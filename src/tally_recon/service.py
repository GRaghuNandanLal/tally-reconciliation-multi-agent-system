"""RunService: the one entry point the API and the tests use to drive runs.

Runs execute in-process as asyncio tasks (decision D8). State lives in the LangGraph
checkpointer (thread_id = run_id) and the app database, so a run awaiting approval
survives a page refresh and a server restart. Raw upload bytes are held only in memory
for the duration of the first invocation.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
from collections import defaultdict
from collections.abc import Coroutine, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import structlog
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from sqlalchemy.exc import IntegrityError

from tally_recon.agents.approval import require_complete, resolve_decision
from tally_recon.agents.intake import Upload
from tally_recon.config import Settings
from tally_recon.errors import (
    AppError,
    ErrorInfo,
    InputValidationError,
    InternalError,
    RunCancelledError,
    RunNotFoundError,
    RunStateConflictError,
    RunTimeBudgetExceeded,
)
from tally_recon.graph.nodes import RunContext
from tally_recon.llm.budget import RunBudget, budget_scope
from tally_recon.llm.replay import replay_scope
from tally_recon.observability import LogTracer, Tracer
from tally_recon.persistence.store import Store
from tally_recon.schemas.common import DocumentType
from tally_recon.schemas.review import ApprovalDecision, DecisionInput
from tally_recon.schemas.run import RunEventType, RunState, RunStatus

log = structlog.get_logger(__name__)

PIPELINE_VERSION = "p4.1"
"""Bump when prompts or matching rules change: identical documents then start a new run."""
INTAKE_VERSION = "docx"
"""Bump when intake accepts or reads files differently: a file that was rejected before
must start a new run instead of returning the old rejection."""

_UNSAFE_ACTOR = re.compile(r"[^A-Za-z0-9_.\-]")

Graph = CompiledStateGraph[RunState, RunContext, RunState, RunState]


def idempotency_key(uploads: Sequence[Upload]) -> str:
    parts = sorted(f"{u.doc_type.value}:{hashlib.sha256(u.data).hexdigest()}" for u in uploads)
    return hashlib.sha256("|".join([PIPELINE_VERSION, INTAKE_VERSION, *parts]).encode()).hexdigest()


def reviewer_actor(reviewer: str) -> str:
    return "user:" + (_UNSAFE_ACTOR.sub("-", reviewer)[:64] or "unknown")


def _decision_summary(d: ApprovalDecision) -> str:
    text = f"{d.discrepancy_id}: {d.choice.value} -> {d.outcome.value}"
    return f"{text}; comment: {d.comment}" if d.comment else text


@dataclass(frozen=True)
class RunLimits:
    """Per-run budgets. Each graph invocation (before the approval gate, and after it)
    gets its own time window: time spent waiting for the human is not counted."""

    token_budget: int = 60_000
    timeout_s: float = 180.0

    @classmethod
    def from_settings(cls, settings: Settings) -> RunLimits:
        return cls(token_budget=settings.run_token_budget, timeout_s=settings.run_timeout_s)


SERVICE_ACTOR = "system:service"
RESTART_MESSAGE = "The server restarted while this run was processing. Please submit it again."

TERMINAL_EVENTS = {
    RunStatus.FAILED: RunEventType.RUN_FAILED,
    RunStatus.CANCELLED: RunEventType.RUN_CANCELLED,
    RunStatus.INTERRUPTED: RunEventType.RUN_FAILED,
}

BACKSTOP_GRACE_S = 10.0
"""Hard ``asyncio.timeout`` margin over the cooperative run deadline."""


@dataclass(frozen=True)
class Submitted:
    run_id: UUID
    status: RunStatus
    reused: bool


class RunService:
    def __init__(
        self,
        graph: Graph,
        store: Store,
        *,
        limits: RunLimits | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._graph = graph
        self._store = store
        self._limits = limits or RunLimits()
        self._tracer = tracer or LogTracer()
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        self._locks: defaultdict[UUID, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._cancelled_by: dict[UUID, str] = {}
        self._shutting_down = False

    @staticmethod
    def _config(run_id: UUID) -> RunnableConfig:
        return {"configurable": {"thread_id": str(run_id)}}

    # -- submit and execute ------------------------------------------------------------------
    async def submit(self, uploads: Sequence[Upload], *, sample: bool = False) -> Submitted:
        """Create a run, or return the existing one for identical documents.

        Sample runs are never shared: everyone has the sample's bytes, so deduplicating
        them would put two visitors' decisions on the same run.
        """
        types = [u.doc_type for u in uploads]
        if len(set(types)) != len(types) or not set(types) <= set(DocumentType):
            raise InputValidationError(
                "duplicate document types", field_errors={"files": "One file per document type."}
            )
        if sample:
            key = hashlib.sha256(f"sample|{uuid4()}".encode()).hexdigest()
        else:
            key = idempotency_key(uploads)
            if (existing := await self._store.find_active_run(key)) is not None:
                return Submitted(existing[0], existing[1], reused=True)
        run_id = uuid4()
        try:
            await self._store.create_run(run_id, key)
        except IntegrityError:  # a concurrent identical submit won the race
            if (existing := await self._store.find_active_run(key)) is not None:
                return Submitted(existing[0], existing[1], reused=True)
            raise InternalError("idempotency race without a winner") from None
        await self._store.append_audit(
            run_id,
            actor="system:service",
            node="service",
            action="run_created",
            input_value={"idempotency_key": key},
            output_summary=f"{len(uploads)} document(s) received",
        )
        await self._store.append_event(run_id, RunEventType.RUN_STARTED, "Run started")
        return Submitted(run_id, RunStatus.RUNNING, reused=False)

    async def execute(
        self, run_id: UUID, uploads: Sequence[Upload], *, sample_id: str | None = None
    ) -> RunStatus:
        """Run the graph from the start until the approval interrupt or the end."""
        key = await self._key_of(run_id)
        state = RunState(run_id=run_id, idempotency_key=key, sample_id=sample_id)
        await self._invoke(run_id, state, RunContext(tuple(uploads)), sample_id=sample_id)
        return await self._store.get_run_status(run_id)

    def start(
        self, run_id: UUID, uploads: Sequence[Upload], *, sample_id: str | None = None
    ) -> asyncio.Task[None]:
        """Schedule :meth:`execute` in the background (used by the API)."""

        async def runner() -> None:
            await self.execute(run_id, uploads, sample_id=sample_id)

        return self._track(run_id, runner())

    def _track(self, run_id: UUID, work: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
        task = asyncio.create_task(work, name=f"run-{run_id}")
        self._tasks[run_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(run_id, None))
        return task

    async def _key_of(self, run_id: UUID) -> str:
        key = await self._store.idempotency_key_of(run_id)  # raises RunNotFoundError
        snapshot = await self._graph.aget_state(self._config(run_id))
        if snapshot.values:
            raise RunStateConflictError("run already executed")
        return key

    async def _invoke(
        self,
        run_id: UUID,
        payload: Any,
        context: RunContext,
        *,
        tokens_used: int = 0,
        sample_id: str | None = None,
    ) -> None:
        budget = RunBudget.start(
            run_id,
            token_limit=self._limits.token_budget,
            timeout_s=self._limits.timeout_s,
            tokens_used=tokens_used,
        )
        try:
            with budget_scope(budget), replay_scope(sample_id):
                async with asyncio.timeout(self._limits.timeout_s + BACKSTOP_GRACE_S):
                    await self._graph.ainvoke(payload, self._config(run_id), context=context)
                await self._publish_reached_status(run_id)
        except TimeoutError:
            # The cooperative deadline degrades LLM items; this backstop catches anything
            # that hangs regardless (a stuck parser, a stuck driver).
            error = RunTimeBudgetExceeded("hard backstop")
            log.warning("run.timed_out", run_id=str(run_id))
            info = error.to_info()
            await self._mark(run_id, RunStatus.FAILED, "timed_out", info.message, error=info)
        except asyncio.CancelledError:
            if self._shutting_down:
                await self._mark(run_id, RunStatus.INTERRUPTED, "interrupted", RESTART_MESSAGE)
            else:
                actor = self._cancelled_by.pop(run_id, SERVICE_ACTOR)
                await self._mark(
                    run_id, RunStatus.CANCELLED, "cancelled", "Run cancelled", actor=actor
                )
            raise
        except AppError as exc:  # store failures inside node wrappers
            log.warning("run.failed", run_id=str(run_id), code=exc.code, detail=exc.detail)
            info = exc.to_info()
            await self._mark(run_id, RunStatus.FAILED, "failed", info.message, error=info)
        finally:
            await self._tracer.flush()

    async def _publish_reached_status(self, run_id: UUID) -> None:
        """Publish where the graph call ended (paused for approval, or completed).

        Only now, after ``ainvoke`` returned, is the matching checkpoint written. A client
        that reacts to the status or the event therefore always reads the state it
        describes (e.g. the review items), never the checkpoint before it.
        """
        state = await self.get_state(run_id)
        if state.status is RunStatus.AWAITING_APPROVAL:
            items = state.review_items
            flagged = sum(i.analysis is None for i in items)
            await self._store.set_run_status(run_id, RunStatus.AWAITING_APPROVAL)
            await self._store.append_event(
                run_id,
                RunEventType.AWAITING_APPROVAL,
                f"{len(items)} item(s) need a decision",
                node="approval_gate",
                data={"items": len(items), "needs_human_review": flagged},
            )
        elif state.status is RunStatus.COMPLETED:
            summary = state.summary or "Run completed"
            await self._store.set_run_status(run_id, RunStatus.COMPLETED, summary)
            await self._store.append_event(
                run_id, RunEventType.RUN_COMPLETED, summary[:300], node="finalize"
            )

    async def _mark(
        self,
        run_id: UUID,
        status: RunStatus,
        action: str,
        message: str,
        *,
        error: ErrorInfo | None = None,
        actor: str = SERVICE_ACTOR,
    ) -> None:
        """Record a terminal transition decided outside the graph: audit record, status,
        then event. Best effort: the database may be the thing that failed."""
        try:
            await self._store.append_audit(
                run_id,
                actor=actor,
                node="service",
                action=action,
                input_value={"run_id": str(run_id), "status": status.value},
                output_summary=message,
            )
            await self._store.set_run_status(run_id, status, message)
            await self._store.append_event(run_id, TERMINAL_EVENTS[status], message, error=error)
        except AppError as exc:
            log.exception("run.status_not_saved", run_id=str(run_id), code=exc.code)

    # -- read --------------------------------------------------------------------------------
    async def get_state(self, run_id: UUID) -> RunState:
        await self._store.get_run_status(run_id)
        snapshot = await self._graph.aget_state(self._config(run_id))
        if not snapshot.values:
            raise RunNotFoundError(f"no checkpoint for {run_id}")
        values = snapshot.values
        return values if isinstance(values, RunState) else RunState.model_validate(values)

    async def snapshot(self, run_id: UUID) -> RunState | None:
        """Like :meth:`get_state`, but None (not an error) for a run that exists and has
        not written its first checkpoint yet."""
        try:
            return await self.get_state(run_id)
        except RunNotFoundError:
            await self._store.get_run_status(run_id)  # re-raises if the run itself is unknown
            return None

    # -- human decisions ------------------------------------------------------------------------
    async def record_decision(
        self, run_id: UUID, decision: DecisionInput, *, reviewer: str
    ) -> ApprovalDecision:
        """Save (or replace) the reviewer's decision for one item. Takes effect on finalize."""
        async with self._locks[run_id]:
            await self._require_awaiting(run_id)
            state = await self.get_state(run_id)
            item = next(
                (i for i in state.review_items if i.discrepancy.id == decision.discrepancy_id), None
            )
            if item is None:
                raise InputValidationError(
                    f"unknown discrepancy {decision.discrepancy_id}",
                    field_errors={"discrepancy_id": "No such item in this run."},
                )
            resolved = resolve_decision(
                item, decision, reviewer=reviewer, decided_at=datetime.now(UTC)
            )
            await self._store.save_decision(run_id, resolved)
            await self._store.append_audit(
                run_id,
                actor=reviewer_actor(reviewer),
                node="approval",
                action=f"decision_{resolved.choice.value}",
                input_value=decision,
                output_summary=_decision_summary(resolved),
                decision=resolved.outcome.value,
            )
            await self._store.append_event(
                run_id,
                RunEventType.DECISION_RECORDED,
                f"Decision recorded: {resolved.choice.value}",
                data={"discrepancy_id": resolved.discrepancy_id, "outcome": resolved.outcome.value},
            )
            return resolved

    async def finalize(self, run_id: UUID) -> RunStatus:
        """Resume the graph with every recorded decision and wait for the end."""
        await self.begin_finalize(run_id)
        if (task := self._tasks.get(run_id)) is not None:
            await asyncio.gather(task, return_exceptions=True)
        return await self._store.get_run_status(run_id)

    async def begin_finalize(self, run_id: UUID) -> None:
        """Validate synchronously (so the API can answer 409/422), then resume the graph
        in the background. RUNNING blocks further decisions while the tail runs."""
        async with self._locks[run_id]:
            await self._require_awaiting(run_id)
            state = await self.get_state(run_id)
            decisions = require_complete(
                state.review_items, await self._store.list_decisions(run_id)
            )
            await self._store.set_run_status(run_id, RunStatus.RUNNING)
        resume = [d.model_dump(mode="json") for d in decisions]
        tokens_used = state.usage.input_tokens + state.usage.output_tokens
        self._track(
            run_id,
            self._invoke(
                run_id,
                Command(resume=resume),
                RunContext(),
                tokens_used=tokens_used,
                sample_id=state.sample_id,
            ),
        )

    async def _require_awaiting(self, run_id: UUID) -> None:
        status = await self._store.get_run_status(run_id)
        if status is RunStatus.CANCELLED:
            raise RunCancelledError(str(run_id))
        if status is not RunStatus.AWAITING_APPROVAL:
            raise RunStateConflictError(f"run is {status.value}")

    # -- lifecycle -------------------------------------------------------------------------------
    async def cancel(self, run_id: UUID, *, actor: str = SERVICE_ACTOR) -> bool:
        """Cancel a processing run (its task) or abandon one awaiting approval.

        Returns False when there was nothing to cancel (finished, failed, unknown run).
        """
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            self._cancelled_by[run_id] = actor
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            return True
        async with self._locks[run_id]:
            if await self._store.get_run_status(run_id) is not RunStatus.AWAITING_APPROVAL:
                return False
            await self._mark(
                run_id,
                RunStatus.CANCELLED,
                "cancelled",
                "Run cancelled while awaiting approval",
                actor=actor,
            )
            return True

    async def recover_after_restart(self) -> list[UUID]:
        """Runs that were mid-flight when the process stopped cannot resume (their raw
        uploads were only in memory): mark them INTERRUPTED. Runs awaiting approval are
        checkpointed and need nothing."""
        stuck = await self._store.runs_with_status(RunStatus.RUNNING)
        for run_id in stuck:
            await self._mark(
                run_id,
                RunStatus.INTERRUPTED,
                "interrupted",
                RESTART_MESSAGE,
            )
        return stuck

    async def shutdown(self, grace_s: float) -> None:
        """Cancel in-flight runs and give them ``grace_s`` to record ``interrupted``
        (a run mid-processing cannot resume: its uploads were only in memory). Runs
        awaiting approval have no task and are untouched: they resume after restart."""
        self._shutting_down = True
        tasks = [t for t in self._tasks.values() if not t.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            _done, pending = await asyncio.wait(tasks, timeout=grace_s)
            if pending:
                log.warning("shutdown.runs_still_pending", count=len(pending))

    @property
    def active_runs(self) -> int:
        return sum(1 for t in self._tasks.values() if not t.done())
