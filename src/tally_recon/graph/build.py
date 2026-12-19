"""The LangGraph state machine.

    intake -> extraction -> matching --(clean)--------------------------------> finalize
                                     \\-> analyze -> verify --(revise once)--> analyze
                                                           \\-> prepare_review -> approval_gate
                                     approval_gate --(vendor follow-up)--> communicate -> finalize
                                                   \\----------------------------------> finalize

Every node is wrapped by :func:`_wrap`, which emits timeline events, writes one audit
record, appends non-fatal ``NodeError``s, and turns an unexpected failure into a typed
``FAILED`` run instead of an exception (every edge then routes a failed run to END).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import structlog
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime

from tally_recon.errors import AppError, InternalError
from tally_recon.graph import nodes
from tally_recon.graph.nodes import Deps, RunContext, Step
from tally_recon.observability import NodeSpan
from tally_recon.schemas.run import ErrorScope, NodeError, RunEventType, RunState, RunStatus

log = structlog.get_logger(__name__)

NodeBody = Callable[[RunState, Deps, RunContext], Awaitable[Step]]

LABELS = {
    "intake": "Checking documents and redacting sensitive data",
    "extraction": "Extracting fields",
    "matching": "Running the three-way match",
    "analyze": "Analysing exceptions",
    "verify": "Verifying analyses against the facts",
    "prepare_review": "Preparing the review",
    "approval_gate": "Applying reviewer decisions",
    "communicate": "Drafting the vendor email",
    "finalize": "Finalising",
}
ACTORS = {"approval_gate": "system:approval-gate", "finalize": "system:finalize"}


def _wrap(name: str, body: NodeBody, deps: Deps) -> Callable[..., Awaitable[dict[str, Any]]]:
    store = deps.store

    async def node(state: RunState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        context = runtime.context or RunContext()
        started_at = datetime.now(UTC)
        input_value = {"node": name, "state": state.model_dump(mode="json", exclude={"usage"})}
        if name != "approval_gate":  # the gate re-runs on resume; announce it only once
            await store.append_event(
                state.run_id, RunEventType.NODE_STARTED, LABELS[name], node=name
            )
        try:
            step = await body(state, deps, context)
        except GraphBubbleUp:
            raise  # LangGraph control flow (interrupt): not an error
        except Exception as exc:  # node boundary: every failure becomes typed
            error = exc if isinstance(exc, AppError) else InternalError(type(exc).__name__)
            if not isinstance(exc, AppError):
                log.exception("node.crashed", node=name, run_id=str(state.run_id))
            return await _fail(name, state, deps, error, input_value, started_at)

        await store.append_audit(
            state.run_id,
            actor=ACTORS.get(name, f"agent:{name}"),
            node=name,
            action="completed_with_errors" if step.errors else "completed",
            input_value=input_value,
            output_summary=step.summary,
            decision=step.decision,
            error_code=step.errors[0].error.code if step.errors else None,
            model=step.model,
            usage=step.usage if step.usage.calls else None,
        )
        degraded = bool(step.errors)
        await store.append_event(
            state.run_id,
            RunEventType.NODE_DEGRADED if degraded else RunEventType.NODE_COMPLETED,
            step.summary,
            node=name,
            data={"errors": len(step.errors)},
            error=step.errors[0].error if degraded else None,
        )
        await deps.tracer.node(
            NodeSpan(
                run_id=state.run_id,
                node=name,
                started_at=started_at,
                ended_at=datetime.now(UTC),
                status="completed_with_errors" if degraded else "completed",
                summary=step.summary,
                error_code=step.errors[0].error.code.value if degraded else None,
            )
        )
        return {**step.update, "errors": step.errors} if step.errors else step.update

    node.__name__ = name
    return node


async def _fail(
    name: str,
    state: RunState,
    deps: Deps,
    error: AppError,
    input_value: Any,
    started_at: datetime,
) -> dict[str, Any]:
    info = error.to_info()
    log.warning(
        "node.failed", node=name, run_id=str(state.run_id), code=info.code, detail=error.detail
    )
    await deps.store.append_audit(
        state.run_id,
        actor=ACTORS.get(name, f"agent:{name}"),
        node=name,
        action="failed",
        input_value=input_value,
        output_summary=info.message,
        error_code=info.code,
    )
    await deps.store.set_run_status(state.run_id, RunStatus.FAILED, info.message)
    await deps.store.append_event(
        state.run_id, RunEventType.RUN_FAILED, info.message, node=name, error=info
    )
    await deps.tracer.node(
        NodeSpan(
            run_id=state.run_id,
            node=name,
            started_at=started_at,
            ended_at=datetime.now(UTC),
            status="failed",
            summary=info.message,
            error_code=info.code.value,
        )
    )
    return {
        "status": RunStatus.FAILED,
        "summary": info.message,
        "errors": (NodeError(node=name, scope=ErrorScope.RUN, ref=None, error=info),),
    }


def _uses_uploads(body: Callable[[RunState, Deps, Any], Awaitable[Step]]) -> NodeBody:
    async def call(state: RunState, deps: Deps, context: RunContext) -> Step:
        return await body(state, deps, context.uploads)

    return call


def _plain(body: Callable[[RunState, Deps], Awaitable[Step]]) -> NodeBody:
    async def call(state: RunState, deps: Deps, _context: RunContext) -> Step:
        return await body(state, deps)

    return call


def _failed(state: RunState) -> bool:
    return state.status is RunStatus.FAILED


def _after_matching(state: RunState) -> str:
    if _failed(state):
        return END
    return "analyze" if state.match and state.match.discrepancies else "finalize"


def _after_verify(state: RunState) -> str:
    if _failed(state):
        return END
    return "analyze" if nodes.needs_revision(state) else "prepare_review"


def _after_gate(state: RunState) -> str:
    if _failed(state):
        return END
    return "communicate" if nodes.follow_ups(state) else "finalize"


def _then(target: str) -> Callable[[RunState], str]:
    def route(state: RunState) -> str:
        return END if _failed(state) else target

    route.__name__ = f"to_{target}"
    return route


def build_graph(
    deps: Deps, checkpointer: BaseCheckpointSaver[str]
) -> CompiledStateGraph[RunState, RunContext, RunState, RunState]:
    graph = StateGraph(RunState, context_schema=RunContext)
    bodies: dict[str, NodeBody] = {
        "intake": _uses_uploads(nodes.intake),
        "extraction": _plain(nodes.extraction),
        "matching": _plain(nodes.matching),
        "analyze": _plain(nodes.analyze),
        "verify": _plain(nodes.verify),
        "prepare_review": _plain(nodes.prepare_review),
        "approval_gate": _plain(nodes.approval_gate),
        "communicate": _plain(nodes.communicate),
        "finalize": _plain(nodes.finalize),
    }
    for name, body in bodies.items():
        graph.add_node(name, _wrap(name, body, deps))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", _then("extraction"), ["extraction", END])
    graph.add_conditional_edges("extraction", _then("matching"), ["matching", END])
    graph.add_conditional_edges("matching", _after_matching, ["analyze", "finalize", END])
    graph.add_conditional_edges("analyze", _then("verify"), ["verify", END])
    graph.add_conditional_edges("verify", _after_verify, ["analyze", "prepare_review", END])
    graph.add_conditional_edges("prepare_review", _then("approval_gate"), ["approval_gate", END])
    graph.add_conditional_edges("approval_gate", _after_gate, ["communicate", "finalize", END])
    graph.add_conditional_edges("communicate", _then("finalize"), ["finalize", END])
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)
