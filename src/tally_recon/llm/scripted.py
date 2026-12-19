"""A deterministic ``StructuredLLM`` that replays a script. Used by tests and the eval
smoke test; it never touches the network."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence

from pydantic import BaseModel

from tally_recon.errors import AppError
from tally_recon.llm.base import LLMRequest, LLMResponse
from tally_recon.schemas.common import LLMUsage

ScriptItem = BaseModel | AppError


class ScriptExhaustedError(LookupError):
    """A test asked for more responses than it scripted (a test bug, not an app error)."""


class ScriptedLLM:
    """Responses are queued per output schema and consumed in order.

    An ``AppError`` in the queue is raised instead of returned, which is how tests
    inject LLM failures at the agent level.
    """

    model_name = "scripted"

    def __init__(self, script: Mapping[type[BaseModel], Sequence[ScriptItem]]) -> None:
        self._queues: dict[type[BaseModel], deque[ScriptItem]] = {
            schema: deque(items) for schema, items in script.items()
        }
        self.requests: list[LLMRequest[BaseModel]] = []

    async def complete[T: BaseModel](self, request: LLMRequest[T]) -> LLMResponse[T]:
        self.requests.append(request)
        queue = self._queues.get(request.schema)
        if not queue:
            raise ScriptExhaustedError(f"no scripted response left for {request.schema.__name__}")
        item = queue.popleft()
        if isinstance(item, AppError):
            raise item
        if not isinstance(item, request.schema):
            raise TypeError(f"scripted {type(item).__name__} for {request.schema.__name__}")
        usage = LLMUsage(calls=1, input_tokens=len(request.user) // 4, output_tokens=200)
        return LLMResponse(parsed=item, model=self.model_name, usage=usage)
