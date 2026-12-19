"""Request body limits, enforced before the body is read.

A declared ``Content-Length`` over the limit is refused without reading a byte. A
chunked body (no length) is counted as it streams and refused at the first chunk past
the limit, so an oversized upload never sits in memory or on disk.

This replaces the framework's built-in limiter on purpose: that one answers with a plain
text 413 from outside every user middleware, so the reply would have neither the
standard error shape nor the request id and security headers.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from starlette.datastructures import Headers
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from tally_recon.api.errors import body_too_large, error_response
from tally_recon.config import Settings

DEFAULT_MAX_BODY_BYTES = 64 * 1024
"""Every route without its own limit (decisions, finalize, ...) accepts at most this."""
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def upload_body_limit(settings: Settings) -> int:
    """The run-upload route takes up to three files of ``MAX_UPLOAD_BYTES`` each. Each
    file is checked against ``MAX_UPLOAD_BYTES`` again, on its own, at intake."""
    return 3 * settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES


class BodyTooLargeError(HTTPException):
    """An HTTPException, so FastAPI's body parsing re-raises it as is (it turns any other
    exception raised while reading the body into a 400)."""

    def __init__(self) -> None:
        super().__init__(status_code=413, detail="request body over limit")


_LENGTH = re.compile(r"[0-9]{1,18}")  # ASCII only: int() rejects "²", which isdigit() accepts


def _declared_length(scope: Scope) -> int | None:
    value = Headers(scope=scope).get("content-length", "").strip()
    return int(value) if _LENGTH.fullmatch(value) else None


class BodyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        limits: Mapping[tuple[str, str], int],
        default_limit: int = DEFAULT_MAX_BODY_BYTES,
    ) -> None:
        """``limits`` maps ``(method, path)`` to that route's limit in bytes."""
        self.app = app
        self.limits = dict(limits)
        self.default_limit = default_limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self.limits.get((scope["method"], scope["path"]), self.default_limit)
        declared = _declared_length(scope)
        if declared is not None and declared > limit:
            await self._reject(scope, receive, send)
            return

        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise BodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except BodyTooLargeError:
            if started:
                raise
            await self._reject(scope, receive, send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send) -> None:
        request_id = scope.get("state", {}).get("request_id", "unknown")
        response = error_response(body_too_large(), request_id, headers={"Connection": "close"})
        await response(scope, receive, send)
