"""Every error response has one shape: ``{error_code, message, request_id, details}``.

Messages come from the taxonomy's client-safe defaults. Internal detail (exception text,
SQL, paths, provider messages, raw model output) goes to the server log only.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import structlog
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from tally_recon.errors import (
    AppError,
    DocumentTooLargeError,
    InputValidationError,
    InternalError,
    MethodNotAllowedError,
    RateLimitExceededError,
    RouteNotFoundError,
)
from tally_recon.schemas.api import ErrorResponse, FieldErrorDetail

log = structlog.get_logger(__name__)


def body_too_large() -> DocumentTooLargeError:
    return DocumentTooLargeError(
        "request body over limit", message="The upload is larger than the allowed size."
    )


def request_id_of(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    return rid if isinstance(rid, str) else "unknown"


def error_response(
    error: AppError, request_id: str, *, headers: Mapping[str, str] | None = None
) -> JSONResponse:
    info = error.to_info()
    details: tuple[FieldErrorDetail, ...] = ()
    if isinstance(error, InputValidationError):
        details = tuple(
            FieldErrorDetail(field=f[:200], message=m[:300])
            for f, m in sorted(error.field_errors.items())
        )
    body = ErrorResponse(
        error_code=info.code, message=info.message, request_id=request_id, details=details
    )
    out = dict(headers or {})
    if isinstance(error, RateLimitExceededError):
        out["Retry-After"] = str(max(1, round(error.retry_after_s)))
    return JSONResponse(body.model_dump(mode="json"), status_code=error.http_status, headers=out)


def field_errors(errors: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Pydantic errors -> {field path: message}. Input values are never included."""
    out: dict[str, str] = {}
    for err in errors:
        loc = [str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path", "header")]
        message = str(err.get("msg", "Invalid value")).removeprefix("Value error, ")
        out.setdefault(".".join(loc) or "request", message)
    return out


def from_validation_error(exc: ValidationError) -> InputValidationError:
    return InputValidationError(
        f"{exc.error_count()} validation error(s)",
        field_errors=field_errors(exc.errors(include_input=False, include_url=False)),
    )


async def _app_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, AppError):  # pragma: no cover - registered for AppError only
        raise exc
    level = log.error if exc.http_status >= 500 else log.info
    level("request.error", code=exc.code, detail=exc.detail, path=request.url.path)
    return error_response(exc, request_id_of(request))


async def _validation(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):  # pragma: no cover
        raise exc
    error = InputValidationError(
        "request validation failed", field_errors=field_errors(exc.errors())
    )
    log.info("request.invalid", fields=sorted(error.field_errors), path=request.url.path)
    return error_response(error, request_id_of(request))


async def _http(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, StarletteHTTPException):  # pragma: no cover
        raise exc
    headers: dict[str, str] = {}
    error: AppError
    if exc.status_code == 404:
        error = RouteNotFoundError(request.url.path[:200])
    elif exc.status_code == 405:
        error = MethodNotAllowedError(request.method)
        if exc.headers and "Allow" in exc.headers:
            headers["Allow"] = exc.headers["Allow"]
    elif exc.status_code == 413:
        error = body_too_large()
    elif 400 <= exc.status_code < 500:
        error = InputValidationError(
            f"http {exc.status_code}", message="The request could not be read."
        )
    else:
        error = InternalError(f"http {exc.status_code}")
    log.info("request.http_error", status=exc.status_code, path=request.url.path)
    return error_response(error, request_id_of(request), headers=headers)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(RequestValidationError, _validation)
    app.add_exception_handler(StarletteHTTPException, _http)
