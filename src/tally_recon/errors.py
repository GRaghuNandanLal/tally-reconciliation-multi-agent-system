"""Error taxonomy for the whole application.

Every failure the system can produce is one of the concrete classes below. Each
concrete class owns exactly one stable :class:`ErrorCode`, so a code identifies
one failure mode across logs, traces, the API, the audit trail and the tests.

Every error carries three separate things:

* ``code``          stable, machine-readable, safe to show anyone.
* ``safe_message``  plain-English text for end users. Never contains internals.
* ``detail``        internal context for logs and traces only. Never sent to clients.
                    Must not contain document text, secrets, or raw LLM output.

Abstract category classes (``DocumentError``, ``LLMError`` ...) exist so callers
can catch a family of failures; they have no code and cannot be raised directly.

See ``docs/error-handling.md`` for how each error is produced and handled.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict


class ErrorCode(StrEnum):
    """Stable error codes. Values are part of the public API: never rename one."""

    # Generic
    INTERNAL_ERROR = "INTERNAL_ERROR"
    REQUEST_VALIDATION_FAILED = "REQUEST_VALIDATION_FAILED"
    NOT_FOUND = "NOT_FOUND"
    METHOD_NOT_ALLOWED = "METHOD_NOT_ALLOWED"

    # Documents, raised at intake
    DOC_UNSUPPORTED_TYPE = "DOC_UNSUPPORTED_TYPE"
    DOC_TOO_LARGE = "DOC_TOO_LARGE"
    DOC_TOO_MANY_PAGES = "DOC_TOO_MANY_PAGES"
    DOC_TEXT_TOO_LONG = "DOC_TEXT_TOO_LONG"
    DOC_CORRUPT = "DOC_CORRUPT"
    DOC_PASSWORD_PROTECTED = "DOC_PASSWORD_PROTECTED"  # noqa: S105 - an error code, not a secret
    DOC_NO_TEXT = "DOC_NO_TEXT"
    DOC_SCAN_UNREADABLE = "DOC_SCAN_UNREADABLE"
    DOC_OCR_FAILED = "DOC_OCR_FAILED"
    DOC_EMPTY = "DOC_EMPTY"

    # Extraction
    EXTRACTION_FAILED = "EXTRACTION_FAILED"
    EXTRACTION_WRONG_DOC_TYPE = "EXTRACTION_WRONG_DOC_TYPE"

    # LLM provider
    LLM_TIMEOUT = "LLM_TIMEOUT"
    LLM_RATE_LIMITED = "LLM_RATE_LIMITED"
    LLM_UNAVAILABLE = "LLM_UNAVAILABLE"
    LLM_CIRCUIT_OPEN = "LLM_CIRCUIT_OPEN"
    LLM_INVALID_OUTPUT = "LLM_INVALID_OUTPUT"
    LLM_REFUSAL = "LLM_REFUSAL"
    LLM_REQUEST_REJECTED = "LLM_REQUEST_REJECTED"
    LLM_AUTH_FAILED = "LLM_AUTH_FAILED"

    # Budgets
    BUDGET_RUN_TOKENS = "BUDGET_RUN_TOKENS"
    BUDGET_RUN_TIME = "BUDGET_RUN_TIME"
    BUDGET_DAILY_SPEND = "BUDGET_DAILY_SPEND"

    # Matching
    MATCHING_FAILED = "MATCHING_FAILED"

    # Persistence
    DB_UNAVAILABLE = "DB_UNAVAILABLE"
    PERSISTENCE_FAILED = "PERSISTENCE_FAILED"

    # Configuration
    CONFIG_INVALID = "CONFIG_INVALID"

    # Security
    SECURITY_PROMPT_INJECTION = "SECURITY_PROMPT_INJECTION"
    RATE_LIMITED = "RATE_LIMITED"

    # Run lifecycle
    RUN_NOT_FOUND = "RUN_NOT_FOUND"
    RUN_STATE_CONFLICT = "RUN_STATE_CONFLICT"
    RUN_CANCELLED = "RUN_CANCELLED"


class ErrorInfo(BaseModel):
    """Serializable, client-safe snapshot of an error.

    This is what graph nodes store in run state and what the audit trail records.
    It deliberately has no ``detail`` field: internal detail goes to logs only.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ErrorCode
    message: str
    retryable: bool


class AppError(Exception):
    """Root of every error the application raises on purpose.

    Subclasses declare ``code``, ``http_status``, ``retryable`` and
    ``default_message`` as class attributes. Pass ``abstract=True`` in the class
    statement for category classes that group codes but are never raised.
    """

    code: ClassVar[ErrorCode]
    http_status: ClassVar[int] = 500
    retryable: ClassVar[bool] = False
    default_message: ClassVar[str] = "Something went wrong. Please try again later."

    _registry: ClassVar[dict[ErrorCode, type[AppError]]] = {}
    _is_abstract: ClassVar[bool] = True

    def __init_subclass__(cls, *, abstract: bool = False, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        cls._is_abstract = abstract
        if abstract:
            return
        code = cls.__dict__.get("code")
        if not isinstance(code, ErrorCode):
            raise TypeError(f"{cls.__name__} must declare its own `code: ErrorCode`")
        if code in AppError._registry:
            other = AppError._registry[code].__name__
            raise TypeError(f"{code} is already owned by {other}; codes must be unique")
        AppError._registry[code] = cls

    def __init__(
        self,
        detail: str = "",
        *,
        message: str | None = None,
        context: Mapping[str, str | int | float | bool | None] | None = None,
    ) -> None:
        if type(self)._is_abstract:
            raise TypeError(f"{type(self).__name__} is a category; raise a concrete subclass")
        self.detail = detail
        self.safe_message = message or self.default_message
        self.context: dict[str, str | int | float | bool | None] = dict(context or {})
        super().__init__(f"[{self.code}] {detail}" if detail else f"[{self.code}]")

    def to_info(self) -> ErrorInfo:
        """Client-safe snapshot for run state, SSE events and the audit trail."""
        return ErrorInfo(code=self.code, message=self.safe_message, retryable=self.retryable)

    @classmethod
    def registry(cls) -> Mapping[ErrorCode, type[AppError]]:
        """Read-only view of ``ErrorCode -> concrete class``."""
        return dict(AppError._registry)


# --------------------------------------------------------------------------- #
# Generic
# --------------------------------------------------------------------------- #
class InternalError(AppError):
    """An unexpected failure. Global handlers wrap unknown exceptions in this."""

    code = ErrorCode.INTERNAL_ERROR


class InputValidationError(AppError):
    """A request failed validation. Named to avoid shadowing ``pydantic.ValidationError``."""

    code = ErrorCode.REQUEST_VALIDATION_FAILED
    http_status = 422
    default_message = "Some fields are missing or invalid."

    def __init__(
        self,
        detail: str = "",
        *,
        field_errors: Mapping[str, str] | None = None,
        message: str | None = None,
    ) -> None:
        super().__init__(detail, message=message)
        self.field_errors: dict[str, str] = dict(field_errors or {})


class RouteNotFoundError(AppError):
    """Unknown URL. Mapped from Starlette's 404 so it uses the standard error shape."""

    code = ErrorCode.NOT_FOUND
    http_status = 404
    default_message = "Not found."


class MethodNotAllowedError(AppError):
    code = ErrorCode.METHOD_NOT_ALLOWED
    http_status = 405
    default_message = "That method is not allowed on this URL."


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #
class DocumentError(AppError, abstract=True):
    """A file was rejected at intake. Scoped to one document, never the whole run."""

    http_status = 422


class UnsupportedDocumentTypeError(DocumentError):
    code = ErrorCode.DOC_UNSUPPORTED_TYPE
    http_status = 415
    default_message = "Only PDF, Word (.docx), JPG and PNG files are supported."


class DocumentTooLargeError(DocumentError):
    code = ErrorCode.DOC_TOO_LARGE
    http_status = 413
    default_message = "The file is larger than the upload limit."


class TooManyPagesError(DocumentError):
    code = ErrorCode.DOC_TOO_MANY_PAGES
    default_message = "The document has more pages than allowed."


class DocumentTextTooLongError(DocumentError):
    code = ErrorCode.DOC_TEXT_TOO_LONG
    default_message = "The document contains more text than can be processed."


class CorruptDocumentError(DocumentError):
    code = ErrorCode.DOC_CORRUPT
    default_message = "The file could not be read. It may be damaged."


class EncryptedDocumentError(DocumentError):
    code = ErrorCode.DOC_PASSWORD_PROTECTED
    default_message = "The file is password-protected. Upload an unlocked copy."


class NoExtractableTextError(DocumentError):
    code = ErrorCode.DOC_NO_TEXT
    default_message = "No readable text was found in the file."


class UnreadableScanError(DocumentError):
    """OCR read the image, but too unreliably to use."""

    code = ErrorCode.DOC_SCAN_UNREADABLE
    default_message = (
        "The image is too unclear to read reliably. Retake it straight on, in good light "
        "and in focus, or upload the original PDF or Word file."
    )


class OcrFailedError(DocumentError):
    """The OCR program is missing, crashed or ran out of time."""

    code = ErrorCode.DOC_OCR_FAILED
    http_status = 503
    default_message = (
        "We couldn't read this image right now. Try again, or upload the original PDF or Word file."
    )


class EmptyDocumentError(DocumentError):
    code = ErrorCode.DOC_EMPTY
    default_message = "The file is empty."


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #
class ExtractionError(AppError, abstract=True):
    """Structured data could not be obtained from a valid document."""

    http_status = 422


class ExtractionFailedError(ExtractionError):
    code = ErrorCode.EXTRACTION_FAILED
    default_message = "We couldn't extract usable data from this document."


class WrongDocumentTypeError(ExtractionError):
    code = ErrorCode.EXTRACTION_WRONG_DOC_TYPE
    default_message = "This document doesn't look like the type it was uploaded as."


# --------------------------------------------------------------------------- #
# LLM provider (raised only by the single LLM wrapper)
# --------------------------------------------------------------------------- #
class LLMError(AppError, abstract=True):
    """Failure talking to the language model. ``retryable`` drives the retry policy."""

    http_status = 503
    default_message = "The AI service is temporarily unavailable. Please try again shortly."


class LLMTimeout(LLMError):
    code = ErrorCode.LLM_TIMEOUT
    http_status = 504
    retryable = True


class LLMRateLimited(LLMError):
    code = ErrorCode.LLM_RATE_LIMITED
    retryable = True

    def __init__(
        self,
        detail: str = "",
        *,
        retry_after_s: float | None = None,
        message: str | None = None,
    ) -> None:
        super().__init__(detail, message=message, context={"retry_after_s": retry_after_s})
        self.retry_after_s = retry_after_s


class LLMUnavailable(LLMError):
    """5xx or connection failure from the provider."""

    code = ErrorCode.LLM_UNAVAILABLE
    retryable = True


class LLMCircuitOpen(LLMUnavailable):
    """Raised without calling the provider while the circuit breaker is open."""

    code = ErrorCode.LLM_CIRCUIT_OPEN
    retryable = False


class LLMInvalidOutput(LLMError):
    """Output still failed schema validation after the single repair attempt."""

    code = ErrorCode.LLM_INVALID_OUTPUT
    http_status = 502
    default_message = "The AI returned a response we couldn't use."


class LLMRefusal(LLMError):
    code = ErrorCode.LLM_REFUSAL
    http_status = 502
    default_message = "The AI declined to process this document."


class LLMRequestRejected(LLMError):
    """Provider returned a non-auth 4xx (bad request, context too long). Never retried."""

    code = ErrorCode.LLM_REQUEST_REJECTED
    http_status = 502
    default_message = "The AI service rejected this request."


class LLMAuthFailed(LLMError):
    """401/403 from the provider. An operator problem: never retried, alerts in logs."""

    code = ErrorCode.LLM_AUTH_FAILED


# --------------------------------------------------------------------------- #
# Budgets
# --------------------------------------------------------------------------- #
class BudgetExceededError(AppError, abstract=True):
    """A token, time or money budget would be exceeded. Checked before spending."""

    http_status = 429


class RunTokenBudgetExceeded(BudgetExceededError):
    code = ErrorCode.BUDGET_RUN_TOKENS
    default_message = "This run reached its processing limit. Remaining items need manual review."


class RunTimeBudgetExceeded(BudgetExceededError):
    code = ErrorCode.BUDGET_RUN_TIME
    http_status = 504
    default_message = "This run took too long. Remaining items need manual review."


class DailySpendCapExceeded(BudgetExceededError):
    code = ErrorCode.BUDGET_DAILY_SPEND
    default_message = (
        "The live demo has reached today's usage limit. Showing a pre-computed sample run instead."
    )


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #
class MatchingError(AppError):
    """An invariant inside the deterministic matcher was violated (a bug, not bad data).

    Bad data never raises: it becomes a discrepancy. This error means the matcher
    itself could not produce a trustworthy result for a line or a run.
    """

    code = ErrorCode.MATCHING_FAILED
    default_message = "Matching could not be completed. The items need manual review."


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
class PersistenceError(AppError, abstract=True):
    pass


class DatabaseUnavailableError(PersistenceError):
    code = ErrorCode.DB_UNAVAILABLE
    http_status = 503
    retryable = True
    default_message = "The service is temporarily unavailable. Please try again shortly."


class PersistenceFailedError(PersistenceError):
    code = ErrorCode.PERSISTENCE_FAILED


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
class ConfigError(AppError):
    """Invalid or missing configuration. Raised at startup only; aborts boot."""

    code = ErrorCode.CONFIG_INVALID
    default_message = "The service is misconfigured."


# --------------------------------------------------------------------------- #
# Security
# --------------------------------------------------------------------------- #
class SecurityError(AppError, abstract=True):
    pass


class PromptInjectionDetected(SecurityError):
    """Recorded (not propagated) when a document contains instructions aimed at the AI.

    The intake node neutralises the offending spans, attaches this error's
    ``ErrorInfo`` to the document, and raises a security exception for human review.
    """

    code = ErrorCode.SECURITY_PROMPT_INJECTION
    http_status = 422
    default_message = (
        "This document contains text that looks like instructions to the AI. "
        "It was ignored and flagged for review."
    )


class RateLimitExceededError(SecurityError):
    code = ErrorCode.RATE_LIMITED
    http_status = 429
    default_message = "Too many requests. Please wait a minute and try again."

    def __init__(self, detail: str = "", *, retry_after_s: float, message: str | None = None):
        super().__init__(detail, message=message, context={"retry_after_s": retry_after_s})
        self.retry_after_s = retry_after_s


# --------------------------------------------------------------------------- #
# Run lifecycle
# --------------------------------------------------------------------------- #
class RunError(AppError, abstract=True):
    pass


class RunNotFoundError(RunError):
    code = ErrorCode.RUN_NOT_FOUND
    http_status = 404
    default_message = "That run does not exist."


class RunStateConflictError(RunError):
    """E.g. submitting an approval for a run that is not awaiting approval."""

    code = ErrorCode.RUN_STATE_CONFLICT
    http_status = 409
    default_message = "This run is not in a state that allows that action."


class RunCancelledError(RunError):
    code = ErrorCode.RUN_CANCELLED
    http_status = 409
    default_message = "This run was cancelled."
