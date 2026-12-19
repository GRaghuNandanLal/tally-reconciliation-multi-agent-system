"""The error taxonomy is a contract: one class per code, safe messages, correct families."""

from __future__ import annotations

import pytest

from tally_recon import errors as e
from tally_recon.errors import AppError, ErrorCode, ErrorInfo


def test_every_error_code_has_exactly_one_concrete_class() -> None:
    registry = AppError.registry()
    assert set(registry) == set(ErrorCode)
    assert len(set(registry.values())) == len(ErrorCode)
    for code, cls in registry.items():
        assert cls.code is code


@pytest.mark.parametrize(
    "category",
    [
        e.DocumentError,
        e.ExtractionError,
        e.LLMError,
        e.BudgetExceededError,
        e.PersistenceError,
        e.SecurityError,
        e.RunError,
    ],
)
def test_categories_cannot_be_raised(category: type[AppError]) -> None:
    with pytest.raises(TypeError, match="is a category"):
        category("boom")


def test_app_error_root_cannot_be_raised() -> None:
    with pytest.raises(TypeError, match="is a category"):
        AppError("boom")


def test_subclass_must_declare_its_own_code() -> None:
    with pytest.raises(TypeError, match="must declare its own"):

        class _NoCode(e.LLMError):  # pyright: ignore[reportUnusedClass]
            pass


def test_codes_cannot_be_shared() -> None:
    with pytest.raises(TypeError, match="already owned by LLMTimeout"):

        class _Dup(e.LLMError):  # pyright: ignore[reportUnusedClass]
            code = ErrorCode.LLM_TIMEOUT


@pytest.mark.parametrize(
    ("cls", "family"),
    [
        (e.UnsupportedDocumentTypeError, e.DocumentError),
        (e.DocumentTooLargeError, e.DocumentError),
        (e.TooManyPagesError, e.DocumentError),
        (e.DocumentTextTooLongError, e.DocumentError),
        (e.CorruptDocumentError, e.DocumentError),
        (e.EncryptedDocumentError, e.DocumentError),
        (e.NoExtractableTextError, e.DocumentError),
        (e.EmptyDocumentError, e.DocumentError),
        (e.ExtractionFailedError, e.ExtractionError),
        (e.WrongDocumentTypeError, e.ExtractionError),
        (e.LLMTimeout, e.LLMError),
        (e.LLMRateLimited, e.LLMError),
        (e.LLMUnavailable, e.LLMError),
        (e.LLMCircuitOpen, e.LLMUnavailable),
        (e.LLMInvalidOutput, e.LLMError),
        (e.LLMRefusal, e.LLMError),
        (e.LLMRequestRejected, e.LLMError),
        (e.LLMAuthFailed, e.LLMError),
        (e.RunTokenBudgetExceeded, e.BudgetExceededError),
        (e.RunTimeBudgetExceeded, e.BudgetExceededError),
        (e.DailySpendCapExceeded, e.BudgetExceededError),
        (e.DatabaseUnavailableError, e.PersistenceError),
        (e.PersistenceFailedError, e.PersistenceError),
        (e.PromptInjectionDetected, e.SecurityError),
        (e.RateLimitExceededError, e.SecurityError),
    ],
)
def test_families(cls: type[AppError], family: type[AppError]) -> None:
    assert issubclass(cls, family)
    assert issubclass(cls, AppError)


def test_only_transient_failures_are_retryable() -> None:
    retryable = {code for code, cls in AppError.registry().items() if cls.retryable}
    assert retryable == {
        ErrorCode.LLM_TIMEOUT,
        ErrorCode.LLM_RATE_LIMITED,
        ErrorCode.LLM_UNAVAILABLE,
        ErrorCode.DB_UNAVAILABLE,
    }


def test_circuit_open_is_not_retryable_even_though_it_is_unavailable() -> None:
    assert issubclass(e.LLMCircuitOpen, e.LLMUnavailable)
    assert e.LLMCircuitOpen.retryable is False


@pytest.mark.parametrize("cls", list(AppError.registry().values()))
def test_every_error_has_a_safe_message_and_http_status(cls: type[AppError]) -> None:
    assert 400 <= cls.http_status <= 599
    assert cls.default_message.strip()
    assert cls.default_message.endswith(".")


def test_detail_never_reaches_client_facing_info() -> None:
    secret_detail = "provider said: invalid key sk-live-123 at /srv/app/llm.py:42"
    err = e.LLMAuthFailed(secret_detail)

    info = err.to_info()

    assert info == ErrorInfo(
        code=ErrorCode.LLM_AUTH_FAILED, message=err.default_message, retryable=False
    )
    assert "sk-live" not in info.model_dump_json()
    assert secret_detail in str(err)  # but it IS available for server-side logs
    assert str(err).startswith("[LLM_AUTH_FAILED]")


def test_custom_safe_message_overrides_default() -> None:
    err = e.TooManyPagesError("pages=40 max=10", message="Max 10 pages; this file has 40.")
    assert err.to_info().message == "Max 10 pages; this file has 40."


def test_rate_limited_carries_retry_after() -> None:
    err = e.LLMRateLimited("429 from provider", retry_after_s=2.5)
    assert err.retry_after_s == 2.5
    assert err.context == {"retry_after_s": 2.5}
    assert err.retryable


def test_input_validation_error_keeps_field_errors() -> None:
    err = e.InputValidationError(field_errors={"comment": "required for override"})
    assert err.field_errors == {"comment": "required for override"}
    assert err.http_status == 422


def test_error_with_no_detail_has_code_only_str() -> None:
    assert str(e.RunNotFoundError()) == "[RUN_NOT_FOUND]"
