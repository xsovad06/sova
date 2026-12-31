"""Tests for the typed LLM error hierarchy and classifier."""

from __future__ import annotations

import pytest

from sova.llm.errors import (
    BillingError,
    ConfigurationError,
    ContentFilteredError,
    LLMError,
    LLMInvocationError,
    LLMTimeoutError,
    ModelUnavailableError,
    ProviderUnavailableError,
    RateLimitError,
    classify_error,
    classify_exception,
    format_fix_llm_failure,
    is_fallback_eligible,
    resolve_error_category,
)

_ALL_ERRORS = (
    LLMError,
    BillingError,
    ModelUnavailableError,
    RateLimitError,
    ProviderUnavailableError,
    LLMTimeoutError,
    ContentFilteredError,
    LLMInvocationError,
)


class TestHierarchy:
    @pytest.mark.parametrize("cls", _ALL_ERRORS)
    def test_subclasses_runtime_error(self, cls: type[Exception]) -> None:
        assert issubclass(cls, RuntimeError)

    @pytest.mark.parametrize("cls", _ALL_ERRORS[1:])
    def test_subclasses_llm_error(self, cls: type[Exception]) -> None:
        assert issubclass(cls, LLMError)

    def test_caught_by_bare_runtime_error(self) -> None:
        with pytest.raises(RuntimeError):
            raise ModelUnavailableError("claude-opus-5 is not available")


class TestClassifyError:
    def test_none_defaults_to_invocation(self) -> None:
        assert classify_error(None) is LLMInvocationError


class TestIsFallbackEligible:
    def test_non_llm_error_is_not_eligible(self) -> None:
        assert not is_fallback_eligible(RuntimeError("boom"))


class TestResolveErrorCategory:
    """Providers still raise bare RuntimeError, so the category must come from the message."""

    def test_typed_error_reports_its_own_class(self) -> None:
        assert resolve_error_category(RateLimitError("anything")) is RateLimitError

    def test_non_exception_is_uncategorized(self) -> None:
        assert resolve_error_category("rate_limit") is LLMInvocationError


def _sdk_exc(name: str, message: str, **attrs: object) -> Exception:
    """Build a stand-in for an optional-SDK exception with the given class name.

    classify_exception matches on the class name rather than isinstance, so the
    stubs only need the right name. That is the same reason the real anthropic
    and litellm classes never have to be importable here.
    """
    exc = type(name, (Exception,), {})(message)
    for key, value in attrs.items():
        setattr(exc, key, value)
    return exc


class TestClassifyException:
    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (402, BillingError),
            (404, ModelUnavailableError),
            (408, LLMTimeoutError),
            (429, RateLimitError),
            (503, ProviderUnavailableError),
        ],
    )
    def test_maps_by_status_code(self, status: int, expected: type[LLMError]) -> None:
        exc = _sdk_exc("APIStatusError", "upstream said no", status_code=status)
        assert classify_exception(exc) is expected

    def test_unmapped_status_code_falls_through_to_message(self) -> None:
        exc = _sdk_exc("APIStatusError", "billing account suspended", status_code=400)
        assert classify_exception(exc) is BillingError

    def test_unknown_exception_is_invocation_error(self) -> None:
        assert classify_exception(ValueError("cannot parse")) is LLMInvocationError

    def test_a_model_the_openai_project_may_not_use_is_unavailable(self) -> None:
        """LiteLLM raises OpenAI's 403 as a plain APIError, so only its message tells it from an unknown failure."""
        message = (
            "litellm.APIError: APIError: OpenAIException - Project `proj_x` does not have access to model `gpt-6.2-sol`"
        )
        exc = _sdk_exc("APIError", message, status_code=403)
        assert classify_exception(exc) is ModelUnavailableError
        assert is_fallback_eligible(ModelUnavailableError(message))

    def test_an_exhausted_quota_is_a_billing_error_not_a_rate_limit(self) -> None:
        """Both are a 429 RateLimitError, but no other model helps once the account's budget is used up."""
        exc = _sdk_exc("RateLimitError", "You exceeded your current quota. code: insufficient_quota", status_code=429)
        assert classify_exception(exc) is BillingError

        # LiteLLM's own text has no token: the SDK error it wraps still carries it.
        text = "litellm.RateLimitError: RateLimitError: OpenAIException - You exceeded your current quota"
        original = _sdk_exc("RateLimitError", "429", body={"type": "insufficient_quota"})
        wrapped = _sdk_exc("RateLimitError", text, status_code=429, __context__=original)
        assert classify_exception(wrapped) is BillingError
        assert classify_exception(_sdk_exc("RateLimitError", text, llm_provider="openai")) is BillingError
        assert classify_exception(_sdk_exc("RateLimitError", text, llm_provider="gemini")) is RateLimitError

    def test_exception_name_wins_over_message(self) -> None:
        """A typed rate limit stays a rate limit even when the text mentions billing."""
        assert classify_exception(_sdk_exc("RateLimitError", "billing tier throttle")) is RateLimitError

    def test_credential_text_in_a_plain_exception_is_not_a_configuration_error(self) -> None:
        """A non-SDK exception can carry an agent's output; a task touching auth code mentions invalid keys."""
        exc = RuntimeError("agent stdout: fixed the 'invalid api key' branch in auth/client.py")
        assert classify_exception(exc) is not ConfigurationError

    def test_credential_text_in_an_sdk_module_exception_is_a_configuration_error(self) -> None:
        """An SDK class not in the name set still counts when it is defined in the SDK's own package."""
        exc_type = type("OpenAIError", (Exception,), {"__module__": "openai._exceptions"})
        assert classify_exception(exc_type("No API key provided.")) is ConfigurationError


class TestFormatFixLlmFailure:
    def test_cycle_number_is_embedded(self) -> None:
        result = format_fix_llm_failure(RuntimeError("boom"), cycle=3)
        assert "cycle 3" in result
