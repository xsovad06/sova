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
    format_develop_llm_timeout,
    format_fix_llm_failure,
    is_billing_failure,
    is_fallback_eligible,
    note_content_filtered_models,
    resolve_error_category,
    was_content_filtered,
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

# The detail the Claude CLI reported when Opus 5.5's safety classifier blocked a review prompt (2026-11-21).
_SAFEGUARDS_DETAIL = (
    "terminal_reason=api_error; is_error=true; API Error: Opus 5.5's safeguards flagged this message "
    "(https://www.anthropic.com/legal/aup). This sometimes happens with safe, normal conversations."
)
# The CLI's other wording for the same block (Haiku 5.5, 2026-12-28), cut at 200 characters as the provider does.
_CANNOT_HELP_DETAIL = (
    "terminal_reason=api_error; is_error=true; API Error: Haiku 5.5 can't help with this. Start a new session to "
    "continue.\n\nIt looked like a request for Claude's internal reasoning. Asking for its thinking"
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
    @pytest.mark.parametrize(
        "detail",
        [
            "budget_exhausted",
            "terminal_reason=budget_exhausted",
            "billing account suspended",
            "insufficient_quota",
        ],
    )
    def test_billing(self, detail: str) -> None:
        assert classify_error(detail) is BillingError

    @pytest.mark.parametrize(
        "detail",
        [
            "The model claude-opus-5 is not available on your vertex deployment",
            "model_not_available: claude-opus-5",
            "not_available",
        ],
    )
    def test_model_unavailable(self, detail: str) -> None:
        assert classify_error(detail) is ModelUnavailableError

    @pytest.mark.parametrize(
        "detail", ["rate_limit exceeded", "API overloaded, try again", "HTTP 429 Too Many Requests"]
    )
    def test_rate_limit(self, detail: str) -> None:
        assert classify_error(detail) is RateLimitError

    @pytest.mark.parametrize(
        "detail",
        [
            "connection refused",
            "connection error to endpoint",
            "claude: command not found",
            "no such file or directory",
        ],
    )
    def test_provider_unavailable(self, detail: str) -> None:
        assert classify_error(detail) is ProviderUnavailableError

    @pytest.mark.parametrize("detail", ["request timed out", "step_hard_timeout", "deadline exceeded"])
    def test_timeout(self, detail: str) -> None:
        assert classify_error(detail) is LLMTimeoutError

    @pytest.mark.parametrize(
        "detail",
        [
            _SAFEGUARDS_DETAIL,
            _CANNOT_HELP_DETAIL,
            "Your request was flagged as potentially violating our usage policy",
        ],
    )
    def test_content_filtered(self, detail: str) -> None:
        assert classify_error(detail) is ContentFilteredError

    def test_content_filter_wins_over_a_timeout_mention(self) -> None:
        """A blocked prompt names the block, not the retry timing: another model can serve it."""
        assert classify_error(f"{_SAFEGUARDS_DETAIL} Retrying timed out.") is ContentFilteredError

    @pytest.mark.parametrize(
        "detail",
        [
            "the safeguards in this module flag nothing",
            "see our usage policy",
            "content filter settings page",
            "I can't help with this. The session store needs a schema change first",
            "FAILED tests/test_views.py::test_content_filter_rejects_empty_query",
        ],
    )
    def test_generic_policy_wording_is_not_content_filtered(self, detail: str) -> None:
        """classify_error() also sees an agent's failure output, so only provider error text counts as a block."""
        assert classify_error(detail) is not ContentFilteredError

    @pytest.mark.parametrize(
        "detail",
        [
            "TypeError: cannot iterate",
            "test assertion failed: expected 3 got 4",
            "ruff check failed with 3 errors",
            "feature not available in free tier",
            "",
        ],
    )
    def test_unknown_defaults_to_invocation(self, detail: str) -> None:
        assert classify_error(detail) is LLMInvocationError

    def test_missing_provider_binary_is_provider_unavailable(self) -> None:
        """The errno-2 text of a failed exec means the provider CLI is absent, not an unknown failure."""
        detail = "FileNotFoundError: [Errno 2] No such file or directory: 'claude'"
        assert classify_error(detail) is ProviderUnavailableError

    def test_none_defaults_to_invocation(self) -> None:
        assert classify_error(None) is LLMInvocationError

    def test_case_insensitive(self) -> None:
        assert classify_error("Model is Not Available on this region") is ModelUnavailableError

    def test_429_requires_leading_space(self) -> None:
        assert classify_error("HTTP 429 Too Many Requests") is RateLimitError
        assert classify_error("failed writing /var/logs/4291/run.txt") is LLMInvocationError

    def test_terminal_first_scan_order(self) -> None:
        assert classify_error("budget_exhausted after HTTP 429 Too Many Requests") is BillingError


class TestIsFallbackEligible:
    @pytest.mark.parametrize(
        "cls", [ModelUnavailableError, RateLimitError, ProviderUnavailableError, LLMTimeoutError, ContentFilteredError]
    )
    def test_eligible(self, cls: type[LLMError]) -> None:
        assert is_fallback_eligible(cls("boom"))

    @pytest.mark.parametrize("cls", [LLMError, BillingError, LLMInvocationError])
    def test_not_eligible(self, cls: type[LLMError]) -> None:
        assert not is_fallback_eligible(cls("boom"))

    def test_non_llm_error_is_not_eligible(self) -> None:
        assert not is_fallback_eligible(RuntimeError("boom"))

    def test_non_exception_is_not_eligible(self) -> None:
        assert not is_fallback_eligible("rate_limit")


class TestResolveErrorCategory:
    """Providers still raise bare RuntimeError, so the category must come from the message."""

    def test_typed_error_reports_its_own_class(self) -> None:
        assert resolve_error_category(RateLimitError("anything")) is RateLimitError

    def test_typed_error_wins_over_its_message(self) -> None:
        """An explicit type is authoritative: no message re-classification."""
        assert resolve_error_category(LLMInvocationError("rate_limit")) is LLMInvocationError

    @pytest.mark.parametrize(
        ("message", "expected"),
        [
            ("Claude CLI failed (exit 1): claude-opus-5 is not available", ModelUnavailableError),
            ("Claude CLI failed (exit 1): HTTP 429 rate_limit", RateLimitError),
            ("Claude CLI failed (exit 1): connection refused", ProviderUnavailableError),
            ("Claude CLI failed (exit 1): budget_exhausted", BillingError),
            ("Claude CLI succeeded but produced no output", LLMInvocationError),
        ],
    )
    def test_untyped_error_is_classified_from_its_message(self, message: str, expected: type[LLMError]) -> None:
        assert resolve_error_category(RuntimeError(message)) is expected

    def test_non_exception_is_uncategorized(self) -> None:
        assert resolve_error_category("rate_limit") is LLMInvocationError


class TestUntypedErrorEligibility:
    """The fallback chain must still advance while providers raise RuntimeError."""

    @pytest.mark.parametrize(
        "message",
        [
            "Claude CLI failed (exit 1): claude-opus-5 is not available",
            "Claude CLI failed (exit 1): HTTP 429 rate_limit",
            "Claude CLI failed (exit 1): connection refused",
            "Claude CLI failed (exit 1): request timed out",
            f"Claude CLI failed (exit 1): {_SAFEGUARDS_DETAIL}",
        ],
    )
    def test_untyped_recoverable_error_is_eligible(self, message: str) -> None:
        assert is_fallback_eligible(RuntimeError(message))

    @pytest.mark.parametrize(
        "message",
        [
            "Claude CLI failed (exit 1): budget_exhausted",
            "Claude CLI succeeded but produced no output",
        ],
    )
    def test_untyped_terminal_error_is_not_eligible(self, message: str) -> None:
        assert not is_fallback_eligible(RuntimeError(message))


class TestIsBillingFailure:
    @pytest.mark.parametrize(
        "detail",
        [
            "budget_exhausted",
            "billing error",
            "rate_limit exceeded",
            "overloaded",
            "insufficient_quota",
            "HTTP 429 Too Many Requests",
            "claude-opus-5 is not available",
            "model_not_available",
            "not_available",
        ],
    )
    def test_legacy_union_matches(self, detail: str) -> None:
        assert is_billing_failure(detail)

    @pytest.mark.parametrize(
        "detail",
        [
            "TypeError: cannot iterate",
            "FileNotFoundError: no such file",
            "step_hard_timeout",
            "connection refused",
            "feature not available in free tier",
            _SAFEGUARDS_DETAIL,
            "",
            None,
        ],
    )
    def test_non_billing_categories_excluded(self, detail: str | None) -> None:
        assert not is_billing_failure(detail)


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


class _VendorConnectionError(ConnectionError):
    """Stand-in for a provider exception deriving from a known base class."""


class TestClassifyException:
    @pytest.mark.parametrize(
        ("exc", "expected"),
        [
            (_sdk_exc("RateLimitError", "slow down"), RateLimitError),
            (_sdk_exc("APITimeoutError", "request timed out"), LLMTimeoutError),
            (_sdk_exc("BudgetExceededError", "over cap"), BillingError),
            (_sdk_exc("NotFoundError", "unknown model"), ModelUnavailableError),
            (_sdk_exc("APIConnectionError", "unreachable"), ProviderUnavailableError),
            (_sdk_exc("ContentPolicyViolationError", "litellm.ContentPolicyViolationError"), ContentFilteredError),
            (TimeoutError("deadline"), LLMTimeoutError),
            (ConnectionRefusedError("no listener"), ProviderUnavailableError),
            (_VendorConnectionError("socket closed"), ProviderUnavailableError),
        ],
    )
    def test_maps_by_exception_name(self, exc: BaseException, expected: type[LLMError]) -> None:
        assert classify_exception(exc) is expected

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

    def test_falls_back_to_message_classification(self) -> None:
        assert classify_exception(RuntimeError("claude-opus-5 is not available")) is ModelUnavailableError

    def test_unknown_exception_is_invocation_error(self) -> None:
        assert classify_exception(ValueError("cannot parse")) is LLMInvocationError

    def test_already_typed_error_keeps_its_class(self) -> None:
        assert classify_exception(BillingError("budget_exhausted")) is BillingError

    def test_exception_name_wins_over_message(self) -> None:
        """A typed rate limit stays a rate limit even when the text mentions billing."""
        assert classify_exception(_sdk_exc("RateLimitError", "billing tier throttle")) is RateLimitError

    @pytest.mark.parametrize(
        "exc",
        [
            # Verbatim from a reviewer run whose OpenAI key was not found: LiteLLM wraps it in an
            # InternalServerError, which the class-name table alone files as a fallback-eligible outage.
            _sdk_exc(
                "InternalServerError",
                "litellm.InternalServerError: InternalServerError: OpenAIException - Missing credentials. Please "
                "pass an `api_key`, `workload_identity`, `admin_api_key`, or set the `OPENAI_API_KEY` or "
                "`OPENAI_ADMIN_KEY` environment variable.",
            ),
            _sdk_exc("AuthenticationError", "litellm.AuthenticationError: bad key"),
            _sdk_exc("APIStatusError", "Incorrect API key provided: sk-abc", status_code=401),
        ],
    )
    def test_credential_failure_is_configuration_error(self, exc: BaseException) -> None:
        """No model and no retry can fix a missing or rejected key, so it is never fallback-eligible."""
        category = classify_exception(exc)
        assert issubclass(category, ConfigurationError)
        assert not is_fallback_eligible(category(str(exc)))

    def test_credential_text_in_a_plain_exception_is_not_a_configuration_error(self) -> None:
        """A non-SDK exception can carry an agent's output; a task touching auth code mentions invalid keys."""
        exc = RuntimeError("agent stdout: fixed the 'invalid api key' branch in auth/client.py")
        assert classify_exception(exc) is not ConfigurationError

    def test_credential_text_in_an_sdk_module_exception_is_a_configuration_error(self) -> None:
        """An SDK class not in the name set still counts when it is defined in the SDK's own package."""
        exc_type = type("OpenAIError", (Exception,), {"__module__": "openai._exceptions"})
        assert classify_exception(exc_type("No API key provided.")) is ConfigurationError

    def test_credential_text_in_step_output_is_not_a_configuration_error(self) -> None:
        """classify_error() reads captured test output too, so the credential patterns stay out of it."""
        assert classify_error("FAILED test_client.py::test_missing_credentials - Missing credentials") is not (
            ConfigurationError
        )


class TestIsBillingFailureExceptions:
    @pytest.mark.parametrize(
        "exc",
        [
            BillingError("budget_exhausted"),
            ModelUnavailableError("model is not available"),
            RateLimitError("slow down"),
            _sdk_exc("RateLimitError", "slow down"),
            _sdk_exc("APIStatusError", "upstream said no", status_code=429),
        ],
    )
    def test_billing_categories_detected(self, exc: BaseException) -> None:
        assert is_billing_failure(exc)

    @pytest.mark.parametrize(
        "exc",
        [
            LLMInvocationError("cannot parse"),
            ProviderUnavailableError("connection refused"),
            LLMTimeoutError("timed out"),
            ConnectionRefusedError("no listener"),
            RuntimeError("test assertion failed"),
        ],
    )
    def test_non_billing_categories_excluded(self, exc: BaseException) -> None:
        assert not is_billing_failure(exc)


class TestFormatFixLlmFailure:
    def test_timeout_gets_distinct_marker(self) -> None:
        result = format_fix_llm_failure(LLMTimeoutError("Command timed out after 180s"), cycle=1)
        assert result.startswith("fix_llm_timeout on cycle 1:")
        assert "Command timed out after 180s" in result

    def test_generic_runtime_error_gets_generic_marker(self) -> None:
        result = format_fix_llm_failure(RuntimeError("something else broke"), cycle=2)
        assert result.startswith("fix_llm_failed on cycle 2:")
        assert "fix_llm_timeout" not in result

    def test_marker_is_distinguishable_from_step_hard_timeout(self) -> None:
        timeout_marker = format_fix_llm_failure(LLMTimeoutError("timed out"), cycle=1)
        assert timeout_marker != "step_hard_timeout"
        assert "step_hard_timeout" not in timeout_marker

    def test_cycle_number_is_embedded(self) -> None:
        result = format_fix_llm_failure(RuntimeError("boom"), cycle=3)
        assert "cycle 3" in result


class TestFormatDevelopLlmTimeout:
    def test_marker_names_the_initial_call_and_its_budget(self) -> None:
        result = format_develop_llm_timeout(LLMTimeoutError("Command timed out after 1135s"), timeout=1135)
        assert result == "develop_llm_timeout (budget 1135s): Command timed out after 1135s"

    def test_marker_is_distinct_from_fix_loop_and_step_timeouts(self) -> None:
        result = format_develop_llm_timeout(LLMTimeoutError("timed out"), timeout=600)
        assert not result.startswith("fix_llm_")
        assert "step_hard_timeout" not in result


class TestWasContentFiltered:
    @pytest.mark.parametrize(
        "exc",
        [ContentFilteredError("blocked"), RuntimeError(_SAFEGUARDS_DETAIL)],
    )
    def test_a_filtered_last_hop_counts(self, exc: Exception) -> None:
        assert was_content_filtered(exc)

    def test_an_earlier_filtered_hop_counts_through_a_different_last_error(self) -> None:
        exc = LLMTimeoutError("timed out")
        note_content_filtered_models(exc, ["opus"])

        assert resolve_error_category(exc) is LLMTimeoutError
        assert was_content_filtered(exc)

    def test_no_recorded_hop_leaves_the_error_unmarked(self) -> None:
        exc = LLMTimeoutError("timed out")
        note_content_filtered_models(exc, [])

        assert not was_content_filtered(exc)
