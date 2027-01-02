"""Typed error hierarchy for LLM invocation failures.

Every class subclasses RuntimeError, so the step layer's `except RuntimeError` keeps catching them. A leaf module: it
imports nothing from sova.
"""

from __future__ import annotations


class LLMError(RuntimeError):
    """Base class for typed LLM invocation failures."""


class BillingError(LLMError):
    """Raised when a budget, billing, or quota limit blocks the invocation."""


class ConfigurationError(LLMError):
    """Raised when a static, operator-fixable configuration fact blocks the invocation.

    Not ``BillingError``: no retry or fallback model changes it, and reliability reporting would log an operator
    misconfiguration as a billing incident.
    """


# How the message of a sandbox that could not start begins (ClaudeCodeRuntime, agent.sandbox).
SANDBOX_START_FAILURE = "sova_configuration_error: the sandbox could not start"


class SandboxUnavailableError(ConfigurationError):
    """``agent.sandbox`` is on and the sandbox cannot start, so no agent ran.

    Its own type so a step that tolerates a failed agent call can still stop on it.
    ``resolve_error_category()`` reports ``ConfigurationError``.
    """


class CredentialRejectedError(ConfigurationError):
    """Raised when the provider answered 401: the key it was built with is rejected, and may have been rotated since.

    Its own type so ``sova.llm.client`` can rebuild a cached provider and retry once. Everything else treats it as
    the ``ConfigurationError`` it is (``resolve_error_category()`` reports that class).
    """


class ComponentMisconfiguredError(ValueError):
    """A provider or runtime factory refused its config; the message is author-written and safe to show a user.

    A ``ValueError`` subclass for existing ``except ValueError`` callers. A route may return ``user_message`` to a
    client, so construct this only from author-written text, never from a wrapped exception's message.
    """

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class ModelUnavailableError(LLMError):
    """Raised when the requested model is not enabled on the deployment."""


class RateLimitError(LLMError):
    """Raised when the provider throttles or is temporarily overloaded."""


class ProviderUnavailableError(LLMError):
    """Raised when the provider backend cannot be reached or invoked."""


class LLMTimeoutError(LLMError):
    """Raised when an invocation exceeds its time budget."""


class ContentFilteredError(LLMError):
    """Raised when the provider's safety classifier refuses the prompt or the response.

    It is one model's verdict on one prompt, with false positives on ordinary code. Another model can accept the same
    text, so it is fallback-eligible, but the same model is not worth a retry.
    """


class LLMInvocationError(LLMError):
    """Raised for failures that do not match a more specific category."""


_BILLING_PATTERNS: tuple[str, ...] = (
    "budget_exhausted",
    "billing",
    "insufficient_quota",
)

# Scanned before every other category: a configuration fault that names a budget cap must not read as billing. The
# "sova_" prefix matters, because classify_error() also reads StepResult.error text with a project's own output, where a
# bare "configuration_error" would cancel the retries of an unrelated failure. Only SOVA raises this token.
_CONFIGURATION_PATTERNS: tuple[str, ...] = ("sova_configuration_error",)

# "is not available" is Vertex AI's rejection of a model version not enabled on the deployment. Narrower than "not
# available", which also matches "feature not available in free tier". "not_available" also covers the
# "model_not_available" code.
_MODEL_UNAVAILABLE_PATTERNS: tuple[str, ...] = (
    "is not available",
    "not_available",
    # OpenAI's 403 for a key whose project may not use the model, which LiteLLM raises as a plain APIError.
    "does not have access to model",
)

# The leading space in " 429" avoids false positives on file paths and port
# numbers that happen to contain those digits.
_RATE_LIMIT_PATTERNS: tuple[str, ...] = (
    "rate_limit",
    "overloaded",
    " 429",
)

# "no such file or directory" is the errno-2 text of a missing provider binary. A step error that carries it still
# classifies as non-billing.
_PROVIDER_UNAVAILABLE_PATTERNS: tuple[str, ...] = (
    "connection refused",
    "connection error",
    "command not found",
    "no such file or directory",
)

_TIMEOUT_PATTERNS: tuple[str, ...] = (
    "timed out",
    "timeout",
    "deadline exceeded",
)

# Provider wording for a safety-classifier block, kept to the exact error text: classify_error() also reads a coding
# agent's failure detail, which can quote the project's own code, so a bare "usage policy" or "safeguards" would misfile
# it. The first two are the Claude CLI's, the third is OpenAI moderation's. LiteLLM's own block is matched by class name
# in _EXCEPTION_NAMES.
_CONTENT_FILTER_PATTERNS: tuple[str, ...] = (
    "safeguards flagged",
    "help with this. start a new session to continue",
    "violating our usage policy",
)

# Scanned terminal-first: a detail mentioning both an exhausted budget and a
# 429 classifies as terminal rather than triggering a pointless fallback.
# ConfigurationError is scanned before BillingError for the same reason.
_CATEGORIES: tuple[tuple[type[LLMError], tuple[str, ...]], ...] = (
    (ConfigurationError, _CONFIGURATION_PATTERNS),
    (BillingError, _BILLING_PATTERNS),
    # Ahead of the transient categories: a block names its cause exactly, while a
    # timeout or rate-limit word in the same detail is incidental.
    (ContentFilteredError, _CONTENT_FILTER_PATTERNS),
    (ModelUnavailableError, _MODEL_UNAVAILABLE_PATTERNS),
    (RateLimitError, _RATE_LIMIT_PATTERNS),
    (ProviderUnavailableError, _PROVIDER_UNAVAILABLE_PATTERNS),
    (LLMTimeoutError, _TIMEOUT_PATTERNS),
)

# A different model cannot fix an exhausted budget, and an unclassified
# failure gives no reason to expect a retry elsewhere to behave differently.
# A content-filter block can: each model runs its own safety classifier.
_FALLBACK_ELIGIBLE: tuple[type[LLMError], ...] = (
    ContentFilteredError,
    ModelUnavailableError,
    RateLimitError,
    ProviderUnavailableError,
    LLMTimeoutError,
)

# Categories the legacy workflow.py billing check treated as one boolean.
_BILLING_FAILURE_CATEGORIES: tuple[type[LLMError], ...] = (
    BillingError,
    ModelUnavailableError,
    RateLimitError,
)

# By name, not isinstance: anthropic and litellm are optional extras, and LiteLLM re-raises upstream exceptions that are
# not anthropic classes at all.
_EXCEPTION_NAMES: dict[str, type[LLMError]] = {
    "APIConnectionError": ProviderUnavailableError,
    "APITimeoutError": LLMTimeoutError,
    "BudgetExceededError": BillingError,
    "ConnectError": ProviderUnavailableError,
    "ConnectionError": ProviderUnavailableError,
    "ContentPolicyViolationError": ContentFilteredError,
    "InternalServerError": ProviderUnavailableError,
    "NotFoundError": ModelUnavailableError,
    "RateLimitError": RateLimitError,
    "ServiceUnavailableError": ProviderUnavailableError,
    "Timeout": LLMTimeoutError,
    "TimeoutError": LLMTimeoutError,
}

# A missing or rejected credential: no other model can succeed until the operator fixes it, so classify_exception()
# files both under ConfigurationError (see _is_credential_failure()), a rejected one (401) as CredentialRejectedError.
_HTTP_UNAUTHORIZED = 401
_CREDENTIAL_EXCEPTION_NAMES: frozenset[str] = frozenset({"AuthenticationError"})
# The message patterns below are only read from an exception a provider SDK raised: one of these class names
# (matched by name, as _EXCEPTION_NAMES is) or a class defined in one of these packages. A plain exception can
# carry an agent's stdout, where a task touching auth code may well say "invalid api key".
_SDK_ERROR_NAMES: frozenset[str] = frozenset(
    {
        "APIConnectionError",
        "APIError",
        "APIStatusError",
        "BadRequestError",
        "InternalServerError",
        "PermissionDeniedError",
        "ServiceUnavailableError",
    }
)
_SDK_MODULE_PREFIXES: tuple[str, ...] = ("litellm", "openai", "anthropic")
_CREDENTIAL_PATTERNS: tuple[str, ...] = (
    "missing credentials",
    "incorrect api key provided",
    "invalid api key",
    "invalid x-api-key",
    "no api key provided",
)

# HTTP status codes for SDK exceptions whose class name is not in the table
# above (e.g. a bare anthropic APIStatusError).
_STATUS_CODES: dict[int, type[LLMError]] = {
    402: BillingError,
    404: ModelUnavailableError,
    408: LLMTimeoutError,
    429: RateLimitError,
}


def classify_error(detail: str | None) -> type[LLMError]:
    """Return the error class matching a failure detail string, by case-insensitive substring, terminal-first.

    LLMInvocationError for missing or unmatched input: this names a failure's category, never whether there was one.
    """
    if not detail:
        return LLMInvocationError
    lower = detail.lower()
    for error_cls, patterns in _CATEGORIES:
        if any(p in lower for p in patterns):
            return error_cls
    return LLMInvocationError


def classify_exception(exc: BaseException) -> type[LLMError]:
    """Return the error class matching a raised provider exception.

    Resolution order: an already-typed LLMError keeps its own class, then the
    exception's class name (walking the MRO so SDK subclasses resolve), then an
    HTTP status_code attribute, then classify_error on the stringified message.
    """
    if isinstance(exc, LLMError):
        return type(exc)

    if _is_rejected_credential(exc):
        return CredentialRejectedError
    if _is_credential_failure(exc):
        return ConfigurationError
    if _is_exhausted_quota(exc):
        return BillingError

    for cls in type(exc).__mro__:
        mapped = _EXCEPTION_NAMES.get(cls.__name__)
        if mapped is not None:
            return mapped

    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        if status in _STATUS_CODES:
            return _STATUS_CODES[status]
        if status >= 500:
            return ProviderUnavailableError

    return classify_error(str(exc))


def _is_rejected_credential(exc: BaseException) -> bool:
    """Whether the provider answered 401, by the SDK's error class or status code, never by the message text."""
    if any(cls.__name__ in _CREDENTIAL_EXCEPTION_NAMES for cls in type(exc).__mro__):
        return True
    return getattr(exc, "status_code", None) == _HTTP_UNAUTHORIZED


def _is_credential_failure(exc: BaseException) -> bool:
    """Return True when a provider SDK's message says the credential is missing or rejected.

    Checked ahead of the class-name table because LiteLLM wraps a missing API key in an ``InternalServerError``,
    which would send the call to every fallback model, each failing identically. The patterns are never matched in
    ``classify_error()``, which also reads a target project's captured test output.
    """
    if not _is_sdk_exception(exc):
        return False
    lower = str(exc).lower()
    return any(p in lower for p in _CREDENTIAL_PATTERNS)


def _is_exhausted_quota(exc: BaseException) -> bool:
    """Whether a 429 means the account's budget is used up (OpenAI's ``insufficient_quota``), not too many calls.

    Checked ahead of the class-name table: both are a ``RateLimitError``, but waiting or another model on the same
    account helps only the second.
    """
    if not any(cls.__name__ == "RateLimitError" for cls in type(exc).__mro__):
        return False
    text = str(exc)
    # Only OpenAI's wording: Gemini says the same of a short-lived rate limit.
    if "insufficient_quota" in text or (
        getattr(exc, "llm_provider", None) == "openai" and "exceeded your current quota" in text.lower()
    ):
        return True
    return _carries_exhausted_quota(exc)


def _carries_exhausted_quota(exc: BaseException) -> bool:
    """Whether ``code`` or ``type`` says so on *exc*, its body or a cause: LiteLLM's message drops the token."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        body = getattr(current, "body", None)
        values = [getattr(current, "code", None), getattr(current, "type", None)]
        if isinstance(body, dict):
            values += [body.get("code"), body.get("type")]
        if "insufficient_quota" in values:
            return True
        current = current.__cause__ or current.__context__
    return False


def _is_sdk_exception(exc: BaseException) -> bool:
    """Whether *exc* was raised by a provider SDK (LiteLLM, OpenAI, Anthropic) rather than carried other text."""
    for cls in type(exc).__mro__:
        if cls.__name__ in _SDK_ERROR_NAMES:
            return True
        module = cls.__module__ or ""
        if module.split(".", 1)[0] in _SDK_MODULE_PREFIXES:
            return True
    return False


def resolve_error_category(exc: object) -> type[LLMError]:
    """Return the category *exc* belongs to.

    A typed error reports its own class, except that a rejected credential or an unavailable sandbox is a
    ``ConfigurationError``. Any other exception is classified from its message: providers still raise a bare
    RuntimeError, and type-only matching would silently disable the fallback chain.
    """
    if isinstance(exc, (CredentialRejectedError, SandboxUnavailableError)):
        return ConfigurationError
    if isinstance(exc, LLMError):
        return type(exc)
    if isinstance(exc, Exception):
        return classify_error(str(exc))
    return LLMInvocationError


# Attribute ``walk_model_chain()`` sets on the error it finally raises when an earlier hop was content-filtered:
# the walk re-raises the last candidate's error, which would otherwise hide that a model refused the prompt.
CONTENT_FILTERED_MODELS_ATTR = "content_filtered_models"


def note_content_filtered_models(exc: BaseException, models: list[str]) -> None:
    """Record on *exc* which chain hops a safety classifier blocked before it was raised."""
    if models:
        setattr(exc, CONTENT_FILTERED_MODELS_ATTR, tuple(models))


FAILED_MODELS_ATTR = "failed_models"


def note_failed_models(exc: BaseException, failures: list[tuple[str, type[LLMError]]]) -> None:
    """Record on *exc* every chain hop that was asked and the category it failed with, in order."""
    setattr(exc, FAILED_MODELS_ATTR, tuple(failures))


def failed_models(exc: object) -> tuple[tuple[str, type[LLMError]], ...]:
    """The hops ``note_failed_models()`` recorded; empty when the error did not come from a model chain."""
    return getattr(exc, FAILED_MODELS_ATTR, ())


def was_content_filtered(exc: object) -> bool:
    """Return True if a safety classifier blocked the prompt, on any hop of the model chain.

    ``resolve_error_category()`` alone reports only the last hop's category: a primary that was filtered and
    a fallback that then timed out reads as a timeout, and a caller that retries on that sends the identical
    prompt to the filtering model again.
    """
    if resolve_error_category(exc) is ContentFilteredError:
        return True
    return bool(getattr(exc, CONTENT_FILTERED_MODELS_ATTR, ()))


def is_fallback_eligible(exc: object) -> bool:
    """Return True if retrying the invocation on a fallback model may help."""
    return issubclass(resolve_error_category(exc), _FALLBACK_ELIGIBLE)


def format_fix_llm_failure(exc: BaseException, cycle: int) -> str:
    """Format a fix-loop LLM failure with a marker: "fix_llm_timeout" for a timeout, else "fix_llm_failed".

    Every fix loop catches a bare ``RuntimeError`` and turns it into text, which loses the type. The marker also tells
    it from the outer deadline's "step_hard_timeout".
    """
    marker = "fix_llm_timeout" if isinstance(exc, LLMTimeoutError) else "fix_llm_failed"
    return f"{marker} on cycle {cycle}: {exc}"


def format_develop_llm_timeout(exc: BaseException, timeout: int) -> str:
    """Format a timed-out initial /develop call with a stable "develop_llm_timeout" marker.

    The develop-step counterpart of format_fix_llm_failure(). The number is the budget the call was given, not the
    elapsed time (the provider chain enforces a slightly shorter wall clock).
    """
    return f"develop_llm_timeout (budget {timeout}s): {exc}"


# Machine-readable prefix of a develop check loop result for a check killed by its own timeout (issue #1712).
# Shared so the producer (DevelopStep) and the dashboard classifier (reliability_service) cannot drift apart.
CHECK_TIMEOUT_PREFIX = "check_timeout ("


def format_check_timeout(effective_timeout: float, configured_timeout: int, cycles_done: int) -> str:
    """Format a develop check killed by its own timeout with a stable "check_timeout" marker.

    The limit named is the one that fired, in whole seconds (never below 1): ``develop.check_timeout``, or the
    step's remaining deadline when it capped the check below the configured value, in which case the text names
    both so the operator raises the right setting. Pure: callers log the timeout themselves.
    """
    effective = max(1, int(effective_timeout))
    if effective < configured_timeout:
        summary = (
            f"{CHECK_TIMEOUT_PREFIX}{effective}s): the check command exceeded the step's remaining time "
            f"(develop.check_timeout is {configured_timeout}s)"
        )
    else:
        summary = f"{CHECK_TIMEOUT_PREFIX}{configured_timeout}s): the check command exceeded develop.check_timeout"
    if cycles_done:
        summary += f" after {cycles_done} fix cycle(s)"
    return summary


# The same marker for a check that never started because other full checks held the machine's turn (issue #1749).
CHECK_QUEUE_TIMEOUT_PREFIX = "check_queue_timeout ("


def format_check_queue_timeout(waited_seconds: float, configured_timeout: int, holder: str) -> str:
    """Format a full check that gave up waiting for its turn with a stable "check_queue_timeout" marker."""
    return (
        f"{CHECK_QUEUE_TIMEOUT_PREFIX}{configured_timeout}s): the check command was not started, it waited "
        f"{int(waited_seconds)}s for another full check on this machine, {holder} (develop.check_queue_timeout)"
    )


# The same marker for a develop run whose base branch moved and whose work could not be rebased onto it (issue #1823).
BASE_UPDATE_FAILED_PREFIX = "base_update_failed ("


def format_base_update_failure(base_branch: str, reason: str) -> str:
    """Format a develop run that could not be brought up to date with a stable "base_update_failed" marker."""
    return f"{BASE_UPDATE_FAILED_PREFIX}origin/{base_branch}): {reason}"


def is_billing_failure(detail: str | BaseException | None) -> bool:
    """Return True if the failure indicates a billing, rate-limit, or availability failure.

    Accepts either a detail string or a raised exception so the workflow layer
    can classify whichever form it holds without duplicating the category set.
    """
    if isinstance(detail, BaseException):
        return classify_exception(detail) in _BILLING_FAILURE_CATEGORIES
    return classify_error(detail) in _BILLING_FAILURE_CATEGORIES


def is_configuration_failure(detail: str | BaseException | None) -> bool:
    """Return True if the failure, a detail string or an exception, is a configuration fault no retry can fix."""
    if isinstance(detail, BaseException):
        return issubclass(classify_exception(detail), ConfigurationError)
    return classify_error(detail) is ConfigurationError
