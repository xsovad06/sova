"""Opt-in evaluation run against a real LLM provider, with real (billable) requests.

The ``evaluation`` marker alone does not keep it out of a default run, because ``make test-all`` collects this file: the
``skipif`` below does, requiring ``SOVA_EVAL_LIVE=1``, a candidate model id and provider credentials.

Run it with ``make test-evaluation`` after setting ``SOVA_EVAL_MODEL_ID`` (the candidate, also the provider config's
``model``), the credentials ``SOVA_LLM_API_KEY``/``SOVA_EVAL_PROVIDER`` (default ``openai``) resolve to and, for a
second row, ``SOVA_EVAL_ESCALATION_MODEL_ID``. Every provider needs the ``litellm`` extra. The target passes ``-s``, so
each attempt is shown as it is recorded.

It asserts nothing about model quality and does not write the results doc: an operator aggregates several runs' attempts
by hand, comparing cost per accepted result. Set ``SOVA_EVAL_REPEATS`` or merge several ``SOVA_EVAL_OUTPUT`` files
before trusting that figure, since acceptance is nondeterministic.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from sova.config.models import LLMConfig
from sova.llm.models import LLMResult
from sova.llm.provider import create_provider
from tests.evaluation.fixtures import FIXTURES
from tests.evaluation.harness import (
    EvalAttempt,
    combined_cost_source,
    cost_per_accepted_result,
    group_by_role_step,
    run_matrix,
)

# Exported as data (not re-derived from source text) so
# tests/test_evaluation_harness.py can assert this coupling without parsing
# this module's source.
DEFAULT_EVAL_PROVIDER = "openai"

# Read once, at import time, and never from os.environ in the test body: tests/conftest.py's _isolate_sova_env deletes
# every SOVA_* variable before each test runs, while collection still sees the operator's environment.
_MODEL_ID = os.environ.get("SOVA_EVAL_MODEL_ID", "")
_ESCALATION_MODEL_ID = os.environ.get("SOVA_EVAL_ESCALATION_MODEL_ID") or None
_PROVIDER = os.environ.get("SOVA_EVAL_PROVIDER", DEFAULT_EVAL_PROVIDER)
_API_KEY = os.environ.get("SOVA_LLM_API_KEY", "")
# Resolved against the real cwd now, before the autouse _isolate_cwd fixture
# chdirs into a pytest tmp dir: a relative SOVA_EVAL_OUTPUT must land where
# the operator pointed it, not inside a directory that is deleted on teardown.
_OUTPUT_PATH = Path(p).resolve() if (p := os.environ.get("SOVA_EVAL_OUTPUT")) else None

# Per-call timeout passed explicitly into provider.invoke() below, so one hung
# turn fails that one fixture rather than silently eating the whole matrix's
# budget (LiteLLMProvider._DEFAULT_TIMEOUT is itself 300s).
_PER_CALL_TIMEOUT_S = float(os.environ.get("SOVA_EVAL_PER_CALL_TIMEOUT_S", "300"))

# Runs of each fixture per invocation. Acceptance is nondeterministic, so only above 1 (or with several merged
# SOVA_EVAL_OUTPUT files) does the cost per accepted result mean something; 1 keeps a single run cheap.
_REPEATS = int(os.environ.get("SOVA_EVAL_REPEATS", "1"))

pytestmark = [
    pytest.mark.evaluation,
    # Up to two calls per fixture and repeat, each capped at _PER_CALL_TIMEOUT_S: a flat limit killed the run mid-matrix
    # after real money had been billed. SOVA_EVAL_TIMEOUT_S overrides it.
    pytest.mark.timeout(
        int(float(os.environ.get("SOVA_EVAL_TIMEOUT_S", str(2 * _PER_CALL_TIMEOUT_S * len(FIXTURES) * _REPEATS))))
    ),
    pytest.mark.skipif(
        os.environ.get("SOVA_EVAL_LIVE") != "1" or not _MODEL_ID,
        reason="opt-in live evaluation: set SOVA_EVAL_LIVE=1 and SOVA_EVAL_MODEL_ID to run",
    ),
    # Every provider here goes through LiteLLMProvider, which raises ImportError without the optional litellm extra:
    # skip cleanly instead.
    pytest.mark.skipif(
        importlib.util.find_spec("litellm") is None,
        reason='live evaluation requires the litellm extra: pip install "sova[litellm]"',
    ),
]


async def test_candidate_model_against_fixture_matrix() -> None:
    # model= is required: LLMConfig rejects the vendor provider types with an empty model. invoke() below passes its
    # own.
    provider = create_provider(
        LLMConfig(
            provider=_PROVIDER,  # type: ignore[arg-type]
            model=_MODEL_ID,
            api_key=_API_KEY,
        )
    )

    async def client(prompt: str, candidate_model_id: str) -> LLMResult:
        return await provider.invoke(prompt, model=candidate_model_id, timeout=_PER_CALL_TIMEOUT_S)

    # Identifies this run in the optional JSON sink below, so attempts from
    # several runs (different candidate models) can be told apart once
    # merged for the checked-in results doc.
    run_id = str(uuid.uuid4())

    # Created before any billable call: opened lazily, a bad path would surface only after the first attempt was paid
    # for.
    if _OUTPUT_PATH is not None:
        _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        _OUTPUT_PATH.touch(exist_ok=True)

    def report(attempt: EvalAttempt) -> None:
        origin = f" (escalated from {attempt.escalated_from_model})" if attempt.escalated_from_model else ""
        error = f" error={attempt.error}" if attempt.error else ""
        print(
            f"{attempt.role}/{attempt.step} via {attempt.model_id}{origin}: "
            f"accepted={attempt.accepted} latency={attempt.latency_s:.1f}s "
            f"tokens={attempt.input_tokens}/{attempt.output_tokens} "
            f"cost={attempt.cost_usd} ({attempt.cost_source}){error}",
            flush=True,
        )
        # Durable record of every billed attempt: a kill still leaves the paid ones on disk, and a script can merge
        # several runs.
        if _OUTPUT_PATH is not None:
            record = {
                **dataclasses.asdict(attempt),
                "run_id": run_id,
                "timestamp": datetime.now(UTC).isoformat(),
            }
            with open(_OUTPUT_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")

    attempts = await run_matrix(
        FIXTURES,
        client,
        _MODEL_ID,
        escalation_model_id=_ESCALATION_MODEL_ID,
        on_attempt=report,
        repeats=_REPEATS,
    )

    assert len(attempts) >= len(FIXTURES) * _REPEATS
    for attempt in attempts:
        assert attempt.cost_usd >= Decimal("0")

    for (role, step), step_attempts in group_by_role_step(attempts).items():
        cost = cost_per_accepted_result(step_attempts)
        models = ", ".join(sorted({a.model_id for a in step_attempts}))
        print(
            f"{role}/{step}: {len(step_attempts)} attempts across [{models}], "
            f"cost per accepted result: {cost} ({combined_cost_source(step_attempts)})",
            flush=True,
        )
