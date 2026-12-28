"""Carry the develop agent's test-failure evidence to the PR body."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sova.llm.egress import scan_and_redact
from sova.llm.payload import trim_payload
from sova.utils.markdown import close_unterminated_fence, extract_section

if TYPE_CHECKING:
    from sova.llm.models import LLMResult

# The heading the self-check in develop.md asks for: rename both together.
FAILURE_EVIDENCE_HEADING = "Test Failure Evidence"
_EVIDENCE_LIMIT = 12_000
FAILURE_EVIDENCE_NOTE = (
    "_Reported by the develop step: it does not cover later commits, and entries past a truncation marker "
    "are missing, not disproven._"
)


def extract_failure_evidence(result: LLMResult) -> str:
    """Return the evidence section of the develop agent's final report, or "" when it wrote none."""
    # Codex caps `text` as a display preview; `full_text` is the whole answer.
    report = (result.full_text if result.full_text is not None else result.text) or ""
    evidence = extract_section(report, FAILURE_EVIDENCE_HEADING, ignore_case=True)
    # Redacted before the cut, so a truncation cannot split a secret past its pattern. The PR body publishes this.
    evidence = scan_and_redact(evidence).redacted_text
    return close_unterminated_fence(trim_payload(evidence, _EVIDENCE_LIMIT, label="failure_evidence", keep="head"))
