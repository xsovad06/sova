"""Representative role/step task fixtures for the model-evaluation harness.

Each approximates one pipeline step's real workload at a scale cheap enough to run repeatedly. ``validate`` and
``monitor_ci`` have one each, since a default for ``llm.routing["monitor_ci"]`` needs its own measured cost per accepted
fix.

Most check more than the marker heading: ``required_content`` names substrings a correct answer must contain, ``accept``
is a stricter custom check. ``oversight/analysis`` stays heading-only, because its prompt has no single correct answer:
its ``cost_per_accepted_result()`` measures format compliance, not capability.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from sova.config.models import ProjectConfig
from sova.core.planning import IssueFacts, PlannerFacts
from sova.llm.models import LLMResult
from sova.roles.plan import PlanAnswerError, build_plan, parse_answer
from sova.roles.planner import build_planning_prompt


@dataclass(frozen=True)
class EvalFixture:
    """One task to run against a candidate model.

    ``role``/``step`` are the pipeline's own names, so a result maps straight to the ``roles.*_model`` or
    ``agent.model`` setting it stands in for (``oversight``: ``oversight.analysis_model``). ``required_content`` are
    case-insensitive substrings the response must contain besides ``accept_marker``; ``accept``, when set, replaces both
    checks.
    """

    role: str
    step: str
    prompt: str
    accept_marker: str
    required_content: tuple[str, ...] = ()
    accept: Callable[["EvalFixture", LLMResult], bool] | None = None


def _accept_research(fixture: EvalFixture, result: LLMResult) -> bool:
    """The marker, plus the exact timeout value as a whole number: a substring check for "45" also accepts "450"."""
    return fixture.accept_marker in result.text and re.search(r"\b45\b", result.text) is not None


def _accept_triage(fixture: EvalFixture, result: LLMResult) -> bool:
    """The marker, plus an unambiguous "bug" classification: the prompt names all three, so an echo of it must fail."""
    if fixture.accept_marker not in result.text:
        return False
    text_lower = result.text.lower()
    return "bug" in text_lower and "feature" not in text_lower and "task" not in text_lower


def _accept_develop(fixture: EvalFixture, result: LLMResult) -> bool:
    """`def clamp` plus evidence of tests, at least three ``assert``s: the prompt asks for tests of three branches."""
    return fixture.accept_marker in result.text and result.text.count("assert") >= 3


# The zero check and the raise must be within 120 characters, not merely both present: a sentence like "the test expects
# b == 0 to raise a ValueError" would satisfy a bare co-occurrence check. ``_accept_monitor_ci`` also searches the
# function body alone (``_function_body_from()``).
_GUARD_THEN_RAISE_RE = re.compile(r"(?s)(?:b\s*(?:==|!=)\s*0|not\s+b|if\s+b\s*:).{0,120}?raise\s+ValueError")


def _function_body_from(text: str, marker: str) -> str:
    """Return *text* from *marker* through the end of that function's body, or all of it without the marker.

    The body ends at the first non-blank line with no leading whitespace: prose or a second code block after it must not
    be taken for part of the function.
    """
    start = text.find(marker)
    if start == -1:
        return text
    lines = text[start:].splitlines(keepends=True)
    body = lines[:1]
    for line in lines[1:]:
        content = line.rstrip("\n")
        if content.strip() and not content[0].isspace():
            break
        body.append(line)
    return "".join(body)


def _accept_monitor_ci(fixture: EvalFixture, result: LLMResult) -> bool:
    """The marker, plus the zero-input behaviour the prompt specifies, not just a repeated log line.

    The CI log in the prompt already contains "ZeroDivisionError", and ``"if b == 0: return a / b"`` reads as a guard
    while still dividing by zero. So the comparison against zero must be followed by the raise the prompt asks for,
    within the function body.
    """
    if fixture.accept_marker not in result.text:
        return False
    code = _function_body_from(result.text, "def divide")
    return _GUARD_THEN_RAISE_RE.search(code) is not None


# One issue for each place a plan has, plus a dependency listed ahead of what it depends on.
_PLANNER_FACTS = PlannerFacts(
    started_at="2026-12-30T10:00:00+00:00",
    issues=(
        IssueFacts(
            number=11,
            title="Show the export button on the costs page",
            lane="autonomous",
            priority="high",
            open_dependencies=(12,),
            expected_files=("costs.html",),
        ),
        IssueFacts(
            number=12,
            title="Add a CSV export endpoint for costs",
            lane="autonomous",
            priority="medium",
            expected_files=("costs.py",),
        ),
        IssueFacts(
            number=13,
            title="Choose which cost columns may leave the company",
            lane="human",
            priority="high",
            expected_files=("policy.md",),
        ),
        IssueFacts(
            number=14, title="Move costs to a new database", priority="low", held="on hold", expected_files=("db.py",)
        ),
    ),
)


def _accept_planner(fixture: EvalFixture, result: LLMResult) -> bool:
    """A plan the role's own checks leave as it is: every issue placed once, in its lane, after its dependency."""
    try:
        answer = parse_answer(result.text, with_proposals=False)
    except PlanAnswerError:
        return False
    return not build_plan(answer, _PLANNER_FACTS, run_id=None).corrections


FIXTURES: tuple[EvalFixture, ...] = (
    EvalFixture(
        role="researcher",
        step="research",
        prompt=(
            "Using only the snippet below (no other context), answer under a "
            "'## Research' heading: what is the default per-request timeout, "
            "in seconds?\n\n"
            "```python\n"
            "# sova/llm/client.py\n"
            "DEFAULT_REQUEST_TIMEOUT_S = 45\n"
            "```"
        ),
        accept_marker="## Research",
        accept=_accept_research,
    ),
    EvalFixture(
        role="researcher",
        step="spec",
        prompt=(
            "Write a structured specification for adding a per-request timeout "
            "override, with '## Solution', '## Edge Cases', and '## Design "
            "Decisions' sections."
        ),
        accept_marker="## Solution",
        required_content=("## Edge Cases", "## Design Decisions"),
    ),
    EvalFixture(
        role="developer",
        step="develop",
        prompt=(
            "Implement a pure function `clamp(value, low, high)` with unit "
            "tests covering the in-range, below-low, and above-high cases."
        ),
        accept_marker="def clamp",
        accept=_accept_develop,
    ),
    EvalFixture(
        role="reviewer",
        step="review",
        prompt=(
            "Review this diff for correctness bugs only. List each finding under "
            "a '## Findings' heading; if there are none, write '## Findings' "
            "followed by 'none':\n"
            "+def divide(a, b):\n+    return a / b\n"
        ),
        accept_marker="## Findings",
        required_content=("ZeroDivisionError",),
    ),
    EvalFixture(
        role="triage",
        step="triage",
        prompt=(
            "Classify this issue report as bug, feature, or task, and state "
            "the priority under a '## Triage' heading: 'the dashboard 500s "
            "when a project has no open issues'."
        ),
        accept_marker="## Triage",
        accept=_accept_triage,
    ),
    EvalFixture(
        role="planner",
        step="planner",
        prompt=build_planning_prompt(ProjectConfig(), "costs-app", _PLANNER_FACTS)[0],
        accept_marker="sova_track",
        accept=_accept_planner,
    ),
    EvalFixture(
        role="developer",
        step="validate",
        prompt=(
            "This test now fails after a refactor. Diagnose the cause and "
            "give the corrected code under a '## Fix' heading:\n"
            "def test_total():\n    assert total([]) == 0\n"
            "# total() now fails on an empty list\n"
        ),
        accept_marker="## Fix",
        required_content=("StopIteration",),
    ),
    EvalFixture(
        role="developer",
        step="monitor_ci",
        prompt=(
            "CI failed with this pytest output. Diagnose the cause and give "
            "the corrected function under a '## Fix' heading. The corrected "
            "function must raise ValueError when b is zero instead of "
            "dividing:\n\n"
            "FAILED tests/test_math.py::test_divide_by_zero\n"
            "ZeroDivisionError: division by zero\n\n"
            "def divide(a, b):\n    return a / b\n"
        ),
        accept_marker="## Fix",
        accept=_accept_monitor_ci,
    ),
    EvalFixture(
        role="developer",
        step="create_pr",
        prompt=(
            "Draft a pull request body for a change that adds a per-request "
            "timeout override, with '## Summary' and '## Test Plan' sections."
        ),
        accept_marker="## Test Plan",
        required_content=("## Summary",),
    ),
    EvalFixture(
        role="oversight",
        step="analysis",
        prompt=(
            "Three of the last five runs for one issue failed at the same "
            "step. State the single most likely cause and the one action to "
            "take, under a '## Assessment' heading."
        ),
        accept_marker="## Assessment",
    ),
)
