"""One answer to how hard an issue is: the tier a developer run routes its model, timeout and budget by.

The spec's rating wins, then the research section's, since both come from an agent that read the code; the keyword
heuristic rates nearly every long issue complex and answers only without them. AssessStep, the Work board and the launch
modal all ask here, so none can name a different tier (docs/architecture/tier-one-per-issue.md).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from sova.core.spec_utils import find_spec_file, spec_complexity
from sova.llm.complexity import ComplexityTier, assess_complexity, rated_complexity
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger
from sova.utils.markdown import mask_fenced_blocks

log = get_logger(component="core.issue_tier")

RESEARCH_HEADING = "## Research"
# The research section's heading line (ResearchStep appends the section and finds it with this pattern too).
# ``\r?`` because GitHub stores an issue body edited in the web UI with CRLF line endings, and ``$`` only
# matches before ``\n``.
RESEARCH_SECTION_RE = re.compile(rf"^{re.escape(RESEARCH_HEADING)}[ \t]*\r?$", re.MULTILINE)
# The heading of whatever section follows the research section; its own subsections are ``###``.
_NEXT_SECTION_RE = re.compile(r"^## ", re.MULTILINE)


class TierSource(StrEnum):
    """Where an issue's tier came from, strongest first."""

    SPEC = "spec"
    RESEARCH = "research"
    HEURISTIC = "heuristic"


@dataclass(frozen=True)
class IssueTier:
    tier: ComplexityTier
    source: TierSource


def spec_tier(issue_number: str, project_dir: Path | None) -> ComplexityTier | None:
    """The tier the issue's spec file names, or None when there is no spec, it cannot be read, or it names none."""
    path = find_spec_file(str(issue_number), project_dir)
    if path is None:
        return None
    text = read_text_or_none(path)
    if text is None:
        log.warning("issue_tier.spec_unreadable", issue=issue_number, path=str(path))
        return None
    return spec_complexity(text)


def research_tier(body: str | None, *, issue: str | None = None, warn: bool = True) -> ComplexityTier | None:
    """The tier on the last ``## Research`` section's ``**Complexity**:`` line, or None.

    The last section wins because a re-research appends a newer one, and only that section counts, so triage's earlier
    line is never read as research's. A value that is no tier (a placeholder, a typo) is no rating and logs a warning; a
    caller that runs on every page refresh passes ``warn=False``, which logs at debug level.
    """
    # Masked fenced blocks: a ``## Research`` heading or rating quoted in an example is never read.
    text = mask_fenced_blocks(body or "")
    headings = list(RESEARCH_SECTION_RE.finditer(text))
    if not headings:
        return None
    # A body edited in the GitHub web UI is stored with CRLF, and ``(.+?)$`` would keep the ``\r``.
    rest = text[headings[-1].end() :].replace("\r\n", "\n")
    following = _NEXT_SECTION_RE.search(rest)
    section = rest[: following.start()] if following else rest
    tier, value = rated_complexity(section)
    if tier is None:
        (log.warning if warn else log.debug)("issue_tier.research_unrated", issue=issue, value=value)
    return tier


def resolve_issue_tier(
    issue_number: str,
    *,
    title: str,
    body: str,
    labels: list[str] | None,
    project_dir: Path | None,
    spec_text: str | None = None,
    log_unrated: bool = False,
) -> IssueTier:
    """The issue's tier and its source: the spec's, else the research section's, else the keyword heuristic's.

    A rating replaces the heuristic outright, so a stray keyword ("no migration") cannot lift a moderate issue. A spec
    wins whatever its age, even over a newer re-research: until a new one is written, it is what the developer is told
    to build.

    *spec_text* saves reading the spec file again. *log_unrated* makes an unrated research section a warning, for
    AssessStep, which asks once per run.
    """
    from_spec = spec_complexity(spec_text) if spec_text is not None else spec_tier(issue_number, project_dir)
    if from_spec is not None:
        return IssueTier(from_spec, TierSource.SPEC)
    from_research = research_tier(body, issue=str(issue_number), warn=log_unrated)
    if from_research is not None:
        return IssueTier(from_research, TierSource.RESEARCH)
    return IssueTier(assess_complexity(title=title, description=body, labels=labels), TierSource.HEURISTIC)
