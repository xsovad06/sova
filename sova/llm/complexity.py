"""Task complexity scoring for cost-optimized model routing.

Analyzes task metadata (title, description, labels, file count) and returns
a complexity tier. Pure function, no side effects, no DB access.
"""

from __future__ import annotations

import re
from enum import StrEnum


class ComplexityTier(StrEnum):
    TRIVIAL = "trivial"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    EPIC = "epic"


# Ordered from lowest to highest for index-based scoring
_TIER_ORDER: list[ComplexityTier] = list(ComplexityTier)

# O(1) tier-to-index lookup (avoids repeated list scans)
_TIER_INDEX: dict[ComplexityTier, int] = {t: i for i, t in enumerate(_TIER_ORDER)}

# ---------------------------------------------------------------------------
# Keyword patterns (case-insensitive)
# ---------------------------------------------------------------------------
# Each entry: (compiled regex, tier)

_KEYWORD_SIGNALS: list[tuple[re.Pattern[str], ComplexityTier]] = [
    # Trivial
    (re.compile(r"\b(?:typo|typos)\b", re.IGNORECASE), ComplexityTier.TRIVIAL),
    (re.compile(r"\brename\b", re.IGNORECASE), ComplexityTier.TRIVIAL),
    (re.compile(r"\bbump\s+version\b", re.IGNORECASE), ComplexityTier.TRIVIAL),
    (re.compile(r"\bupdate\s+(?:readme|docs|changelog)\b", re.IGNORECASE), ComplexityTier.TRIVIAL),
    (re.compile(r"\bconfig\s+change\b", re.IGNORECASE), ComplexityTier.TRIVIAL),
    # Simple
    (re.compile(r"\badd\s+test\b", re.IGNORECASE), ComplexityTier.SIMPLE),
    (re.compile(r"\bsingle[- ]file\b", re.IGNORECASE), ComplexityTier.SIMPLE),
    (re.compile(r"\bsmall\s+fix\b", re.IGNORECASE), ComplexityTier.SIMPLE),
    (re.compile(r"\bminor\s+(?:fix|change|update)\b", re.IGNORECASE), ComplexityTier.SIMPLE),
    # Moderate
    (re.compile(r"\bmulti[- ]file\b", re.IGNORECASE), ComplexityTier.MODERATE),
    (re.compile(r"\bnew\s+(?:function|endpoint|route|command)\b", re.IGNORECASE), ComplexityTier.MODERATE),
    (re.compile(r"\bintegrat(?:e|ion)\b", re.IGNORECASE), ComplexityTier.MODERATE),
    # Complex
    (re.compile(r"\brefactor\b", re.IGNORECASE), ComplexityTier.COMPLEX),
    (re.compile(r"\bmigrat(?:e|ion)\b", re.IGNORECASE), ComplexityTier.COMPLEX),
    (re.compile(r"\bnew\s+module\b", re.IGNORECASE), ComplexityTier.COMPLEX),
    (re.compile(r"\barchitectur(?:e|al)\b", re.IGNORECASE), ComplexityTier.COMPLEX),
    (re.compile(r"\bredesign\b", re.IGNORECASE), ComplexityTier.COMPLEX),
    # Epic
    (re.compile(r"\bcross[- ]cutting\b", re.IGNORECASE), ComplexityTier.EPIC),
    (re.compile(r"\bmulti[- ]system\b", re.IGNORECASE), ComplexityTier.EPIC),
    (re.compile(r"\bbreaking\s+change\b", re.IGNORECASE), ComplexityTier.EPIC),
    (re.compile(r"\bfull\s+rewrite\b", re.IGNORECASE), ComplexityTier.EPIC),
]

# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------

_LABEL_TIERS: dict[str, ComplexityTier] = {
    "good first issue": ComplexityTier.TRIVIAL,
    "good-first-issue": ComplexityTier.TRIVIAL,
    "beginner": ComplexityTier.TRIVIAL,
    "trivial": ComplexityTier.TRIVIAL,
    "easy": ComplexityTier.SIMPLE,
    "simple": ComplexityTier.SIMPLE,
    "moderate": ComplexityTier.MODERATE,
    "complex": ComplexityTier.COMPLEX,
    "epic": ComplexityTier.EPIC,
}

# Pre-normalized keys for O(1) lookup without per-call string allocation
_LABEL_NORMALIZED: dict[str, ComplexityTier] = {k.strip().lower().replace(":", ""): v for k, v in _LABEL_TIERS.items()}

# ---------------------------------------------------------------------------
# Description length thresholds (character count)
# ---------------------------------------------------------------------------

_LENGTH_THRESHOLDS: list[tuple[int, ComplexityTier]] = [
    (100, ComplexityTier.TRIVIAL),
    (500, ComplexityTier.SIMPLE),
    (1500, ComplexityTier.MODERATE),
    (4000, ComplexityTier.COMPLEX),
    # >4000 -> EPIC
]

# ---------------------------------------------------------------------------
# Explicit complexity override
# ---------------------------------------------------------------------------

_EXPLICIT_COMPLEXITY_RE = re.compile(
    r"^[ \t]*\*\*Complexity\*\*:[ \t]*(.+?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)


def extract_explicit_complexity(text: str) -> ComplexityTier | None:
    """Extract an explicit ``**Complexity**:`` override from *text*, if present.

    Returns ``None`` when no such line is present, or when the last one's
    value isn't a real :class:`ComplexityTier` (e.g. a typo), so the caller
    falls back to the keyword/label/length/file-count heuristic vote. A
    triage- or spec-written ``**Complexity**:`` line is a stronger signal
    than that heuristic vote (see :func:`assess_complexity`, which combines
    the two as a floor rather than a flat override).

    The value must terminate the line (trailing whitespace aside): every real
    producer writes exactly ``f"**Complexity**: {value}"`` with nothing after
    it, so this rejects an unfilled template placeholder copied verbatim into
    an issue body, e.g. ``**Complexity**: simple | moderate | complex`` or
    ``**Complexity**: {complexity rating}``, which would otherwise capture
    the first word and be read as a real assessment.

    An issue body can carry more than one such line: triage appends a
    ``## Triage Assessment`` section first, and the researcher pipeline
    appends ``## Research`` and then ``## Spec`` sections after it, each a
    deeper look than the last. The *last* line in the text wins rather than
    the first, so a later, more informed assessment overrides an earlier
    guess instead of being shadowed by it.
    """
    matches = list(_EXPLICIT_COMPLEXITY_RE.finditer(text))
    if not matches:
        return None
    try:
        return ComplexityTier(matches[-1].group(1).lower())
    except ValueError:
        return None


# A rating line as a model writes it without meaning to, as research.py's ``_ISSUE_LINE_RE`` is for the Issue line:
# an indent, a list marker, the colon inside or outside the bold. The capture runs to the end of the line and
# ``rated_complexity()`` reads the tier from its start: a lazy value followed by ``[ \t]*$`` backtracks super-linearly.
_RATED_COMPLEXITY_RE = re.compile(
    r"^[ \t]*(?:[-*+][ \t]+)?\*\*Complexity(?::\*\*|\*\*:)[ \t]*(\S.*)$", re.IGNORECASE | re.MULTILINE
)
# A tier word, then the end of the line or a separator that starts a reason: ``complex (touches signals)``,
# ``moderate - follows the X pattern``, ``simple: one file``. A ``|`` after the word (the unfilled
# ``simple | moderate | complex`` placeholder) and a hyphenated compound (``moderate-to-complex``) are no rating.
_RATED_VALUE_RE = re.compile(r"([A-Za-z]+)(?=[ \t]*$|[ \t]*[(:,;.]|[ \t]*[-\u2013\u2014][ \t])")


def rated_complexity(text: str) -> tuple[ComplexityTier | None, str | None]:
    """The tier on the last ``**Complexity**:`` line of *text* and that line's raw value, as ``(tier, value)``.

    More tolerant than :func:`extract_explicit_complexity`, for text an agent wrote after reading the code (a spec,
    a research section): a list marker, the colon inside the bold and a reason after the tier word are accepted.
    ``tier`` is None when there is no such line or its value does not start with a tier (a placeholder, a typo);
    ``value`` is None only when there is no line, so a caller can name what it rejected.
    """
    matches = list(_RATED_COMPLEXITY_RE.finditer(text))
    if not matches:
        return None, None
    value = matches[-1].group(1).strip()
    word = _RATED_VALUE_RE.match(value)
    if word is None:
        return None, value
    try:
        return ComplexityTier(word.group(1).lower()), value
    except ValueError:
        return None, value


# ---------------------------------------------------------------------------
# File count thresholds
# ---------------------------------------------------------------------------

_FILE_COUNT_THRESHOLDS: list[tuple[int, ComplexityTier]] = [
    (1, ComplexityTier.TRIVIAL),
    (3, ComplexityTier.SIMPLE),
    (7, ComplexityTier.MODERATE),
    (15, ComplexityTier.COMPLEX),
    # >15 -> EPIC
]

# Changed lines (added plus deleted) in a finished diff, used by score_diff().
_LINE_COUNT_THRESHOLDS: list[tuple[int, ComplexityTier]] = [
    (20, ComplexityTier.TRIVIAL),
    (100, ComplexityTier.SIMPLE),
    (400, ComplexityTier.MODERATE),
    (1200, ComplexityTier.COMPLEX),
    # >1200 -> EPIC
]


def _tier_index(tier: ComplexityTier) -> int:
    return _TIER_INDEX[tier]


def _score_keywords(text: str) -> ComplexityTier | None:
    """Return the highest-complexity keyword match, or None if no match."""
    best: ComplexityTier | None = None
    for pattern, tier in _KEYWORD_SIGNALS:
        if pattern.search(text):
            if best is None or _tier_index(tier) > _tier_index(best):
                best = tier
    return best


def _score_labels(labels: list[str]) -> ComplexityTier | None:
    """Return the highest-complexity label match, or None."""
    best: ComplexityTier | None = None
    for label in labels:
        # Extract value portion of compound labels (e.g. "type:bug" -> "bug")
        # so SOVA's namespace:value taxonomy matches the flat _LABEL_NORMALIZED keys.
        value = label.split(":")[-1] if ":" in label else label
        normalized = value.strip().lower()
        tier = _LABEL_NORMALIZED.get(normalized)
        if tier is not None and (best is None or _tier_index(tier) > _tier_index(best)):
            best = tier
    return best


def _score_length(text: str) -> ComplexityTier:
    """Score based on description length."""
    length = len(text)
    for threshold, tier in _LENGTH_THRESHOLDS:
        if length <= threshold:
            return tier
    return ComplexityTier.EPIC


def _score_file_count(file_count: int) -> ComplexityTier:
    """Score based on estimated file count."""
    for threshold, tier in _FILE_COUNT_THRESHOLDS:
        if file_count <= threshold:
            return tier
    return ComplexityTier.EPIC


def _score_line_count(line_count: int) -> ComplexityTier:
    """Score based on changed (added plus deleted) lines."""
    for threshold, tier in _LINE_COUNT_THRESHOLDS:
        if line_count <= threshold:
            return tier
    return ComplexityTier.EPIC


def score_diff(file_count: int, line_count: int) -> ComplexityTier:
    """Score a finished diff as the higher of its file-count tier and its changed-line tier."""
    return max(_score_file_count(file_count), _score_line_count(line_count), key=_tier_index)


def tier_gap(observed: ComplexityTier, assessed: ComplexityTier) -> int:
    """How many tiers *observed* sits above *assessed* (negative when below), compared by tier order."""
    return _tier_index(observed) - _tier_index(assessed)


# Timeout/budget scaling by complexity tier, used by the wall-clock runaway
# guard (WorkflowEngine._check_runaway_guard) so a legitimate COMPLEX/EPIC run
# is never paused by a limit sized for the default tier. Per-step hard timeouts
# no longer use this: WorkflowEngine._step_timeout selects an explicit per-tier
# base instead (see docs/performance-guidelines.md).
_COMPLEXITY_MULTIPLIERS: dict[ComplexityTier, float] = {
    ComplexityTier.COMPLEX: 1.5,
    ComplexityTier.EPIC: 2.0,
}
_MAX_COMPLEXITY_MULTIPLIER = 3.0

# Tiers that resolve to the "complex" per-step timeout base. COMPLEX and EPIC
# deliberately share one base: EPIC is rare enough that a third tier is not
# warranted today (see docs/performance-guidelines.md).
_COMPLEX_TIMEOUT_TIERS = frozenset({ComplexityTier.COMPLEX, ComplexityTier.EPIC})


def tier_timeout(tier: ComplexityTier | None, normal: int, complex_tier: int) -> int:
    """Select the per-tier step timeout base for *tier*.

    COMPLEX and EPIC resolve to *complex_tier*; every other tier, plus an
    unassessed ``None``, resolves to *normal*. Used by
    WorkflowEngine._step_timeout for each step's outer hard timeout.
    DevelopStep's inner ``/develop`` invocation deliberately does not use
    this dispatch; it is capped by the flat legacy ``develop.step_timeout``.
    """
    return complex_tier if tier in _COMPLEX_TIMEOUT_TIERS else normal


def complexity_multiplier(tier: ComplexityTier | None) -> float:
    """Return the timeout/budget scaling multiplier for *tier*, capped at 3.0x.

    ``None`` (complexity not yet assessed) and any tier without an explicit
    entry (TRIVIAL, SIMPLE, MODERATE) return 1.0, i.e. no scaling.
    """
    if tier is None:
        return 1.0
    return min(_COMPLEXITY_MULTIPLIERS.get(tier, 1.0), _MAX_COMPLEXITY_MULTIPLIER)


def assess_complexity(
    title: str,
    description: str,
    labels: list[str] | None = None,
    file_count_estimate: int | None = None,
) -> ComplexityTier:
    """Score task complexity from metadata.

    Uses a weighted voting system across four signals: keyword matches in the
    combined title+description, label-based hints, description length, and
    estimated file count. Labels carry the highest weight (4.0), followed by
    file count (3.0), keywords (2.0), and description length (1.0). This
    ensures multiple strong signals (labels + file count) can override a
    single misleading keyword.

    An explicit ``**Complexity**:`` line in the title or description (written
    by triage or a spec) acts as a floor on this vote rather than replacing
    it outright: the final tier is whichever of the explicit value and the
    heuristic vote is higher (see extract_explicit_complexity()). A real,
    stronger-signal assessment can still raise an underestimated issue, but a
    coarse or fallback-default explicit line (triage's heuristic can never
    emit EPIC, and falls back to a hardcoded "moderate" whenever its own LLM
    call fails or is skipped) can no longer silently downgrade one the
    keyword/label/length/file-count vote scored higher.

    Returns ``ComplexityTier.MODERATE`` when no signals are available.
    """
    combined_text = f"{title}\n{description}".strip()
    if not combined_text:
        return ComplexityTier.MODERATE

    explicit = extract_explicit_complexity(combined_text)

    # Collect weighted votes: (tier_index, weight)
    votes: list[tuple[int, float]] = []

    keyword_tier = _score_keywords(combined_text)
    if keyword_tier is not None:
        votes.append((_tier_index(keyword_tier), 2.0))

    if labels:
        label_tier = _score_labels(labels)
        if label_tier is not None:
            votes.append((_tier_index(label_tier), 4.0))

    # Length is a weak signal: skip when description is empty or when a
    # keyword match already provides a strong directional signal (keywords
    # must dominate length-only conflicts per the scoring contract).
    if description.strip() and keyword_tier is None:
        length_tier = _score_length(description)
        votes.append((_tier_index(length_tier), 1.0))

    if file_count_estimate is not None and file_count_estimate > 0:
        file_tier = _score_file_count(file_count_estimate)
        votes.append((_tier_index(file_tier), 3.0))

    if not votes:
        return explicit if explicit is not None else ComplexityTier.MODERATE

    # Weighted average, rounded to nearest tier
    total_weight = sum(w for _, w in votes)
    weighted_sum = sum(idx * w for idx, w in votes)
    avg_index = weighted_sum / total_weight
    rounded_index = min(max(round(avg_index), 0), len(_TIER_ORDER) - 1)
    heuristic_tier = _TIER_ORDER[rounded_index]

    if explicit is not None and _tier_index(explicit) > rounded_index:
        return explicit
    return heuristic_tier
