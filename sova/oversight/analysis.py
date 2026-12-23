"""Oversight analysis: send snapshot to LLM, parse findings, persist to DB.

The ``analyze_snapshot()`` function serializes a snapshot summary, sends it to
the LLM with the operations persona, parses a JSON array of structured
findings, deduplicates against the last 14 days of DB history, and persists
new findings as ``OversightFinding`` rows linked to the current
``OversightRun``.

The entire LLM call is wrapped in non-fatal error handling so a failure sets
ERROR status with a "partial:" error message prefix rather than aborting the
wake cycle.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from sova.db.models import OversightFinding
from sova.db.session import get_session
from sova.llm.client import call_with_auth_retry
from sova.llm.models import resolve_model_alias
from sova.llm.provider import LLMProvider
from sova.utils.json import extract_json
from sova.utils.logging import get_logger

log = get_logger(component="oversight.analysis")

_DEFAULT_DEDUP_WINDOW_DAYS = 14
_DEFAULT_ANALYSIS_TIMEOUT = 120
_DEFAULT_ANALYSIS_MODEL = resolve_model_alias("cheap")  # tracks the cheap tier instead of pinning a release
_MAX_DEDUP_TITLES = 5000  # Query limit to prevent unbounded memory usage

_VALID_SEVERITIES = {"info", "warning", "critical"}
_VALID_SCOPES = {"global", "project"}

_DEFAULT_PERSONA = """\
You are an operations analyst reviewing a fleet of software projects managed \
by SOVA (Software Orchestration Via Agents). Identify actionable findings: \
failures, bottlenecks, stale issues, resource pressure, or patterns that need \
human attention. Be concise. Group related observations.
"""

_ANALYSIS_PROMPT_TEMPLATE = """\
{persona}

Analyze the following cross-project health snapshot and return a JSON array of findings.

Each finding must be a JSON object with these fields:
- "title" (string, required): short one-line summary
- "scope" (string, required): "global" for fleet-wide or "project" for project-specific
- "severity" (string): "info", "warning", or "critical" (default: "info")
- "description" (string): detailed observation
- "recommendation" (string): actionable next step
- "confidence" (float 0.0-1.0): how certain you are (default: 0.5)
- "project_slug" (string): relevant project slug, empty for global findings

Return ONLY the JSON array. No markdown, no explanation, no wrapping.
If there are no findings, return an empty array: []

## Snapshot

{snapshot}
"""

_MAX_SNAPSHOT_CHARS = 50_000


def compute_fingerprint(title: str, scope: str, project_slug: str) -> str:
    """Compute a content-based fingerprint for deduplication.

    Normalizes numbers, percentages, and issue references so findings about
    the same topic with different metrics (e.g., "CPU at 85%" vs "CPU at 92%")
    are recognized as duplicates.
    """
    normalized = re.sub(r"#\d+", "#N", title.lower().strip())
    normalized = re.sub(r"(?>\d+)(?:\.(?>\d*))?%", "N%", normalized)
    normalized = re.sub(r"(?<!\S)\d{2,}(?=\s|$)", "N", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    key = f"{scope}:{project_slug}:{normalized}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _to_dict(snapshot: Any) -> dict:
    """Convert a snapshot to a dict without mutating the original."""
    if snapshot is None:
        return {}
    if isinstance(snapshot, dict):
        return copy.deepcopy(snapshot)
    if hasattr(snapshot, "to_dict"):
        return snapshot.to_dict()
    return {"raw": str(snapshot)}


def _truncate_projects(data: dict) -> None:
    """Remove open_issues and open_prs from projects to reduce size (in-place)."""
    projects = data.get("projects")
    if not isinstance(projects, list):
        return
    for project in reversed(projects):
        if not isinstance(project, dict):
            continue
        for key in ("open_issues", "open_prs"):
            if key in project:
                project[key] = []


def _serialize_snapshot(snapshot: Any, max_chars: int = _MAX_SNAPSHOT_CHARS) -> str:
    """Serialize a snapshot to a JSON string, truncating if needed.

    Truncation removes per-project failure details (oldest first) to stay
    within the character budget while preserving project-level summaries.
    The original snapshot dict is never mutated.
    """
    data = _to_dict(snapshot)

    text = json.dumps(data, indent=2, default=str)
    if len(text) <= max_chars:
        return text

    _truncate_projects(data)
    text = json.dumps(data, indent=2, default=str)
    if len(text) <= max_chars:
        return text

    return text[:max_chars]


def _build_prompt(persona: str, snapshot_text: str) -> str:
    """Build the LLM analysis prompt from persona and snapshot."""
    effective_persona = persona.strip() if persona.strip() else _DEFAULT_PERSONA
    return _ANALYSIS_PROMPT_TEMPLATE.format(
        persona=effective_persona,
        snapshot=snapshot_text,
    )


def _parse_findings(raw_text: str) -> list[dict]:
    """Parse the LLM response into a list of finding dicts.

    Handles JSON wrapped in markdown code fences, prose, and trailing text.
    """
    json_str = extract_json(raw_text)
    if not json_str:
        raise ValueError("No JSON found in LLM response")
    parsed = json.loads(json_str)
    if not isinstance(parsed, list):
        raise TypeError(f"Expected JSON array, got {type(parsed).__name__}")
    return parsed


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _finding_from_dict(d: dict, run_id: str) -> OversightFinding | None:
    """Construct an OversightFinding from a parsed dict, or None if invalid."""
    title = d.get("title")
    scope = d.get("scope")
    if not title or not scope:
        log.warning("oversight.analysis.skip_finding", reason="missing title or scope", raw=d)
        return None

    raw_confidence = d.get("confidence", 0.5)
    try:
        confidence = _clamp(float(raw_confidence), 0.0, 1.0)
    except (ValueError, TypeError):
        confidence = 0.5

    # Validate severity with safe fallback
    severity = str(d.get("severity", "info")).lower()[:20]
    if severity not in _VALID_SEVERITIES:
        log.debug("oversight.analysis.invalid_severity", severity=severity, fallback="info")
        severity = "info"

    # Validate scope with safe fallback
    scope_str = str(scope).lower()[:20]
    if scope_str not in _VALID_SCOPES:
        log.debug("oversight.analysis.invalid_scope", scope=scope_str, fallback="project")
        scope_str = "project"

    title_str = str(title)[:300]
    slug = str(d.get("project_slug", ""))[:100]
    fp = compute_fingerprint(title_str, scope_str, slug)

    return OversightFinding(
        run_id=run_id,
        title=title_str,
        scope=scope_str,
        severity=severity,
        description=str(d.get("description", "")),
        recommendation=str(d.get("recommendation", "")),
        confidence=confidence,
        project_slug=slug,
        dismissed=False,
        github_issue_number=None,
        fingerprint=fp,
    )


async def _load_recent_fingerprints(session: Any, dedup_window_days: int = _DEFAULT_DEDUP_WINDOW_DAYS) -> set[str]:
    """Load finding fingerprints from the last N days.

    Limits to _MAX_DEDUP_TITLES most recent to prevent unbounded memory usage.
    Uses fingerprints for content-based deduplication instead of exact titles.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(days=dedup_window_days)
    stmt = (
        select(OversightFinding.fingerprint)
        .where(OversightFinding.created_at >= cutoff)
        .where(OversightFinding.fingerprint.isnot(None))
        .order_by(OversightFinding.created_at.desc())
        .limit(_MAX_DEDUP_TITLES)
    )
    result = await session.execute(stmt)
    return {row[0] for row in result.all()}


async def _persist_findings(
    findings: list[OversightFinding],
    run_id: str,
    *,
    project_dir: Path | None = None,
) -> int:
    """Persist findings to the DB. Returns number persisted."""
    if not findings:
        return 0

    try:
        async with await get_session(project_dir=project_dir) as session, session.begin():
            session.add_all(findings)
            await session.flush()
        return len(findings)
    except (OSError, RuntimeError, SQLAlchemyError):
        log.error("oversight.analysis.persist_failed", run_id=run_id, count=len(findings), exc_info=True)
        return 0


def _new_findings(parsed: list, run_id: str, seen: set[str]) -> list[OversightFinding]:
    """Findings built from *parsed*, without invalid entries and without any fingerprint in *seen* or repeated."""
    findings: list[OversightFinding] = []
    for entry in parsed:
        if not isinstance(entry, dict):
            continue
        finding = _finding_from_dict(entry, run_id)
        if finding is None:
            continue
        if finding.fingerprint and finding.fingerprint in seen:
            log.debug("oversight.analysis.dedup_skip", title=finding.title, fingerprint=finding.fingerprint)
            continue
        findings.append(finding)
        if finding.fingerprint:
            seen.add(finding.fingerprint)
    return findings


async def analyze_snapshot(
    snapshot: Any,
    run_id: str,
    persona: str,
    provider: LLMProvider,
    *,
    model: str = _DEFAULT_ANALYSIS_MODEL,
    dedup_window_days: int = _DEFAULT_DEDUP_WINDOW_DAYS,
    analysis_timeout: int = _DEFAULT_ANALYSIS_TIMEOUT,
    project_dir: Path | None = None,
) -> tuple[list[OversightFinding], str | None]:
    """Analyze a snapshot via LLM and persist deduplicated findings.

    Args:
        snapshot: The OversightSnapshot (or dict) from the observation phase.
        run_id: The OversightRun.id for this wake cycle.
        persona: The operations persona text (already loaded by caller).
        provider: An LLMProvider instance for the LLM call.
        model: Model identifier to use for analysis.
        project_dir: The database the dedup query and the findings write use, passed by the caller
            so background work never resolves it from an ambient contextvar. ``None`` keeps
            ``get_session()``'s default resolution.

    Returns:
        Tuple of (list of persisted OversightFinding instances, error message or None).
        On success: (findings, None). On failure: ([], error_message).
    """
    try:
        snapshot_text = _serialize_snapshot(snapshot)
        prompt = _build_prompt(persona, snapshot_text)

        try:
            # One deadline for both attempts and the rebuild between them: the cycle lock is held meanwhile.
            async with asyncio.timeout(analysis_timeout):
                llm_result = await call_with_auth_retry(
                    provider, lambda p: p.invoke(prompt, model=model, timeout=analysis_timeout), project_dir
                )
        except TimeoutError:
            log.error("oversight.analysis.timed_out", run_id=run_id, timeout=analysis_timeout)
            return ([], f"partial: analysis timed out after {analysis_timeout}s")
        raw_text = llm_result.text

        try:
            parsed = _parse_findings(raw_text)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            log.error("oversight.analysis.parse_failed", run_id=run_id, error=str(exc))
            return ([], "partial: parse failed")

        # Deduplicate against recent history using fingerprints
        try:
            async with await get_session(project_dir=project_dir) as session:
                recent_fps = await _load_recent_fingerprints(session, dedup_window_days)
        except (OSError, RuntimeError, SQLAlchemyError):
            log.warning("oversight.analysis.dedup_query_failed", run_id=run_id, exc_info=True)
            recent_fps = set()

        new_findings = _new_findings(parsed, run_id, recent_fps)
        persisted = await _persist_findings(new_findings, run_id, project_dir=project_dir)

        global_count = sum(1 for f in new_findings if f.scope == "global")
        local_count = len(new_findings) - global_count
        log.info(
            "oversight.analysis.complete",
            run_id=run_id,
            total=persisted,
            global_findings=global_count,
            local_findings=local_count,
        )

        if new_findings and persisted == 0:
            return ([], "partial: persist failed, suppressing to prevent dedup gap")

        return (new_findings, None)

    except Exception as exc:  # noqa: BLE001 (analysis spans LLM, dedup and DB; partial failure is reported, not raised)
        log.error("oversight.analysis.failed", run_id=run_id, exc_info=True)
        return ([], f"partial: {exc}")
