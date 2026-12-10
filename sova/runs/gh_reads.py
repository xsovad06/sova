"""Read-only probes of a run's PR (through ``gh``) and worktree (through ``git``).

A ``gh`` read uses the project's ``github_user`` token when ``_resolve_project_gh_env`` can resolve it, and
otherwise inherits the ambient environment (and its ``gh`` login). The ``git`` read takes no credentials.

``lifecycle`` captures a PR's or worktree's head before a run starts (``_capture_pr_head_sha``,
``_capture_worktree_head_sha``) and ``outcome`` reads the PR again when the run exits (``_fetch_pr_fields``), so
both sides of the comparison resolve the repo the same way. Kept out of ``db`` (run persistence) so that module
holds no network calls.
"""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path

from sova.runs.context import _resolve_project_gh_env
from sova.utils.logging import get_logger

log = get_logger(component="runs.gh_reads")


# The project gh environments one outcome validation resolved, by project, so its several PR reads pay for one
# config load and `gh auth token` each rather than one per read. Set by `_validate_command_outcome()` for exactly
# the duration of its validator; unset (None) everywhere else, where each read resolves its own.
_validation_gh_envs: ContextVar[dict[Path, dict[str, str] | None] | None] = ContextVar(
    "_validation_gh_envs", default=None
)


async def _project_gh_env(project_dir: Path) -> dict[str, str] | None:
    """The project's ``gh`` environment, resolved once per outcome validation (``_validation_gh_envs``)."""
    resolved = _validation_gh_envs.get()
    if resolved is None:
        return await _resolve_project_gh_env(project_dir)
    if project_dir not in resolved:
        resolved[project_dir] = await _resolve_project_gh_env(project_dir)
    return resolved[project_dir]


async def _fetch_pr_fields(
    pr_number: int,
    project_dir: Path,
    fields: str,
    jq_expr: str,
    *,
    cwd: Path | str | None = None,
    warn_event: str | None = None,
) -> tuple[str | None, bool]:
    """Fetch PR fields via gh CLI with standard timeout and error handling.

    Returns ``(value, network_blocked)``: the stripped stdout on success, else
    None plus whether the call failed because the network was unreachable.
    Callers need that second value to tell "verified: nothing happened" apart
    from "could not verify", which during an outage is the difference between
    blaming the agent and reporting the outage.

    ``gh`` runs with the project's ``github_user`` token when ``_resolve_project_gh_env`` resolves one (a
    ``--multi`` hub's own login may not see this project's repo). With no account configured, or when the token
    lookup fails, the resolver answers None and ``gh`` inherits the ambient environment and its login.
    *cwd* (default *project_dir*) is where ``gh`` resolves the repo; *warn_event* names a warning logged with
    the cause when the read fails, for a caller whose failure is not otherwise reported.
    """
    from sova.utils.shell import run as run_shell

    try:
        env = await _project_gh_env(project_dir) if project_dir is not None else None
        result = await run_shell(
            "gh",
            "pr",
            "view",
            str(pr_number),
            "--json",
            fields,
            "--jq",
            jq_expr,
            cwd=cwd or project_dir,
            timeout=10,
            env=env,
        )
        # This is a gh call that bypasses the adapter and sova/git/pr.py, so it
        # would otherwise be invisible to the connectivity tracker.
        _track_connectivity_safe(result)
        if result.success and (output := result.stdout.strip()):
            return output, False
        if warn_event:
            stderr = str(result.stderr or "").strip()[:300]
            cause = "gh returned no value" if result.success else (stderr or "gh failed")
            log.warning(warn_event, pr=pr_number, fields=fields, cause=cause)
        return None, result.is_network_unreachable
    except (RuntimeError, OSError) as exc:
        if warn_event:
            log.warning(warn_event, pr=pr_number, fields=fields, cause=str(exc) or type(exc).__name__)
        log.debug("fetch_pr_fields.failed", pr=pr_number, fields=fields, exc_info=True)
    return None, False


def _track_connectivity_safe(result: object) -> None:
    """Feed a ShellResult to the connectivity tracker, never raising."""
    try:
        from sova.supervisor.network_health import track_connectivity

        track_connectivity(result, source="github")
    except Exception:  # noqa: BLE001 (tracking must never break the validation it observes)
        log.debug("track_connectivity.failed", exc_info=True)


async def _capture_pr_head_sha(pr_number: int, project_dir: Path) -> str | None:
    """Capture the current headRefOid of a PR before an agent run starts.

    Returns None on any error (API failure, timeout, missing PR), logging a warning with the cause. A command
    run then captures the worktree's local HEAD instead (``_capture_worktree_head_sha``), and address PR
    validation falls back to the run's own address summary (``_validate_address_pr_without_baseline``).
    """
    sha, _ = await _fetch_pr_fields(
        pr_number, project_dir, "headRefOid", ".headRefOid", warn_event="capture_pr_head_sha.failed"
    )
    if sha:
        log.debug("capture_pr_head_sha.ok", pr=pr_number, sha=sha[:12])
    return sha


async def _capture_worktree_head_sha(worktree_dir: Path) -> str | None:
    """Capture the resolved worktree's local HEAD before a command run starts, when no PR head was captured.

    The command start calls it whenever ``pre_run_sha`` is still unset: the run has no PR number (a
    ``rearrange-commits`` invoked without one), or it has one but the PR head read failed
    (``_capture_pr_head_sha`` returned None). Either way ``_check_pr_diff_guard()`` then has a local baseline.
    Returns None on any error.
    """
    from sova.utils.shell import run as run_shell

    try:
        result = await run_shell("git", "rev-parse", "HEAD", cwd=worktree_dir, timeout=10)
    except (RuntimeError, OSError):
        log.debug("capture_worktree_head_sha.failed", worktree_dir=str(worktree_dir), exc_info=True)
        return None
    if not result.success:
        return None
    sha = result.stdout.strip()
    return sha or None
