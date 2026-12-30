"""Technology guidance: one short file per project type, installed where no agent loads it by itself.

``.claude/rules/`` is loaded in full at every agent start, so these files go to ``.claude/guidance/`` and only the
prompts that ask for code changes name one (:func:`guidance_line`). A project has at most one, chosen by the
``project_type`` setting or else by ``detect_persona()``.
"""

from __future__ import annotations

from pathlib import Path

from sova.commands.catalog import get_guidelines_dir
from sova.commands.distribution import (
    DiffResult,
    ReverseDiffResult,
    UpdateResult,
    _diff_files,
    _log_update,
    _reverse_diff_files,
    _update_files,
)
from sova.commands.manifest import read_manifest
from sova.commands.templates import build_variables
from sova.config.models import ProjectConfig
from sova.knowledge.personas import detect_persona
from sova.utils.logging import get_logger

log = get_logger(component="commands.tech_guidance")

GUIDANCE_SUBDIR = Path(".claude") / "guidance"
UNDETERMINED_NOTE = (
    "Technology guidance: project type could not be determined (unreadable file); set project_type to choose one"
)


def get_tech_guidelines_dir() -> Path:
    """The packaged guidance files, one ``<type>.md`` per supported technology."""
    return get_guidelines_dir() / "tech"


def guidance_type(project_dir: Path, cfg: ProjectConfig) -> str | None:
    """The type whose guidance *project_dir* gets, or None: turned off, nothing detected, or no file for the type."""
    wanted = detect_persona(project_dir) if cfg.project_type == "auto" else cfg.project_type
    return wanted if wanted and (get_tech_guidelines_dir() / f"{wanted}.md").is_file() else None


def guidance_files(project_dir: Path, cfg: ProjectConfig) -> list[tuple[str, Path]]:
    """What *project_dir* should have in ``.claude/guidance/``: one ``(filename, source)`` pair, or none."""
    name = guidance_type(project_dir, cfg)
    return [(f"{name}.md", get_tech_guidelines_dir() / f"{name}.md")] if name else []


def _known_files(project_dir: Path, cfg: ProjectConfig) -> list[tuple[str, Path]] | None:
    """:func:`guidance_files`, or None when the type cannot be determined, so that nothing gets removed."""
    try:
        return guidance_files(project_dir, cfg)
    except OSError:
        log.warning("tech_guidance.detection_failed", project_dir=str(project_dir), exc_info=True)
        return None


def guidance_managed(project_dir: Path) -> bool:
    """Whether this project takes SOVA's guidelines, so a dashboard sync or diff should cover the guidance file."""
    return any(read_manifest(project_dir / subdir) is not None for subdir in (GUIDANCE_SUBDIR, ".claude/rules"))


def sync_tech_guidance(
    project_dir: Path, cfg: ProjectConfig, *, force: bool = False, filenames: list[str] | None = None
) -> UpdateResult | None:
    """Install or update the matching guidance file and remove one of another type.

    Used by a first install too: ``_install_files()`` would overwrite a file the project wrote itself and forget
    the one an earlier type left. *force* and *filenames* are ``update_guidelines()``'s, except that a selection
    naming the current file or a leftover one syncs the whole directory, which holds at most one file. A file
    edited by hand is kept and reported in ``conflicts``. None, with nothing changed: the type is undetectable.
    """
    target_dir = project_dir / GUIDANCE_SUBDIR
    result = UpdateResult()
    files = _known_files(project_dir, cfg)
    if files is None:
        return None
    if filenames is not None:
        current = {filename for filename, _ in files}
        manifest = read_manifest(target_dir)
        installed = set(manifest.commands) if manifest is not None else set()
        if set(filenames) & (current | installed):
            force = force and bool(set(filenames) & current)
            filenames = None
    try:
        _update_files(
            files,
            target_dir,
            build_variables(cfg),
            force=force,
            filenames=filenames,
            prune_stale=filenames is None,
            prune_force=False,
            canonical_names={filename for filename, _ in files},
            result=result,
        )
    finally:
        _log_update("tech_guidance.updated", target_dir, result)
    return result


def diff_tech_guidance(project_dir: Path, cfg: ProjectConfig) -> DiffResult | None:
    """What a sync would change in ``.claude/guidance/``, a leftover file of another type included; None if unknown."""
    files = _known_files(project_dir, cfg)
    return None if files is None else _diff(project_dir, cfg, files)


def reverse_diff_tech_guidance(project_dir: Path, cfg: ProjectConfig) -> ReverseDiffResult | None:
    """Local edits to the installed guidance file; None if the type is unknown."""
    files = _known_files(project_dir, cfg)
    return None if files is None else _reverse_diff_files(files, project_dir / GUIDANCE_SUBDIR, build_variables(cfg))


def review_tech_guidance(project_dir: Path, cfg: ProjectConfig) -> tuple[DiffResult, ReverseDiffResult] | None:
    """Both diffs from one detection, which can walk the whole project tree."""
    files = _known_files(project_dir, cfg)
    if files is None:
        return None
    reverse = _reverse_diff_files(files, project_dir / GUIDANCE_SUBDIR, build_variables(cfg))
    return _diff(project_dir, cfg, files), reverse


def _diff(project_dir: Path, cfg: ProjectConfig, files: list[tuple[str, Path]]) -> DiffResult:
    target_dir = project_dir / GUIDANCE_SUBDIR
    if files:
        return _diff_files(files, target_dir, build_variables(cfg))
    # _diff_files() reads an empty source as "nothing to compare", but here it means the installed file must go.
    manifest = read_manifest(target_dir)
    managed = [name for name, entry in manifest.commands.items() if entry.managed] if manifest is not None else []
    return DiffResult(removed=managed)


def guidance_line(project_dir: Path, run_dir: Path, cfg: ProjectConfig) -> str:
    """The sentence that sends an agent working in *run_dir* to its guidance file, or "" when it has none.

    The type is resolved from *project_dir* and not from what lies in *run_dir*: a worktree can still hold the file
    of an earlier type (one edited there, or not refreshed since).
    """
    try:
        # The directory first: detecting the type can walk the whole project tree.
        name = guidance_type(project_dir, cfg) if (run_dir / GUIDANCE_SUBDIR).is_dir() else None
        path = GUIDANCE_SUBDIR / f"{name}.md"
        if name is None or not (run_dir / path).is_file():
            return ""
    except OSError:
        log.warning("tech_guidance.lookup_failed", project_dir=str(project_dir), exc_info=True)
        return ""
    return f"Before changing code, read `{path.as_posix()}`: the mistakes reviews keep finding in this technology."


def with_guidance_line(prompt: str, project_dir: Path, run_dir: Path, cfg: ProjectConfig) -> str:
    """*prompt* with :func:`guidance_line` as its last paragraph, or unchanged when there is none.

    Last and not first: Claude Code runs a slash command only when the prompt starts with it.
    """
    line = guidance_line(project_dir, run_dir, cfg)
    return f"{prompt}\n\n{line}" if line else prompt
