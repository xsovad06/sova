"""Project type detection for target projects.

Reads marker files only. The one detector behind the setup wizard, the Settings page and the technology
guidance file SOVA installs (``sova/commands/tech_guidance.py``), so the three never name a project differently.
"""

from __future__ import annotations

import os
from pathlib import Path

from sova.utils.files import read_text_or_none

_SETUP_PY = "setup.py"
_PIPFILE = "Pipfile"
_DEPENDENCY_FILES = (
    "requirements.txt",
    "requirements-dev.txt",
    "pyproject.toml",
    _SETUP_PY,
    "setup.cfg",
    _PIPFILE,
)
# Read one directory down too, for a monorepo that keeps its application in a subdirectory (app/setup.py).
_NESTED_DEPENDENCY_FILES = (_SETUP_PY, "requirements.txt", _PIPFILE)


def _has_file(project_dir: Path, name: str) -> bool:
    return (project_dir / name).is_file()


def _subdirectories(project_dir: Path) -> list[Path]:
    """The visible directories directly under *project_dir* that can be read and entered.

    One that cannot (a container volume owned by another user) holds no code an agent could work on.
    """
    return [
        child
        for child in project_dir.iterdir()
        if not child.name.startswith(".") and child.is_dir() and os.access(child, os.R_OK | os.X_OK)
    ]


def package_json_mention(project_dir: Path, package_name: str) -> bool:
    """Check if package.json lists a package in dependencies or devDependencies."""
    from sova.utils.package_json import has_dependency

    return has_dependency(project_dir, package_name)


def requirements_mention(project_dir: Path, keyword: str) -> bool:
    """Whether a Python dependency file in *project_dir*, or one directory down, mentions *keyword*.

    Raises ``OSError`` when none does and one could not be read: the answer is then unknown, not no.
    """
    candidates = [project_dir / name for name in _DEPENDENCY_FILES]
    candidates += [child / name for child in _subdirectories(project_dir) for name in _NESTED_DEPENDENCY_FILES]
    failure: OSError | None = None
    for path in candidates:
        try:
            # A stray non-UTF-8 byte must not hide the rest of the file.
            if keyword in path.read_text(encoding="utf-8", errors="replace").lower():
                return True
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
            continue
        except OSError as exc:
            failure = exc
    if failure is not None:
        raise failure
    return False


def is_django_project(project_dir: Path) -> bool:
    """Whether ``manage.py`` sits at the top or one directory down and a dependency file mentions Django."""
    roots = [project_dir, *_subdirectories(project_dir)]
    return any(_has_file(root, "manage.py") for root in roots) and requirements_mention(project_dir, "django")


_WALK_SKIP = {".git", "node_modules", ".venv", "__pycache__", ".tox", ".mypy_cache", ".nox", ".eggs"}


def _has_odoo_manifest(project_dir: Path) -> bool:
    """Check if the project contains an Odoo-style __manifest__.py."""
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in _WALK_SKIP and not d.startswith(".")]
        if "__manifest__.py" in files:
            content = (read_text_or_none(Path(root) / "__manifest__.py") or "").lower()
            if "installable" in content or "'depends'" in content or '"depends"' in content:
                return True
    return False


def detect_persona(project_dir: Path) -> str | None:
    """Scan project directory for marker files and detect tech stack.

    Returns the persona name (e.g., "django", "fastapi", "python") or None.
    Detection order: specific frameworks first, generic language fallbacks last.
    Raises ``OSError`` when the project directory or a Python dependency file cannot be read. A subdirectory
    it cannot enter and an unreadable Odoo manifest are skipped.
    """
    # Django: manage.py (top or one directory down) + "django" in requirements
    if is_django_project(project_dir):
        return "django"

    # Odoo: __manifest__.py with Odoo-style keys
    if _has_odoo_manifest(project_dir):
        return "odoo"

    # FastAPI: "fastapi" in any requirements file (including nested)
    if requirements_mention(project_dir, "fastapi"):
        return "fastapi"

    # PatternFly React: @patternfly/react-core in package.json (before generic node)
    if package_json_mention(project_dir, "@patternfly/react-core"):
        return "patternfly"

    # Node / frontend
    if _has_file(project_dir, "package.json"):
        return "node"

    # Go
    if _has_file(project_dir, "go.mod"):
        return "go"

    # Rust
    if _has_file(project_dir, "Cargo.toml"):
        return "rust"

    # Python (generic, after framework-specific checks)
    if any(_has_file(project_dir, name) for name in ("pyproject.toml", _SETUP_PY, _PIPFILE)):
        return "python"

    # Ruby
    if _has_file(project_dir, "Gemfile"):
        return "ruby"

    return None
