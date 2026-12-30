"""Tests for sova.knowledge.personas: tech-stack detection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import sova.commands.catalog as catalog
import sova.knowledge.personas as personas
from sova.knowledge.personas import package_json_mention

# ---------------------------------------------------------------------------
# personas.py: detect_persona
# ---------------------------------------------------------------------------


def test_detect_persona_django(tmp_path: Path) -> None:
    """detect_persona() returns 'django' for manage.py + django in requirements."""
    (tmp_path / "manage.py").write_text("#!/usr/bin/env python")
    (tmp_path / "requirements.txt").write_text("django>=4.2\ncelery\n")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "django"


@pytest.mark.parametrize(
    ("manage_py", "dependencies", "expected"),
    [
        pytest.param("backend/manage.py", "Pipfile", "django", id="one-directory-down-with-a-pipfile"),
        pytest.param("manage.py", "Pipfile", "django", id="top-directory-with-a-pipfile"),
        pytest.param("backend/manage.py", "backend/Pipfile", "django", id="everything-one-directory-down"),
        pytest.param("a/b/manage.py", "Pipfile", "python", id="two-directories-down"),
        pytest.param(".cache/manage.py", "Pipfile", "python", id="hidden-directory"),
        pytest.param(None, "Pipfile", "python", id="no-manage-py"),
    ],
)
def test_detect_persona_django_layouts(manage_py: str | None, dependencies: str, expected: str, tmp_path: Path) -> None:
    for name, text in ((manage_py, ""), (dependencies, '[packages]\nDjango = "*"\n')):
        if name is not None:
            (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name).write_text(text, encoding="utf-8")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == expected


def test_detect_persona_reads_past_an_undecodable_file(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_bytes(b"\xff\xfe")
    (tmp_path / "__manifest__.py").write_bytes(b"\xff\xfe")
    (tmp_path / "pyproject.toml").write_text('dependencies = ["fastapi"]\n', encoding="utf-8")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "fastapi"


def test_detect_persona_node(tmp_path: Path) -> None:
    """detect_persona() returns 'node' for package.json."""
    (tmp_path / "package.json").write_text('{"name": "test"}')

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "node"


def test_detect_persona_go(tmp_path: Path) -> None:
    """detect_persona() returns 'go' for go.mod."""
    (tmp_path / "go.mod").write_text("module example.com/test")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "go"


def test_detect_persona_rust(tmp_path: Path) -> None:
    """detect_persona() returns 'rust' for Cargo.toml."""
    (tmp_path / "Cargo.toml").write_text('[package]\nname = "test"')

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "rust"


def test_detect_persona_python(tmp_path: Path) -> None:
    """detect_persona() returns 'python' for pyproject.toml."""
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "python"


def test_detect_persona_ruby(tmp_path: Path) -> None:
    """detect_persona() returns 'ruby' for Gemfile."""
    (tmp_path / "Gemfile").write_text("source 'https://rubygems.org'")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "ruby"


def test_detect_persona_fastapi_in_nested_setup(tmp_path: Path) -> None:
    """detect_persona() finds fastapi in a nested setup.py (monorepo layout)."""
    (tmp_path / "pyproject.toml").write_text("[tool.ruff]\nline-length = 120\n")
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "setup.py").write_text('install_requires=["fastapi>=0.104"]\n')

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "fastapi"

    # A directory that cannot be entered (a container volume) says nothing about the project.
    locked = tmp_path / "pgdata"
    locked.mkdir(mode=0)
    try:
        assert detect_persona(tmp_path) == "fastapi"
    finally:
        locked.chmod(0o700)


def test_detect_persona_odoo(tmp_path: Path) -> None:
    """detect_persona() returns 'odoo' for __manifest__.py with Odoo keys."""
    mod_dir = tmp_path / "my_module"
    mod_dir.mkdir()
    (mod_dir / "__manifest__.py").write_text("{'name': 'Test', 'installable': True, 'depends': ['base']}")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "odoo"


def test_detect_persona_odoo_requires_odoo_keys(tmp_path: Path) -> None:
    """__manifest__.py without Odoo-specific keys does not trigger Odoo detection."""
    mod_dir = tmp_path / "my_module"
    mod_dir.mkdir()
    (mod_dir / "__manifest__.py").write_text("{'name': 'Test'}")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "python"


# ---------------------------------------------------------------------------
# personas.py: package_json_mention
# ---------------------------------------------------------------------------


def test_package_json_mention_no_file(tmp_path: Path) -> None:
    """package_json_mention returns False when no package.json."""
    assert package_json_mention(tmp_path, "@patternfly/react-core") is False


# ---------------------------------------------------------------------------
# personas.py: PatternFly detection
# ---------------------------------------------------------------------------


def test_detect_persona_patternfly(tmp_path: Path) -> None:
    """detect_persona() returns 'patternfly' for @patternfly/react-core in package.json."""
    pkg = json.dumps({"name": "test", "dependencies": {"@patternfly/react-core": "^5.0.0", "react": "^18.0.0"}})
    (tmp_path / "package.json").write_text(pkg)

    from sova.knowledge.personas import detect_persona

    assert detect_persona(tmp_path) == "patternfly"


def test_load_persona_and_packaged_persona_lookup_are_gone() -> None:
    assert not hasattr(personas, "load_persona")
    assert not hasattr(catalog, "get_personas_dir")
