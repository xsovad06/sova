"""Every ``sova.runs`` module imports on its own in a fresh interpreter.

The run code moved out of the dashboard with many lazy in-function imports left in place. A module-level cycle
only shows when a module is the first one imported, so each module gets its own subprocess instead of sharing
the test process's already-populated ``sys.modules``.
"""

from __future__ import annotations

import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import sova.runs

_REPO_ROOT = Path(sova.runs.__file__).resolve().parents[2]
_MODULES = sorted(m.name for m in pkgutil.iter_modules(sova.runs.__path__, "sova.runs."))


def test_runs_package_has_modules() -> None:
    assert _MODULES, "sova.runs has no modules to check"


@pytest.mark.parametrize("module", _MODULES)
def test_module_imports_first_in_a_fresh_interpreter(module: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", f"import importlib; importlib.import_module({module!r})"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, f"importing {module} first failed:\n{result.stderr}"
