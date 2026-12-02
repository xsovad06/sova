"""The checked-in tailwind.min.css must be exactly what `make css` builds from today's templates (#1388).

The bundle is rebuilt by hand, so a template class added without `make css` renders unstyled with no
error anywhere. This runs the Makefile's own `css` recipe into a temporary file (`TAILWIND_OUT`), so the
test and `make css` cannot build different bundles, and compares byte for byte (modulo trailing
whitespace). It needs node, and npx fetches the package on a cold cache, so locally it skips when node is
missing or npx cannot run the build at all; a build that runs and differs fails. In CI (`CI` is 1, true or yes)
a missing node, or a build that fails or times out, fails too, so the check can never turn into a silent
skip there. `make test-ci` selects every marker, `slow` included, so CI runs it.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
from pathlib import Path
from typing import NoReturn

import pytest

REPO_ROOT = Path(__file__).parent.parent
BUNDLE = REPO_ROOT / "sova" / "dashboard" / "static" / "tailwind.min.css"
_BUILD_TIMEOUT_SECONDS = 150


def _in_ci() -> bool:
    """`CI=false` or `CI=0`, which some dev shells export, is not CI."""
    return os.environ.get("CI", "").strip().lower() in {"1", "true", "yes"}


def _skip_or_fail(reason: str) -> NoReturn:
    if _in_ci():
        pytest.fail(reason)
    pytest.skip(reason)


def test_makefile_pins_an_exact_tailwind_version() -> None:
    makefile = (REPO_ROOT / "Makefile").read_text(encoding="utf-8")
    assert re.search(r"^TAILWIND := tailwindcss@\d+\.\d+\.\d+$", makefile, re.MULTILINE), (
        "Makefile must pin TAILWIND to an exact tailwindcss version, or the rebuild below drifts per release"
    )


@pytest.mark.slow(reason="npx may download Tailwind, then builds the whole bundle")
@pytest.mark.timeout(_BUILD_TIMEOUT_SECONDS + 30)
def test_checked_in_bundle_matches_a_rebuild(tmp_path: Path) -> None:
    for tool in ("make", "npx"):
        if shutil.which(tool) is None:
            _skip_or_fail(f"{tool} is not installed")
    output = tmp_path / "tailwind.min.css"
    # Its own process group: on a timeout the whole tree (make, npx, node, tailwind) is killed, because
    # subprocess.run() kills only `make` and then waits on pipes the grandchildren still hold open.
    process = subprocess.Popen(
        ["make", "--no-print-directory", "css", f"TAILWIND_OUT={output}"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        _, stderr = process.communicate(timeout=_BUILD_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.communicate()
        _skip_or_fail("the Tailwind build did not finish (cold npx cache on a slow network?)")
    if process.returncode != 0 or not output.is_file():
        _skip_or_fail(f"`make css` could not run Tailwind: {stderr.strip()[-500:]}")

    rebuilt = output.read_text(encoding="utf-8").rstrip()
    assert rebuilt == BUNDLE.read_text(encoding="utf-8").rstrip(), (
        "sova/dashboard/static/tailwind.min.css is stale against the templates: run `make css` and commit it"
    )
