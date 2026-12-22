"""Shared helpers for the new-code coverage tests: a git repo with a feature branch, and a Cobertura report."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_feature_repo(root: Path) -> Path:
    """A git repo with ``main`` holding ``sova/mod.py``, and a feature branch checked out on top."""
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.com")
    git(root, "config", "user.name", "t")
    (root / "sova").mkdir()
    (root / "sova" / "mod.py").write_text("def a():\n    return 1\n", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    git(root, "checkout", "-q", "-b", "feat")
    return root


def cobertura_report(
    root: Path, lines: dict[str, dict[int, int]], *, timestamp_ms: int | None = None, source: str = ""
) -> str:
    """A Cobertura report listing *lines* (file under ``sova/`` -> line -> hits), written a minute from now."""
    stamp = timestamp_ms if timestamp_ms is not None else int((time.time() + 60) * 1000)
    classes = "".join(
        f'<class name="{Path(name).name}" filename="{name}"><lines>'
        + "".join(f'<line number="{n}" hits="{h}"/>' for n, h in hits.items())
        + "</lines></class>"
        for name, hits in lines.items()
    )
    return (
        f'<?xml version="1.0" ?><coverage timestamp="{stamp}"><sources><source>{source or root / "sova"}</source>'
        f"</sources><packages><package><classes>{classes}</classes></package></packages></coverage>"
    )
