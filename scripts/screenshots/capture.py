#!/usr/bin/env python3
"""Take the README and docs screenshots from a throwaway demo project.

    python3 scripts/screenshots/capture.py                 # writes assets/screenshots/*.webp
    python3 scripts/screenshots/capture.py --out /tmp/shots --only work
    python3 scripts/screenshots/capture.py --serve         # keep the demo dashboard open to look around

It installs SOVA into a new project in a temporary folder, with HOME there too, so the project registry, databases
and settings of this machine are never opened. The issues, pull requests, runs and costs are invented
(``demo_data.py``), and the server's ``gh`` is ``fake_gh.py``, so nothing is read from or written to GitHub. No agent
can start: the server's ``claude`` only answers that it is signed in. Needs Google Chrome or Chromium.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shlex
import shutil
import signal
import site
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import demo_data

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parent.parent
_MAX_BYTES = 300_000
_DEFAULT_SOVA_PORT = 8111
_CHROME_NAMES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
_MAC_CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
# Ends by itself when this script does: its standard input is a pipe only this script holds.
_STAND_IN_AGENT = "import sys; sys.stdin.read()"
_FAKE_CLAUDE = """#!/bin/sh
case "$*" in
  --version) echo "2.1.400 (Claude Code)" ;;
  "auth status --json") echo '{"loggedIn": true, "authMethod": "claude.ai", "email": "demo@example.com"}' ;;
  *) echo "The screenshot demo starts no agent." >&2; exit 1 ;;
esac
"""
# Only the dashboard itself and the CDN its two pinned scripts come from: no avatar or other request leaves the page.
_HOST_RULES = "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE cdn.jsdelivr.net"


@dataclass(frozen=True)
class Shot:
    """One picture: the page, its size in CSS pixels, and a script expression that is true once it is drawn."""

    name: str
    path: str
    width: int
    height: int
    ready: str
    mobile: bool = False


_BOARD_READY = "document.querySelectorAll('#work-board [data-work-card]').length > 8"
# Every live run and the pending approval are listed: an error page or a failed section has neither.
_HOME_READY = (
    f"document.querySelectorAll('#phone-running .sova-phone-row').length === {len(demo_data.live_runs())}"
    " && document.querySelector('#phone-waiting .sova-phone-row') !== null"
    " && !document.body.innerText.includes('Loading...')"
)
SHOTS = (
    Shot("work", "/work", 1440, 900, f"{_BOARD_READY} && !document.body.innerText.includes('Loading PRs')"),
    # At 1440 px the graph's legend and buttons do not fit the card.
    Shot("supervisor", "/supervisor", 1920, 1080, "document.querySelectorAll('#graph-svg g.dep-node').length > 8"),
    Shot("phone-home", "/phone", 390, 844, _HOME_READY, mobile=True),
    Shot("phone-work", "/work", 390, 844, _BOARD_READY, mobile=True),
)  # fmt: skip


def _chrome() -> str:
    found = next((path for name in _CHROME_NAMES if (path := shutil.which(name))), None)
    if found is None and _MAC_CHROME.exists():
        found = str(_MAC_CHROME)
    if found is None:
        sys.exit("Google Chrome or Chromium is needed to take the screenshots.")
    return found


def _free_port() -> int:
    """A free port, never the default one: a SOVA server of this machine may only be stopped for a moment."""
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port != _DEFAULT_SOVA_PORT:
            return port


def _demo_env(root: Path) -> dict[str, str]:
    """The demo's whole environment, built from nothing: no token, SOVA_ variable or home of this machine."""
    paths = [str(root / "version"), str(_REPO_ROOT), site.getusersitepackages(), *site.getsitepackages()]
    return {
        "HOME": str(root / "home"),
        "PATH": os.pathsep.join([str(root / "bin"), "/usr/bin", "/bin", "/usr/sbin", "/sbin"]),
        "PYTHONPATH": os.pathsep.join(p for p in paths if Path(p).is_dir()),
        "LANG": "en_US.UTF-8",
        "TERM": "dumb",
        "GIT_CONFIG_NOSYSTEM": "1",
        "BOOKSHOP_DEMO": "1",
    }


def _write_version(root: Path, version: str) -> None:
    """Package metadata that comes first in the demo's path, so the sidebar names the release and not a dev build."""
    info = root / "version" / f"sova-{version}.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: sova\nVersion: {version}\n", encoding="utf-8")


def _write_fake_tools(root: Path) -> None:
    """The ``gh`` and ``claude`` the demo finds in its PATH."""
    now = datetime.now(timezone.utc)
    midnight = datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
    (root / "gh.json").write_text(json.dumps(demo_data.github(now, midnight)), encoding="utf-8")
    command = [sys.executable, "-S", str(_HERE / "fake_gh.py"), str(root / "gh.json"), str(root / "gh-unanswered.log")]
    for name, text in (("gh", f'#!/bin/sh\nexec {shlex.join(command)} "$@"\n'), ("claude", _FAKE_CLAUDE)):
        script = root / "bin" / name
        script.write_text(text, encoding="utf-8")
        script.chmod(0o755)


@contextmanager
def _stand_in_agents(env: dict[str, str]) -> Iterator[list[int]]:
    """One idle process per live run, marked as an agent, so the server adopts it and counts it as running."""
    marked = {**env, "SOVA_AGENT_RUN": "1"}
    command = [sys.executable, "-S", "-c", _STAND_IN_AGENT]
    agents = [subprocess.Popen(command, env=marked, stdin=subprocess.PIPE) for _ in demo_data.live_runs()]
    try:
        yield [agent.pid for agent in agents]
    finally:
        for agent in agents:
            agent.kill()
            agent.wait()


def _build_project(root: Path, env: dict[str, str], agent_pids: list[int]) -> Path:
    """A git repository with SOVA installed and the invented runs in its database."""
    project = root / demo_data.PROJECT_NAME
    for folder in (project, root / "bin", root / "home"):
        folder.mkdir()
    _write_fake_tools(root)
    (project / "README.md").write_text("# Bookshop\n\nAn invented project for SOVA's screenshots.\n", encoding="utf-8")
    git = ["git", "-c", "user.name=Demo", "-c", "user.email=demo@example.com", "-c", "commit.gpgsign=false"]
    steps = (
        ["git", "init", "-q", "-b", "main"],
        ["git", "remote", "add", "origin", f"https://github.com/{demo_data.REPO}.git"],
        [*git, "add", "README.md"],
        [*git, "commit", "-q", "-m", "chore: start the bookshop"],
        [sys.executable, "-m", "sova", "install", str(project)],
        [sys.executable, str(_HERE / "seed.py"), str(project), *map(str, agent_pids)],
    )
    for step in steps:
        done = subprocess.run(step, cwd=project, env=env, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            sys.exit(f"{shlex.join(step)} failed:\n{done.stdout[-2000:]}{done.stderr[-4000:]}")
    return project


@contextmanager
def _running(
    command: list[str], *, env: dict[str, str] | None, cwd: Path, log: Path
) -> Iterator[subprocess.Popen[bytes]]:
    """Run *command* in the background in a process group of its own, and end the whole group afterwards."""
    with log.open("w", encoding="utf-8") as output:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output, stderr=output, start_new_session=True)
        try:
            yield process
        finally:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                    process.wait(timeout=3)
                except (ProcessLookupError, PermissionError):
                    break
                except subprocess.TimeoutExpired:
                    continue


def _get_json(url: str) -> Any:
    with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 (loopback only)
        return json.load(response)


def _wait_for(url: str, process: subprocess.Popen[bytes], log: Path, seconds: float = 30) -> Any:
    """The JSON *url* answers with, once it does; an HTTP error or an ended *process* fails at once."""
    deadline = time.monotonic() + seconds
    problem = f"no answer in {seconds:.0f} s"
    while time.monotonic() < deadline:
        if process.poll() is not None:
            problem = f"the process ended with code {process.returncode}"
            break
        try:
            return _get_json(url)
        except urllib.error.HTTPError as error:
            problem = f"HTTP {error.code}"
            break
        except (OSError, ValueError):
            time.sleep(0.2)
    sys.exit(f"{url}: {problem}. Last output:\n{log.read_text(encoding='utf-8')[-3000:]}")


class _Page:
    """One Chrome tab driven over the DevTools protocol."""

    def __init__(self, socket_: Any) -> None:
        self._socket = socket_
        self._next_id = 0

    async def call(self, method: str, **params: Any) -> dict:
        self._next_id += 1
        await self._socket.send(json.dumps({"id": self._next_id, "method": method, "params": params}))
        while True:
            message = json.loads(await self._socket.recv())
            if message.get("id") == self._next_id:
                if "error" in message:
                    raise RuntimeError(f"{method}: {message['error']}")
                return message["result"]

    async def evaluate(self, expression: str) -> Any:
        return (await self.call("Runtime.evaluate", expression=expression, returnByValue=True))["result"].get("value")

    async def wait(self, expression: str, what: str, seconds: float = 20) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if await self.evaluate(expression):
                return
            await asyncio.sleep(0.25)
        text = await self.evaluate("document.body.innerText.slice(0, 1500)")
        sys.exit(f"{what} was not drawn within {seconds:.0f} s. The page says:\n{text}")


async def _take(page: _Page, shot: Shot, base: str, out: Path) -> None:
    await page.call(
        "Emulation.setDeviceMetricsOverride",
        width=shot.width, height=shot.height, deviceScaleFactor=2, mobile=shot.mobile,
    )  # fmt: skip
    await page.call("Emulation.setTouchEmulationEnabled", enabled=shot.mobile)
    navigation = await page.call("Page.navigate", url=f"{base}{shot.path}")
    if error := navigation.get("errorText"):
        sys.exit(f"{shot.name}: {base}{shot.path} did not load: {error}")
    await page.wait(f"document.readyState === 'complete' && ({shot.ready})", shot.name)
    await page.evaluate("document.fonts.ready.then(() => { window._fontsReady = true; })")
    await page.wait("window._fontsReady === true", f"{shot.name} fonts")
    await asyncio.sleep(2.5)  # late panels and the graph's opening animation
    for quality in (90, 80, 70, 60):
        image = await page.call("Page.captureScreenshot", format="webp", quality=quality)
        data = base64.b64decode(image["data"])
        if len(data) <= _MAX_BYTES:
            break
    else:
        sys.exit(f"{shot.name} is {len(data)} bytes even at the lowest quality, over the {_MAX_BYTES} byte limit.")
    target = out / f"{shot.name}.webp"
    target.write_bytes(data)
    print(f"{target}  {shot.width}x{shot.height}@2x  {len(data) / 1000:.0f} KB  quality {quality}")


async def _take_in_new_window(shot: Shot, base: str, devtools: str, out: Path) -> None:
    """Take *shot* in a window of its own: a background tab counts as hidden, and the dashboard pauses a hidden tab."""
    import websockets

    browser = _get_json(f"{devtools}/json/version")["webSocketDebuggerUrl"]
    async with websockets.connect(browser) as socket_:
        target = (await _Page(socket_).call("Target.createTarget", url="about:blank", newWindow=True))["targetId"]
    async with websockets.connect(f"{devtools.replace('http', 'ws')}/devtools/page/{target}", max_size=None) as socket_:
        page = _Page(socket_)
        await page.call("Page.enable")
        await page.call("Emulation.setFocusEmulationEnabled", enabled=True)
        dismissed = "localStorage.setItem('sova-notif-dismissed', '1')"
        await page.call("Page.addScriptToEvaluateOnNewDocument", source=f"try {{ {dismissed}; }} catch (e) {{}}")
        await page.call("Emulation.setEmulatedMedia", features=[{"name": "prefers-reduced-motion", "value": "reduce"}])
        await _take(page, shot, base, out)


async def _take_all(shots: list[Shot], base: str, devtools: str, out: Path) -> None:
    await asyncio.gather(*(_take_in_new_window(shot, base, devtools, out) for shot in shots))


def _capture(shots: list[Shot], base: str, root: Path, out: Path) -> None:
    port = _free_port()
    command = [
        _chrome(), "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={root / 'chrome'}",
        "--no-first-run", "--no-default-browser-check", "--hide-scrollbars", "--force-color-profile=srgb",
        "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
        f"--host-resolver-rules={_HOST_RULES}", "about:blank",
    ]  # fmt: skip
    with _running(command, env=None, cwd=root, log=root / "chrome.log") as chrome:
        devtools = f"http://127.0.0.1:{port}"
        _wait_for(f"{devtools}/json/version", chrome, root / "chrome.log")
        asyncio.run(_take_all(shots, base, devtools, out))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=_REPO_ROOT / "assets" / "screenshots", help="folder for the images")
    parser.add_argument("--only", choices=[shot.name for shot in SHOTS], action="append", help="take only this picture")
    parser.add_argument("--version", help="version the sidebar shows (default: what `make next-version` prints)")
    parser.add_argument("--serve", action="store_true", help="start the demo dashboard and wait instead of capturing")
    return parser.parse_args()


def _next_version() -> str:
    command = [sys.executable, str(_REPO_ROOT / "scripts" / "changelog.py"), "next-version"]
    done = subprocess.run(command, cwd=_REPO_ROOT, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        sys.exit(f"{shlex.join(command)} failed (--version skips this step):\n{done.stderr[-4000:]}")
    return done.stdout.strip()


def _report_unanswered(log: Path) -> None:
    if log.exists():
        calls = sorted(set(log.read_text(encoding="utf-8").splitlines()))
        print("GitHub calls the demo does not answer:", *calls, sep="\n  ")


def main() -> int:
    args = _parse_args()
    shots = [shot for shot in SHOTS if not args.only or shot.name in args.only]
    port = _free_port()
    with tempfile.TemporaryDirectory(prefix="sova-demo-", ignore_cleanup_errors=True) as folder:
        root = Path(folder).resolve()
        _write_version(root, args.version or _next_version())
        env = _demo_env(root)
        try:
            with _stand_in_agents(env) as agent_pids:
                project = _build_project(root, env, agent_pids)
                base = f"http://127.0.0.1:{port}/p/{demo_data.PROJECT_NAME}"
                # The hub, not --project: a single-project server's Work header does not count the agents it adopted.
                server = [sys.executable, "-m", "sova", "dashboard", "--port", str(port)]
                log = root / "server.log"
                with _running(server, env=env, cwd=project, log=log) as process:
                    _wait_for(f"{base}/api/work/board", process, log)
                    if args.serve:
                        input(f"The demo dashboard is at {base}/work (logs: {log}). Press Enter to stop it. ")
                    else:
                        args.out.mkdir(parents=True, exist_ok=True)
                        _capture(shots, base, root, args.out)
        finally:
            _report_unanswered(root / "gh-unanswered.log")
    return 0


if __name__ == "__main__":
    sys.exit(main())
