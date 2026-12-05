"""The Costs page marks estimated spend (issue #1394), run under node.

``setCostFigure()`` (the summary cards) and ``renderCost()`` (the cost tables) are cut out of the shipped
``pages/costs/costs.js`` and run against a fake element, so these tests check what the page shows: a figure with an
estimated share reads ``~$`` and names that share, and one without reads a plain ``$``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

_COSTS_JS = Path(__file__).parent.parent / "sova" / "dashboard" / "static" / "js" / "pages" / "costs" / "costs.js"

# Skipped without node on a developer machine; in CI (CI=true) a missing node fails these tests instead, so the
# estimate labelling is never silently unchecked there.
pytestmark = pytest.mark.skipif(
    shutil.which("node") is None and not os.environ.get("CI"),
    reason="node is a dev requirement for dashboard JS tests",
)

# argv: the two functions' source, then the cost and its estimated share. Prints what the card and the table show.
_RUNNER = r"""
const [source, cost, estimated] = process.argv.slice(2);
const el = {
  textContent: '',
  attrs: {},
  setAttribute(name, value) { this.attrs[name] = value; },
  removeAttribute(name) { delete this.attrs[name]; },
};
const document = { getElementById: () => el };
const { setCostFigure, renderCost } = new Function('document', source + '\nreturn { setCostFigure, renderCost };')(
  document,
);
el.attrs['data-tooltip'] = 'left over from an earlier load';
setCostFigure('cost-total', cost, estimated);
console.log(JSON.stringify({
  card: el.textContent,
  tooltip: el.attrs['data-tooltip'] ?? null,
  table: renderCost({ cost_usd: cost, estimated_cost_usd: estimated }),
}));
"""


def _function(source: str, name: str) -> str:
    match = re.search(rf"function {name}\([^)]*\) \{{.*?\n\}}\n", source, re.DOTALL)
    assert match, f"{name}() not found in pages/costs/costs.js"
    return match.group(0)


def _render(tmp_path: Path, cost: str, estimated: str) -> dict:
    source = _COSTS_JS.read_text(encoding="utf-8")
    functions = _function(source, "setCostFigure") + _function(source, "renderCost")
    script = tmp_path / "runner.mjs"
    script.write_text(_RUNNER, encoding="utf-8")
    done = subprocess.run(
        ["node", str(script), functions, cost, estimated], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_figure_with_an_estimated_share_is_marked_as_an_estimate(tmp_path: Path) -> None:
    shown = _render(tmp_path, "1.50", "0.25")

    assert shown["card"] == "~$1.50"
    assert shown["tooltip"] == "Includes $0.25 estimated from token counts"
    assert "~$1.50" in shown["table"]
    assert "Includes $0.25 estimated from token counts" in shown["table"]


def test_a_figure_without_an_estimated_share_is_plain(tmp_path: Path) -> None:
    shown = _render(tmp_path, "1.50", "0")

    assert shown["card"] == "$1.50"
    assert shown["tooltip"] is None
    assert shown["table"] == "$1.50"
