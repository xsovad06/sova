"""A stand-in for the GitHub CLI that answers SOVA's reads from the demo data and refuses everything else.

``capture.py`` puts it first in the demo server's PATH as ``gh``, so the dashboard runs its normal code and still
cannot reach GitHub. Usage: ``fake_gh.py DATA.json UNANSWERED.log <gh arguments>``. A call it does not know fails
like a 404 and is written to the log, which ``capture.py`` prints.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_ALIAS_RE = re.compile(r"\b(i|pr)(\d+):\s*(?:issue|pullRequest)\(")
_FIELD_FLAGS = {"-f", "-F", "--raw-field", "--field", "--input"}
# Also matches the attached spellings gh accepts: --flag=value, -Xvalue and -X=value.
_ATTACHED_RE = re.compile(r"(--[\w-]+)=(.*)|(-[XfFqsHlSLR])=?(.+)", re.DOTALL)
_LIST_FLAGS = {
    "--state",
    "-s",
    "--head",
    "-H",
    "--label",
    "-l",
    "--search",
    "-S",
    "--json",
    "--limit",
    "-L",
    "--repo",
    "-R",
}


def _split_attached(args: list[str]) -> list[str]:
    """*args* with every flag and its attached value as two arguments."""
    matches = ((arg, _ATTACHED_RE.fullmatch(arg)) for arg in args)
    return [part for arg, m in matches for part in ([g for g in m.groups() if g is not None] if m else [arg])]


def _option(args: list[str], *names: str) -> str:
    return next((args[i + 1] for i, arg in enumerate(args[:-1]) if arg in names), "")


def _is_api_write(args: list[str]) -> bool:
    """Whether ``gh api`` would change something. Given a field and no method, gh sends a POST."""
    if "graphql" in args:
        # Only a query written out in the call can be seen to be a read, not one from a file or standard input.
        queries = [arg.removeprefix("query=").lstrip() for arg in args if arg.startswith("query=")]
        unseen = not queries or any(arg.startswith("--input") for arg in args)
        return unseen or any(query.startswith(("mutation", "@")) for query in queries)
    method = _option(args, "--method", "-X").upper()
    return method != "GET" if method else not _FIELD_FLAGS.isdisjoint(args)


def _pick(items: list[dict], args: list[str]) -> list[dict] | None:
    """The ``--json`` fields of *items*, or None for a ``--jq`` or a field the demo data cannot answer."""
    fields = [name for name in _option(args, "--json").split(",") if name]
    if "--jq" in args or "-q" in args or any(name not in item for item in items for name in fields):
        return None
    return [{name: item[name] for name in fields} for item in items]


def _search(items: list[dict], search: str) -> list[dict] | None:
    """The two ``--search`` forms SOVA's board sends, or None for any other."""
    if not search:
        return items
    if match := re.fullmatch(r"merged:>=(\S+)", search):
        return [item for item in items if item.get("mergedAt", "") >= match[1]]
    if match := re.fullmatch(r"(#\d+) in:body", search):
        return [item for item in items if re.search(rf"{match[1]}\b", item["body"])]
    return None


def _list(data: dict, args: list[str]) -> str | None:
    """``issue list`` and ``pr list`` with their filters; None for a filter the demo does not apply."""
    if any(arg.startswith("-") and arg not in _LIST_FLAGS | {"--jq", "-q"} for arg in args):
        return None
    state = (_option(args, "--state", "-s") or "open").upper()
    if args[0] == "issue":
        items = [issue for issue in data["issues"] if state in ("ALL", issue["state"])]
    else:
        pools = {"OPEN": ["open_prs"], "MERGED": ["merged_prs"], "CLOSED": ["merged_prs"]}
        items = [pr for pool in pools.get(state, ["open_prs", "merged_prs"]) for pr in data[pool]]
    if head := _option(args, "--head", "-H"):
        items = [item for item in items if item.get("headRefName") == head]
    if labels := _option(args, "--label", "-l"):
        wanted = set(labels.split(","))
        items = [item for item in items if wanted <= {label["name"] for label in item["labels"]}]
    found = _search(items, _option(args, "--search", "-S"))
    picked = None if found is None else _pick(found, args)
    return None if picked is None else json.dumps(picked)


def _graphql(data: dict, args: list[str]) -> dict | None:
    """The batched per-issue and per-PR reads, answered by alias; None for any other query."""
    query = next((arg for arg in args if arg.startswith("query=")), "")
    issues = {str(issue["number"]): issue for issue in data["issues"]}
    page = {"pageInfo": {"hasNextPage": False}, "nodes": []}
    repository: dict[str, dict | None] = {}
    aliases = _ALIAS_RE.findall(query)
    if not aliases:
        return None
    for kind, number in aliases:
        if kind == "pr":
            repository[f"pr{number}"] = data["review_data"].get(number)
        elif number in issues:
            labels = {"pageInfo": {"hasNextPage": False}, "nodes": issues[number]["labels"]}
            connections = {name: page for name in re.findall(r"(\w+)\(first: \d+\)", query) if name != "labels"}
            repository[f"i{number}"] = {**connections, "labels": labels, "authorAssociation": "OWNER"}
    return {"data": {"repository": repository}}


def _api(data: dict, args: list[str]) -> str | None:
    if "graphql" in args:
        answered = _graphql(data, args)
        return None if answered is None else json.dumps(answered)
    path = next((arg for arg in args[1:] if "/" in arg and not arg.startswith("-")), args[1] if len(args) > 1 else "")
    if path == "user":
        login = {"login": data["user"], "plan": {"name": "free"}}
        return data["user"] if _option(args, "--jq", "-q") == ".login" else json.dumps(login)
    if path == f"repos/{data['repo']}":
        answers = {".stargazers_count": str(data["stars"]), ".private": "false"}
        return answers.get(_option(args, "--jq", "-q"))
    if "/settings/billing/usage" in path:
        minutes = {"product": "Actions", "unitType": "Minutes", "quantity": 640, "repositoryName": "bookshop-data"}
        return json.dumps({"usageItems": [minutes]})
    if path.endswith("/bookshop-data"):
        return "true"
    if "--include" in args and re.match(rf"repos/{re.escape(data['repo'])}/(pulls|issues)\?", path):
        return 'HTTP/2.0 200 OK\nEtag: "demo"\n\n[]'
    return "[]" if re.search(r"/(reviews|comments|events|files|pulls)(\?|$)", path) else None


def answer(data: dict, args: list[str]) -> str | None:
    """What ``gh <args>`` prints, or None for a call the demo does not cover (every write among them)."""
    args = _split_attached(args)
    if args[:2] == ["auth", "token"]:
        return "demo-token"
    if args[:2] == ["auth", "status"]:
        return json.dumps({"hosts": {"github.com": [{"login": data["user"], "active": True, "state": "success"}]}})
    if args[:1] == ["--version"]:
        return "gh version 2.83.0"
    if args[:1] == ["api"]:
        return None if _is_api_write(args) else _api(data, args)
    if args[:2] in (["issue", "list"], ["pr", "list"]):
        return _list(data, args)
    if args[:2] in (["issue", "view"], ["pr", "view"]):
        pool = data["issues"] if args[0] == "issue" else data["open_prs"] + data["merged_prs"]
        picked = _pick([item for item in pool if str(item["number"]) == args[2]], args)
        return json.dumps(picked[0]) if picked else None
    if args[:2] == ["pr", "diff"] and "--name-only" in args:
        return f"shop/change_{args[2]}.py"
    if args[:2] == ["label", "list"]:
        names = sorted({label["name"] for issue in data["issues"] for label in issue["labels"]})
        return json.dumps([{"name": name} for name in names])
    return None


def main(argv: list[str]) -> int:
    data_file, log_file, *args = argv
    result = answer(json.loads(Path(data_file).read_text(encoding="utf-8")), args)
    if result is None:
        with Path(log_file).open("a", encoding="utf-8") as log:
            log.write(" ".join(args)[:300].replace("\n", " ") + "\n")
        print("gh: Not Found (HTTP 404)", file=sys.stderr)
        return 1
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
