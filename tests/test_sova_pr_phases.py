"""`sova pr` phase logic (issue #1337): the CI wait, mergeability, merge and base lookups against a fake GitHub.

The CI wait cases are the ones `tests/test_pr_ci_wait.py` and `tests/test_integrate_pr_ci_wait.py` ran against the
shell blocks this subcommand replaced: required names from the rulesets (every page), `--required` names joining
them only when the rulesets name a check (#1321, #1434), the no-CI and no-check exits, and fail-closed lookups.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import yaml

from sova.adapters.review_threads import DismissOutcome, ReviewFinding, ReviewSnapshot
from sova.config.models import IntegrationConfig
from sova.git import merge as merge_module
from sova.git import pr_phases, required_checks
from sova.git.pr import CheckConclusion, CheckStatus, CICheck, UnknownCommitError
from sova.git.pr_phases import VERDICTS, FullSuiteLabel, PhaseError, Verdict

REPO = "o/r"
REPO_ROOT = Path(__file__).resolve().parent.parent
SHA = "abc123"
SONAR = "SonarCloud Analysis"
FIVE = ["lint", "test", "build", "docs", SONAR]
POLLS = 10
INTERVAL = 30.0
_CONCLUSIONS = {
    "pass": CheckConclusion.SUCCESS,
    "skipping": CheckConclusion.SKIPPED,
    "cancel": CheckConclusion.CANCELLED,
    "fail": CheckConclusion.FAILURE,
    "timed_out": CheckConclusion.TIMED_OUT,
}
NO_REQUIRED = (False, "", "no required checks reported on the 'feat/x' branch\n")
NO_RULESETS_PLAN = (False, '{"message":"Upgrade to GitHub Pro or make this repository public"}', "HTTP 403\n")
GH_ERROR = (False, "", "HTTP 502: Bad Gateway\n")


def _issues(*issues: tuple[int, str]) -> tuple[bool, str, str]:
    """`gh issue list --json number,title` output."""
    return True, json.dumps([{"number": n, "title": title} for n, title in issues]), ""


def checks(*buckets: str, names: list[str] | None = None) -> list[CICheck]:
    names = names or (FIVE if len(buckets) <= len(FIVE) else [f"check-{i}" for i in range(len(buckets))])
    return [
        CICheck(
            name=name,
            status=CheckStatus.IN_PROGRESS if b == "pending" else CheckStatus.COMPLETED,
            conclusion=None if b == "pending" else _CONCLUSIONS[b],
            details_url=f"https://example.invalid/{name}",
        )
        for name, b in zip(names, buckets, strict=False)
    ]


def rules(*pages: list[str], strict: bool = False) -> tuple[bool, str, str]:
    """A paginated rulesets answer: one JSON array per page, back to back, as `gh api --paginate` prints it."""
    out = "".join(
        json.dumps(
            [
                {
                    "type": "required_status_checks",
                    "parameters": {
                        "strict_required_status_checks_policy": strict,
                        "required_status_checks": [{"context": n} for n in page],
                    },
                }
            ]
        )
        for page in pages
    )
    return True, out, ""


def required(*names: str) -> tuple[bool, str, str]:
    return True, json.dumps([{"name": n} for n in names]), ""


def _allowed(*methods: str) -> str:
    """`gh repo view`'s allowed-merge-method fields for a repository allowing *methods*."""
    fields = {"merge": "mergeCommitAllowed", "rebase": "rebaseMergeAllowed", "squash": "squashMergeAllowed"}
    return json.dumps({key: method in methods for method, key in fields.items()})


class FakeGitHub:
    """Serves each lookup its next scripted answer; the last answer repeats."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, **scenario: object) -> None:
        self.scenario = scenario
        self.calls: dict[str, int] = {"checks": 0, "required": 0, "runs": 0, "view": 0, "merge": 0}
        self.merge_args: list[str] = []
        self.gh_args: list[tuple[str, ...]] = []
        self.now = 0.0
        for module in (pr_phases, required_checks):
            monkeypatch.setattr(module, "run_gh", self._gh)
        monkeypatch.setattr(pr_phases, "get_ci_checks_for_sha", self._checks)
        monkeypatch.setattr(pr_phases, "sha_has_workflow_runs", self._runs)
        monkeypatch.setattr(pr_phases, "run", self._run)
        monkeypatch.setattr(merge_module, "run", self._repo_view)

    def _next(self, key: str, default: object) -> object:
        answers = self.scenario.get(key, [default])
        assert isinstance(answers, list)
        index = self.calls.get(key, 0)
        self.calls[key] = index + 1
        return answers[min(index, len(answers) - 1)]

    async def _gh(self, *args: str, env: object = None, cwd: object = None) -> tuple[bool, str, str]:
        self.gh_args.append(args)
        if args[0] == "api" and args[1].endswith("/labels"):
            return self._next("add_label", (True, "[]", ""))  # type: ignore[return-value]
        if args[0] == "api" and "/events" in args[1]:
            return self._next("events", (True, "[]", ""))  # type: ignore[return-value]
        if args[:2] == ("run", "list"):
            return self._next("run_list", (True, "[]", ""))  # type: ignore[return-value]
        if args[:2] == ("api", "graphql"):
            return self._next("workflows", _workflows())  # type: ignore[return-value]
        if args[0] == "api" and "/files" in args[1]:
            return self._next("files", _files("src/app.py"))  # type: ignore[return-value]
        if args[0] == "api" and "/protection/" in args[1]:
            return self._next("classic", (False, "", "gh: Branch not protected (HTTP 404)"))  # type: ignore[return-value]
        if args[0] == "api":
            return self._next("rules", (True, "[]", ""))  # type: ignore[return-value]
        if args[:2] == ("pr", "checks"):
            return self._next("required", NO_REQUIRED)  # type: ignore[return-value]
        if args[:2] == ("issue", "list"):
            return self._next("issues", (True, "[]", ""))  # type: ignore[return-value]
        if args[:2] == ("pr", "view"):
            default = {"headRefOid": SHA, "baseRefName": "main", "headRefName": "feat/x", "state": "OPEN"}
            return self._next("view", (True, json.dumps(default), ""))  # type: ignore[return-value]
        return self._next("repo", (True, "main\n", ""))  # type: ignore[return-value]

    async def _checks(self, sha: str, *, repo: str, github_user: str = "") -> list[CICheck] | None:
        answer = self._next("checks", [])
        if isinstance(answer, Exception):
            raise answer
        return answer  # type: ignore[return-value]

    async def _runs(self, sha: str, *, repo: str, github_user: str = "") -> bool | None:
        return self._next("runs", True)  # type: ignore[return-value]

    async def _repo_view(self, *args: str, **_kwargs: object) -> object:
        assert args[:3] == ("gh", "repo", "view"), args
        ok, out, err = self._next("allowed", (True, _allowed("squash"), ""))  # type: ignore[misc]
        return type("R", (), {"success": ok, "stdout": out, "stderr": err})()

    async def _run(self, *args: str, **_kwargs: object) -> object:
        self.merge_args = list(args)
        ok, out, err = self._next("merge", (True, "merged", ""))  # type: ignore[misc]
        return type("R", (), {"success": ok, "stdout": out, "stderr": err})()

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


async def wait(gh: FakeGitHub, lines: list[str] | None = None, full_suite: FullSuiteLabel | None = None) -> Verdict:
    out = lines if lines is not None else []
    extra = {} if full_suite is None else {"full_suite": full_suite}
    return await pr_phases.wait_ci(
        7,
        repo=REPO,
        env=None,
        emit=out.append,
        budget=POLLS * INTERVAL,
        interval=INTERVAL,
        clock=gh.clock,
        sleep=gh.sleep,
        **extra,
    )


def test_every_wait_ci_verdict_has_its_own_exit_code() -> None:
    codes = VERDICTS["wait-ci"]
    assert set(codes) == {"CI PASSED", "CI FAILED", "CI CANCELED", "CI PENDING", "NO CI TRIGGERED", "NO CHECKS"}
    assert len(set(codes.values())) == len(codes)
    assert codes["CI PASSED"] == 0
    assert pr_phases.ERROR_EXIT not in codes.values()


def test_one_call_returns_within_the_bash_tool_cap() -> None:
    assert pr_phases.WAIT_CI_BUDGET_SECONDS <= 540 < 600


async def test_a_slow_lookup_cannot_overrun_the_budget(monkeypatch) -> None:
    """A lookup that outlasts the whole budget ends the wait with a non-passing verdict that names the head."""
    gh = FakeGitHub(monkeypatch, rules=[rules(["lint"])], checks=[checks("pass")])

    async def slow_checks(sha: str, *, repo: str, github_user: str = "") -> list[CICheck] | None:
        await asyncio.sleep(5)
        return checks("pass")

    monkeypatch.setattr(pr_phases, "get_ci_checks_for_sha", slow_checks)
    verdict = await pr_phases.wait_ci(7, repo=REPO, env=None, emit=lambda _line: None, budget=0.05, interval=1)
    assert verdict.token == "CI PENDING"
    assert SHA in verdict.detail
    assert gh.calls["checks"] == 0


class TestRequiredNamesFromRulesets:
    @pytest.mark.parametrize(
        ("bad", "token"), [("fail", "CI FAILED"), ("cancel", "CI CANCELED"), ("timed_out", "CI FAILED")]
    )
    async def test_a_failure_or_cancel_wins_while_others_are_missing(self, monkeypatch, bad: str, token: str) -> None:
        gh = FakeGitHub(monkeypatch, rules=[rules(FIVE)], checks=[checks("pass", bad, "pass")])
        assert (await wait(gh)).token == token
        assert gh.calls["checks"] == 1

    async def test_only_non_required_checks_registered_is_never_a_pass(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, rules=[rules(["lint", "test"])], checks=[checks("pass", names=["CodeRabbit"])])
        assert await wait(gh) == Verdict(
            "CI PENDING", "0 of 0 required checks still pending; 2 required not registered: lint, test"
        )


class TestClassicProtectionJoinsRulesetNames:
    """A check `--required` reports but the rulesets do not list (classic protection) still decides."""

    async def test_an_unreadable_required_lookup_stops_without_a_pass(self, monkeypatch) -> None:
        gh = FakeGitHub(
            monkeypatch, rules=[rules(["lint"])], required=[GH_ERROR], checks=[checks("pass", names=["lint"])]
        )
        with pytest.raises(PhaseError, match="required checks of PR #7"):
            await wait(gh)


class TestNoRulesetNames:
    """Without ruleset names every check decides and `--required` is never consulted (#1434)."""

    @pytest.mark.parametrize(
        "answer",
        [GH_ERROR, (True, "not json", ""), (True, '{"message": "Not Found"}', "")],
        ids=["http", "non-json", "non-array"],
    )
    async def test_a_failed_or_unparseable_rules_lookup_stops_before_reading_checks(self, monkeypatch, answer) -> None:
        gh = FakeGitHub(monkeypatch, rules=[answer], checks=[checks("pass")])
        with pytest.raises(PhaseError, match="rulesets of main"):
            await wait(gh)
        assert gh.calls["checks"] == 0


class TestNoChecks:
    async def test_no_check_and_no_run_ends_early_as_no_ci_triggered(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, checks=[[]], runs=[False])
        assert await wait(gh) == Verdict("NO CI TRIGGERED", f"no check and no workflow run for head {SHA}")
        assert gh.calls["checks"] == pr_phases.NO_CI_POLLS

    async def test_zero_checks_with_required_names_still_ends_as_no_ci_triggered(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, rules=[rules(FIVE)], checks=[[]], runs=[False])
        assert (await wait(gh)).token == "NO CI TRIGGERED"

    async def test_a_run_without_checks_waits_out_the_call_as_no_checks(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, checks=[[]], runs=[True])
        assert (await wait(gh)).token == "NO CHECKS"
        assert gh.calls["checks"] == POLLS

    async def test_a_failed_run_lookup_restarts_the_grace(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, checks=[[]], runs=[False, False, False, None, False])
        lines: list[str] = []
        assert (await wait(gh, lines)).token == "NO CI TRIGGERED"
        assert "Unable to list the workflow runs for the PR head" in lines
        assert gh.calls["runs"] == 9

    @pytest.mark.parametrize("answer", [None, UnknownCommitError("gone")], ids=["unreadable", "unknown-commit"])
    async def test_an_unreadable_check_list_is_an_error_never_a_pass(self, monkeypatch, answer) -> None:
        gh = FakeGitHub(monkeypatch, checks=[answer])
        with pytest.raises(PhaseError):
            await wait(gh)


NO_NAMES: dict[str, object] = {"rules": [(True, "[]", "")], "required": [NO_REQUIRED]}
LABEL = "full-ci"
BEFORE, LABELED_AT, AFTER = "2026-12-24T10:00:00Z", "2026-12-24T11:00:00Z", "2026-12-24T11:00:05Z"


def _pr(*labels: str, sha: str = SHA) -> tuple[bool, str, str]:
    data = {"headRefOid": sha, "baseRefName": "main", "labels": [{"name": name} for name in labels]}
    return True, json.dumps(data), ""


def _events(*changes: tuple[str, str], removed: tuple[str, ...] = ()) -> tuple[bool, str, str]:
    """(label, time) changes in order; a time listed in *removed* took the label off."""
    rows = [
        {"event": "unlabeled" if at in removed else "labeled", "label": {"name": name}, "created_at": at}
        for name, at in changes
    ]
    return True, json.dumps([{"event": "assigned", "created_at": AFTER}, *rows]), ""


def _runs(*runs: tuple[int, str], going: dict[int, str] | None = None) -> tuple[bool, str, str]:
    """`gh run list` rows: (run id, created at). Runs whose ids share the last digit are of one workflow.

    *going* gives the status of each run that is not completed.
    """
    rows = [
        {
            "databaseId": i,
            "workflowDatabaseId": i % 10,
            "createdAt": at,
            "status": (going or {}).get(i, "completed"),
        }
        for i, at in runs
    ]
    return True, json.dumps(rows), ""


def run_check(name: str, bucket: str, run_id: int, *, started: str = "") -> CICheck:
    """A check of workflow run *run_id*, as the check-runs endpoint reports a job."""
    [check] = checks(bucket, names=[name])
    check.details_url = f"https://github.com/{REPO}/actions/runs/{run_id}/job/9{run_id}"
    check.started_at = started
    return check


SUITE = """
on:
  pull_request:
    types: [opened, synchronize, reopened, labeled]
    paths-ignore: ['*.md', 'docs/**', '!docs/runbooks.md']
"""


def _workflows(*texts: str, **named: str) -> tuple[bool, str, str]:
    """The base branch's workflow files: ci.yml (SUITE unless *texts* replaces it) and each *named* one."""
    files = {"ci": "\n".join(texts) or SUITE, **named}
    entries = [{"name": f"{name}.yml", "object": {"text": text}} for name, text in files.items()]
    return True, json.dumps({"data": {"repository": {"object": {"entries": entries}}}}), ""


def _files(*paths: str, renamed_from: str = "") -> tuple[bool, str, str]:
    """The PR's changed files, one page per path; *renamed_from* is the last one's old name."""
    rows = [{"filename": path} for path in paths]
    if renamed_from:
        rows[-1]["previous_filename"] = renamed_from
    return True, "".join(json.dumps([row]) for row in rows) or "[]", ""


def label_scenario(**overrides: object) -> dict[str, object]:
    """The label goes on during the wait; run 10 is the cheap run before it, run 20 the full run it starts."""
    return {
        "rules": [rules(["test"])],
        "required": [required("test")],
        "view": [_pr()],
        "events": [_events((LABEL, LABELED_AT))],
        "run_list": [_runs((10, BEFORE), (20, AFTER))],
        **overrides,
    }


class TestFullSuiteLabel:
    """`ci.full_suite_label` (issue #1703): only the run the label starts proves the head."""

    WANTED = FullSuiteLabel(LABEL, grace=120)

    @staticmethod
    def _added(gh: FakeGitHub) -> list[tuple[str, ...]]:
        return [args for args in gh.gh_args if args[0] == "api" and args[1].endswith("/labels")]

    @pytest.mark.parametrize("full_suite", [None, FullSuiteLabel("")], ids=["default", "empty"])
    async def test_without_the_setting_no_call_changes(self, monkeypatch, full_suite) -> None:
        gh = FakeGitHub(monkeypatch, rules=[rules(["test"])], checks=[checks("pass", names=["test"])])
        assert (await wait(gh, full_suite=full_suite)).token == "CI PASSED"
        assert [args[0] for args in gh.gh_args] == ["pr", "api", "pr", "pr"]
        assert any("rules/branches/main" in arg for arg in gh.gh_args[1])
        assert gh.gh_args[0][-1] == "headRefOid,baseRefName"

    async def test_a_missing_label_is_added_once_and_only_its_run_decides(self, monkeypatch) -> None:
        cheap = run_check("test", "pass", 10)
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(
                run_list=[_runs((10, BEFORE)), _runs((10, BEFORE), (20, AFTER))],
                checks=[
                    [cheap],
                    [cheap, run_check("test", "pending", 20)],
                    [cheap, run_check("test", "pass", 20)],
                ],
            ),
        )
        lines: list[str] = []
        verdict = await wait(gh, lines, self.WANTED)
        assert verdict.token == "CI PASSED"
        assert gh.calls["checks"] == 3
        [call] = self._added(gh)
        assert call == ("api", "repos/o/r/issues/7/labels", "--method", "POST", "-f", f"labels[]={LABEL}")
        assert [line for line in lines if LABEL in line and SHA in line and "added" in line] == [lines[0]]

    async def test_an_earlier_green_run_on_the_same_head_never_decides(self, monkeypatch) -> None:
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(run_list=[_runs((10, BEFORE))], checks=[[run_check("test", "pass", 10)]]),
        )
        lines: list[str] = []
        verdict = await wait(gh, lines, self.WANTED)
        assert verdict.token == "NO CI TRIGGERED"
        assert LABEL in verdict.detail
        # Phase 4 of /integrate-pr stops on NO CI TRIGGERED only after a `missing` line.
        assert any(line.startswith("missing\t") and LABEL in line for line in lines)
        assert gh.now == 120

    async def test_without_rulesets_a_rerun_workflow_may_rename_its_jobs(self, monkeypatch) -> None:
        cheap, full = run_check("test (selected)", "fail", 10), run_check("test", "pass", 20)
        gh = FakeGitHub(
            monkeypatch, **label_scenario(rules=[(True, "[]", "")], required=[NO_REQUIRED], checks=[[cheap, full]])
        )
        assert (await wait(gh, full_suite=self.WANTED)).token == "CI PASSED"

    async def test_a_started_run_without_checks_yet_is_not_a_pass(self, monkeypatch) -> None:
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(
                rules=[(True, "[]", "")],
                required=[NO_REQUIRED],
                checks=[checks("pass", names=["jenkins"])],
            ),
        )
        assert (await wait(gh, full_suite=self.WANTED)).token not in ("CI PASSED", "NO CI TRIGGERED")

    async def test_an_external_services_check_keeps_its_result(self, monkeypatch) -> None:
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(
                rules=[rules(["jenkins", "test"])],
                required=[required("jenkins", "test")],
                checks=[[*checks("pass", names=["jenkins"]), run_check("test", "pass", 20)]],
            ),
        )
        assert (await wait(gh, full_suite=self.WANTED)).token == "CI PASSED"

    @pytest.mark.parametrize("broken", ["add_label", "events", "run_list"])
    async def test_a_failed_label_event_or_run_lookup_is_an_error_never_a_pass(self, monkeypatch, broken: str) -> None:
        scenario = label_scenario(checks=[[run_check("test", "pass", 20)]])
        gh = FakeGitHub(monkeypatch, **{**scenario, broken: [GH_ERROR]})
        with pytest.raises(PhaseError, match="502"):
            await wait(gh, full_suite=self.WANTED)

    @staticmethod
    def _docs_only(**overrides: object) -> dict[str, object]:
        """A docs-only PR on a project whose rulesets require nothing: neither the push nor the label starts a run."""
        return label_scenario(
            **{
                "rules": [(True, "[]", "")],
                "required": [NO_REQUIRED],
                "run_list": [_runs()],
                "checks": [[]],
                "runs": [False],
                "files": [_files("README.md", "docs/guide/a.md")],
                **overrides,
            }
        )

    @pytest.mark.parametrize(
        ("overrides", "reason"),
        [
            ({"files": [_files("README.md", "src/app.py")]}, "src/app.py"),
            ({"files": [_files("docs/runbooks.md")]}, "docs/runbooks.md"),
            ({"files": [_files("docs/app.md", renamed_from="src/app.py")]}, "src/app.py"),
            ({"files": [_files()]}, "no changed file"),
            ({"run_list": [_runs((10, BEFORE))]}, "earlier run"),
            ({"events": [_events()]}, "when the label went on"),
            ({"workflows": [_workflows(lint="on: {pull_request: {types: [labeled]}}")]}, "lint.yml"),
            ({"workflows": [_workflows("on: {pull_request: {paths-ignore: ['**']}}")]}, "no workflow of the base"),
            ({"workflows": [_workflows("on: [")]}, "ci.yml"),
        ],
        ids=[
            "code-file",
            "re-included-file",
            "renamed-from-code",
            "no-file-listed",
            "a-run-before-the-label",
            "label-time-unknown",
            "unfiltered-workflow",
            "no-workflow-reacts-to-a-label",
            "unreadable-workflow",
        ],
    )
    async def test_a_pr_that_owes_its_suite_still_stops(self, monkeypatch, overrides, reason: str) -> None:
        gh = FakeGitHub(monkeypatch, **self._docs_only(**overrides))
        lines: list[str] = []
        verdict = await wait(gh, lines, self.WANTED)
        assert verdict.token == "NO CI TRIGGERED"
        assert reason in verdict.detail
        assert lines[-1].startswith("missing\t")

    @pytest.mark.parametrize(
        ("bucket", "token"), [("pass", "CI PASSED"), ("fail", "CI FAILED"), ("pending", "CI PENDING")]
    )
    async def test_another_services_check_decides_when_no_run_is_due(self, monkeypatch, bucket: str, token) -> None:
        gh = FakeGitHub(monkeypatch, **self._docs_only(checks=[checks(bucket, names=["jenkins"])]))
        lines: list[str] = []
        assert (await wait(gh, lines, self.WANTED)).token == token
        assert (gh.calls["files"], gh.calls["workflows"]) == (1, 1)
        assert len([line for line in lines if "path filters" in line]) == 1

    async def test_a_required_check_still_holds_a_pr_that_starts_no_workflow(self, monkeypatch) -> None:
        """GitHub would block that merge too: the `missing` line stops /integrate-pr before it tries."""
        gh = FakeGitHub(monkeypatch, **self._docs_only(rules=[rules(["test"])], required=[required("test")]))
        lines: list[str] = []
        assert (await wait(gh, lines, self.WANTED)).token == "NO CI TRIGGERED"
        assert "missing\ttest" in lines

    async def test_a_file_list_github_may_have_cut_is_an_error(self, monkeypatch) -> None:
        paths = [f"docs/{i}.md" for i in range(pr_phases._MAX_LISTED_FILES)]
        gh = FakeGitHub(monkeypatch, **self._docs_only(files=[_files(*paths)]))
        with pytest.raises(PhaseError, match="more files than GitHub lists"):
            await wait(gh, full_suite=self.WANTED)

    @pytest.mark.parametrize("broken", ["files", "workflows"])
    @pytest.mark.parametrize("answer", [GH_ERROR, (True, "not json", ""), (True, '{"data": null}', "")])
    async def test_an_unreadable_file_or_workflow_list_is_an_error(self, monkeypatch, broken: str, answer) -> None:
        gh = FakeGitHub(monkeypatch, **self._docs_only(**{broken: [answer]}))
        with pytest.raises(PhaseError):
            await wait(gh, full_suite=self.WANTED)

    @pytest.mark.parametrize("names", [["jenkins"], ["gate"], []], ids=["external-required", "gate-required", "none"])
    @pytest.mark.parametrize("status", ["queued", "completed"])
    async def test_a_started_run_without_a_check_holds_the_pass(
        self, monkeypatch, names: list[str], status: str
    ) -> None:
        """Queued behind a concurrency group, or ended before any job (awaiting approval): it proves nothing."""
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(
                rules=[rules(names)] if names else [(True, "[]", "")],
                required=[required(*names)] if names else [NO_REQUIRED],
                run_list=[_runs((10, BEFORE), (20, AFTER), (31, AFTER), going={20: status})],
                checks=[
                    [
                        *checks("pass", names=["jenkins"]),
                        run_check("test", "pass", 10),
                        run_check("gate", "pass", 31),
                    ]
                ],
            ),
        )
        verdict = await wait(gh, full_suite=self.WANTED)
        assert verdict.token == "CI PENDING"
        assert f"workflow run 20 ({status})" in verdict.detail

    @pytest.mark.parametrize(
        ("bucket", "token"), [("pending", "CI PENDING"), ("fail", "CI FAILED"), ("pass", "CI PASSED")]
    )
    async def test_a_suite_beside_a_rerun_required_workflow_still_decides(
        self, monkeypatch, bucket: str, token: str
    ) -> None:
        """Only lint is required and the label runs it again too: its pass must not stand in for the suite."""
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(
                rules=[rules(["lint"])],
                required=[required("lint")],
                run_list=[_runs((10, BEFORE), (20, AFTER), (31, AFTER))],
                checks=[[run_check("test", bucket, 20), run_check("lint", "pass", 31)]],
            ),
        )
        assert (await wait(gh, full_suite=self.WANTED)).token == token

    async def test_a_check_beside_a_required_one_in_its_workflow_does_not_decide(self, monkeypatch) -> None:
        gh = FakeGitHub(
            monkeypatch,
            **label_scenario(checks=[[run_check("test", "pass", 20), run_check("experimental", "fail", 20)]]),
        )
        assert (await wait(gh, full_suite=self.WANTED)).token == "CI PASSED"


class TestUnfinishedRunsWithoutRequiredNames:
    """Every check decides, so a green list is no pass while a run of the head can still start a job (issue #1868)."""

    LINT = run_check("lint", "pass", 20)

    @pytest.mark.parametrize(
        ("full_suite", "labels"),
        [(None, ()), (FullSuiteLabel(LABEL, request=False, grace=0), ()), (FullSuiteLabel(LABEL, grace=0), (LABEL,))],
        ids=["no-label", "push-checks", "labelled"],
    )
    @pytest.mark.parametrize(
        ("going", "named"),
        [
            ({20: "in_progress"}, "workflow run 20 (in_progress)"),
            ({11: "waiting"}, "workflow run 11 (waiting)"),
        ],
        ids=["its-own-run", "a-run-without-a-check"],
    )
    async def test_a_late_job_still_decides(
        self,
        monkeypatch: pytest.MonkeyPatch,
        full_suite: FullSuiteLabel | None,
        labels: tuple[str, ...],
        going: dict[int, str],
        named: str,
    ) -> None:
        runs = ((11, BEFORE), (20, AFTER))
        scenario = {**NO_NAMES, "view": [_pr(*labels)], "events": [_events((LABEL, LABELED_AT))]}
        gh = FakeGitHub(monkeypatch, **scenario, run_list=[_runs(*runs, going=going)], checks=[[self.LINT]])
        verdict = await wait(gh, full_suite=full_suite)
        assert verdict.token == "CI PENDING"
        assert named in verdict.detail

        late = [self.LINT, run_check("package", "fail", 20)]
        run_list = [_runs(*runs, going=going), _runs(*runs)]
        gh = FakeGitHub(monkeypatch, **scenario, run_list=run_list, checks=[[self.LINT], late])
        assert (await wait(gh, full_suite=full_suite)).token == "CI FAILED"
        assert gh.calls["checks"] == 2

    async def test_the_runs_are_read_before_the_checks(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A run that completes between the two reads has registered every job by the second, never by the first."""
        gh = FakeGitHub(monkeypatch, **NO_NAMES, run_list=[_runs((20, AFTER))])

        async def checks_after_the_runs(_sha: str, **_kwargs: object) -> list[CICheck]:
            assert gh.calls.get("run_list", 0) == 1
            return [self.LINT]

        monkeypatch.setattr(pr_phases, "get_ci_checks_for_sha", checks_after_the_runs)
        assert (await wait(gh)).token == "CI PASSED"

    @pytest.mark.parametrize(
        ("run_list", "bucket", "token"),
        [
            ([_runs((20, AFTER), going={20: "in_progress"})], "fail", "CI FAILED"),
            ([GH_ERROR], "fail", "CI FAILED"),
            ([GH_ERROR], "pending", "CI PENDING"),
            ([GH_ERROR, _runs((20, AFTER))], "pass", "CI PASSED"),
        ],
        ids=["failure-of-a-going-run", "failure-unreadable", "pending-unreadable", "readable-again"],
    )
    async def test_only_a_pass_waits_for_the_run_list(
        self, monkeypatch: pytest.MonkeyPatch, run_list: list[tuple[bool, str, str]], bucket: str, token: str
    ) -> None:
        gh = FakeGitHub(monkeypatch, **NO_NAMES, run_list=run_list, checks=[[run_check("lint", bucket, 20)]])
        assert (await wait(gh)).token == token
        assert gh.calls["checks"] == (POLLS if token == "CI PENDING" else len(run_list))

    async def test_a_404_means_no_actions_only_without_an_actions_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        not_found = [(False, "", "HTTP 404: Not Found")]
        external = FakeGitHub(monkeypatch, **NO_NAMES, run_list=not_found, checks=[checks("pass", names=["jenkins"])])
        assert (await wait(external)).token == "CI PASSED"

        check_run = run_check("sonar", "pass", 5)
        check_run.details_url = f"https://github.com/{REPO}/runs/5"
        linked = FakeGitHub(monkeypatch, **NO_NAMES, run_list=not_found, checks=[[check_run]])
        assert (await wait(linked)).token == "CI PASSED"

        actions = FakeGitHub(monkeypatch, **NO_NAMES, run_list=not_found, checks=[[run_check("lint", "pass", 20)]])
        with pytest.raises(pr_phases.PhaseError, match="HTTP 404"):
            await wait(actions)

    @pytest.mark.parametrize("answer", [GH_ERROR, (True, "[1]", "")], ids=["http", "malformed"])
    async def test_a_run_list_that_stays_unreadable_is_an_error_never_a_pass(
        self, monkeypatch: pytest.MonkeyPatch, answer: tuple[bool, str, str]
    ) -> None:
        gh = FakeGitHub(monkeypatch, **NO_NAMES, run_list=[answer], checks=[[self.LINT]])
        with pytest.raises(PhaseError, match=f"Unable to list the workflow runs of {SHA}"):
            await wait(gh)

    async def test_with_required_names_a_check_beside_them_and_its_run_decide_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gh = FakeGitHub(
            monkeypatch,
            rules=[rules(["lint"])],
            run_list=[_runs((20, AFTER), (31, AFTER), going={31: "in_progress"})],
            checks=[[self.LINT, run_check("nightly", "fail", 31)]],
        )
        assert (await wait(gh)).token == "CI PASSED"
        assert "run_list" not in gh.calls


class TestPushChecksOnly:
    """`sova pr wait-ci --push-checks` (`/pr`): judge what the push ran and leave the full suite to integration."""

    PUSH = FullSuiteLabel(LABEL, request=False, grace=60)

    def _github(self, monkeypatch, *polls: list[CICheck], **overrides: object) -> FakeGitHub:
        scenario = {"rules": [rules(["lint", "test"])], "required": [required("lint")], "view": [_pr()]}
        return FakeGitHub(monkeypatch, **{**scenario, "checks": list(polls), **overrides})

    async def test_a_check_that_registers_late_still_decides(self, monkeypatch) -> None:
        gh = self._github(monkeypatch, checks("pass", names=["lint"]), checks("pass", "fail", names=["lint", "test"]))
        assert (await wait(gh, full_suite=self.PUSH)).token == "CI FAILED"

    @pytest.mark.parametrize("bot", ["fail", "pending"])
    async def test_a_non_required_check_does_not_decide_while_the_required_one_registers(
        self, monkeypatch, bot: str
    ) -> None:
        review = checks(bot, names=["review-bot"])
        gh = self._github(monkeypatch, review, [*review, *checks("pass", names=["lint"])], rules=[rules(["lint"])])
        assert (await wait(gh, full_suite=self.PUSH)).token == "CI PASSED"
        assert gh.calls["checks"] == 2

    async def test_a_red_job_beside_a_required_one_in_its_run_fails_the_push(self, monkeypatch) -> None:
        """The job that stands in for the suite has a name of its own, which no ruleset requires (issue #1746)."""
        run = [run_check("lint", "pass", 10), run_check("test (selected)", "fail", 10)]
        assert (await wait(self._github(monkeypatch, run), full_suite=self.PUSH)).token == "CI FAILED"

    async def test_a_job_of_a_run_without_a_required_check_does_not_decide(self, monkeypatch) -> None:
        gh = self._github(monkeypatch, [run_check("lint", "pass", 10), run_check("nightly", "fail", 11)])
        assert (await wait(gh, full_suite=self.PUSH)).token == "CI PASSED"

    @pytest.mark.parametrize(("late", "token"), [("fail", "CI FAILED"), ("pass", "CI PASSED")])
    async def test_a_run_that_can_still_start_a_job_holds_the_pass(self, monkeypatch, late: str, token: str) -> None:
        """A job registers only once the jobs it needs are done, so no check of a going run need be pending."""
        lint, done = run_check("lint", "pass", 10), _runs((10, BEFORE))
        gh = self._github(
            monkeypatch,
            [lint],
            [lint],
            [lint, run_check("package", late, 10)],
            rules=[rules(["lint"])],
            run_list=[_runs((10, BEFORE), going={10: "in_progress"}), _runs((10, BEFORE), going={10: "queued"}), done],
        )
        assert (await wait(gh, full_suite=self.PUSH)).token == token
        assert gh.calls["checks"] == 3


def _view(**fields: object) -> tuple[bool, str, str]:
    return True, json.dumps({"state": "OPEN", "baseRefName": "main", **fields}), ""


class TestMergeability:
    async def check(self, gh: FakeGitHub) -> Verdict:
        return await pr_phases.mergeability(7, repo=REPO, env=None, sleep=gh.sleep)

    @pytest.mark.parametrize(
        ("view", "token"),
        [
            (_view(state="MERGED"), "MERGED"),
            (_view(state="CLOSED"), "CLOSED"),
            (_view(mergeable="CONFLICTING", mergeStateStatus="DIRTY"), "CONFLICTING"),
            (_view(mergeable="MERGEABLE", mergeStateStatus="CLEAN"), "MERGEABLE"),
        ],
    )
    async def test_states(self, monkeypatch, view, token: str) -> None:
        assert (await self.check(FakeGitHub(monkeypatch, view=[view]))).token == token

    async def test_unknown_is_re_queried_five_times_five_seconds_apart(self, monkeypatch) -> None:
        unknown = _view(mergeable="UNKNOWN")
        gh = FakeGitHub(monkeypatch, view=[unknown] * 5 + [_view(mergeable="MERGEABLE", mergeStateStatus="CLEAN")])
        assert (await self.check(gh)).token == "MERGEABLE"
        assert gh.now == 25

    async def test_unknown_after_five_retries_is_an_error_not_mergeable(self, monkeypatch) -> None:
        gh = FakeGitHub(monkeypatch, view=[_view(mergeable="UNKNOWN")])
        with pytest.raises(PhaseError, match="UNKNOWN"):
            await self.check(gh)
        assert gh.calls["view"] == 6

    @pytest.mark.parametrize(
        ("answer", "token"),
        [
            (rules(["lint"], strict=True), "UPDATE_REQUIRED"),
            (rules(["lint"]), "MERGEABLE"),
            (NO_RULESETS_PLAN, "MERGEABLE"),
        ],
        ids=["strict", "not-strict", "no-rulesets-plan"],
    )
    async def test_behind_needs_an_update_only_under_a_strict_policy(self, monkeypatch, answer, token: str) -> None:
        gh = FakeGitHub(monkeypatch, view=[_view(mergeable="MERGEABLE", mergeStateStatus="BEHIND")], rules=[answer])
        assert (await self.check(gh)).token == token

    @pytest.mark.parametrize(
        ("classic", "token"),
        [
            ((True, '{"strict": true, "contexts": []}', ""), "UPDATE_REQUIRED"),
            ((True, '{"strict": false}', ""), "MERGEABLE"),
            ((False, "", "gh: Required status checks not enabled (HTTP 404)"), "MERGEABLE"),
        ],
        ids=["classic-strict", "classic-not-strict", "classic-no-checks"],
    )
    async def test_classic_branch_protection_can_require_an_update(self, monkeypatch, classic, token: str) -> None:
        view = _view(mergeable="MERGEABLE", mergeStateStatus="BEHIND")
        gh = FakeGitHub(monkeypatch, view=[view], rules=[rules(["lint"])], classic=[classic])
        assert (await self.check(gh)).token == token

    async def test_an_unreadable_classic_protection_is_an_error(self, monkeypatch) -> None:
        view = _view(mergeable="MERGEABLE", mergeStateStatus="BEHIND")
        gh = FakeGitHub(monkeypatch, view=[view], rules=[rules(["lint"])], classic=[(False, "", "HTTP 500")])
        with pytest.raises(PhaseError):
            await self.check(gh)


class TestMerge:
    async def merge(
        self,
        gh: FakeGitHub,
        tmp_path: Path,
        *,
        method: str = "squash",
        queue: bool = False,
        subject: str = "",
        allow_red_main: bool = False,
        title_checked: bool = True,
    ) -> Verdict:
        cfg = IntegrationConfig(merge_method=method, delete_branch=True)
        return await pr_phases.merge(
            7,
            match_head=SHA,
            subject=subject,
            cfg=cfg,
            use_queue=queue,
            repo=REPO,
            env=None,
            queue_marker_dir=tmp_path,
            issue_number="42",
            allow_red_main=allow_red_main,
            title_checked=title_checked,
        )

    async def test_an_open_red_main_issue_holds_the_merge(self, monkeypatch, tmp_path: Path) -> None:
        """Merging more onto a broken main buries the break (#1679): the merge holds and says why."""
        gh = FakeGitHub(monkeypatch, issues=[_issues((12, "unrelated"), (99, pr_phases.RED_MAIN_ISSUE_TITLE))])
        verdict = await self.merge(gh, tmp_path)
        assert verdict.token == "MAIN_RED"
        assert "issue #99" in verdict.detail
        assert "--allow-red-main" in verdict.detail
        assert gh.merge_args == []

    async def test_the_override_merges_without_looking(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, issues=[_issues((99, pr_phases.RED_MAIN_ISSUE_TITLE))])
        assert (await self.merge(gh, tmp_path, allow_red_main=True)).token == "MERGED"
        assert gh.calls.get("issues", 0) == 0

    async def test_only_the_exact_alert_title_holds(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, issues=[_issues((99, pr_phases.RED_MAIN_ISSUE_TITLE + " (copy)"))])
        assert (await self.merge(gh, tmp_path)).token == "MERGED"

    @pytest.mark.parametrize("answer", [GH_ERROR, (True, "not json", ""), (True, "{}", "")], ids=["gh", "junk", "dict"])
    async def test_an_unreadable_issue_list_is_an_error_never_a_merge(
        self, monkeypatch, tmp_path: Path, answer: tuple[bool, str, str]
    ) -> None:
        gh = FakeGitHub(monkeypatch, issues=[answer])
        with pytest.raises(PhaseError, match="main is red"):
            await self.merge(gh, tmp_path)
        assert gh.merge_args == []

    def test_the_alert_title_and_label_match_ci(self) -> None:
        """The hold looks for the issue the main-red-alert job's script opens: the two must name it alike."""
        github = REPO_ROOT / ".github"
        job = yaml.safe_load((github / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]["main-red-alert"]
        script = (github / "scripts" / "main-red-alert.sh").read_text(encoding="utf-8")
        assert f'readonly ALERT_TITLE="{pr_phases.RED_MAIN_ISSUE_TITLE}"' in script
        assert f'readonly ALERT_LABEL="{pr_phases.RED_MAIN_ISSUE_LABEL}"' in script
        assert any("main-red-alert.sh report" in step.get("run", "") for step in job["steps"])
        create = script[script.index('gh issue create --title "$ALERT_TITLE"') :].split("return", 1)[0]
        assert '--label "$ALERT_LABEL"' in create
        assert "refs/heads/" + pr_phases.RED_MAIN_BRANCH in job["if"]

    @pytest.mark.parametrize(
        ("allowed", "subject", "flags"),
        [
            pytest.param(("squash",), "feat(x): y (#7)", ["--squash", "--subject", "feat(x): y (#7)"], id="squash"),
            pytest.param(("squash",), "", ["--squash", "--delete-branch"], id="squash-without-subject"),
            pytest.param(("rebase",), "feat(x): y (#7)", ["--rebase", "--delete-branch"], id="rebase-ignores-subject"),
            pytest.param(("merge",), "", ["--merge", "--delete-branch"], id="merge-commit"),
        ],
    )
    async def test_auto_passes_the_one_allowed_method(
        self, monkeypatch, tmp_path: Path, allowed: tuple[str, ...], subject: str, flags: list[str]
    ) -> None:
        """`gh pr merge` with no method flag prompts, which fails headless (#1709): auto always names one."""
        gh = FakeGitHub(monkeypatch, allowed=[(True, _allowed(*allowed), "")])
        assert (await self.merge(gh, tmp_path, method="auto", subject=subject)).token == "MERGED"
        assert gh.merge_args[6 : 6 + len(flags)] == flags
        assert ("--subject" in gh.merge_args) == ("--subject" in flags)

    async def test_a_squash_resolved_after_a_skipped_check_never_merges(self, monkeypatch, tmp_path: Path) -> None:
        """The caller skipped the title check on a failed lookup; a later lookup resolving to squash must not merge."""
        gh = FakeGitHub(monkeypatch, allowed=[(True, _allowed("squash"), "")])
        verdict = await self.merge(gh, tmp_path, method="auto", title_checked=False)
        assert verdict.token == "MERGE_FAILED"
        assert "title" in verdict.detail
        assert gh.merge_args == []

    async def test_a_rebase_resolved_after_a_skipped_title_check_merges(self, monkeypatch, tmp_path: Path) -> None:
        """A rebase lands no PR-title subject, so the skipped check costs it nothing."""
        gh = FakeGitHub(monkeypatch, allowed=[(True, _allowed("rebase"), "")])
        assert (await self.merge(gh, tmp_path, method="auto", title_checked=False)).token == "MERGED"

    @pytest.mark.parametrize("subject", ["", "feat(x): y (#7)"])
    async def test_auto_with_several_allowed_methods_never_merges(self, monkeypatch, tmp_path: Path, subject) -> None:
        gh = FakeGitHub(monkeypatch, allowed=[(True, _allowed("squash", "rebase"), "")])
        verdict = await self.merge(gh, tmp_path, method="auto", subject=subject)
        assert verdict.token == "MERGE_FAILED"
        assert "(rebase, squash)" in verdict.detail
        assert "integration.merge_method" in verdict.detail
        assert gh.merge_args == []

    @pytest.mark.parametrize(
        "answer", [GH_ERROR, (True, "not json", ""), (True, _allowed(), "")], ids=["gh", "junk", "none-allowed"]
    )
    async def test_auto_with_unreadable_allowed_methods_is_a_lookup_error(
        self, monkeypatch, tmp_path: Path, answer: tuple[bool, str, str]
    ) -> None:
        gh = FakeGitHub(monkeypatch, allowed=[answer])
        with pytest.raises(PhaseError, match="integration.merge_method"):
            await self.merge(gh, tmp_path, method="auto")
        assert gh.merge_args == []

    async def test_a_moved_head_is_never_merged(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, view=[_view(headRefOid="other")])
        assert (await self.merge(gh, tmp_path)).token == "HEAD_CHANGED"
        assert gh.merge_args == []

    @pytest.mark.parametrize(
        ("stderr", "token"),
        [
            ("GraphQL: the base branch policy prohibits the merge", "POLICY_BLOCKED"),
            ("GraphQL: Head branch was modified. Review and try the merge again.", "HEAD_CHANGED"),
            ("Pull request is not mergeable: the merge commit cannot be cleanly created", "MERGE_FAILED"),
        ],
    )
    async def test_refusals(self, monkeypatch, tmp_path: Path, stderr: str, token: str) -> None:
        gh = FakeGitHub(monkeypatch, merge=[(False, "", stderr)])
        verdict = await self.merge(gh, tmp_path)
        assert verdict == Verdict(token, stderr)

    async def test_a_refusal_on_a_later_stderr_line_is_still_classified(self, monkeypatch, tmp_path: Path) -> None:
        stderr = "X Pull request #7 is not mergeable.\nGraphQL: the base branch policy prohibits the merge"
        gh = FakeGitHub(monkeypatch, merge=[(False, "", stderr)])
        assert await self.merge(gh, tmp_path) == Verdict("POLICY_BLOCKED", "X Pull request #7 is not mergeable.")

    async def test_enqueue_writes_the_marker_and_binds_the_head(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch)
        assert (await self.merge(gh, tmp_path, queue=True)).token == "ENQUEUED"
        assert not {"--squash", "--delete-branch"} & set(gh.merge_args)
        assert gh.merge_args[gh.merge_args.index("--match-head-commit") + 1] == SHA
        marker = json.loads((tmp_path / "merge-queue-7.json").read_text(encoding="utf-8"))
        assert marker == {"pr_number": 7, "repo": REPO, "issue_number": "42", "branch_name": "feat/x"}

    async def test_an_unwritable_marker_still_reports_the_enqueue(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch)
        blocker = tmp_path / "agent-control"
        blocker.write_text("a file, so the marker directory cannot be created", encoding="utf-8")
        verdict = await self.merge(gh, blocker, queue=True)
        assert verdict.token == "ENQUEUED"
        assert "marker" in verdict.detail
        assert "do NOT run the merge again" in verdict.detail


class TestResolveBase:
    async def base(self, gh: FakeGitHub, tmp_path: Path) -> str:
        return await pr_phases.resolve_base(tmp_path, env=None)

    async def test_the_repository_default_only_without_a_pr(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(
            monkeypatch, view=[(False, "", 'no pull requests found for branch "x"')], repo=[(True, "trunk\n", "")]
        )
        assert await self.base(gh, tmp_path) == "trunk"

    async def test_any_other_failure_is_an_error_never_the_default(self, monkeypatch, tmp_path: Path) -> None:
        gh = FakeGitHub(monkeypatch, view=[GH_ERROR], repo=[(True, "trunk\n", "")])
        with pytest.raises(PhaseError, match="base branch"):
            await self.base(gh, tmp_path)


class TestHeadBoundRequiredNames:
    async def test_names_read_after_a_push_never_decide_the_old_head(self, monkeypatch) -> None:
        """`gh pr checks --required` reads the PR's current head: a head that moved mid-poll discards the poll."""
        moved = (True, json.dumps({"headRefOid": "def456", "baseRefName": "main"}), "")
        first = (True, json.dumps({"headRefOid": SHA, "baseRefName": "main"}), "")
        gh = FakeGitHub(
            monkeypatch, rules=[rules(["lint"])], view=[first, moved], checks=[checks("pass", names=["lint"])]
        )
        verdict = await wait(gh)
        assert verdict.token == "CI PENDING"
        assert "def456" in verdict.detail


class TestClassicProtectionResponse:
    @pytest.mark.parametrize("body", ["[]", "null", '{"contexts": []}', '{"strict": "yes"}'])
    async def test_a_response_that_is_not_a_protection_object_is_an_error(self, monkeypatch, body: str) -> None:
        gh = FakeGitHub(monkeypatch, classic=[(True, body, "")])
        with pytest.raises(PhaseError, match="branch protection"):
            await pr_phases.classic_strict_policy(REPO, "main", env=None)
        assert gh.calls["classic"] == 1

    async def test_a_strict_flag_is_read_as_given(self, monkeypatch) -> None:
        FakeGitHub(monkeypatch, classic=[(True, '{"strict": true}', "")])
        assert await pr_phases.classic_strict_policy(REPO, "main", env=None) is True
        FakeGitHub(monkeypatch, classic=[(True, '{"strict": false}', "")])
        assert await pr_phases.classic_strict_policy(REPO, "main", env=None) is False


DD = " " + "-" * 2  # the prose double dash, spelled out so the repo's scan does not flag this file


class TestProseView:
    def test_a_shorter_fence_inside_a_longer_one_stays_literal(self) -> None:
        text = f"````\n```\nliteral{DD} dash\n```\n````\nprose{DD} dash\n"
        assert [n for n, _ in pr_phases._double_dash_lines(text)] == [6]


def _review(
    rid: int, login: str, state: str, commit: str, *, bot: bool = True, at: str = "", assoc: str = "COLLABORATOR"
) -> dict:
    user = {"login": f"{login}[bot]" if bot else login, "type": "Bot" if bot else "User"}
    return {
        "id": rid,
        "user": user,
        "state": state,
        "commit_id": commit,
        "submitted_at": at or f"2026-12-0{rid}",
        "author_association": assoc,
    }


def _finding(review_id: int, author: str = "coderabbitai") -> ReviewFinding:
    return ReviewFinding(
        ref=f"thread:T{review_id}",
        kind="thread",
        author=author,
        author_is_bot=True,
        body="x",
        review_id=review_id,
    )


class TestChangeRequests:
    """`sova pr change-requests` (Phase 4): a stale bot change request is dismissed; anything else still blocks."""

    def setup(
        self,
        monkeypatch,
        reviews: list[dict],
        findings: list[ReviewFinding] | None = None,
        *,
        unreadable: str = "",
        **scenario: object,
    ) -> list[dict]:
        FakeGitHub(monkeypatch, **{"checks": [checks("pass", "pass")], **scenario})
        snapshot = ReviewSnapshot(findings=findings or [], threads={}, reviews=reviews, unreadable=unreadable)
        calls: list[dict] = []

        async def read(*_args: object, **_kwargs: object) -> ReviewSnapshot:
            return snapshot

        async def dismiss(repo: str, pr: int, **kwargs: object) -> DismissOutcome:
            calls.append(kwargs)
            ids = [r["id"] for r in kwargs["reviews"] if kwargs["authorized"](r["id"])]  # type: ignore[index,operator]
            return DismissOutcome(dismissed=ids)

        monkeypatch.setattr(pr_phases, "read_review_snapshot", read)
        monkeypatch.setattr(pr_phases, "dismiss_bot_reviews", dismiss)
        return calls

    async def check(self, head: str = SHA, **kwargs: object) -> Verdict:
        return await pr_phases.change_requests(7, head=head, repo=REPO, env=None, github_user="me", **kwargs)

    async def test_no_change_request_passes(self, monkeypatch) -> None:
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "COMMENTED", "old")])
        assert (await self.check()).token == "NO_CHANGE_REQUESTS"
        assert calls == []

    async def test_a_stale_bot_change_request_is_dismissed(self, monkeypatch) -> None:
        """PR #1658: CodeRabbit requested changes on an earlier commit, its thread was resolved, nothing re-reviewed."""
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")])
        verdict = await self.check()
        assert verdict.token == "STALE_DISMISSED"
        assert "coderabbitai[bot] review 1" in verdict.detail
        assert calls[0]["message"] == pr_phases.STALE_DISMISS_MESSAGE

    @pytest.mark.parametrize(
        ("review", "findings", "why"),
        [
            (_review(1, "alice", "CHANGES_REQUESTED", "old", bot=False), [], "person"),
            (_review(1, "coderabbitai", "CHANGES_REQUESTED", SHA), [], "current head"),
            (_review(1, "coderabbitai", "CHANGES_REQUESTED", "old"), [_finding(1)], "open finding"),
        ],
        ids=["person", "bot-on-head", "bot-with-open-finding"],
    )
    async def test_a_live_change_request_blocks_and_dismisses_nothing(self, monkeypatch, review, findings, why) -> None:
        stale = _review(2, "otherbot", "CHANGES_REQUESTED", "old")
        calls = self.setup(monkeypatch, [review, stale], findings)
        verdict = await self.check()
        assert verdict.token == "CHANGES_REQUESTED"
        assert why in verdict.detail
        assert calls == []

    async def test_an_open_finding_of_another_review_does_not_hold_this_one(self, monkeypatch) -> None:
        calls = self.setup(
            monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], [_finding(99, "otherbot")]
        )
        assert (await self.check()).token == "STALE_DISMISSED"
        assert len(calls) == 1

    async def test_an_open_finding_of_the_same_bot_in_a_later_review_holds_the_request(self, monkeypatch) -> None:
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], [_finding(99)])
        verdict = await self.check()
        assert verdict.token == "CHANGES_REQUESTED"
        assert "thread:T99" in verdict.detail
        assert calls == []

    async def test_a_request_from_a_person_without_write_access_does_not_block(self, monkeypatch) -> None:
        review = _review(1, "drive-by", "CHANGES_REQUESTED", "old", bot=False, assoc="NONE")
        calls = self.setup(monkeypatch, [review])
        assert (await self.check()).token == "NO_CHANGE_REQUESTS"
        assert calls == []

    async def test_a_push_during_the_reads_is_caught_before_the_dismissal(self, monkeypatch) -> None:
        moved = (True, json.dumps({"headRefOid": "moved"}), "")
        first = (True, json.dumps({"headRefOid": SHA}), "")
        calls = self.setup(
            monkeypatch,
            [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")],
            view=[first, moved],
        )
        verdict = await self.check()
        assert verdict.token == "HEAD_CHANGED"
        assert calls == []

    @pytest.mark.parametrize(
        "scenario",
        [
            {"checks": [checks("pass", "fail")]},
            {"checks": [checks("pass", "pending")]},
            {"checks": [[]], "runs": [True]},
            {"checks": [checks("pass", names=["lint"])], "rules": [rules(["lint", "test"])], "required": [required()]},
            {"checks": [checks("pass", "fail")], "run_list": [GH_ERROR]},
        ],
        ids=["failing", "pending", "runs-without-checks", "required-check-missing", "failing-with-unreadable-runs"],
    )
    async def test_a_head_without_passing_ci_dismisses_nothing(self, monkeypatch, scenario) -> None:
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], **scenario)
        assert (await self.check()).token == "CI_NOT_PASSED"
        assert calls == []

    @pytest.mark.parametrize(
        ("label", "created", "named"),
        [
            ("", AFTER, "workflow run 20 (queued)"),
            (LABEL, AFTER, "workflow run 20 (queued)"),
            (LABEL, BEFORE, "the head has an earlier run"),
        ],
        ids=["no-label", "labelled-docs-only", "labelled-docs-only-run-before-the-label"],
    )
    async def test_a_run_that_can_still_start_a_job_holds_the_dismissal(
        self, monkeypatch: pytest.MonkeyPatch, label: str, created: str, named: str
    ) -> None:
        """No check is required. Path filters excuse a labelled PR only from a run the head does not have."""
        scenario = TestFullSuiteLabel._docs_only(
            view=[_pr(LABEL)],
            checks=[[run_check("lint", "pass", 20)]],
            run_list=[_runs((20, created), going={20: "queued"})],
        )
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], **scenario)
        verdict = await self.check(full_suite_label=label)
        assert verdict.token == "CI_NOT_PASSED"
        assert named in verdict.detail
        assert calls == []

    async def test_an_unreadable_run_list_dismisses_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], run_list=[GH_ERROR])
        with pytest.raises(PhaseError, match="Unable to list the workflow runs"):
            await self.check()
        assert calls == []

    @pytest.mark.parametrize(
        ("overrides", "token"),
        [
            ({"view": [_pr()]}, "CI_NOT_PASSED"),
            ({"run_list": [_runs((10, BEFORE))]}, "CI_NOT_PASSED"),
            ({"checks": [[run_check("test", "pending", 20)]]}, "CI_NOT_PASSED"),
            ({}, "STALE_DISMISSED"),
        ],
        ids=["label-missing", "only-the-run-before-the-label", "full-run-pending", "full-run-green"],
    )
    async def test_only_the_labelled_suite_allows_a_dismissal(self, monkeypatch, overrides, token: str) -> None:
        green = [[run_check("test", "pass", 10), run_check("test", "pass", 20)]]
        scenario = label_scenario(**{"view": [_pr(LABEL)], "checks": green, **overrides})
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], **scenario)
        assert (await self.check(full_suite_label=LABEL)).token == token
        assert len(calls) == (token == "STALE_DISMISSED")

    @pytest.mark.parametrize(
        ("path", "token"), [("docs/a.md", "STALE_DISMISSED"), ("src/app.py", "CI_NOT_PASSED")], ids=["docs", "code"]
    )
    async def test_a_labelled_pr_without_a_run_may_dismiss_only_when_none_is_due(
        self, monkeypatch, path: str, token: str
    ) -> None:
        scenario = TestFullSuiteLabel._docs_only(view=[_pr(LABEL)], files=[_files(path)])
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")], **scenario)
        assert (await self.check(full_suite_label=LABEL)).token == token
        assert len(calls) == (token == "STALE_DISMISSED")

    async def test_a_later_comment_leaves_the_request_in_force(self, monkeypatch) -> None:
        reviews = [
            _review(1, "alice", "CHANGES_REQUESTED", "old", bot=False),
            _review(2, "alice", "COMMENTED", SHA, bot=False),
        ]
        self.setup(monkeypatch, reviews)
        assert (await self.check()).token == "CHANGES_REQUESTED"

    async def test_a_moved_head_is_never_judged(self, monkeypatch) -> None:
        calls = self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")])
        assert (await self.check(head="gated")).token == "HEAD_CHANGED"
        assert calls == []

    async def test_an_unreadable_snapshot_is_an_error(self, monkeypatch) -> None:
        self.setup(monkeypatch, [], unreadable="threads")
        with pytest.raises(PhaseError, match="threads"):
            await self.check()

    async def test_a_failed_dismissal_is_reported(self, monkeypatch) -> None:
        self.setup(monkeypatch, [_review(1, "coderabbitai", "CHANGES_REQUESTED", "old")])

        async def fail(*_args: object, **_kwargs: object) -> DismissOutcome:
            return DismissOutcome(failed=[1])

        monkeypatch.setattr(pr_phases, "dismiss_bot_reviews", fail)
        assert (await self.check()).token == "DISMISS_FAILED"
