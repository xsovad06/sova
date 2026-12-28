"""Dependency graph engine: parse issue dependencies, build DAG, check readiness."""

from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from sova.adapters.base import AdapterError, NativeRelationships, Task, TaskAdapter, TaskFilters, TaskState
from sova.supervisor.github_quota import get_github_quota_tracker

# is_ready: used by callers importing it from here rather than from its
# canonical home in sova.supervisor.labels (kept for backward compatibility).
from sova.supervisor.labels import (  # noqa: F401
    is_epic,
    is_human_only,
    is_interactive_recommended,
    is_ready,
)
from sova.supervisor.suitability import (
    AGENT_ELIGIBLE_MODES,
    Suitability,
    SuitabilityMode,
    assess_suitability,
    issue_lane,
    lane_payload,
    unsatisfied_dependencies,
)
from sova.utils.log_dedup import warn_once
from sova.utils.logging import get_logger
from sova.utils.markdown import extract_section

log = get_logger(component="supervisor.dependency_graph")

_GRAPH_CACHE_TTL = 180.0  # 3 minutes
GRAPH_CACHE_TTL = _GRAPH_CACHE_TTL  # public alias: how long a consumer may see a stale graph
_graph_cache: dict[str, dict[str, tuple[float, DependencyGraph]]] = {}  # repo/project -> scope -> (monotonic_ts, graph)
# Bumped by every invalidation of a repo. A build captures it before its first await and caches only if
# it is unchanged, so a fetch that began before an invalidation (an agent spawn or epic close) cannot put
# its pre-invalidation snapshot back for the rest of the TTL.
_graph_cache_generation: dict[str, int] = {}
# How many of the most recent issues (open and closed) one build asks the tracker for.
_GRAPH_ISSUE_LIMIT = 500

_DEP_PATTERN = re.compile(r"#(\d+)")


# States that should be excluded from "ready to work on": either already
# being worked on, already completed, or explicitly rejected/blocked.
_EXCLUDED_FROM_READY: frozenset[TaskState] = frozenset(
    {TaskState.DONE, TaskState.IN_PROGRESS, TaskState.IN_REVIEW, TaskState.ON_QA, TaskState.HUMAN_ONLY}
)

# Actions a user or supervisor can take for each issue state, surfaced in the graph drawer.
_STATE_ACTIONS: dict[TaskState, list[dict]] = {
    TaskState.BACKLOG: [{"id": "triage", "label": "Triage", "role": "triage"}],
    TaskState.TRIAGED: [{"id": "researcher", "label": "Run Researcher", "role": "researcher"}],
    # Parked for a human or `sova harden`: the researcher accepts only TRIAGED, so offering it here would fail.
    TaskState.NEEDS_SPEC: [],
    TaskState.RESEARCHED: [{"id": "developer", "label": "Run Developer", "role": "developer"}],
    TaskState.IN_PROGRESS: [],
    TaskState.IN_REVIEW: [
        {"id": "integrate-pr", "label": "Integrate PR", "role": "integrate-pr"},
        {"id": "address-pr", "label": "Address PR", "role": "address-pr"},
    ],
    TaskState.ON_QA: [],
    TaskState.DONE: [],
    TaskState.HUMAN_ONLY: [],
}

# The slash command an interactive session runs in place of each agent role a drawer action would launch.
_INTERACTIVE_COMMANDS: dict[str, str] = {"researcher": "/research", "developer": "/develop-full"}

# The spec actions that start an agent: approving runs the developer, revising re-runs the researcher.
_SPEC_LAUNCH_ROLES: dict[str, str] = {"approve-spec": "developer", "revise-spec": "researcher"}

# Modes whose drawer offers no Run Researcher or Run Developer: a human or the epic's children own the work,
# and a `blocked` node (a dependency or an `agent:on-hold` label) must not start a researcher or developer from
# one click. Triage is kept on purpose: it only classifies a backlog ticket and never writes code.
_NO_LAUNCH_MODES: frozenset[SuitabilityMode] = frozenset(
    {SuitabilityMode.HUMAN, SuitabilityMode.EPIC, SuitabilityMode.BLOCKED}
)

_BODY_EXCERPT_LEN = 100


def _launch_role(action: dict) -> str | None:
    """The researcher or developer role an action starts (a role button or a spec action), else None."""
    role = _SPEC_LAUNCH_ROLES.get(action.get("id", ""), action.get("role"))
    return role if role in _INTERACTIVE_COMMANDS else None


def withholds_launch(mode: str | None, role: str | None) -> bool:
    """Whether an issue in suitability *mode* offers no first-start launch of *role*, on the graph or the board."""
    return role in _INTERACTIVE_COMMANDS and (mode in _NO_LAUNCH_MODES or mode == SuitabilityMode.INTERACTIVE)


def _actions_for_mode(actions: list[dict], mode: SuitabilityMode, issue_id: int) -> list[dict]:
    """Filter a node's drawer actions by its suitability mode, so the API is the one place that decides.

    `human`/`epic`/`blocked` drop every researcher and developer launch (triage stays, it only classifies).
    `interactive` swaps them for one
    `copy` action carrying a command to run in an interactive session, which starts no agent run.
    Other actions (triage, PR actions, the spec link) and the remaining modes are left as they are.
    """
    kept = [a for a in actions if not withholds_launch(mode, _launch_role(a))]
    launch_roles = [role for a in actions if (role := _launch_role(a)) is not None]
    if mode != SuitabilityMode.INTERACTIVE or not launch_roles:
        return kept
    command = f"{_INTERACTIVE_COMMANDS[launch_roles[0]]} {issue_id}"
    return [{"id": "copy-command", "label": "Copy command", "type": "copy", "command": command}, *kept]


def _add_dependency_reasons(payload: dict, issue_id: int, graph: DependencyGraph) -> None:
    """Append a dependency reason per open blocker the classifier left out of a held node's reasons."""
    listed = {r["value"] for r in payload["reasons"] if r.get("source") == "dependency"}
    missing = [dep for dep in unsatisfied_dependencies(issue_id, graph) or [] if dep not in listed]
    payload["reasons"] = [*payload["reasons"], *({"source": "dependency", "value": dep} for dep in missing)]


def _get_spec_meta(issue_id: int, project_dir: Path | None = None) -> dict | None:
    """Return spec metadata for an issue, or None if no spec file exists.

    Reads status, complexity, and open-question count from the spec file at
    ``.claude/specs/{issue_id}-*.md`` through ``sova.core.spec_utils.read_spec()``.
    """
    if project_dir is None:
        return None

    from sova.core.spec_utils import read_spec

    spec = read_spec(str(issue_id), project_dir)
    if spec is None:
        return None
    return {
        "url": f"/spec/{issue_id}",
        "status": spec.get("status", "draft"),
        "complexity": spec.get("complexity", "unknown"),
        "open_questions": len(spec.get("open_questions", [])),
    }


@dataclass
class ValidationResult:
    """Result of DAG validation."""

    valid: bool
    cycle_members: list[int] = field(default_factory=list)
    missing_refs: list[int] = field(default_factory=list)


@dataclass
class ParallelGroup:
    """A group of tasks that can execute in parallel (same topological tier)."""

    tier: int
    task_ids: list[int] = field(default_factory=list)


class DependencyGraph:
    """DAG of issue dependencies with readiness checks and traversal.

    Built from issue bodies via the adapter layer, plus the tracker's native blocking relationships
    (*native_blockers*) where the tracker has them. Graphs share a cache per repository and issue listing
    scope. An agent spawn or epic close invalidates the repository. Milestone-filtered builds bypass the cache.

    *unverified* names the issues whose native relationships could not be read: their blockers are
    unknown, so `assess_suitability()` and `check_dependency_gate()` hold them as blocked.
    *external_blockers* maps an issue to its open native blockers in another repository (``owner/repo#N``):
    no node stands for them, yet they hold the issue the same way.
    """

    def __init__(
        self,
        tasks: list[Task],
        *,
        requested: Iterable[int] | None = None,
        native_blockers: Mapping[int, Iterable[int]] | None = None,
        unverified: Iterable[int] = (),
        external_blockers: Mapping[int, Iterable[str]] | None = None,
    ) -> None:
        self._tasks: dict[int, Task] = {int(t.id): t for t in tasks}
        # When this graph was fetched (time.monotonic()), so a holder of a cached graph can say how old it is.
        self.fetched_at: float = time.monotonic()
        # The issues the build was asked for, as opposed to the out-of-scope dependencies it also fetched
        # individually so blockers classify. None means every node was asked for.
        self._requested: frozenset[int] | None = None if requested is None else frozenset(requested)
        # adjacency: edges[A] = {B, C} means A depends on B and C
        self._deps: dict[int, set[int]] = defaultdict(set)
        # reverse: rdeps[B] = {A} means A depends on B
        self._rdeps: dict[int, set[int]] = defaultdict(set)

        self._unverified: frozenset[int] = frozenset(unverified)
        self._external: dict[int, tuple[str, ...]] = {
            int(issue): tuple(sorted(refs)) for issue, refs in (external_blockers or {}).items() if refs
        }

        for task in tasks:
            tid = int(task.id)
            deps = parse_dependencies(task.body, exclude_self=tid)
            deps |= {dep for dep in (native_blockers or {}).get(tid, ()) if dep != tid}
            self._deps[tid] = deps
            for dep in deps:
                self._rdeps[dep].add(tid)

    # Public API -----------------------------------------------------------

    @property
    def nodes(self) -> list[int]:
        """All issue IDs in the graph."""
        return sorted(self._tasks.keys())

    @property
    def requested_issues(self) -> list[int]:
        """The issues this graph was built for, ascending.

        Every node, except for a milestone-filtered build: there it is the issues the milestone
        fetch returned, not the dependencies outside it that were fetched one by one. The adapter
        decides what the milestone value matches (a number or a title, in any case), so callers
        read this instead of comparing a task's ``milestone`` against the value they passed.
        """
        if self._requested is None:
            return self.nodes
        return sorted(issue for issue in self._requested if issue in self._tasks)

    @property
    def edges(self) -> list[tuple[int, int]]:
        """All dependency edges as (dependent, dependency) tuples."""
        result: list[tuple[int, int]] = []
        for tid, deps in sorted(self._deps.items()):
            for dep in sorted(deps):
                result.append((tid, dep))
        return result

    def get_task(self, issue: int) -> Task | None:
        """Get task by ID, or None if not in the graph."""
        return self._tasks.get(issue)

    def has_task(self, issue: int) -> bool:
        """Check if an issue exists in the graph."""
        return issue in self._tasks

    def get_dependencies(self, issue: int) -> set[int]:
        """Direct dependencies of an issue."""
        return set(self._deps.get(issue, set()))

    def get_dependents(self, issue: int) -> set[int]:
        """Issues that directly depend on the given issue."""
        return set(self._rdeps.get(issue, set()))

    def relationships_unverified(self, issue: int) -> bool:
        """True when the issue's native tracker relationships could not be read, so its blockers are unknown."""
        return issue in self._unverified

    def external_blockers(self, issue: int) -> list[str]:
        """The issue's open native blockers in another repository, as sorted ``owner/repo#N`` references."""
        return list(self._external.get(issue, ()))

    def validate(self) -> ValidationResult:
        """Validate the DAG: detect cycles and missing references.

        Always performs both checks for completeness: callers get the full
        picture in one call.  Not short-circuited on missing_refs because
        cycle information is independently valuable.
        """
        all_ids = set(self._tasks.keys())

        # Find missing references (deps pointing outside the task set)
        missing: set[int] = set()
        for deps in self._deps.values():
            missing |= deps - all_ids

        # Cycle detection via Kahn's algorithm (only on known nodes)
        in_degree = self._build_in_degree(all_ids)
        cycle_members = sorted(all_ids - set(self._topo_sort(all_ids, in_degree)))

        return ValidationResult(
            valid=len(cycle_members) == 0 and len(missing) == 0,
            cycle_members=cycle_members,
            missing_refs=sorted(missing),
        )

    def get_ready_tasks(self, suitabilities: dict[int, Suitability] | None = None) -> list[int]:
        """Issues classified `autonomous` or `unclassified` by `assess_suitability`.

        Missing deps are treated as blocking (fail-closed).
        Issues already in progress, in review, on QA, done, or human-only are excluded
        by state; epics, human-only/interactive-recommended/on-hold labels, and open
        non-epic dependencies are excluded via the suitability classifier.

        *suitabilities*, when given, is a precomputed `{issue_id: Suitability}`
        map (`to_dict()` passes its own per-node classification through here
        rather than re-running `assess_suitability()` a second time per node).
        A missing entry for a given node falls back to computing it fresh, so
        a partial map is safe to pass: it is treated as "not precomputed" for
        the ids it omits rather than raising `KeyError`.
        """
        ready: list[int] = []
        for tid, task in sorted(self._tasks.items()):
            if task.state in _EXCLUDED_FROM_READY:
                continue
            suitability = (suitabilities or {}).get(tid) or assess_suitability(task, self)
            if suitability.mode in AGENT_ELIGIBLE_MODES:
                ready.append(tid)

        return ready

    def get_chain(self, issue: int) -> list[int]:
        """Transitive dependency chain for an issue (topological order).

        Returns all transitive dependencies ordered so that a dependency
        always appears before its dependents.  The issue itself is last.
        """
        visited = self._collect_transitive_deps(issue)
        sub_in_degree = self._build_in_degree(visited)
        return self._topo_sort(visited, sub_in_degree)

    def get_parallel_groups(self) -> list[ParallelGroup]:
        """Group tasks into tiers that can execute in parallel.

        Tier 0 has no dependencies, tier 1 depends only on tier 0, etc.
        """
        all_ids = set(self._tasks.keys())
        in_degree = self._build_in_degree(all_ids)

        remaining = set(all_ids)
        groups: list[ParallelGroup] = []
        tier = 0

        while remaining:
            tier_nodes = sorted(tid for tid in remaining if in_degree[tid] == 0)
            if not tier_nodes:
                break
            groups.append(ParallelGroup(tier=tier, task_ids=tier_nodes))
            remaining -= set(tier_nodes)
            for nid in tier_nodes:
                for dependent in self._rdeps.get(nid, set()):
                    if dependent in remaining:
                        in_degree[dependent] -= 1
            tier += 1

        return groups

    # Internal helpers ------------------------------------------------------

    def _build_in_degree(self, node_ids: set[int]) -> dict[int, int]:
        """Build in-degree map for a subset of nodes."""
        in_degree = dict.fromkeys(node_ids, 0)
        for tid in node_ids:
            for dep in self._deps.get(tid, set()):
                if dep in node_ids:
                    in_degree[tid] += 1
        return in_degree

    def _topo_sort(self, node_ids: set[int], in_degree: dict[int, int]) -> list[int]:
        """Kahn's algorithm topological sort over a node subset."""
        queue: deque[int] = deque(sorted(nid for nid, deg in in_degree.items() if deg == 0))
        result: list[int] = []
        while queue:
            nid = queue.popleft()
            result.append(nid)
            for dependent in self._rdeps.get(nid, set()):
                if dependent in node_ids:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        queue.append(dependent)
        return result

    def _collect_transitive_deps(self, issue: int) -> set[int]:
        """BFS to collect all transitive dependencies including the issue itself."""
        visited: set[int] = set()
        to_visit: deque[int] = deque([issue])
        while to_visit:
            nid = to_visit.popleft()
            if nid in visited:
                continue
            visited.add(nid)
            for dep in self._deps.get(nid, set()):
                if dep in self._tasks:
                    to_visit.append(dep)
        return visited

    def to_dict(
        self,
        *,
        pr_map: dict[int, dict] | None = None,
        pr_state_actions: dict[str, list[dict]] | None = None,
        agent_map: dict[int, dict] | None = None,
        handoff_map: dict[int, dict] | None = None,
        last_run_map: dict[int, dict] | None = None,
        project_dir: Path | None = None,
    ) -> dict:
        """Serialize the graph for API responses.

        *pr_map* maps issue IDs to PR info dicts (pr_number, pr_url, pr_state,
        pr_state_label, pr_state_color).  When provided, nodes are enriched with PR fields and
        IN_REVIEW nodes get PR-state-aware available_actions via *pr_state_actions*.

        *agent_map* maps issue IDs to running agent info (run_id, role, status, elapsed_seconds).
        *handoff_map* maps issue IDs to pending handoff info (next_action).
        *last_run_map* maps issue IDs to last terminal run info (run_id, status).
        *project_dir* is forwarded to ``_get_spec_meta`` so RESEARCHED nodes can
        be enriched with spec metadata and spec-aware action buttons.  When None,
        the spec service falls back to the contextvar-based project directory.

        Each node carries both ``is_human_only``/``is_interactive_recommended``
        (label-only, legacy) and ``suitability`` (the classifier verdict, where
        ``blocked`` outranks ``interactive`` but not ``human``). The two can
        disagree: an interactive-recommended issue with an open dependency has
        ``is_interactive_recommended=True`` but ``suitability.mode="blocked"``.

        ``suitability.mode``/``reasons``/``blocked_by`` reflect labels and
        dependency state alone: `assess_suitability()` never looks at
        ``task.state`` (state exclusion is this method's own
        ``_EXCLUDED_FROM_READY`` filter, applied separately in
        ``get_ready_tasks()``) or at the local ``task_assessments`` record
        (only `queue_maintenance` resolves that fallback; building this graph
        has no DB access), so a DONE or IN_PROGRESS node can still carry
        ``mode="autonomous"``. ``suitability.eligible`` folds in the one of
        those two gaps this module can answer on its own: it is
        ``mode in AGENT_ELIGIBLE_MODES and task.state not in
        _EXCLUDED_FROM_READY``, matching ``get_ready_tasks()``'s own combined
        filter. A consumer deciding whether an issue is schedulable should
        read ``suitability.eligible``, never the bare ``mode``.

        ``available_actions`` follow ``suitability.mode`` (see ``_actions_for_mode``): ``human``,
        ``epic`` and ``blocked`` drop every researcher and developer launch (the spec actions included; triage and
        PR actions stay), and ``interactive`` swaps them for a ``copy`` action carrying a command for an
        interactive session.

        A ``blocked`` node held by ``agent:on-hold`` that also waits on open dependencies gets a
        ``{source: "dependency", value: N}`` reason per open blocker appended to the serialized
        ``suitability.reasons`` (the classifier reports only the hold), so the drawer shows both.

        ``lane`` and ``lane_label`` come from ``issue_lane()``, which leaves dependencies out: a ``blocked`` node can
        have a lane, and both are ``None`` on a node without one.

        Recomputes validate(), get_ready_tasks(), and get_parallel_groups()
        on every call.  Avoid calling repeatedly on the same graph instance;
        cache the result if multiple reads are needed.
        """
        effective_pr_map = pr_map or {}
        effective_agent_map = agent_map or {}
        effective_handoff_map = handoff_map or {}
        effective_last_run_map = last_run_map or {}
        nodes = []
        suitabilities: dict[int, Suitability] = {}
        for tid, task in sorted(self._tasks.items()):
            body = task.body or ""
            # Skip section headers (#...) and list/dep items (-...) so the excerpt
            # shows the human-readable description, not dependency boilerplate.
            excerpt_lines = [
                ln.strip()
                for ln in body.splitlines()
                if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("-")
            ]
            excerpt = " ".join(excerpt_lines)[:_BODY_EXCERPT_LEN].strip()

            actions = list(_STATE_ACTIONS.get(task.state, []))
            pr_info = effective_pr_map.get(tid)

            # Override actions for IN_REVIEW nodes when PR state is known
            if pr_info and task.state == TaskState.IN_REVIEW and pr_state_actions:
                pr_state = pr_info.get("pr_state", "")
                if pr_state in pr_state_actions:
                    # Actions may carry an "{issue}" placeholder in "url" (e.g. the
                    # rebase endpoint), substituted with this node's issue id.
                    actions = [
                        {**a, "url": a["url"].format(issue=tid)} if "url" in a else dict(a)
                        for a in pr_state_actions[pr_state]
                    ]

            # Enrich RESEARCHED nodes with spec metadata and spec-aware actions
            spec_meta: dict | None = None
            if task.state == TaskState.RESEARCHED:
                try:
                    spec_meta = _get_spec_meta(tid, project_dir)
                except Exception:  # noqa: BLE001 (spec enrichment is optional; the node renders without it)
                    log.warning("dependency_graph.spec_meta_failed", issue=tid, exc_info=True)
                if spec_meta:
                    actions = [
                        {"id": "view-spec", "label": "View Spec", "type": "link", "url": f"/spec/{tid}"},
                        {
                            "id": "approve-spec",
                            "label": "Approve & Develop",
                            "type": "api",
                            "url": f"/spec/{tid}/approve",
                        },
                        {
                            "id": "revise-spec",
                            "label": "Revise Spec",
                            "type": "api",
                            "url": f"/spec/{tid}/revise",
                        },
                    ]

            task_is_human_only = is_human_only(task.labels)
            task_is_interactive = is_interactive_recommended(task.labels)
            suitability = assess_suitability(task, self)
            suitabilities[tid] = suitability
            actions = _actions_for_mode(actions, suitability.mode, tid)
            suitability_payload = asdict(suitability)
            if suitability.mode == SuitabilityMode.BLOCKED:
                _add_dependency_reasons(suitability_payload, tid, self)
            suitability_payload["eligible"] = (
                suitability.mode in AGENT_ELIGIBLE_MODES and task.state not in _EXCLUDED_FROM_READY
            )
            node: dict = {
                "id": tid,
                "title": task.title,
                "state": task.state.value,
                "milestone": task.milestone,
                "dependencies": sorted(self._deps.get(tid, set())),
                "body_excerpt": excerpt,
                "available_actions": actions,
                "priority": task.priority.value,
                "is_epic": is_epic(task.labels),
                "is_human_only": task_is_human_only,
                "is_interactive_recommended": task_is_interactive and not task_is_human_only,
                "suitability": suitability_payload,
                **lane_payload(issue_lane(task)),
            }
            if pr_info:
                node["pr_number"] = pr_info.get("pr_number")
                node["pr_url"] = pr_info.get("pr_url", "")
                node["pr_state"] = pr_info.get("pr_state", "")
                node["pr_state_label"] = pr_info.get("pr_state_label", "")
                node["pr_state_color"] = pr_info.get("pr_state_color", "")
            agent_info = effective_agent_map.get(tid)
            if agent_info:
                node["agent_running"] = True
                node["agent_run_id"] = agent_info["run_id"]
                node["agent_role"] = agent_info["role"]
                node["agent_status"] = agent_info["status"]
                node["agent_elapsed_seconds"] = agent_info.get("elapsed_seconds", 0)
            handoff_info = effective_handoff_map.get(tid)
            if handoff_info:
                node["handoff_pending"] = True
                node["handoff_action"] = handoff_info.get("next_action", "")
            last_run_info = effective_last_run_map.get(tid)
            if last_run_info:
                node["last_run_status"] = last_run_info["status"]
                node["last_run_id"] = last_run_info["run_id"]
            if spec_meta:
                node["spec_meta"] = spec_meta
            nodes.append(node)

        validation = self.validate()
        ready = self.get_ready_tasks(suitabilities)
        groups = self.get_parallel_groups()

        return {
            "nodes": nodes,
            "edges": [{"from": e[0], "to": e[1]} for e in self.edges if e[1] in self._tasks],
            "ready": ready,
            "parallel_groups": [{"tier": g.tier, "task_ids": g.task_ids} for g in groups],
            "validation": {
                "valid": validation.valid,
                "cycle_members": validation.cycle_members,
                "missing_refs": validation.missing_refs,
            },
        }


# Module-level helpers -----------------------------------------------------


def parse_dependencies(body: str, *, exclude_self: int | None = None) -> set[int]:
    """Extract issue references from the first ``## Dependencies`` section."""
    if not body:
        return set()

    # Case-insensitive heading search: find the actual heading text, then extract
    heading_match = re.search(r"^## (dependencies)\s*$", body, re.MULTILINE | re.IGNORECASE)
    section = extract_section(body, heading_match.group(1)) if heading_match else ""
    if not section:
        return set()

    # Warn if there are multiple ## Dependencies sections
    dep_heading_count = len(re.findall(r"^## dependencies\s*$", body, re.MULTILINE | re.IGNORECASE))
    if dep_heading_count > 1:
        dedup_key = str(exclude_self) if exclude_self is not None else str(hash(body))
        warn_once(
            log,
            "dependency_graph.multiple_dependencies_sections",
            dedup_key,
            issue=exclude_self,
        )

    deps: set[int] = set()
    for ref in _DEP_PATTERN.findall(section):
        dep_id = int(ref)
        if exclude_self is not None and dep_id == exclude_self:
            continue
        deps.add(dep_id)

    return deps


def invalidate_graph_cache(repo: str = "") -> None:
    """Force the next ``build_dependency_graph`` call to rebuild from the API.

    A build already in flight is not cached either: it fetched before this call, so what it
    holds predates whatever triggered the invalidation.
    """
    keys = [repo] if repo else list(set(_graph_cache) | set(_graph_cache_generation))
    for key in keys:
        _graph_cache.pop(key, None)
        _graph_cache_generation[key] = _graph_cache_generation.get(key, 0) + 1


async def _with_every_open_issue(adapter: TaskAdapter, window: list[Task], milestone: str) -> list[Task]:
    """*window* plus every open issue it left out.

    The window is cut by recency and by whatever cap the adapter applies (Jira's unpaginated
    listing returns at most 50 whatever limit is asked for), so a short window is no proof it is
    complete: an older open issue would otherwise be no node at all, could not be ranked, and
    would have its work item classified as if the graph were broken. The open issues are
    therefore always listed on their own, without that cap, and merged in. The failure of that
    second fetch propagates. An empty open listing that contradicts an open issue in the window
    also fails the build, so the cache cannot record that there are no open issues.
    """
    open_tasks = await adapter.list_tasks(TaskFilters(milestone=milestone, state="open", paginate=True))
    if not open_tasks and any(t.state != TaskState.DONE for t in window):
        raise AdapterError("the open issue listing came back empty although the issue window holds open issues")
    seen = {int(t.id) for t in window}
    older_open = [t for t in open_tasks if int(t.id) not in seen]
    log.info(
        "build_dependency_graph.open_issues_merged",
        window=len(window),
        limit=_GRAPH_ISSUE_LIMIT,
        open_issues=len(open_tasks),
        added_older_open=len(older_open),
    )
    return [*window, *older_open]


async def _read_native_relationships(adapter: TaskAdapter, issue_ids: list[int]) -> NativeRelationships | None:
    """The tracker's native blockers of *issue_ids*, or None when the tracker reads none.

    The read is withheld while the GitHub API cooldown is active, and a raised error is no answer: either
    way the issues it covers come back unverified. Every requested issue the adapter neither answered nor
    marked is unverified too, so only an explicit empty answer reads as "no native blockers".
    """
    # An adapter without the method (a duck-typed one) has nothing to read, like the TaskAdapter default.
    read = getattr(adapter, "get_native_relationships", None)
    if not issue_ids or read is None:
        return None
    identity = getattr(adapter, "github_user", "")
    try:
        native = await read(issue_ids, should_skip=lambda: get_github_quota_tracker(identity).should_skip())
    except Exception:  # noqa: BLE001 (an optional read whose issues stay unverified while the graph builds)
        log.warning("build_dependency_graph.native_relationships_failed", issues=len(issue_ids), exc_info=True)
        return NativeRelationships(unverified=frozenset(issue_ids))
    # None is the adapter's "not supported"; anything else that is not a result (a test double) is treated alike.
    if not isinstance(native, NativeRelationships):
        return None
    requested = set(issue_ids)
    unverified = (native.unverified & requested) | (requested - set(native.blockers))
    # An answer for an issue not asked about is dropped: each read speaks only for the issues it covers.
    blockers = {
        issue: deps for issue, deps in native.blockers.items() if issue in requested and issue not in unverified
    }
    external = {issue: refs for issue, refs in native.external.items() if issue in blockers and refs}
    log.info(
        "build_dependency_graph.native_relationships",
        issues=len(issue_ids),
        blocked=sum(1 for issue, deps in blockers.items() if deps or issue in external),
        cross_repo=len(external),
        unverified=len(unverified),
    )
    return NativeRelationships(blockers=blockers, unverified=frozenset(unverified), external=external)


def _merge_native(first: NativeRelationships | None, second: NativeRelationships | None) -> NativeRelationships | None:
    """Two native reads over disjoint issues as one; None only when neither tracker read answered."""
    if first is None or second is None:
        return first or second
    return NativeRelationships(
        blockers={**first.blockers, **second.blockers},
        unverified=first.unverified | second.unverified,
        external={**first.external, **second.external},
    )


async def build_dependency_graph(
    adapter: TaskAdapter,
    *,
    milestone: str = "",
) -> DependencyGraph:
    """Build a dependency graph from the adapter's task list.

    Fetches the most recent ``_GRAPH_ISSUE_LIMIT`` issues (open + closed), plus every open
    issue on its own listing (the window can be cut shorter than the limit by the adapter), so that:
    - open issues are always included, however old
    - closed issues within a milestone that still has open issues are included
      (shows completed sub-tasks of an in-progress feature)
    - milestones where every issue is closed are excluded (feature is done)

    When *milestone* is provided, only tasks in that milestone are fetched.
    Dependencies outside the filtered set are fetched individually, and the graph's
    ``requested_issues`` names only the ones the milestone fetch returned.

    The tracker's native blocking relationships (GitHub ``blocked_by`` and sub-issues) of the open
    issues are read once per build and added as edges; a blocker they name outside the fetched set is
    fetched individually like a body dependency. An issue whose relationships could not be read is
    marked unverified on the graph. Only the listed open issues are read: every open issue is listed
    unless *milestone* narrows the build, and a closed issue is never a candidate to hold.

    Results are cached per repository and issue listing scope for ``_GRAPH_CACHE_TTL`` seconds.
    Invalidating a repository or Jira project drops every scope. Milestone-filtered builds bypass the cache.
    """
    repo_key = getattr(adapter, "repo", "") or getattr(adapter, "project_key", "") or ""
    scope = getattr(adapter, "graph_cache_scope", "")
    cacheable = not milestone and bool(repo_key)
    # setdefault, not get: the key must exist before the awaits below so a concurrent
    # invalidate_graph_cache() can see and bump it.
    generation = _graph_cache_generation.setdefault(repo_key, 0) if cacheable else 0
    if cacheable:
        now = time.monotonic()
        cached = _graph_cache.get(repo_key, {}).get(scope)
        if cached is not None and (now - cached[0]) < _GRAPH_CACHE_TTL:
            log.debug("build_dependency_graph.cached", repo=repo_key, age_s=round(now - cached[0], 1))
            return cached[1]

    # The most recent _GRAPH_ISSUE_LIMIT issues, open and closed: the closed ones are context.
    # gh CLI handles pagination automatically when --limit > 100.
    filters = TaskFilters(milestone=milestone, state="all", limit=_GRAPH_ISSUE_LIMIT)
    tasks = await adapter.list_tasks(filters)
    tasks = await _with_every_open_issue(adapter, tasks, milestone)

    # Milestones that have at least one open (non-done) issue
    active_milestones: set[str] = {t.milestone for t in tasks if t.milestone and t.state != TaskState.DONE}

    # Parse dependencies from ALL tasks before filtering to identify tasks with dependencies
    tasks_with_deps: set[int] = set()
    for task in tasks:
        tid = int(task.id)
        deps = parse_dependencies(task.body, exclude_self=tid)
        if deps:
            tasks_with_deps.add(tid)

    # Keep open issues + closed issues within active milestones + closed issues with dependencies.
    # The third condition ensures DONE children of epics are preserved even without milestones:
    # if child #2 lists epic #1 in its Dependencies section, child #2 is in tasks_with_deps.
    tasks = [
        t
        for t in tasks
        if t.state != TaskState.DONE
        or (t.milestone and t.milestone in active_milestones)
        or int(t.id) in tasks_with_deps
    ]

    # What the milestone fetch returned, before dependencies outside it are added to classify blockers.
    requested = {int(t.id) for t in tasks} if milestone else None

    # Collect all referenced deps and fetch missing ones
    all_dep_ids: set[int] = set()
    task_map: dict[int, Task] = {}
    for task in tasks:
        tid = int(task.id)
        task_map[tid] = task
        deps = parse_dependencies(task.body, exclude_self=tid)
        all_dep_ids |= deps

    native = await _read_native_relationships(
        adapter, sorted(tid for tid, task in task_map.items() if task.state != TaskState.DONE)
    )
    native_ids: set[int] = set()
    for native_deps in (native.blockers if native else {}).values():
        native_ids |= native_deps
    all_dep_ids |= native_ids
    # The native read reports only open blockers, so one the listing had as DONE reopened in between:
    # fetch it again rather than let its stale DONE satisfy the dependency. This relies on the adapter
    # mapping only a closed issue to DONE (GitHub's does); the log makes a steady refetch visible.
    stale_done = {dep for dep in native_ids if dep in task_map and task_map[dep].state == TaskState.DONE}
    if stale_done:
        log.info("build_dependency_graph.native_refetch_done", issues=sorted(stale_done))
    for dep in stale_done:
        # Dropped first, so a failed refetch leaves a missing reference, which blocks, never a satisfied one.
        del task_map[dep]

    missing_ids = all_dep_ids - set(task_map.keys())
    if missing_ids:

        async def _fetch(mid: int) -> Task | None:
            try:
                return await adapter.get_task(str(mid))
            except Exception:  # noqa: BLE001 (best-effort: missing deps still surface via validate())
                log.debug("Could not fetch dependency #%d", mid, exc_info=True)
                return None

        results = await asyncio.gather(*[_fetch(mid) for mid in missing_ids])
        fetched = [dep_task for dep_task in results if dep_task is not None]
        for dep_task in fetched:
            task_map[int(dep_task.id)] = dep_task
        # An open node fetched here was outside the first read: read its native blockers too, so it is never
        # reported as having none. A blocker this second read names is not fetched again: it stays a missing
        # reference, which blocks.
        fetched_open = sorted(int(t.id) for t in fetched if t.state != TaskState.DONE)
        native = _merge_native(native, await _read_native_relationships(adapter, fetched_open))

    graph = DependencyGraph(
        list(task_map.values()),
        requested=requested,
        native_blockers=native.blockers if native else None,
        unverified=native.unverified if native else (),
        external_blockers=native.external if native else None,
    )
    # Still returned when an invalidation raced it: this caller asked before it, only the cache must not keep it.
    if cacheable and _graph_cache_generation.get(repo_key, 0) == generation:
        now = time.monotonic()
        scopes = {
            key: entry for key, entry in _graph_cache.get(repo_key, {}).items() if now - entry[0] < _GRAPH_CACHE_TTL
        }
        scopes[scope] = (now, graph)
        _graph_cache[repo_key] = scopes
    return graph
