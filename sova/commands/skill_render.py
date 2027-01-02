"""Render SOVA's canonical sova/commands/data/commands/*.md into Codex-native SKILL.md packages.

Codex has no slash commands but discovers ``SKILL.md`` packages, so each canonical command becomes one. As in
``sova.commands.marketplace_export``, a reviewed substitution list rewrites Claude-specific idioms; here every command
ships, so a ``/foo`` cross-reference points at that other skill.
"""

from __future__ import annotations

import re
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Callable, Union

from sova.commands.catalog import CommandEntry, discover, get_canonical_dir, get_skills_dir, parse_frontmatter
from sova.commands.distribution import InstallResult, install_skills
from sova.commands.manifest import Manifest, drop_hashes, file_hash, read_manifest
from sova.commands.self_render import repo_root, self_config
from sova.commands.templates import build_variables, dedash_prose, split_fenced_lines, workflow_reference_re
from sova.config.models import ProjectConfig
from sova.utils.files import read_text_or_none
from sova.utils.logging import get_logger

# A plain string, or a callable for a replacement that depends on what matched (an article's capitalization).
_Replacement = Union[str, Callable[["re.Match[str]"], str]]

log = get_logger(component="commands.skill_render")

# Keeps a SOVA-managed entry from colliding with hand-authored content in the same ``skills/`` directory (this repo's
# ``.agents/skills/testing-patterns``).
SKILL_NAME_PREFIX = "sova-"


class SkillRenderError(ValueError):
    """A canonical command contains an idiom _CODEX_SUBSTITUTIONS doesn't cover."""


# Applied to every canonical command body. Reviewed by hand: a new Claude-specific idiom needs an entry here, and
# _assert_fully_rendered() rejects one that has none.
#
# SOVA template variables (`{{ check_cmd }}`) are deliberately not here: `render_command()` fills them at install time,
# so a Codex skill gets the project's real command and no generic placeholder inside a ```bash fence.
_CODEX_SUBSTITUTIONS: list[tuple[re.Pattern[str], _Replacement]] = [
    (re.compile(r"\$ARGUMENTS"), "the arguments provided when this skill is invoked"),
    # The provider-neutral form of $ARGUMENTS, consumed here so a Codex skill never receives Claude's literal token.
    (re.compile(r"\{\{\s*arguments\s*\}\}"), "the arguments provided when this skill is invoked"),
    # Claude slash commands with no Codex skill become neutral prose: _assert_fully_rendered() would reject the `/name`.
    (
        re.compile(r"a `/verify-local` command"),
        "a local verification procedure",
    ),
    (
        re.compile(r"the `/verify-local` procedure"),
        "that procedure",
    ),
    (
        re.compile(r"no `/verify-local` command exists"),
        "no such procedure exists",
    ),
    # Exact phrases, not a blanket word substitution: "Claude Code" must survive where a command legitimately discusses
    # it (agent-readiness.md).
    (
        re.compile(r'Use `subagent_type="general-purpose"` for all three\.'),
        "Run each as a parallel helper agent.",
    ),
    (
        re.compile(r"the entire Claude Code knowledge system"),
        "the entire project knowledge system",
    ),
]

_CODEX_FENCE_SUBSTITUTIONS: list[tuple[re.Pattern[str], _Replacement]] = [
    (re.compile(r"\$ARGUMENTS"), "<arguments>"),
    (re.compile(r"\{\{\s*arguments\s*\}\}"), "<arguments>"),
]


# Placeholders render_command() fills at install time, so _assert_fully_rendered() must not report them. Derived from
# build_variables(), so a new template variable cannot be forgotten.
#
# Lazy, and through model_construct(): ProjectConfig() validates SOVA_* overrides, so a malformed one would raise at
# import of this module, which sova.core.steps.develop imports.
@lru_cache(maxsize=1)
def _known_deferred_placeholders() -> frozenset[str]:
    # "arguments" is excluded: its value is Claude's literal $ARGUMENTS token. render_codex_skill() must consume that
    # placeholder itself, and one it missed should fail loudly here.
    return frozenset(build_variables(ProjectConfig.model_construct())) - {"arguments"}


_PLACEHOLDER_RE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

# Claude Code Agent-tool tokens with no other meaning in a canonical command ("Claude Code" itself has one, in
# agent-readiness.md). A survivor means a command uses one without a _CODEX_SUBSTITUTIONS entry.
_CLAUDE_ONLY_TOOL_TOKEN_RE = re.compile(r"\b(?:TodoWrite|subagent_type|Task tool)\b")

# A backticked slash reference that survived every pass. The lookbehind wants the backtick at a word boundary: in "the
# `MERGEABLE`/not-`BEHIND` case" the `/not-` is two code spans joined by a slash, not a command.
_RESIDUAL_SLASH_COMMAND_RE = re.compile(r"(?<![`\w])`/[a-z][a-z0-9-]*`")

# The same for a bare reference ("Run before /pr"). The lookarounds exclude path segments and longer names
# (`build/test/lint`, `/tmp/pr-commits.txt`), as _cross_reference_re() does. Every hyphen needs an alphanumeric after
# it: with its code spans stripped, "the `MERGEABLE`/not-`BEHIND` case" leaves a bare "/not-".
_RESIDUAL_BARE_SLASH_COMMAND_RE = re.compile(r"(?<![`\w/.\-])/[a-z][a-z0-9]*(?:-[a-z0-9]+)*(?![\w\-/])")

# Removed before the bare-reference check, so a path inside a longer code span (`gh api .../pulls/<N>/comments`) is not
# read as a command.
_INLINE_CODE_SPAN_RE = re.compile(r"`[^`\n]*`")


# A determiner plus at most one modifier word before a cross-reference ("a previous `/integrate-pr` run"), re-emitted
# verbatim so the result is not "a previous the `sova-x` skill".
#
# One modifier, not more: with a higher cap "that" would also match as a relative pronoun ("that happens via
# `/integrate-pr`"), and the needed "the" would be left out.
_DETERMINER_RE_FRAGMENT = r"\b(?:[Tt]he|[Aa]n?|[Tt]his|[Tt]hat|[Ee]ach|[Ee]very|[Ii]ts|[Oo]ur|[Yy]our)\s+(?:[a-z]+\s+)?"


def _cross_reference_re(name: str) -> re.Pattern[str]:
    """Match a ``/name`` cross-reference, and nothing that merely contains that text.

    The lookbehind rejects a path segment (``build/test/lint``), the lookahead a longer command name: ``/review-pr`` is
    for its own pattern, never for ``/review``'s.
    """
    return re.compile(rf"(?<![\w/.\-])/{re.escape(name)}(?![\w\-])")


def _cross_reference_substitutions(skill_names: list[str]) -> list[tuple[re.Pattern[str], _Replacement]]:
    """Two regexes per canonical command name, rewriting a /foo cross-reference to its skill name.

    The backticked form goes first and consumes its backticks, or the bare pattern would nest the replacement's own. It
    carries a trailing argument hint along (``` `/develop <description>` ```), keeps a preceding determiner ("The
    `/develop` step", "a previous `/integrate-pr` run"), injects "the" only when there is none, and swallows a trailing
    " command".

    ``skill_names`` includes the command's own name: a self-reference names a slash command Codex does not have either.
    """
    substitutions: list[tuple[re.Pattern[str], _Replacement]] = []
    for name in skill_names:
        skill_label = f"{SKILL_NAME_PREFIX}{name}"
        escaped = re.escape(name)

        def repl(match: re.Match[str], skill_label: str = skill_label) -> str:
            article = match.group("article")
            arg = match.group("arg") or ""
            prefix = article if article else "the "
            return f"{prefix}`{skill_label}` skill{arg}"

        backticked = re.compile(
            rf"(?P<article>{_DETERMINER_RE_FRAGMENT})?`/{escaped}(?![\w\-])(?P<arg>[^`\n]*)`(?:\s+command\b)?"
        )
        substitutions.append((backticked, repl))
        substitutions.append((_cross_reference_re(name), f"the `{skill_label}` skill"))
    return substitutions


def _workflow_reference_substitutions(skill_names: list[str]) -> list[tuple[re.Pattern[str], _Replacement]]:
    """Rewrite the provider-neutral `name` workflow syntax to `sova-name` skill.

    Companion to ``_cross_reference_substitutions()`` above, which still
    handles the legacy ``/name`` syntax used by commands not yet converted to
    the neutral form (see ``sova.commands.templates.workflow_reference_re()``).
    """
    return [(workflow_reference_re(name), f"`{SKILL_NAME_PREFIX}{name}` skill") for name in skill_names]


_RESIDUAL_WORKFLOW_REFERENCE_RE = re.compile(r"`[a-z][a-z0-9-]*`\s+workflow\b")


def _apply_substitutions(
    body: str,
    prose_substitutions: list[tuple[re.Pattern[str], _Replacement]],
    fence_substitutions: list[tuple[re.Pattern[str], _Replacement]],
) -> str:
    """Rewrite each line with the substitution set matching its prose/code context."""
    lines: list[str] = []
    for fenced, line in split_fenced_lines(body):
        for pattern, replacement in fence_substitutions if fenced else prose_substitutions:
            line = pattern.sub(replacement, line)
        lines.append(line)
    return "\n".join(lines)


def _assert_fully_rendered(source: str, text: str, *, label: str = "body") -> None:
    """Fail loudly on any idiom the substitution lists above didn't cover, rather than shipping it verbatim.

    Also applied to the frontmatter description (``label`` only changes the message): Codex reads it to decide whether
    to activate the skill. ``source`` is the path of the file an author has to edit.
    """
    if "$ARGUMENTS" in text:
        raise SkillRenderError(f"{source}: unrendered $ARGUMENTS reached the Codex skill {label}")
    deferred = _known_deferred_placeholders()
    leftover = sorted({name for name in _PLACEHOLDER_RE.findall(text) if name not in deferred})
    if leftover:
        raise SkillRenderError(f"{source}: unrendered placeholder(s) {leftover} reached the Codex skill {label}")
    tool_tokens = sorted(set(_CLAUDE_ONLY_TOOL_TOKEN_RE.findall(text)))
    if tool_tokens:
        raise SkillRenderError(f"{source}: Claude-only tool token(s) {tool_tokens} reached the Codex skill {label}")
    # Cross-references are rewritten in prose only: a `/foo` inside a fence is a
    # shell command or path and is left verbatim by design, so checking the whole
    # body here would fire on text the renderer deliberately did not touch.
    prose = "\n".join(line for fenced, line in split_fenced_lines(text) if not fenced)
    prose_outside_code_spans = _INLINE_CODE_SPAN_RE.sub("", prose)
    residual = _RESIDUAL_SLASH_COMMAND_RE.findall(prose) + _RESIDUAL_BARE_SLASH_COMMAND_RE.findall(
        prose_outside_code_spans
    )
    if residual:
        raise SkillRenderError(f"{source}: unrendered command reference(s) {residual} reached the Codex skill {label}")
    residual_workflow = _RESIDUAL_WORKFLOW_REFERENCE_RE.findall(prose)
    if residual_workflow:
        raise SkillRenderError(
            f"{source}: unrendered workflow reference(s) {residual_workflow} reached the Codex skill {label}"
        )


_QUOTED_SCALAR_RE = re.compile(r'"(?:[^"\\]|\\.)*"')


def _unwrap_quoted(value: str) -> str:
    """Strip a pre-existing double-quoted YAML scalar wrapper, if present.

    ``_parse_yaml_simple`` leaves it on, and ``_yaml_escape`` would quote the value again. Only one well-formed quoted
    scalar counts: a description such as ``"review" mode for "pr"`` starts and ends with ``"`` but is not wrapped.
    """
    if len(value) >= 2 and value.startswith('"') and value.endswith('"') and _QUOTED_SCALAR_RE.fullmatch(value):
        return value[1:-1].replace('\\"', '"').replace("\\\\", "\\")
    return value


def _yaml_escape(value: str) -> str:
    """Make a frontmatter value safe as a double-quoted YAML scalar."""
    escaped = _unwrap_quoted(value).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rewrite_frontmatter_description(content: str, new_description: str) -> str:
    """Replace a single-line ``description:`` frontmatter value, leaving every other field untouched.

    Without it a standalone skill would ship the original description, with the rendered one only validated.
    """
    lines = content.split("\n")
    if not lines or lines[0].strip() != "---":
        return content
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            break
        if re.match(r"^description:\s*\S", lines[i]):
            lines[i] = f"description: {_yaml_escape(new_description)}"
            return "\n".join(lines)
    return content


def render_codex_skill(entry: CommandEntry, skill_names: list[str]) -> str:
    """Mechanically transform one canonical command into a Codex SKILL.md package body."""
    content = entry.path.read_text(encoding="utf-8")
    parsed = parse_frontmatter(content)
    if parsed is None:
        raise SkillRenderError(f"{entry.path} has no valid frontmatter")
    _fields, body = parsed

    cross_references = _cross_reference_substitutions(skill_names)
    prose_substitutions = _CODEX_SUBSTITUTIONS + cross_references + _workflow_reference_substitutions(skill_names)
    body = dedash_prose(_apply_substitutions(body, prose_substitutions, _CODEX_FENCE_SUBSTITUTIONS)).strip("\n")
    _assert_fully_rendered(str(entry.path), body, label="body")

    # Substituted and checked like the body: several descriptions name another command or hold a placeholder, and the
    # description is what Codex reads to decide whether to activate the skill.
    description = dedash_prose(_apply_substitutions(entry.description, prose_substitutions, []))
    _assert_fully_rendered(str(entry.path), description, label="description")

    frontmatter = "\n".join(
        [
            "---",
            f"name: {SKILL_NAME_PREFIX}{entry.name}",
            f"description: {_yaml_escape(description)}",
            "---",
        ]
    )
    return f"{frontmatter}\n\n{body}\n"


def _default_codex_filter(cmd: CommandEntry) -> bool:
    """Fallback restriction used only when a caller doesn't pass ``supports=``.

    Repeats ``RuntimeAdapter.supports_command()`` for "codex", because importing ``CodexAdapter`` here would close an
    import cycle. Anything that ships passes ``supports=`` explicitly; this serves a caller with no adapter.
    """
    return not cmd.runtimes or "codex" in cmd.runtimes


def render_codex_skills(
    canonical_dir: Path | None = None,
    *,
    supports: Callable[[CommandEntry], bool] | None = None,
) -> dict[str, str]:
    """Render every Codex-eligible canonical command into {name: SKILL.md content}.

    Keyed by the bare name (``develop``): ``materialize_combined_skill_sources()`` adds the ``sova-`` prefix. Pass an
    adapter's own ``supports_command`` as ``supports``; the default filter is for a caller with no adapter.
    """
    canonical = canonical_dir if canonical_dir is not None else get_canonical_dir()
    accept = supports if supports is not None else _default_codex_filter
    entries = [cmd for cmd in discover(canonical) if accept(cmd)]
    all_names = [cmd.name for cmd in entries]

    duplicates = sorted({name for name in all_names if all_names.count(name) > 1})
    if duplicates:
        raise SkillRenderError(f"duplicate canonical command name(s) {duplicates}: each must map to one Codex skill")

    rendered: dict[str, str] = {}
    for entry in entries:
        rendered[entry.name] = render_codex_skill(entry, all_names)

    return rendered


def _parse_frontmatter_name_line(line: str) -> str | None:
    """The declared value of a ``name: ...`` frontmatter line, or None if absent.

    A string scan, not a regex with a quote backreference: static analysis flags that one as prone to backtracking.
    """
    if not line.startswith("name:"):
        return None
    value = line[len("name:") :].strip()
    if len(value) >= 2 and value[0] in "'\"" and value[-1] == value[0]:
        value = value[1:-1]
    return value or None


def _check_skill_frontmatter_name(content: str, skill_dir_name: str) -> None:
    """Reject a standalone skill whose frontmatter ``name:`` disagrees with its directory name.

    It installs under the directory name, while a runtime may key skills by the declared one. A skill that declares no
    name is left unchecked: there is nothing to compare.
    """
    lines = content.split("\n")
    if not lines or lines[0].strip() != "---":
        return
    for line in lines[1:]:
        if line.strip() == "---":
            return
        declared_name = _parse_frontmatter_name_line(line.rstrip())
        if declared_name is None:
            continue
        if declared_name != skill_dir_name:
            raise SkillRenderError(
                f"skills/{skill_dir_name}/SKILL.md declares name {declared_name!r}, which does not match its "
                f"directory name {skill_dir_name!r}"
            )


# Meaningless outside Claude Code, so dropped for other targets: `allowed_tools` would imply a restriction Codex does
# not enforce.
_CLAUDE_ONLY_FRONTMATTER_KEYS = frozenset({"allowed_tools"})


def _strip_claude_only_frontmatter_keys(content: str) -> str:
    """Drop any ``_CLAUDE_ONLY_FRONTMATTER_KEYS`` line from a SKILL.md's frontmatter block."""
    lines = content.split("\n")
    if not lines or lines[0].strip() != "---":
        return content
    out = [lines[0]]
    i = 1
    while i < len(lines) and lines[i].strip() != "---":
        key_match = re.match(r"^([a-zA-Z_][\w-]*):", lines[i])
        if key_match is None or key_match.group(1) not in _CLAUDE_ONLY_FRONTMATTER_KEYS:
            out.append(lines[i])
        i += 1
    out.extend(lines[i:])
    return "\n".join(out)


def materialize_combined_skill_sources(
    standalone_skills_dir: Path,
    extra: dict[str, str],
    scratch_dir: Path,
    *,
    name_prefix: str = "",
    existing_target_dir: Path | None = None,
) -> None:
    """Combine hand-authored and mechanically-rendered skill sources into one directory tree.

    ``install_skills()``/``update_skills()`` read a single source directory, and one call writes one coherent manifest.

    ``name_prefix`` goes on each ``extra`` (command-derived) entry here, so the caller installs with no prefix of its
    own. A standalone skill keeps its bare name; one that already starts with the prefix is rejected, since that
    namespace is reserved for command-derived output.

    A standalone skill gets the same substitutions and checks as a command-derived one, since it can hold the same
    Claude-specific idioms; without frontmatter it stays plain prose. One with entries beside ``SKILL.md`` is rejected:
    only ``SKILL.md`` is read, so what it references would silently be missing.

    ``existing_target_dir`` is a skills directory shared with content SOVA does not own. A standalone skill whose name
    is taken there by unmanaged content is skipped, even under ``force``: two skills with overlapping triggers would
    compete, and the hand-authored one must win. ``_is_unmanaged_at()`` tells it apart from SOVA's own earlier install
    (docs/architecture/sova-agents.md).
    """
    combined: dict[str, str] = {f"{name_prefix}{name}": content for name, content in extra.items()}
    skill_names = list(extra)
    cross_references = _cross_reference_substitutions(skill_names)
    prose_substitutions = _CODEX_SUBSTITUTIONS + cross_references + _workflow_reference_substitutions(skill_names)
    existing_manifest = read_manifest(existing_target_dir) if existing_target_dir is not None else None

    if standalone_skills_dir.is_dir():
        for skill_dir in sorted(standalone_skills_dir.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_file = skill_dir / "SKILL.md"
            if not skill_file.is_file():
                continue
            if name_prefix and skill_dir.name.startswith(name_prefix):
                raise SkillRenderError(
                    f"skills/{skill_dir.name}/ uses the reserved {name_prefix!r} prefix, which is reserved for "
                    "command-derived skills"
                )
            other_entries = sorted(p.name for p in skill_dir.iterdir() if p.name != "SKILL.md")
            if other_entries:
                raise SkillRenderError(
                    f"skills/{skill_dir.name}/ has sibling entr(ies) {other_entries} that materialize_combined_"
                    "skill_sources() would silently drop; copy them explicitly or fold their content into SKILL.md"
                )
            if skill_dir.name in combined:
                raise SkillRenderError(
                    f"skill name collision: {skill_dir.name!r} is both a command-derived and a standalone skill"
                )
            content = skill_file.read_text(encoding="utf-8")
            parsed = parse_frontmatter(content)
            if parsed is not None:
                fields, body = parsed
                rendered_body = dedash_prose(
                    _apply_substitutions(body, prose_substitutions, _CODEX_FENCE_SUBSTITUTIONS)
                ).rstrip("\n")
                _assert_fully_rendered(str(skill_file), rendered_body, label="body")
                frontmatter_raw = content[: len(content) - len(body)]
                description = fields.get("description")
                if isinstance(description, str):
                    rendered_description = dedash_prose(_apply_substitutions(description, prose_substitutions, []))
                    _assert_fully_rendered(str(skill_file), rendered_description, label="description")
                    frontmatter_raw = _rewrite_frontmatter_description(frontmatter_raw, rendered_description)
                content = f"{frontmatter_raw}{rendered_body}\n"
            content = _strip_claude_only_frontmatter_keys(content)
            _check_skill_frontmatter_name(content, skill_dir.name)
            if existing_target_dir is not None and _is_unmanaged_at(
                existing_target_dir, skill_dir.name, content, existing_manifest
            ):
                continue
            combined[skill_dir.name] = content

    scratch_dir.mkdir(parents=True, exist_ok=True)
    for name, content in combined.items():
        dest_dir = scratch_dir / name
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "SKILL.md").write_text(content, encoding="utf-8")


def _is_unmanaged_at(existing_target_dir: Path, skill_name: str, candidate: str, manifest: Manifest | None) -> bool:
    """Whether *skill_name* already exists at *existing_target_dir* as content SOVA doesn't manage.

    *manifest* is ``None`` when its file is missing or unreadable, which is no evidence either way, so the content
    decides: equal to *candidate*, it is SOVA's own earlier output and may be adopted again. Answering True there would
    drop a managed skill for good, beyond the reach of ``--force``.
    """
    path = existing_target_dir / skill_name / "SKILL.md"
    if not path.is_file():
        return False
    if manifest is None:
        local = read_text_or_none(path)
        return local is None or file_hash(local) != file_hash(candidate)
    entry = manifest.commands.get(f"{skill_name}/SKILL.md")
    return entry is None or not entry.managed


def render_self_skills(root: Path | None = None, target_dir: Path | None = None) -> InstallResult:
    """Render this repo's own canonical commands + standalone skills into .agents/skills/.

    Run by ``make skills-render``; ``tests/test_skill_render_drift.py`` guards the checked-in result. The filter and the
    default directory come from ``CodexAdapter``, as in a real ``sova install`` (imported here, since it imports this
    module).
    """
    from sova.agents.codex import CodexAdapter

    # An explicit root is a synthetic repo layout (tests), not SOVA's own
    # packaged canonical commands/skills.
    base = root if root is not None else repo_root()
    commands_dir = root / "commands" if root is not None else get_canonical_dir()
    standalone_dir = root / "skills" if root is not None else get_skills_dir()
    adapter = CodexAdapter()
    # The checked-in directory, not `target`, which the drift test points at an empty one: the collision check must
    # still see the committed `testing-patterns/`, or a fresh render would disagree with the checked-in tree.
    real_target = adapter.skills_dir(base)
    target = target_dir if target_dir is not None else real_target
    if target is None:
        raise SkillRenderError("CodexAdapter.skills_dir() returned None; cannot render self skills")

    extra = render_codex_skills(commands_dir, supports=adapter.supports_command)
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        materialize_combined_skill_sources(
            standalone_dir, extra, scratch, name_prefix=SKILL_NAME_PREFIX, existing_target_dir=real_target
        )
        # No name_prefix here: materialize_combined_skill_sources() already baked
        # SKILL_NAME_PREFIX into each command-derived entry's directory name above,
        # and deliberately left every standalone skill's directory name bare.
        result = install_skills(scratch, target, self_config())
    drop_hashes(target)

    log.info("skills.self_rendered", target=str(target), installed=result.installed)
    return result


def main() -> None:
    """Entry point for ``make skills-render``."""
    from sova.agents.codex import CodexAdapter

    result = render_self_skills()
    target = CodexAdapter().skills_dir(repo_root())
    print(f"Rendered {result.installed} skills into {target}/")


if __name__ == "__main__":
    main()
