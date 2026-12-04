"""SOVA's current recipe for a command, rendered for one project, for a run that must not read the project's copy.

``start_command()`` normally sends ``/<command>`` and Claude Code reads the
project's copy under ``.claude/commands/``. When that copy is missing or stale
(:mod:`sova.commands.staleness`), the run instead receives the recipe text
itself: the canonical template rendered with the target project's config,
exactly as a sync would install it. A recipe that tells the agent to follow
another recipe ("Follow the `/rearrange-commits` workflow") would send it back
to the files under ``.claude/commands/``, so every such recipe whose copy in the
run directory cannot be trusted is attached to the prompt as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sova.agents.claude_code import ClaudeCodeAdapter
from sova.commands.catalog import discover, get_canonical_dir, parse_frontmatter
from sova.commands.distribution import render_canonical_command
from sova.commands.staleness import SAFETY_CRITICAL_COMMANDS, find_unverified_copies
from sova.config.models import ProjectConfig
from sova.utils.logging import get_logger

log = get_logger(component="commands.recipes")

# The wording a recipe uses to make another recipe one of its steps. A plain
# mention ("then run `/pr`", "the remedy is `/address-pr`") names a next step
# for a person, not text the agent must read, and attaching those would put
# whole unrelated recipes into the prompt.
_FOLLOW_RE = re.compile(r"[Ff]ollow the `/([a-z0-9][a-z0-9-]*)`")


class RecipeUnavailable(Exception):
    """SOVA's current recipe for a command could not be rendered, so the run must not start."""


@dataclass(frozen=True)
class InlineRecipe:
    """A command's current recipe body plus the current bodies of the recipes it follows, in prompt order."""

    command: str
    body: str
    attached: tuple[tuple[str, str], ...] = ()

    @property
    def attached_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.attached)


def render_current_recipe(command: str, cfg: ProjectConfig) -> str:
    """The body of SOVA's current ``command`` recipe rendered with ``cfg``, frontmatter removed.

    Raises :class:`RecipeUnavailable` when the packaged template is missing,
    unreadable or has no frontmatter, never returning partial text.
    """
    try:
        rendered = render_canonical_command(get_canonical_dir(), f"{command}.md", cfg)
    except FileNotFoundError as exc:
        raise RecipeUnavailable(f"SOVA has no packaged recipe for /{command}.") from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise RecipeUnavailable(f"SOVA's packaged recipe for /{command} could not be read ({exc}).") from exc
    parsed = parse_frontmatter(rendered)
    if parsed is None:
        raise RecipeUnavailable(f"SOVA's packaged recipe for /{command} has no frontmatter.")
    return parsed[1].lstrip("\n")


def catalog_names() -> set[str]:
    """The packaged commands this runtime installs, the only names a recipe can be told to follow."""
    adapter = ClaudeCodeAdapter()
    return {cmd.name for cmd in discover(get_canonical_dir()) if adapter.supports_command(cmd)}


def followed_recipes(body: str, catalog: set[str]) -> list[str]:
    """The commands in ``catalog`` that ``body`` tells the agent to follow, in order of first mention."""
    found: list[str] = []
    for name in _FOLLOW_RE.findall(body):
        if name in catalog and name not in found:
            found.append(name)
    return found


def _check_referenced_recipes_load(body: str, catalog: set[str], cfg: ProjectConfig) -> None:
    """Refuse a recipe that follows a packaged command the catalog skipped because its template cannot be loaded.

    ``catalog_names()`` drops an unreadable or frontmatter-less template, so
    ``followed_recipes()`` would silently omit it and the run would follow the
    stale copy under ``.claude/commands/`` for that step. A template that is
    present but loads is a command this runtime does not install, which stays
    out of the prompt. A safety-critical reference is always rendered, so one whose
    template is missing is refused too. Raises :class:`RecipeUnavailable` for the unloadable one.
    """
    for name in _FOLLOW_RE.findall(body):
        packaged = name in SAFETY_CRITICAL_COMMANDS or (get_canonical_dir() / f"{name}.md").exists()
        if name not in catalog and packaged:
            render_current_recipe(name, cfg)


def follows_safety_critical_recipe(command: str) -> bool:
    """Whether ``command`` or any recipe it follows (transitively) is safety-critical.

    The graph is read from the template rendered with default settings, since which
    recipes a template follows does not depend on the project's config. Raises
    :class:`RecipeUnavailable` when a template in the graph cannot be rendered.
    """
    catalog = catalog_names()
    defaults = ProjectConfig()
    seen: set[str] = set()
    queue = [command]
    while queue:
        name = queue.pop(0)
        if name in seen:
            continue
        seen.add(name)
        if name in SAFETY_CRITICAL_COMMANDS:
            return True
        queue.extend(followed_recipes(render_current_recipe(name, defaults), catalog))
    return False


def build_inline_recipe(command: str, project_dir: Path, run_dir: Path, cfg: ProjectConfig) -> InlineRecipe:
    """``command``'s current recipe with every followed recipe whose copy in ``run_dir`` is missing or stale.

    References are followed through attached recipes as well (a visited set
    stops a cycle), and a recipe whose copy is current is left to the file, as
    a slash command would be. Raises :class:`RecipeUnavailable` when any recipe
    that must be attached cannot be rendered: a run that would follow an older
    copy for one of its steps is exactly what the inline path exists to prevent.
    """
    catalog = catalog_names()
    body = render_current_recipe(command, cfg)
    _check_referenced_recipes_load(body, catalog, cfg)
    bodies = {command: body}
    queue = followed_recipes(body, catalog)
    order: list[str] = []
    while queue:
        name = queue.pop(0)
        if name in bodies:
            continue
        bodies[name] = render_current_recipe(name, cfg)
        _check_referenced_recipes_load(bodies[name], catalog, cfg)
        order.append(name)
        queue.extend(followed_recipes(bodies[name], catalog))

    unverified = find_unverified_copies(project_dir, run_dir, order, cfg) if order else set()
    attached = tuple((name, bodies[name]) for name in order if name in unverified)
    if attached:
        log.info("recipes.attached", command=command, attached=[name for name, _ in attached], run_dir=str(run_dir))
    return InlineRecipe(command=command, body=body, attached=attached)


def inline_prompt(recipe: InlineRecipe, arg_str: str) -> str:
    """The prompt text for ``recipe``: a note on what to read, the recipe, then each attached recipe in a block."""
    note = (
        f"This is SOVA's current /{recipe.command} recipe, given inline. "
        f"Do not read or run .claude/commands/{recipe.command}.md."
    )
    if recipe.attached:
        names = ", ".join(f"/{name}" for name in recipe.attached_names)
        note += (
            f" Where it says to follow {names}, follow the matching <recipe> block at the end of this prompt "
            "instead of the file under .claude/commands/, the slash command or the skill of that name: "
            "the copies in this checkout are older."
        )
    parts = [note, "", recipe.body.replace("$ARGUMENTS", arg_str)]
    for name, body in recipe.attached:
        parts += ["", f'<recipe name="{name}">', body.replace("$ARGUMENTS", ""), "</recipe>"]
    return "\n".join(parts)
