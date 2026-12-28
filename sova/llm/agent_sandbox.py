"""Claude Code's own sandbox, as the settings a pipeline step's agent starts with (``agent.sandbox``).

It lowers what a misled agent can do; it is not a hard boundary (docs/security-guidelines.md, "Sandboxed Steps").
"""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sova.config.models import ProjectConfig

# The oldest Claude Code that applies every setting below and hides the usual credential folders from commands.
MIN_SANDBOX_CLI_VERSION = (2, 1, 341)

# Where credentials live, in Claude Code's rule syntax. One list for commands and the Read tool alike. A folder ends
# in ``/**``: Linux supports no other wildcard. The folders above them stay readable, since checks need them.
CREDENTIAL_PATHS: tuple[str, ...] = (
    "~/.ssh/**",
    "~/.gnupg/**",
    "~/Library/Keychains/**",
    "~/.netrc",
    "~/.git-credentials",
    "~/.config/git/credentials",
    "~/.config/gh/**",
    "~/.aws/**",
    "~/.azure/**",
    "~/.config/gcloud/**",
    "~/.okta/**",
    "~/.vault-token",
    "~/.terraformrc",
    "~/.terraform.d/credentials.tfrc.json",
    "~/.kube/**",
    "~/.docker/config.json",
    "~/.npmrc",
    "~/.pypirc",
    "~/.cargo/credentials.toml",
    "~/.gem/credentials",
    "~/.claude.json",
    "~/.claude/.credentials.json",
    "~/.codex/auth.json",
    # sova.awareness.auth.google_oauth's defaults; awareness.gmail_token_path is added per project.
    "~/.config/sova/google_token.pickle",
    "~/.config/sova/google_credentials.json",
)

# The one file outside the worktree and the temporary folder an agent's own `make check` must open for writing:
# without it two sandboxed agents could run full suites at once (sova.utils.check_turn).
CHECK_TURN_LOCK = "~/.config/sova/check-turn.lock"

# Where the worktree's own hooks live. Claude Code 2.1.355 keeps the Edit tool out of the settings files by itself, but
# not out of the hook scripts.
WORKTREE_HOOK_PATHS: tuple[str, ...] = (
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".claude/hooks/**",
)


# Environment variables that move a credential store, and what to hide under the folder or file each one names.
_RELOCATED_CREDENTIALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CLAUDE_CONFIG_DIR", ("/.credentials.json", "/.claude.json")),
    ("CODEX_HOME", ("/auth.json",)),
    ("GH_CONFIG_DIR", ("/**",)),
    ("GNUPGHOME", ("/**",)),
    ("CLOUDSDK_CONFIG", ("/**",)),
    ("AZURE_CONFIG_DIR", ("/**",)),
    ("DOCKER_CONFIG", ("/config.json",)),
    ("AWS_SHARED_CREDENTIALS_FILE", ("",)),
    ("AWS_CONFIG_FILE", ("",)),
    ("KUBECONFIG", ("",)),
)


def _absolute_rule_path(path: str) -> str:
    return f"/{os.path.abspath(os.path.expanduser(path))}"


def _relocated_credential_paths() -> list[str]:
    paths: list[str] = []
    for name, suffixes in _RELOCATED_CREDENTIALS:
        # KUBECONFIG may name several files; the others name one path.
        for value in filter(None, os.environ.get(name, "").split(os.pathsep)):
            paths.extend(_absolute_rule_path(value) + suffix for suffix in suffixes)
    return paths


def sandbox_applies(config: ProjectConfig | None, *, sandboxable: bool) -> bool:
    """Whether a Claude agent started with *config* runs in the sandbox.

    The one place that decides it: the spawn and SOVA's own work around the call must never disagree.
    """
    return sandboxable and config is not None and config.agent.sandbox


def sandbox_settings(config: ProjectConfig) -> dict[str, Any]:
    """The Claude Code settings that sandbox one agent.

    ``allowUnsandboxedCommands: false`` also makes Claude Code ignore whatever a file in the worktree sets to loosen
    them. The operator's own user settings still merge in, so what they allow there widens the sandbox.
    """
    reads = [*CREDENTIAL_PATHS, *_relocated_credential_paths()]
    if config.awareness.gmail_token_path:
        reads.append(_absolute_rule_path(config.awareness.gmail_token_path))
    claude_dir = os.environ.get("CLAUDE_CONFIG_DIR")
    moved_claude = [f"Edit({_absolute_rule_path(claude_dir)}/**)"] if claude_dir else []
    return {
        "sandbox": {
            "enabled": True,
            "failIfUnavailable": True,
            "allowUnsandboxedCommands": False,
            # Not strictAllowlist: the operator's own WebFetch(domain:...) allow rules would still add hosts.
            "network": {"deniedDomains": ["*"]},
            # The system temporary folder, next to the sandbox's own: SOVA puts the agent's check wait folder there.
            "filesystem": {"allowWrite": [os.path.realpath(tempfile.gettempdir()), CHECK_TURN_LOCK]},
        },
        "permissions": {
            "blockWritesOutsideWorkingDirectories": True,
            "deny": [
                *(f"Read({path})" for path in reads),
                # Hooks run outside the sandbox. An additionalDirectories entry would make the operator's writable.
                "Edit(~/.claude/**)",
                *moved_claude,
                *(f"Edit({path})" for path in WORKTREE_HOOK_PATHS),
                # Both run outside the sandbox. A step only has them when agent.inherit_mcp_servers loads every tool.
                "WebFetch",
                "WebSearch",
            ],
        },
    }
