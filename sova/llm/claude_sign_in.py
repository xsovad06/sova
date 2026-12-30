"""How the operator's Claude Code signs in, for a call that skips their settings files.

``--setting-sources ""`` keeps the user settings file out of a conversation turn, and with it an API key helper or the
provider variables of its ``env`` block, so such an operator's turn would fail to sign in. This reads those values and
nothing else: never hooks, permissions, MCP servers or any other setting. The file is the operator's own; a project's
settings files are not read, since a checkout must not choose where the turn's credentials go.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# Settings keys that name a command printing or refreshing a credential.
_SIGN_IN_SETTINGS = ("apiKeyHelper", "awsAuthRefresh", "awsCredentialExport", "gcpAuthRefresh")

# Variables that pick the provider, authenticate to it, or are needed to reach it (a proxy, a private CA).
_SIGN_IN_ENV = re.compile(
    r"ANTHROPIC_\w+|AWS_\w+|VERTEX_REGION_\w+|CLOUD_ML_REGION|GOOGLE_APPLICATION_CREDENTIALS|GOOGLE_CLOUD_PROJECT"
    r"|GCLOUD_PROJECT|CLAUDE_CODE_USE_(?:BEDROCK|VERTEX|FOUNDRY|MANTLE|ANTHROPIC_AWS|ANTHROPIC_GOOGLE_CLOUD)"
    r"|CLAUDE_CODE_SKIP_\w+_AUTH|CLAUDE_CODE_OAUTH_TOKEN|CLAUDE_CODE_API_KEY_HELPER_TTL_MS|CLAUDE_CODE_CLIENT_\w+"
    r"|HTTPS?_PROXY|https?_proxy|NO_PROXY|no_proxy|NODE_EXTRA_CA_CERTS"
)


class ClaudeSignInError(RuntimeError):
    """The user settings file is there but unusable, so what it says about signing in is unknown."""


def claude_sign_in(env: Mapping[str, str] | None = None) -> tuple[dict[str, Any], dict[str, str]]:
    """``(settings, environment)`` holding only the sign-in values of the operator's user settings file.

    *env* is the child's source environment (None: this process's), whose ``CLAUDE_CONFIG_DIR`` moves that file. The
    environment values can be secrets, so they belong in the child's environment, never on its argv. Both are empty when
    there is no file or it holds no such value; a file that cannot be used raises ``ClaudeSignInError``, since a call
    without its values could run on another account or provider.
    """
    config_dir = (os.environ if env is None else env).get("CLAUDE_CONFIG_DIR")
    path = (Path(config_dir) if config_dir else Path.home() / ".claude") / "settings.json"
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text) if text.strip() else {}
    except (FileNotFoundError, NotADirectoryError):
        return {}, {}
    except (OSError, UnicodeDecodeError) as e:
        raise ClaudeSignInError(f"{path} cannot be read") from e
    except ValueError as e:
        raise ClaudeSignInError(f"{path} is not valid JSON") from e
    if not isinstance(data, dict):
        raise ClaudeSignInError(f"{path} is not a JSON object")
    settings = {key: data[key] for key in _SIGN_IN_SETTINGS if data.get(key) not in (None, "")}
    for key, value in settings.items():
        if not isinstance(value, str):
            raise ClaudeSignInError(f"{key} in {path} is not a string")
    variables = data.get("env")
    if variables is None:
        variables = {}
    if not isinstance(variables, dict):
        raise ClaudeSignInError(f"env in {path} is not a JSON object")
    return settings, {
        name: value if isinstance(value, str) else json.dumps(value)
        for name, value in variables.items()
        if _SIGN_IN_ENV.fullmatch(name)
    }
