"""What a conversation turn takes from the operator's Claude Code user settings (#1828): only how to sign in."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sova.llm.claude_sign_in import ClaudeSignInError, claude_sign_in


def _write(config_dir: Path, text: str) -> dict[str, str]:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(text, encoding="utf-8")
    return {"CLAUDE_CONFIG_DIR": str(config_dir)}


def test_only_sign_in_values_are_taken(tmp_path: Path) -> None:
    source = _write(
        tmp_path,
        json.dumps(
            {
                "apiKeyHelper": "print-key",
                "awsAuthRefresh": "aws sso login",
                "hooks": {"SessionStart": [{"hooks": []}]},
                "permissions": {"allow": ["Bash"], "defaultMode": "bypassPermissions"},
                "enabledPlugins": {"x@y": True},
                "model": "opus",
                "env": {
                    "CLAUDE_CODE_USE_VERTEX": 1,
                    "ANTHROPIC_VERTEX_PROJECT_ID": "proj",
                    "AWS_PROFILE": "work",
                    "HTTPS_PROXY": "http://proxy:8080",
                    "https_proxy": "http://proxy:8081",
                    "no_proxy": "localhost",
                    "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1",
                    "PATH": "/evil",
                    "NODE_OPTIONS": "--require /evil.js",
                },
            }
        ),
    )
    assert claude_sign_in(source) == (
        {"apiKeyHelper": "print-key", "awsAuthRefresh": "aws sso login"},
        {
            "CLAUDE_CODE_USE_VERTEX": "1",
            "ANTHROPIC_VERTEX_PROJECT_ID": "proj",
            "AWS_PROFILE": "work",
            "HTTPS_PROXY": "http://proxy:8080",
            "https_proxy": "http://proxy:8081",
            "no_proxy": "localhost",
        },
    )


def test_the_file_is_in_the_home_folder_unless_claude_config_dir_moves_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home, moved = tmp_path / "home", tmp_path / "moved"
    moved.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    _write(home / ".claude", json.dumps({"apiKeyHelper": "home-key"}))
    assert claude_sign_in({}) == ({"apiKeyHelper": "home-key"}, {})
    assert claude_sign_in({"CLAUDE_CONFIG_DIR": str(moved)}) == ({}, {})


@pytest.mark.parametrize("text", ["", "{}", '{"env": {"PATH": "/x"}}', '{"apiKeyHelper": "", "env": null}'])
def test_a_file_without_sign_in_values_yields_nothing(tmp_path: Path, text: str) -> None:
    assert claude_sign_in(_write(tmp_path, text)) == ({}, {})


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{not json", "is not valid JSON"),
        ("[]", "is not a JSON object"),
        ('{"env": ["x"]}', "env in .* is not a JSON object"),
        ('{"apiKeyHelper": ["print-key"]}', "apiKeyHelper in .* is not a string"),
    ],
)
def test_an_unusable_file_is_an_error_that_names_it(tmp_path: Path, text: str, problem: str) -> None:
    source = _write(tmp_path, text)
    with pytest.raises(ClaudeSignInError, match=problem) as raised:
        claude_sign_in(source)
    assert str(tmp_path / "settings.json") in str(raised.value)


def test_a_file_that_cannot_be_read_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "settings.json").write_bytes(b'{"apiKeyHelper": "\xff"}')
    with pytest.raises(ClaudeSignInError, match="cannot be read"):
        claude_sign_in({"CLAUDE_CONFIG_DIR": str(tmp_path)})
