"""Run-scoped MCP tokens: the HMAC token a spawned agent presents to the dashboard's MCP and A2A endpoints.

Run code issues one per spawned run (``context._resolve_mcp_env()``); the endpoints validate it against the same
per-project secret.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sova.config.loader import load_config
from sova.utils.logging import get_logger

log = get_logger(component="runs.mcp_token")


def generate_mcp_token(run_id: int, secret: str, expiry_hours: int = 24) -> str:
    """Generate a run-scoped HMAC token for MCP authentication.

    Args:
        run_id: TaskRun ID to encode in the token
        secret: HMAC secret key
        expiry_hours: Token expiry in hours

    Returns:
        HMAC-signed token: {hex-encoded-payload}.{hex-signature}
    """
    exp = datetime.now(timezone.utc) + timedelta(hours=expiry_hours)
    payload = json.dumps({"run_id": run_id, "exp": exp.isoformat()})
    payload_bytes = payload.encode()
    sig = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
    return f"{payload_bytes.hex()}.{sig}"


def validate_mcp_token(token: str, secret: str) -> int:
    """Validate an MCP token and extract the run_id claim.

    Args:
        token: HMAC-signed token
        secret: HMAC secret key

    Returns:
        run_id from the token

    Raises:
        ValueError: Invalid token format, signature, or expired
    """
    try:
        payload_hex, sig = token.split(".")
        payload_bytes = bytes.fromhex(payload_hex)
        expected_sig = hmac.new(secret.encode(), payload_bytes, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected_sig):
            raise ValueError("Invalid MCP token: signature mismatch")

        payload = json.loads(payload_bytes.decode())
        exp = datetime.fromisoformat(payload["exp"])
        if datetime.now(timezone.utc) > exp:
            raise ValueError("MCP token expired")

        return int(payload["run_id"])
    except (KeyError, ValueError) as e:
        raise ValueError(f"Invalid MCP token: {e}") from e


def get_or_generate_secret(project_dir: Path | None) -> str:
    """Load or generate MCP token secret from config.

    If token_secret is empty in config, generates a random secret
    and persists it to .claude/mcp_secret (gitignored) so it survives
    dashboard restarts. This prevents agent tokens from becoming invalid
    mid-run when the dashboard restarts.
    """
    cfg = load_config(project_dir)
    if cfg.mcp.token_secret:
        return cfg.mcp.token_secret

    # Check for persisted ephemeral secret
    secret_file = (project_dir or Path.cwd()) / ".claude" / "mcp_secret"
    if secret_file.exists():
        try:
            return secret_file.read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            log.debug("mcp.secret_read_failed", exc_info=True)

    # Generate and persist new secret with restrictive permissions
    secret = secrets.token_hex(32)
    try:
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(secret_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
        try:
            os.write(fd, secret.encode())
        finally:
            os.close(fd)
    except (OSError, ValueError):
        log.debug("mcp.secret_write_failed", exc_info=True)
    return secret
