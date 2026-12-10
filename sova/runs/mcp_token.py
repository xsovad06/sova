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
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sova.config.loader import load_config
from sova.utils.log_dedup import warn_once
from sova.utils.logging import get_logger

try:
    import fcntl
except ImportError:  # pragma: no cover (non-POSIX: no cross-process lock, the atomic link still decides a first write)
    fcntl = None  # type: ignore[assignment]

log = get_logger(component="runs.mcp_token")

# A generated secret is 64 hex characters (256 bits). A stored or configured value shorter than this is
# not a key at all: an empty one, from a write a crash or a full disk cut short, makes a token signed with
# the empty key valid, so it is treated as missing and never used.
MIN_SECRET_LENGTH = 32


def _require_secret(secret: str) -> None:
    if not secret:
        raise ValueError("MCP token secret is empty")


def generate_mcp_token(run_id: int, secret: str, expiry_hours: int = 24) -> str:
    """Generate a run-scoped HMAC token for MCP authentication.

    Args:
        run_id: TaskRun ID to encode in the token
        secret: HMAC secret key
        expiry_hours: Token expiry in hours

    Returns:
        HMAC-signed token: {hex-encoded-payload}.{hex-signature}
    """
    _require_secret(secret)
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
        _require_secret(secret)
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


def _read_stored_secret(secret_file: Path, *, warn: bool = True) -> str | None:
    """The stored secret, or None when the file is missing, unreadable, or too short to be a key.

    *warn* is False for the re-read after a lost creation race, which would only repeat the first warning.
    """
    try:
        stored = secret_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError):
        if warn:
            log.warning("mcp.secret_read_failed", path=str(secret_file), exc_info=True)
        return None
    if len(stored) < MIN_SECRET_LENGTH:
        if warn:
            log.warning("mcp.secret_invalid", path=str(secret_file), length=len(stored), action="regenerate")
        return None
    return stored


def _store_secret(secret_file: Path, secret: str) -> str:
    """Persist *secret* atomically and return the secret the file holds afterwards.

    Written to a private temp file in the same directory and moved into place, so a crash or a full disk
    never leaves an empty or partial key behind. With no file yet, ``os.link`` creates it only if no other
    process did first, and the winner's secret is returned, so two processes starting at once sign with one
    key. A file that holds no usable key is replaced, and a filesystem without hard links gets a plain move.
    A failed write raises ``OSError`` (after logging it): returning a key nothing remembers would sign tokens the
    next call, which mints another key, rejects.
    """
    tmp_path: str | None = None
    try:
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=secret_file.parent, prefix=".mcp_secret.")  # mode 0600
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(secret)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(tmp_path, secret_file)
        except FileExistsError:
            winner = _read_stored_secret(secret_file, warn=False)
            if winner is not None:
                return winner
            os.replace(tmp_path, secret_file)
            tmp_path = None
        except OSError:
            # A filesystem without hard links: move the file into place, without the creation race check,
            # rather than persist nothing and hand every caller a different key.
            os.replace(tmp_path, secret_file)
            tmp_path = None
    except (OSError, ValueError) as exc:
        log.warning("mcp.secret_write_failed", path=str(secret_file), exc_info=True)
        raise OSError(f"could not persist the MCP token secret at {secret_file}: {exc}") from exc
    finally:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)
    return secret


@contextmanager
def _secret_repair_lock(secret_file: Path) -> Iterator[None]:
    """Hold an exclusive cross-process lock while an invalid secret is replaced.

    Without it two callers that both find a short file each install their own key, and the second replacement
    invalidates tokens signed with the first. A platform without ``fcntl`` (SOVA targets macOS and Linux, the
    launchd and systemd deploys), or a filesystem whose ``flock`` fails, runs unlocked with a warning.
    """
    if fcntl is None:
        yield
        return
    fd: int | None = None
    try:
        secret_file.parent.mkdir(parents=True, exist_ok=True)
        # Lock the directory itself, so no lock file is left in `.claude/` for git to see.
        fd = os.open(secret_file.parent, os.O_RDONLY)
    except OSError as exc:
        log.warning("mcp.secret_write_failed", path=str(secret_file), exc_info=True)
        raise OSError(f"could not prepare the MCP token secret lock at {secret_file}: {exc}") from exc
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            # flock unsupported here (ENOLCK on some network mounts): replace unlocked, as without fcntl.
            log.warning("mcp.secret_lock_unavailable", path=str(secret_file), exc_info=True)
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def get_or_generate_secret(project_dir: Path | None) -> str:
    """Load or generate the MCP token secret for *project_dir*.

    ``mcp.token_secret`` wins when set and at least ``MIN_SECRET_LENGTH`` characters; a shorter one is
    ignored with a warning. Otherwise the secret persisted in ``.claude/mcp_secret`` (gitignored) is used,
    so agent tokens survive a dashboard restart, and a missing, empty or short file gets a new secret.
    Raises ``OSError`` when a new secret cannot be persisted.
    """
    cfg = load_config(project_dir)
    configured = cfg.mcp.token_secret
    if configured and len(configured) >= MIN_SECRET_LENGTH:
        return configured
    if configured:
        warn_once(
            log,
            "mcp.token_secret_too_short",
            "token-secret",
            minimum=MIN_SECRET_LENGTH,
            action="use the generated secret",
        )

    secret_file = (project_dir or Path.cwd()) / ".claude" / "mcp_secret"
    stored = _read_stored_secret(secret_file)
    if stored is not None:
        return stored
    with _secret_repair_lock(secret_file):
        # Re-read under the lock: another caller may have installed a valid key while this one waited.
        stored = _read_stored_secret(secret_file, warn=False)
        if stored is not None:
            return stored
        return _store_secret(secret_file, secrets.token_hex(32))
