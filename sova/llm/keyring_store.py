"""Optional OS-keyring-backed storage for secret settings.

Wraps the optional ``keyring`` package behind an import guard, mirroring the
Headroom compression pattern in ``sova/llm/compression.py``. When the package
is not installed, or no usable backend exists (e.g. headless Linux with no
Secret Service, where ``keyring.get_keyring()`` returns the null
``keyring.backends.fail.Keyring``), every function degrades gracefully and
the caller falls back to plaintext database storage. No exception escapes
this module.

Only settings named in ``RESOLVED_SECRET_KEYS`` are moved into the keyring by
the settings layer (``sova/settings/store.py``). Their
read paths must resolve the sentinel before use: the LLM provider and
notifications resolve at consumption, while the Jira token and the SMTP
password are resolved by ``load_config()`` because their consumers read those
config fields directly.
"""

from __future__ import annotations

import os
from pathlib import Path

from sova.utils.logging import get_logger

try:
    import keyring
    from keyring.backends.fail import Keyring as _FailKeyring
    from keyring.errors import PasswordDeleteError

    _KEYRING_IMPORTABLE = True
except ImportError:
    keyring = None  # type: ignore[assignment]
    _FailKeyring = None
    PasswordDeleteError = Exception  # unreachable (guarded by is_keyring_available()) but keeps except clauses valid
    _KEYRING_IMPORTABLE = False

log = get_logger()

SERVICE_NAME = "sova"

# A non-secret marker stored in project_settings once a value has been moved
# into the OS keyring. Contains a colon so it can never collide with a real
# API key, token, or password a user might type.
SENTINEL = "keyring:stored"

NTFY_TOKEN_KEY = "notification.ntfy_token"
JIRA_TOKEN_KEY = "task_source.jira_api_token"
SMTP_PASSWORD_KEY = "notification.email_smtp_password"
# Fixed scope segment for NTFY_TOKEN_KEY: unlike llm.api_key it does not depend on the active LLM provider.
NTFY_SCOPE = "ntfy"
JIRA_SCOPE = "jira"
SMTP_SCOPE = "smtp"

RESOLVED_SECRET_KEYS = frozenset({"llm.api_key", NTFY_TOKEN_KEY, JIRA_TOKEN_KEY, SMTP_PASSWORD_KEY})

# Keys whose keyring scope segment is fixed; every other key is scoped by the LLM provider.
_FIXED_SCOPES: dict[str, str] = {
    NTFY_TOKEN_KEY: NTFY_SCOPE,
    JIRA_TOKEN_KEY: JIRA_SCOPE,
    SMTP_PASSWORD_KEY: SMTP_SCOPE,
}

# Keyring-backed keys that load_config() resolves, so every reader of the config field gets the value, never the
# sentinel. The settings layer keeps the stored marker visible for these (sova/settings/store.py:_get_raw_config).
LOADER_RESOLVED_SECRET_KEYS: tuple[str, ...] = (JIRA_TOKEN_KEY, SMTP_PASSWORD_KEY)

_backend_usable: bool | None = None


def is_keyring_available() -> bool:
    """Return True if ``keyring`` is importable and has a usable backend.

    Backend usability is probed lazily (``keyring.get_keyring()`` can be slow
    and can raise on a machine with no Secret Service/Keychain/Credential
    Manager) and cached for the life of the process, since availability does
    not change mid-run.
    """
    global _backend_usable  # noqa: PLW0603
    if not _KEYRING_IMPORTABLE:
        return False
    if _backend_usable is None:
        try:
            backend = keyring.get_keyring()
            _backend_usable = backend is not None and not isinstance(backend, _FailKeyring)
        except Exception:  # noqa: BLE001 (any probe failure means no usable backend)
            log.debug("keyring_store.probe_failed", exc_info=True)
            _backend_usable = False
    return _backend_usable


def get_secret(name: str) -> str | None:
    """Read a secret from the OS keyring.

    Returns None on any failure: package missing, no usable backend, a
    locked keychain, or a missing entry. Callers fall back to their own next
    source in that case.
    """
    if not is_keyring_available():
        return None
    try:
        return keyring.get_password(SERVICE_NAME, name)
    except Exception:  # noqa: BLE001 (keyring backends raise arbitrary errors; a read must never crash a caller)
        log.warning("keyring_store.get_failed", name=name, exc_info=True)
        return None


def set_secret(name: str, value: str) -> bool:
    """Write a secret to the OS keyring. Returns True on success."""
    if not is_keyring_available():
        return False
    try:
        keyring.set_password(SERVICE_NAME, name, value)
        return True
    except Exception:  # noqa: BLE001 (keyring backends raise arbitrary errors; a write must never crash a caller)
        log.warning("keyring_store.set_failed", name=name, exc_info=True)
        return False


def delete_secret(name: str) -> bool:
    """Delete a secret from the OS keyring.

    Returns True on success, including when the entry was already absent:
    deleting a secret that isn't there is not a failure.
    """
    if not is_keyring_available():
        return False
    try:
        keyring.delete_password(SERVICE_NAME, name)
        return True
    except PasswordDeleteError:
        return True
    except Exception:  # noqa: BLE001 (keyring backends raise arbitrary errors; a delete must never crash a caller)
        log.warning("keyring_store.delete_failed", name=name, exc_info=True)
        return False


def scoped_secret_name(name: str, project_dir: str | Path, provider: str) -> str:
    """Build the per-project, per-provider keyring entry name for *name*.

    A bare, global name (e.g. ``"llm.api_key"``) would let two SOVA projects
    on the same machine, or two providers configured within the same
    project over time, read or overwrite each other's credential in the one
    shared OS keychain namespace (``SERVICE_NAME``). The scoped name embeds
    the resolved absolute project path and the provider id, so each
    (project, provider) pair gets its own keyring entry. The bare ``name``
    remains the legacy, unscoped entry that ``resolve_secret()`` can still
    read as a read-only fallback via its ``legacy_name`` parameter.

    *provider* is the LLM provider id for ``llm.api_key``, or a fixed scope
    for a key in ``_FIXED_SCOPES``: ``NTFY_SCOPE`` for the ntfy token and
    ``JIRA_SCOPE`` for the Jira API token (``JIRA_TOKEN_KEY``). *project_dir*
    must be the checkout that owns the settings database holding the marker.
    """
    resolved_dir = str(Path(project_dir).resolve())
    return f"{name}:{provider}:{resolved_dir}"


def resolve_secret(name: str, db_value: str | None, *, legacy_name: str | None = None) -> str:
    """Resolve a secret's live value: keyring first, then a plaintext database value.

    ``name`` is normally a scoped key built by :func:`scoped_secret_name`.
    When the scoped entry is absent, ``legacy_name`` (if given and different
    from ``name``) is read as a read-only fallback: a pre-upgrade global
    entry (e.g. the old unscoped ``"llm.api_key"``) is never written to or
    deleted by this function, only read, so upgrading to scoped storage never
    destructively migrates it.

    ``db_value`` is treated as absent when it equals ``SENTINEL`` (the value
    was moved to the keyring but the keychain entry is now gone: deleted from
    the keychain, or the database was copied to another machine without it).
    Returns "" when nothing resolves; callers apply their own further
    fallback (e.g. an environment variable) on top of that.
    """
    value = get_secret(name)
    if value:
        return value
    if legacy_name and legacy_name != name:
        legacy_value = get_secret(legacy_name)
        if legacy_value:
            return legacy_value
    if db_value and db_value != SENTINEL:
        return db_value
    return ""


def fixed_scope(name: str) -> str | None:
    """Return *name*'s fixed keyring scope segment, or ``None`` when it is scoped by the LLM provider."""
    return _FIXED_SCOPES.get(name)


NTFY_TOKEN_ENV = "SOVA_NOTIFICATION_NTFY_TOKEN"


def resolve_ntfy_token(db_value: str | None, project_dir: str | Path) -> str:
    """Resolve the ntfy bearer token for *project_dir*: the environment variable, then keyring, then the database.

    The environment variable is read here, ahead of the keyring, because it is an explicit operator override
    (for example rotating a token that the keyring still holds in its old form).
    """
    env_value = os.environ.get(NTFY_TOKEN_ENV, "").strip()
    if env_value:
        return env_value
    return resolve_secret(scoped_secret_name(NTFY_TOKEN_KEY, project_dir, NTFY_SCOPE), db_value)


def migrate_plaintext_to_keyring(name: str, value: str) -> bool:
    """Write ``value`` to the keyring and verify it by reading it back.

    Returns True only when the round-trip succeeds, so a caller can safely
    replace its plaintext copy with ``SENTINEL``. A partial failure (write
    succeeds but read-back fails or disagrees) reports False so the caller
    leaves the plaintext copy in place rather than losing the value.
    """
    if not set_secret(name, value):
        return False
    return get_secret(name) == value
