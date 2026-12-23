"""Save the machine-level LLM key that projects opt in to, and hand it to the Codex CLI in the same step (#1733).

One OS keyring entry holds the key; a project uses it only when it stores ``keyring_store.SHARED_MARKER``, so the
per-project scoping of #1148 stays the default. ``sova config set llm.api_key - --shared`` and the Connections page
both save through here.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Coroutine
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

from sova.config.loader import env_override_var
from sova.config.root import owning_config_dir
from sova.ipc.codex_runtime import CodexLoginResult, login_codex_with_api_key
from sova.llm import keyring_store
from sova.settings import store
from sova.utils.file_lock import LockUnavailableError, file_lock
from sova.utils.logging import get_logger

log = get_logger(component="settings.shared_key")

SHARED_KEY_SETTING = "llm.api_key"
CODEX_LOGIN_COMMAND = "codex login --with-api-key"
# Longer than one save: its keyring work, a wait for the Codex login lock and the login itself.
_SAVE_LOCK_TIMEOUT = 120.0


class SharedKeySaveResponse(TypedDict):
    """What ``POST /settings/config/shared-key`` answers once nothing was refused; an error becomes an HTTP status."""

    status: Literal["ok"]
    key: str
    saved: bool
    opted_in: bool
    codex: CodexLoginResult | None
    warning: NotRequired[str]
    # Added by the route when the key was saved but the server could not reload its provider.
    lifecycle_error: NotRequired[str]


async def _store_or_find_key(value: str, provider: str, project_dir: Path | None) -> dict | None:
    """Store *value*, or check that a blank one has a stored key to switch to; return the refusal, or None."""
    entry = keyring_store.shared_secret_name(SHARED_KEY_SETTING, provider)
    if value:
        written = await asyncio.to_thread(keyring_store.write_verified_secret, entry, value)
        if written == "failed":
            return {"error": "The shared key could not be written to the OS keyring", "unavailable": True}
        if written == "unverified":
            log.warning("settings.shared_key_unverified", provider=provider)
            error = (
                "The shared key was written to the OS keyring but could not be read back. This project and the Codex "
                "login were not updated. Save it again to finish"
            )
            return {"error": error, "unavailable": True, "saved": True}
        log.info("settings.shared_key_saved", provider=provider)
        return None
    if project_dir is None:
        return {"error": "No key was given; the shared key was not changed"}
    if not await asyncio.to_thread(keyring_store.get_secret, entry):
        return {"error": "No key was given and no shared key could be read from the OS keyring; enter the key"}
    return None


async def save_shared_key(project_dir: Path | None, value: str, *, provider: str) -> dict:
    """Store *value* as *provider*'s shared key, switch *project_dir* to it and log the Codex CLI in with it.

    A blank *value* never overwrites the entry: it only switches the project to the key already stored, without a
    Codex login. ``project_dir=None`` stores the key and marks no project. Other projects' markers are never
    touched. Refused, with nothing written, for a provider that cannot share a key and when the keyring is
    unavailable: a project database cannot be shared, so there is no plaintext fallback.

    Returns ``{"status": "ok", "key", "saved", "opted_in", "codex"}`` plus ``warning``, or ``{"error": ...}``.
    ``codex`` is ``{"status": "updated"|"skipped"|"failed", "detail"}``, or None when no login was attempted; its
    failure never undoes the save. An error carrying ``saved`` changed the shared entry.
    """
    if provider not in keyring_store.SHARED_KEY_PROVIDERS:
        supported = ", ".join(sorted(keyring_store.SHARED_KEY_PROVIDERS))
        return {"error": f"A shared key is not supported for provider '{provider}' (supported: {supported})"}
    if not await asyncio.to_thread(keyring_store.is_keyring_available):
        return {"error": "The OS keyring is not available on this machine, so a shared key cannot be stored"}
    value = value.strip()
    if keyring_store.is_keyring_marker(value):
        return {"error": f"'{SHARED_KEY_SETTING}' was given a reserved storage marker, not a key"}

    if project_dir is not None and (env_var := env_override_var(SHARED_KEY_SETTING)):
        error = f"'{SHARED_KEY_SETTING}' is set by {env_var} in the server environment. Change it there."
        return {"error": error, "env_var": env_var}

    # One save at a time on this machine, so the shared entry and the Codex login cannot end on different keys.
    try:
        async with file_lock(Path.home() / ".config" / "sova" / "shared-key.lock", timeout=_SAVE_LOCK_TIMEOUT):
            return await _finish_despite_cancel(_save_and_log_in(project_dir, value, provider))
    except LockUnavailableError:
        log.warning("settings.shared_key_lock_unavailable", exc_info=True)
        error = "Another shared key save may still be running on this machine; nothing was changed. Try again"
        return {"error": error, "unavailable": True}


async def _finish_despite_cancel(save: Coroutine[Any, Any, dict]) -> dict:
    """Run *save* to its end even when the caller is cancelled, which is then raised.

    A keyring write keeps running in its thread after a cancel, so the lock must not be released before it ends.
    """
    task = asyncio.ensure_future(save)
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait([task])
        raise


async def _save_and_log_in(project_dir: Path | None, value: str, provider: str) -> dict:
    """``save_shared_key()`` once the request is accepted and the machine-wide lock is held."""
    refusal = await _store_or_find_key(value, provider, project_dir)
    if refusal is not None:
        return refusal

    result: dict = {"status": "ok", "key": SHARED_KEY_SETTING, "saved": bool(value), "opted_in": False, "codex": None}
    if project_dir is not None:
        opted = await store.opt_in_to_shared_key(owning_config_dir(project_dir), provider)
        if "error" in opted:
            if not value:
                return opted
            detail = "The shared key was saved, but the Codex login was not updated. Save it again to finish"
            return {**opted, "error": f"{opted['error']}. {detail}", "saved": True}
        result["opted_in"] = True
        if "warning" in opted:
            result["warning"] = opted["warning"]
    if value:
        result["codex"] = asdict(await login_codex_with_api_key(value))
    return result
