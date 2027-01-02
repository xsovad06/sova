"""Manifest tracking for installed commands.

Manages ``.sova-manifest.json`` in the target project's commands directory,
tracking which commands are managed by SOVA, their content hashes, and
distinguishing them from project-local commands.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from sova.utils.logging import get_logger

log = get_logger(component="commands.manifest")

MANIFEST_FILENAME = ".sova-manifest.json"
MANIFEST_VERSION = 1


@dataclass
class ManifestEntry:
    """A single command entry in the manifest. ``hash`` is None when the manifest records none."""

    hash: str | None
    managed: bool = True


@dataclass
class Manifest:
    """The full manifest tracking installed commands."""

    version: int = MANIFEST_VERSION
    commands: dict[str, ManifestEntry] = field(default_factory=dict)
    records_hashes: bool = True  # False for a manifest that lists names only (see drop_hashes())


def create_manifest(target_dir: Path, entries: dict[str, str]) -> None:
    """Create a new manifest file from a dict of filename -> content hash."""
    data = {
        "version": MANIFEST_VERSION,
        "commands": {name: {"hash": h, "managed": True} for name, h in entries.items()},
    }
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    log.info("manifest.created", path=str(manifest_path), count=len(entries))


def read_manifest(target_dir: Path) -> Manifest | None:
    """Read and parse the manifest file. Returns None if not found."""
    manifest_path = target_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        log.warning("manifest.read_error", path=str(manifest_path))
        return None

    manifest = Manifest(version=data.get("version", MANIFEST_VERSION))
    for name, entry_data in data.get("commands", {}).items():
        manifest.commands[name] = ManifestEntry(
            hash=entry_data.get("hash"),
            managed=entry_data.get("managed", True),
        )
    manifest.records_hashes = not manifest.commands or any(e.hash is not None for e in manifest.commands.values())

    return manifest


def drop_hashes(target_dir: Path) -> None:
    """Reduce the manifest in *target_dir* to its names, for a checked-in tree whose tests compare every file.

    A hash of the file beside it changes with every edit, so two branches that edit one command conflict on it even
    where the command itself merges, and neither side's hash fits the merged file.
    """
    manifest = read_manifest(target_dir)
    if manifest is None:
        raise OSError(f"No readable manifest in {target_dir}")
    manifest.records_hashes = False
    write_manifest(target_dir, manifest)


def update_manifest(target_dir: Path, filename: str, content_hash: str) -> None:
    """Update a single entry in the manifest."""
    manifest = read_manifest(target_dir)
    if manifest is None:
        create_manifest(target_dir, {filename: content_hash})
        return

    manifest.commands[filename] = ManifestEntry(hash=content_hash, managed=True)
    write_manifest(target_dir, manifest)


def file_hash(content: str) -> str:
    """Compute a SHA-256 hash of file content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def write_manifest(target_dir: Path, manifest: Manifest) -> None:
    """Write a full ``Manifest`` object to disk in one shot, without hashes when it does not record them.

    Public so a caller updating several entries in a loop (e.g.
    ``_update_files`` in ``sova.commands.distribution``) can mutate a single
    in-memory ``Manifest`` and write it once, rather than calling
    ``update_manifest()`` per entry, which re-reads and rewrites the whole
    file on every call.
    """
    data = {
        "version": manifest.version,
        "commands": {
            name: {"hash": e.hash, "managed": e.managed} if manifest.records_hashes else {"managed": e.managed}
            for name, e in manifest.commands.items()
        },
    }
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
