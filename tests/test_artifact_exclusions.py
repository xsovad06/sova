"""Pure unit tests for ``sova.git.artifact_exclusions``' pathspec builders (no git subprocess).

The end-to-end behaviour (git accepting the pathspecs, a sidecar staying out of a stash) is covered against a
real repository in ``tests/test_untracked_collisions.py``; these pin the pathspec shapes themselves (#1522).
"""

from __future__ import annotations

from sova.config.db_loader import SETTINGS_STAMP_SUFFIX
from sova.git.artifact_exclusions import (
    INFO_EXCLUDE_ENTRIES,
    RUNTIME_STATE_PATHS,
    _needs_sidecar_exclude,
    exclude_pathspecs,
)

DB = ".claude/sova.db"
STAMP = ".claude/sova.db.settings-stamp"


class TestSettingsStampIsRuntimeState:
    def test_runtime_state_paths_name_the_settings_stamp(self) -> None:
        assert STAMP in RUNTIME_STATE_PATHS

    def test_info_exclude_entries_anchor_the_settings_stamp(self) -> None:
        assert f"/{STAMP}*" in INFO_EXCLUDE_ENTRIES

    def test_the_stamp_literal_matches_the_config_cache_suffix(self) -> None:
        """The module hard-codes the stamp to stay a leaf; a rename of the suffix must fail here, not drift."""
        assert f"{DB}{SETTINGS_STAMP_SUFFIX}" == STAMP
        assert f"{DB}{SETTINGS_STAMP_SUFFIX}" in RUNTIME_STATE_PATHS


class TestExcludePathspecsSidecarGlobs:
    def test_exclude_pathspecs_emits_nothing_for_an_ignored_stamp_the_db_globs_cover(self) -> None:
        """With the install rules both are ignored: only the `sova.db` sidecar globs remain, none for the stamp."""
        specs = exclude_pathspecs((DB, STAMP), ignored=frozenset({DB, STAMP}))

        assert specs == (":/", f":(exclude,glob){DB}-*", f":(exclude,glob){DB}.*")

    def test_exclude_pathspecs_adds_no_sidecar_glob_when_the_parent_dir_is_ignored(self) -> None:
        specs = exclude_pathspecs((DB, STAMP), ignored=frozenset({".claude"}))

        assert specs == (":/",)


class TestNeedsSidecarExclude:
    def test_needs_sidecar_exclude_false_when_the_prefix_is_not_ignored(self) -> None:
        assert _needs_sidecar_exclude(DB, frozenset()) is False

    def test_needs_sidecar_exclude_true_when_only_the_file_is_ignored(self) -> None:
        assert _needs_sidecar_exclude(DB, frozenset({DB})) is True
