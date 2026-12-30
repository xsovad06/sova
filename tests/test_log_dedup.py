"""Tests for sova.utils.log_dedup."""

from __future__ import annotations

from unittest.mock import MagicMock

import structlog
from structlog.testing import capture_logs

from sova.utils import log_dedup
from sova.utils.log_dedup import log_once, warn_once


class TestWarnOnce:
    def test_different_keys_both_log(self) -> None:
        log = MagicMock()
        warn_once(log, "some.event", "key1")
        warn_once(log, "some.event", "key2")
        assert log.warning.call_count == 2

    def test_oldest_entry_evicted_past_max_entries(self) -> None:
        """A long-uptime process must not grow this state without bound."""
        log = MagicMock()
        log_dedup.reset()
        try:
            for i in range(log_dedup._MAX_ENTRIES):
                warn_once(log, "some.event", f"key{i}")
            assert len(log_dedup._seen) == log_dedup._MAX_ENTRIES

            # One more distinct key evicts the oldest ("key0") rather than growing.
            warn_once(log, "some.event", "key_new")
            assert len(log_dedup._seen) == log_dedup._MAX_ENTRIES
            assert "some.event:key0" not in log_dedup._seen

            # The evicted key is no longer deduped: it logs again.
            log.reset_mock()
            warn_once(log, "some.event", "key0")
            log.warning.assert_called_once()
        finally:
            log_dedup.reset()


class TestLogOnce:
    def test_invalid_level_still_records_the_dedup_entry(self) -> None:
        log_dedup.reset()
        log = structlog.get_logger(component="log-once-probe")
        log_once(log, "some.event", "key1", level="bogus")
        with capture_logs() as entries:
            log_once(log, "some.event", "key1", level="bogus")
        assert entries == []
