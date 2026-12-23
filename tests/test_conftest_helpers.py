"""Tests for shared helpers defined in tests/conftest.py."""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import _lower_fixed_numprocesses, closing_stand_in


async def _noop() -> None:
    """A coroutine function to build un-awaited coroutine objects from."""


class _Boom(Exception):
    """Distinct exception type for the raise paths."""


class TestClosingStandIn:
    def test_closes_the_coroutine_and_returns_the_result(self) -> None:
        coro = _noop()
        assert closing_stand_in("done")(coro) == "done"
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED

    def test_closes_the_coroutine_before_raising(self) -> None:
        coro = _noop()
        with pytest.raises(_Boom):
            closing_stand_in(raises=_Boom)(coro)
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED

    def test_returns_none_by_default(self) -> None:
        coro = _noop()
        assert closing_stand_in()(coro) is None
        coro.close()

    @pytest.mark.parametrize("argument", [42, "text", None])
    def test_tolerates_a_non_coroutine_argument(self, argument: object) -> None:
        assert closing_stand_in("ok")(argument) == "ok"

    def test_tolerates_a_future_argument(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            future = loop.create_future()
            assert closing_stand_in("ok")(future) == "ok"
            assert not future.done()
        finally:
            loop.close()

    def test_ignores_extra_positional_and_keyword_arguments(self) -> None:
        coro = _noop()
        assert closing_stand_in(7)(coro, 1.5, timeout=3) == 7
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED

    def test_raises_an_exception_class(self) -> None:
        with pytest.raises(_Boom):
            closing_stand_in(raises=_Boom)(42)

    def test_raises_an_exception_instance(self) -> None:
        error = _Boom("x")
        with pytest.raises(_Boom) as caught:
            closing_stand_in(raises=error)(42)
        assert caught.value is error

    def test_an_instance_is_raised_with_a_fresh_traceback_each_call(self) -> None:
        stand_in = closing_stand_in(raises=_Boom("x"))
        tracebacks = []
        for _ in range(2):
            with pytest.raises(_Boom) as caught:
                stand_in(42)
            tracebacks.append(caught.value.__traceback__)
        # The helper drops the stored traceback, so the second raise does not chain onto the first call's frames.
        frames = [[tb.tb_frame.f_code.co_name for tb in _walk(traceback)] for traceback in tracebacks]
        assert frames[0] == frames[1]


def _walk(traceback: object) -> list:
    """Flatten a traceback chain into a list of traceback entries."""
    entries = []
    while traceback is not None:
        entries.append(traceback)
        traceback = traceback.tb_next  # type: ignore[attr-defined]
    return entries


class TestLowerFixedNumprocesses:
    """A fixed ``-n`` above SOVA's ``PYTEST_XDIST_AUTO_NUM_WORKERS`` cap is lowered to it, with one warning (#1713)."""

    @pytest.mark.parametrize(
        ("cap", "requested", "expected"),
        [
            ("2", 8, 2),
            (None, 8, 8),
            ("2", 2, 2),
            ("4", 2, 2),
            ("2", 0, 0),
            ("2", None, None),
            ("2", "auto", "auto"),
            ("2", "logical", "logical"),
            ("many", 8, 8),
            ("0", 8, 8),
            ("-3", 8, 8),
        ],
    )
    def test_only_a_count_above_a_valid_cap_is_lowered(
        self,
        cap: str | None,
        requested: object,
        expected: object,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        if cap is None:
            monkeypatch.delenv("PYTEST_XDIST_AUTO_NUM_WORKERS", raising=False)
        else:
            monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", cap)
        config = SimpleNamespace(option=SimpleNamespace(numprocesses=requested))

        _lower_fixed_numprocesses(config)  # type: ignore[arg-type]

        assert config.option.numprocesses == expected
        warning = capsys.readouterr().err
        assert warning == (
            f"warning: -n {requested} lowered to {expected} by PYTEST_XDIST_AUTO_NUM_WORKERS (SOVA worker cap)\n"
            if expected != requested
            else ""
        )

    def test_no_xdist_option_and_an_xdist_worker_are_left_alone(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "2")
        without_xdist = SimpleNamespace(option=SimpleNamespace())
        worker = SimpleNamespace(option=SimpleNamespace(numprocesses=8), workerinput={})

        _lower_fixed_numprocesses(without_xdist)  # type: ignore[arg-type]
        _lower_fixed_numprocesses(worker)  # type: ignore[arg-type]

        assert not hasattr(without_xdist.option, "numprocesses")
        assert worker.option.numprocesses == 8

    @pytest.mark.slow(reason="a pytest subprocess whose two xdist workers each import the suite conftest")
    def test_a_real_run_starts_the_capped_worker_count_and_warns_once(
        self, pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytester.syspathinsert(Path(__file__).resolve().parent.parent)
        # pytester's throwaway HOME hides user site-packages from the subprocess.
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in sys.path if p))
        monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "2")
        pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\nfilterwarnings = error\n")
        pytester.makepyfile(
            test_count="""
                import os

                def test_count() -> None:
                    assert os.environ["PYTEST_XDIST_WORKER_COUNT"] == "2"
            """
        )

        result = pytester.runpytest_subprocess("-p", "tests.conftest", "-n", "3")

        result.assert_outcomes(passed=1)
        assert (
            result.errlines.count("warning: -n 3 lowered to 2 by PYTEST_XDIST_AUTO_NUM_WORKERS (SOVA worker cap)") == 1
        )
