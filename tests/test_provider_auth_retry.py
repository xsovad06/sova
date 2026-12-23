"""A 401 from a cached LLM provider: one rebuild with the current key, one retry (#1733)."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from sova.config.loader import invalidate_config_cache
from sova.llm import client
from sova.llm.errors import (
    ConfigurationError,
    CredentialRejectedError,
    classify_exception,
    is_configuration_failure,
    is_fallback_eligible,
    resolve_error_category,
)
from sova.llm.models import BatchRequest, LLMResult, StreamEvent
from sova.llm.provider import LLMProvider


@pytest.fixture(autouse=True)
def _reset_provider() -> Iterator[None]:
    """Drop the global provider a test built: a later test on this worker would run on it."""
    yield
    client.reset_provider()


class _Keyed(LLMProvider):
    """A provider holding the key it was built with, answered 401 unless that is the key OpenAI currently accepts."""

    def __init__(self, world: _World, key: str, project: Path | None) -> None:
        self.world, self.key, self.project = world, key, project
        self.calls: list[str | None] = []

    def _authenticate(self, model: str | None) -> None:
        self.calls.append(model)
        if self.key != self.world.accepted:
            raise CredentialRejectedError(f"401 for {self.project}")

    async def invoke(self, prompt: str, *, model: str | None = None, **_kwargs: object) -> LLMResult:  # type: ignore[override]
        self._authenticate(model)
        return LLMResult(text=self.key, model=str(model))

    async def invoke_streaming(  # type: ignore[override]
        self, prompt: str, *, model: str | None = None, **_kwargs: object
    ) -> AsyncIterator[StreamEvent]:
        if self.world.emit_before_auth:
            yield StreamEvent(type="content", text="partial")
        self._authenticate(model)
        yield StreamEvent(type="content", text=self.key)

    async def check_available(self) -> tuple[bool, str]:
        return True, ""


class _World:
    """The keyring's current key, the key OpenAI accepts, and every provider built."""

    def __init__(self) -> None:
        self.keyring = self.accepted = "old"
        self.emit_before_auth = False
        self.built: list[_Keyed] = []

    def create(self, _cfg: object, project: Path | None = None) -> _Keyed:
        self.built.append(_Keyed(self, self.keyring, project))
        return self.built[-1]

    def rotate(self) -> None:
        self.keyring = self.accepted = "new"


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    world = _World()
    monkeypatch.setattr(client, "create_provider", world.create)
    return world


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "rbac"
    root.mkdir()
    (root / "sova.toml").write_text(
        '[llm]\nprovider = "openai"\nmodel = "openai/a"\n[agent]\nfallback_models = ["openai/b"]\n', encoding="utf-8"
    )
    return root


@pytest.fixture(params=["per-project", "global"])
def cached(request: pytest.FixtureRequest, world: _World, project: Path) -> _Keyed:
    """The provider a long-running process already holds, built with the old key: a hub's, and a single project's."""
    cfg = client.load_config(project)
    if request.param == "per-project":
        client.enable_project_scoped_providers()
        client.provider_for(cfg, project)
    else:
        client.reload_provider(cfg, project)
    return world.built[0]


async def _collect(project: Path) -> list[str]:
    return [event.text async for event in client.invoke_streaming("hi", model="openai/a", cwd=project)]


async def _batch(project: Path) -> list[str]:
    requests = [BatchRequest(custom_id=str(n), prompt="hi", model="openai/a") for n in range(2)]
    results = await client.invoke_batch(requests, cwd=project)
    return [item.result.text if item.result else item.error for item in results]


async def _invoke(project: Path) -> list[str]:
    return [(await client.invoke("hi", model="openai/a", cwd=project)).text]


class TestRotatedKey:
    @pytest.mark.parametrize(("call", "expected"), [(_invoke, ["new"]), (_collect, ["new"]), (_batch, ["new", "new"])])
    async def test_is_picked_up_by_one_rebuild(
        self, world: _World, cached: _Keyed, project: Path, call: Callable, expected: list[str]
    ) -> None:
        world.rotate()
        assert await call(project) == expected
        assert len(world.built) == 2
        assert world.built[1].project == project
        # The same model, so the 401 neither advanced the fallback chain nor counted as a failed candidate.
        assert set(world.built[1].calls) == {"openai/a"}
        assert await call(project) == expected
        assert len(world.built) == 2

    async def test_a_second_401_raises_the_configuration_error(
        self, world: _World, cached: _Keyed, project: Path
    ) -> None:
        world.accepted = "revoked elsewhere"
        for call in (_invoke, _collect):
            world.built[-1].calls.clear()
            before = len(world.built)
            with pytest.raises(ConfigurationError, match="401 for"):
                await call(project)
            assert len(world.built) == before + 1
            assert world.built[-1].calls == ["openai/a"]
        assert await _batch(project) == [f"401 for {project}"] * 2

    async def test_a_stream_that_already_emitted_is_not_retried(
        self, world: _World, cached: _Keyed, project: Path
    ) -> None:
        world.rotate()
        world.emit_before_auth = True
        with pytest.raises(CredentialRejectedError):
            await _collect(project)
        assert len(world.built) == 1

    async def test_a_late_failure_keeps_the_provider_another_call_rebuilt(
        self, world: _World, cached: _Keyed, project: Path
    ) -> None:
        world.rotate()
        first = await client.rebuild_rejected_provider(cached, project)
        assert await client.rebuild_rejected_provider(cached, project) is first
        assert len(world.built) == 2

    async def test_concurrent_failures_all_succeed_on_one_kept_provider(
        self, world: _World, cached: _Keyed, project: Path
    ) -> None:
        world.rotate()
        assert await asyncio.gather(*(_invoke(project) for _ in range(5))) == [["new"]] * 5
        kept = client.provider_for(client.load_config(project), project)
        await _invoke(project)
        assert client.provider_for(client.load_config(project), project) is kept


class TestNoRebuild:
    async def test_an_injected_provider_is_never_replaced(self, world: _World, project: Path) -> None:
        injected = _Keyed(world, "other", None)
        client.set_provider(injected)
        with pytest.raises(CredentialRejectedError):
            await _invoke(project)
        assert client.get_provider() is injected
        assert world.built == []

    async def test_a_project_switched_to_a_provider_without_a_keyring_key(
        self, world: _World, cached: _Keyed, project: Path
    ) -> None:
        (project / "sova.toml").write_text('[llm]\nprovider = "claude-code"\n', encoding="utf-8")
        invalidate_config_cache(project)
        assert await client.rebuild_rejected_provider(cached, project) is None
        assert world.built == [cached]

    async def test_a_failed_rebuild_surfaces_the_401(
        self, world: _World, cached: _Keyed, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _broken(*_args: object) -> None:
            raise ValueError("cannot build")

        world.accepted = "new"
        monkeypatch.setattr(client, "create_provider", _broken)
        with pytest.raises(CredentialRejectedError):
            await _invoke(project)


class TestDeadline:
    """The rebuild after a 401 reads the OS keyring, which can block: it shares the call's own timeout."""

    @pytest.fixture
    def blocked_keyring(self, world: _World, cached: _Keyed, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
        """Rebuilds block until the event is set. A test sets it itself: the loop's teardown joins the thread."""
        release = threading.Event()
        world.rotate()
        monkeypatch.setattr(client, "create_provider", lambda *_args: release.wait(30))
        return release

    async def test_a_blocked_rebuild_surfaces_the_401(self, project: Path, blocked_keyring: threading.Event) -> None:
        started = time.monotonic()
        with pytest.raises(CredentialRejectedError, match="401 for"):
            await client.invoke("hi", model="openai/a", cwd=project, timeout=0.3)
        elapsed = time.monotonic() - started
        blocked_keyring.set()
        assert elapsed < 10

    async def test_a_blocked_rebuild_returns_the_rejected_batch(
        self, project: Path, blocked_keyring: threading.Event
    ) -> None:
        started = time.monotonic()
        requests = [BatchRequest(custom_id="0", prompt="hi", model="openai/a")]
        (item,) = await client.invoke_batch(requests, cwd=project, timeout=1)
        elapsed = time.monotonic() - started
        blocked_keyring.set()
        assert item.credential_rejected
        assert elapsed < 10

    async def test_a_blocked_rebuild_surfaces_the_401_on_a_stream(
        self, project: Path, blocked_keyring: threading.Event, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(client, "_STREAM_REBUILD_TIMEOUT", 0.3)
        started = time.monotonic()
        with pytest.raises(CredentialRejectedError, match="401 for"):
            async for _event in client.invoke_streaming("hi", model="openai/a", cwd=project):
                pass
        elapsed = time.monotonic() - started
        blocked_keyring.set()
        assert elapsed < 10

    async def test_a_batch_resend_keeps_a_fraction_of_a_second(
        self, world: _World, cached: _Keyed, project: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """llm.batch_timeout = 1: the first attempt always leaves less than one whole second."""
        given: list[float] = []
        send = _Keyed.invoke_batch

        async def _spy(self: _Keyed, requests: list[BatchRequest], *, timeout: float, **kwargs: int) -> list:
            given.append(timeout)
            return await send(self, requests, timeout=60, **kwargs)

        monkeypatch.setattr(_Keyed, "invoke_batch", _spy)
        world.rotate()
        requests = [BatchRequest(custom_id="0", prompt="hi", model="openai/a")]
        (item,) = await client.invoke_batch(requests, cwd=project, timeout=1)
        assert item.result is not None
        assert item.result.text == "new"
        assert given[0] == 1
        assert 0 < given[1] < 1


async def test_a_caller_holding_the_cached_provider_retries_on_the_rebuilt_one(
    world: _World, cached: _Keyed, project: Path
) -> None:
    """Oversight holds the cached provider itself, outside invoke()."""
    world.rotate()
    result = await client.call_with_auth_retry(cached, lambda p: p.invoke("hi", model="openai/a"), project)
    assert result.text == "new"


def _sdk_error(name: str, message: str, status: int | None = None) -> Exception:
    exc = type(name, (Exception,), {"__module__": "openai"})(message)
    if status is not None:
        exc.status_code = status  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("exc", "rejected"),
    [
        (_sdk_error("AuthenticationError", "nope"), True),
        (_sdk_error("APIStatusError", "nope", 401), True),
        (_sdk_error("PermissionDeniedError", "Incorrect API key provided", 403), False),
        (_sdk_error("InternalServerError", "Missing credentials"), False),
        (RuntimeError("401 invalid api key"), False),
    ],
)
def test_only_a_401_is_a_rejected_credential(exc: Exception, rejected: bool) -> None:
    assert (classify_exception(exc) is CredentialRejectedError) is rejected


def test_every_consumer_still_sees_a_configuration_error() -> None:
    exc = CredentialRejectedError("401")
    assert resolve_error_category(exc) is ConfigurationError
    assert is_configuration_failure(exc)
    assert not is_fallback_eligible(exc)


class TestRetryDestination:
    @pytest.mark.parametrize("changed", [{"provider": "anthropic"}, {"api_base": "https://other.example"}])
    async def test_a_changed_destination_gets_no_replay(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: dict[str, str]
    ) -> None:
        from sova.config.models import LLMConfig
        from sova.llm import client

        base = {"provider": "openai", "model": "gpt-5"}
        configs = [LLMConfig(**base), LLMConfig(**{**base, **changed})]
        monkeypatch.setattr(client, "create_provider", lambda _llm, _dir: MagicMock())
        monkeypatch.setattr(client, "_try_load_config", lambda _root: MagicMock(llm=configs[1]))
        monkeypatch.setattr(client, "_config_root", lambda _cwd: tmp_path)
        client.enable_project_scoped_providers()
        try:
            failed = client.provider_for(MagicMock(llm=configs[0]), tmp_path)
            assert await client.rebuild_rejected_provider(failed, tmp_path) is None
        finally:
            client.enable_project_scoped_providers(False)

    def test_a_config_read_before_a_save_is_not_cached(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from sova.config.models import LLMConfig
        from sova.llm import client

        def build_during_a_save(_llm: object, _dir: object) -> MagicMock:
            client.clear_project_providers()
            return MagicMock()

        monkeypatch.setattr(client, "create_provider", build_during_a_save)
        monkeypatch.setattr(client, "_config_root", lambda _cwd: tmp_path)
        client.enable_project_scoped_providers()
        try:
            client.provider_for(MagicMock(llm=LLMConfig(provider="openai", model="gpt-5")), tmp_path)
            assert tmp_path not in client._project_providers
        finally:
            client.enable_project_scoped_providers(False)
