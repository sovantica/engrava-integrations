"""The shutdown contract, at the store level.

``close`` is synchronous only -- there is no ``aclose``, and no
cancellation concept for it. Async tests offload every lifecycle call
through ``asyncio.to_thread`` (the README's own recipe for an async caller),
since ``open``/``close`` refuse a thread with a running event loop; a test
that sends a real SIGINT is a plain ``def`` on the main thread instead.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING, Any

import pytest

from engrava_integrations.openai_agents import (
    EngravaSessionStore,
    LifecycleOnEventLoopError,
    SessionStoreClosedError,
)
from tests.conftest import (
    refuse_submissions,
    requires_a_real_signal_to_one_thread,
    returned,
    sigint_to_main_thread_when,
    write_config,
)
from tests.openai_agents import _reentry_producer

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from engrava import MindQLResult, ThoughtRecord


pytestmark = pytest.mark.integration


async def test_admitted_call_still_running_completes_before_close_returns(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    session = store.session("shutdown-drain")
    core = store._core
    assert core is not None
    original_bulk_store = core.bulk_store
    started = threading.Event()

    async def _slow_bulk_store(
        *args: Any,  # noqa: ANN401 -- a real forward, not a copy of today's defaults
        **kwargs: Any,  # noqa: ANN401 -- ditto
    ) -> list[ThoughtRecord]:
        started.set()
        await asyncio.sleep(0.2)
        return await original_bulk_store(*args, **kwargs)

    monkeypatch.setattr(core, "bulk_store", _slow_bulk_store)

    task = asyncio.ensure_future(session.add_items([{"role": "user", "content": "slow"}]))
    await asyncio.to_thread(started.wait)  # the call is now admitted and in flight
    await asyncio.to_thread(store.close)  # must wait for the in-flight call rather than cut it off

    assert task.exception() is None

    reopened = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        assert await reopened.session("shutdown-drain").get_items() == [
            {"role": "user", "content": "slow"}
        ]
    finally:
        await asyncio.to_thread(reopened.close)


async def test_the_loop_is_left_running_when_the_store_s_close_raises(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlike a normal close, a raising close never stops the loop or joins the thread.

    This protects whatever the core's own close deliberately left running
    in the background (its physical close, for instance) -- the adapter
    never cuts it short.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    original_close = core.close

    async def _failing_close() -> None:
        # Closes the real connection first, so nothing leaks, then raises.
        await original_close()
        msg = "simulated close failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(core, "close", _failing_close)

    with pytest.raises(RuntimeError, match="simulated close failure"):
        await asyncio.to_thread(store.close)

    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    await asyncio.to_thread(bridge_thread.join, 0.2)
    assert bridge_thread.is_alive()


async def test_second_close_returns_none_without_raising_the_first_exception_again(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    original_close = core.close

    async def _failing_close() -> None:
        await original_close()
        msg = "simulated close failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(core, "close", _failing_close)

    with pytest.raises(RuntimeError, match="simulated close failure"):
        await asyncio.to_thread(store.close)

    assert await asyncio.to_thread(returned, store.close) is None


async def test_concurrent_close_waits_for_the_first_and_returns_none(config_path: Path) -> None:
    """Close is blocking now, not cancellable -- "concurrent" means real OS threads."""
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    results: list[object] = []
    barrier = threading.Barrier(3)

    def _close() -> None:
        barrier.wait(timeout=5)
        results.append(returned(store.close))

    threads = [threading.Thread(target=_close) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert results == [None, None, None]


async def test_call_from_the_bridge_thread_closing_the_store_is_refused(
    tmp_path: Path,
) -> None:
    from engrava_integrations.openai_agents import SessionReentryError

    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n"
            "  enabled: true\n"
            "  on_error: log\n"
            "hooks:\n"
            '  class: "tests.openai_agents._reentry_producer.ReentryProducer"\n'
        ),
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("shutdown-reentry")

        async def _sync_close_call() -> None:
            # `close()` is synchronous now: the collaborator calls it
            # directly from within this coroutine, which itself runs on the
            # bridge loop -- no `await` needed for the reentry check to fire.
            store.close()

        _reentry_producer.ReentryProducer.target = _sync_close_call

        await session.add_items([{"role": "user", "content": "x"}])

        assert isinstance(_reentry_producer.ReentryProducer.caught, SessionReentryError)
    finally:
        _reentry_producer.ReentryProducer.target = None
        _reentry_producer.ReentryProducer.caught = None
        await asyncio.to_thread(store.close)


async def test_call_not_admitted_before_close_is_refused_without_touching_the_store(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    calls: list[str] = []
    for method_name in ("execute_mindql", "bulk_store", "delete_thought", "close"):
        original = getattr(core, method_name)

        def _tracking(
            *args: object,
            _name: str = method_name,
            _original: Callable[..., object] = original,
            **kwargs: object,
        ) -> object:
            calls.append(_name)
            return _original(*args, **kwargs)

        monkeypatch.setattr(core, method_name, _tracking)

    await asyncio.to_thread(store.close)
    calls.clear()  # the close above legitimately touches the store; only what follows matters

    with pytest.raises(SessionStoreClosedError):
        await store.session("after-close").get_items()

    assert calls == []


async def test_close_on_a_thread_with_a_running_loop_raises_and_touches_nothing(
    config_path: Path,
) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        with pytest.raises(LifecycleOnEventLoopError):
            store.close()
        # Touches nothing: the store is still open and usable.
        assert await store.session("after-event-loop-refusal").get_items() == []
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_a_real_sigint_during_the_drain_leaves_the_closer_thread_to_close_the_core(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Interrupted while draining, close re-raises at once; the closer thread carries on.

    A class-3 regression test of best-effort behaviour, not a guarantee:
    here the admitted call finishes, the core's own close runs, the loop is
    torn down and its thread exits, and a later close returns ``None``.
    """
    store = EngravaSessionStore.open(config_path)
    core = store._core
    assert core is not None
    bridge_thread = store._bridge._thread
    assert bridge_thread is not None

    core_closes: list[str] = []
    original_close = core.close

    async def _tracking_close() -> None:
        core_closes.append("close")
        await original_close()

    monkeypatch.setattr(core, "close", _tracking_close)

    call_started = threading.Event()
    release_call = threading.Event()
    original_execute = core.execute_mindql

    async def _held_execute(
        *args: Any,  # noqa: ANN401 -- a real forward, not a copy of today's signature
        **kwargs: Any,  # noqa: ANN401 -- ditto
    ) -> MindQLResult:
        call_started.set()
        await asyncio.to_thread(release_call.wait)
        return await original_execute(*args, **kwargs)

    monkeypatch.setattr(core, "execute_mindql", _held_execute)

    reads: list[object] = []
    reader = threading.Thread(
        target=lambda: reads.append(asyncio.run(store.session("drain").get_items()))
    )
    reader.start()
    assert call_started.wait(timeout=5)

    draining = threading.Event()
    original_wait_drained = store._bridge._wait_drained

    def _wait_drained() -> None:
        draining.set()
        original_wait_drained()

    monkeypatch.setattr(store._bridge, "_wait_drained", _wait_drained)

    with (
        sigint_to_main_thread_when(draining, waiting_in="close"),
        pytest.raises(KeyboardInterrupt),
    ):
        store.close()
    assert core_closes == [], "the interrupt was meant to land while still draining"

    release_call.set()
    reader.join(timeout=5)
    bridge_thread.join(timeout=5)
    assert not bridge_thread.is_alive()
    assert core_closes == ["close"]
    assert reads == [[]]
    assert returned(store.close) is None


def _track_closes(monkeypatch: pytest.MonkeyPatch, store: EngravaSessionStore) -> list[str]:
    core = store._core
    assert core is not None
    closes: list[str] = []
    original_close = core.close

    async def _tracking_close() -> None:
        closes.append(threading.current_thread().name)
        await original_close()

    monkeypatch.setattr(core, "close", _tracking_close)
    return closes


def test_a_close_the_loop_refuses_says_the_store_is_still_open_and_a_later_close_closes_it(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = EngravaSessionStore.open(config_path)
    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    closes = _track_closes(monkeypatch, store)
    refuse_submissions(monkeypatch, of="_run_closer")

    with pytest.raises(RuntimeError, match="never ran, so it is still open"):
        store.close()
    assert closes == []
    assert bridge_thread.is_alive()

    async def _read() -> None:
        with pytest.raises(SessionStoreClosedError):
            await store.session("still-open-but-not-admitting").get_items()

    asyncio.run(_read())

    assert returned(store.close) is None
    assert closes == ["engrava-integrations-bridge"]
    assert not bridge_thread.is_alive()


def test_a_closer_thread_that_cannot_start_still_closes_the_store(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = EngravaSessionStore.open(config_path)
    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    closes = _track_closes(monkeypatch, store)
    original_start = threading.Thread.start

    def _start(thread: threading.Thread) -> None:
        if thread.name == "engrava-integrations-closer":
            msg = "can't start new thread"
            raise RuntimeError(msg)
        original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", _start)

    assert returned(store.close) is None
    assert closes == ["engrava-integrations-bridge"]
    assert not bridge_thread.is_alive()
