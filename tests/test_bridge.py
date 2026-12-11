"""Unit tests for ``engrava_integrations._bridge`` (the shared concurrency bridge).

Phases are established by handshakes -- events a step sets when it reaches a
point -- never by sleeping and hoping. Ordinary failures (class 1) and a
cancelled async caller (class 2) carry the lifecycle guarantees, and their
tests are acceptance tests. Interrupts (class 3) carry no recovery
guarantee: the tests that send one -- a real SIGINT delivered to the main
thread (see ``tests.conftest.sigint_to_main_thread_when``), or a
collaborator raising ``KeyboardInterrupt``/``SystemExit`` on the loop -- are
regression tests of the best-effort handling, and say so.
"""

from __future__ import annotations

import _thread
import asyncio
import concurrent.futures
import contextlib
import functools
import inspect
import signal
import threading
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any
from unittest import mock

import pytest

from engrava_integrations._bridge import (
    Bridge,
    BridgeClosedError,
    BridgeDiedError,
    BridgeOnEventLoopError,
    BridgeReentryError,
    _settle_exception,
    _Submission,
)
from tests.conftest import (
    RETRY_BUDGET_SECONDS,
    WAIT_BUDGET_SECONDS,
    main_thread_is_blocked_in_a_wait,
    recorded_thread_exceptions,
    refuse_submissions,
    refuse_tasks,
    requires_a_real_signal_to_one_thread,
    returned,
    sigint_to_main_thread_when,
)

if TYPE_CHECKING:
    import contextvars
    from collections.abc import Callable, Coroutine, Iterator


class CustomClosedError(Exception):
    pass


class CustomReentryError(Exception):
    pass


class CustomEventLoopError(Exception):
    pass


class CustomDiedError(Exception):
    pass


def make_bridge() -> Bridge[str]:
    return Bridge(
        closed_error=CustomClosedError,
        reentry_error=CustomReentryError,
        event_loop_error=CustomEventLoopError,
        died_error=CustomDiedError,
    )


def started_bridge() -> Bridge[str]:
    """A bridge with its loop running and its gate open, as after a successful open."""
    bridge = make_bridge()
    bridge.start()
    bridge.open_gate()
    return bridge


async def _noop_closer() -> None:
    return


async def _identity(x: int) -> int:
    return x


async def _produce_resource() -> str:
    return "resource"


async def _prepare_nothing(resource: str) -> None:
    return


async def _close_nothing(resource: str) -> None:
    return


async def _raise(exception_type: type[BaseException]) -> None:
    raise exception_type


async def _wait_forever() -> None:
    await asyncio.Event().wait()


def inject_collaborator(bridge: Bridge[str], coro: Coroutine[object, object, object]) -> None:
    """Run ``coro`` directly on the bridge loop, the way a collaborator already there runs.

    Bypasses admission on purpose: a collaborator (a hook, a provider) is
    never reached through it -- it runs inside some call already admitted.
    """
    assert bridge._loop is not None
    asyncio.run_coroutine_threadsafe(coro, bridge._loop)


def run_in_thread(target: Callable[[], object], outcomes: list[object]) -> threading.Thread:
    """Start ``target`` on a new thread, appending its result or exception to ``outcomes``."""

    def _run() -> None:
        try:
            outcomes.append(target())
        except BaseException as exc:  # noqa: BLE001 -- captured for the test's own assertions
            outcomes.append(exc)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    return thread


def signal_when_close_starts_draining(
    bridge: Bridge[str], monkeypatch: pytest.MonkeyPatch
) -> threading.Event:
    """Return an event the closer thread sets as it enters the drain wait."""
    draining = threading.Event()
    original = bridge._wait_drained

    def _wait_drained() -> None:
        draining.set()
        original()

    monkeypatch.setattr(bridge, "_wait_drained", _wait_drained)
    return draining


def stop_retained_loop(bridge: Bridge[str]) -> None:
    """End a loop without closing anything, so a test leaves nothing behind.

    For a loop a raising close deliberately left running, and for a test
    whose own failure would otherwise leave a close draining forever.
    """
    assert bridge._loop is not None
    assert bridge._thread is not None
    bridge._loop.call_soon_threadsafe(bridge._shutdown_signal.set)
    bridge._thread.join(timeout=5)
    assert not bridge._thread.is_alive()


class TestLoopAndThread:
    def test_start_creates_a_dedicated_daemon_thread(self) -> None:
        bridge = make_bridge()
        bridge.start()
        try:
            assert bridge._thread is not None
            assert bridge._thread.daemon is True
            assert bridge._thread is not threading.current_thread()
        finally:
            bridge.close(_noop_closer)

    def test_on_bridge_thread_is_true_only_on_the_bridge_s_own_thread(self) -> None:
        bridge = started_bridge()
        try:
            assert bridge.on_bridge_thread() is False
            observed = []

            async def _check() -> None:
                observed.append(bridge.on_bridge_thread())

            asyncio.run(bridge.call(_check))
            assert observed == [True]
        finally:
            bridge.close(_noop_closer)


class TestStartupFailure:
    """A failure while the loop is being built reaches ``start``; it never waits forever."""

    def test_a_failure_inside_the_runners_own_loop_construction_reaches_start(self) -> None:
        """The Runner builds its loop inside its own initialization -- the boundary under test.

        The failure is raised by the event-loop constructor the Runner itself
        calls there (``asyncio.events.new_event_loop``), not by an accessor
        reached only once construction already succeeded. ``start`` runs on a
        worker thread under a watchdog, so a hang fails this test in bounded
        time rather than after a call that never returns.
        """
        bridge = make_bridge()
        outcomes: list[object] = []
        with mock.patch(
            "asyncio.events.new_event_loop", side_effect=OSError("loop construction failed")
        ):
            starter = run_in_thread(bridge.start, outcomes)
            starter.join(timeout=5)
            assert not starter.is_alive(), "start() is still waiting for a loop never built"
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], OSError)
        assert bridge._thread is not None
        assert not bridge._thread.is_alive()
        # _thread is set (to the now-dead thread) but _loop never was: a
        # later call must still refuse with "not called", not reach the
        # loop that was never built.
        assert bridge._loop is None
        with pytest.raises(RuntimeError, match=r"^Bridge\.start\(\) was not called$"):
            bridge.call_sync(_noop_closer)


class TestMarshallingParity:
    """A sync caller, a worker thread, and a foreign event loop all agree."""

    def test_sync_caller(self) -> None:
        bridge = started_bridge()
        try:
            assert bridge.call_sync(lambda: _identity(42)) == 42
        finally:
            bridge.close(_noop_closer)

    def test_worker_thread_caller(self) -> None:
        bridge = started_bridge()
        try:
            results: list[int] = []

            def _worker() -> None:
                results.append(asyncio.run(bridge.call(lambda: _identity(2))))

            thread = threading.Thread(target=_worker)
            thread.start()
            thread.join()
            assert results == [2]
        finally:
            bridge.close(_noop_closer)

    def test_foreign_event_loop_caller(self) -> None:
        bridge = started_bridge()
        try:

            async def _main() -> int:
                return await bridge.call(lambda: _identity(100))

            assert asyncio.run(_main()) == 100
        finally:
            bridge.close(_noop_closer)


class TestReentry:
    def test_a_call_from_the_bridge_thread_is_refused(self) -> None:
        bridge = started_bridge()
        try:

            async def _reenter() -> None:
                await bridge.call(_noop_closer)

            with pytest.raises(
                CustomReentryError,
                match=r"^a collaborator called back into the bridge from its own loop or thread$",
            ):
                bridge.call_sync(_reenter)
        finally:
            bridge.close(_noop_closer)

    def test_close_from_the_bridge_thread_is_refused(self) -> None:
        """The bridge's own thread also "has a running loop" -- re-entry still wins (precedence)."""
        bridge = started_bridge()
        try:

            async def _reenter_close() -> None:
                bridge.close(_noop_closer)

            with pytest.raises(
                CustomReentryError, match=r"^close\(\) called from the bridge's own loop or thread$"
            ):
                bridge.call_sync(_reenter_close)
        finally:
            bridge.close(_noop_closer)

    def test_open_from_any_bridge_thread_is_refused_before_the_event_loop_check(self) -> None:
        """A collaborator opening a resource from a bridge thread gets re-entry, not event-loop."""
        bridge = started_bridge()
        other = make_bridge()
        try:

            async def _open_from_here() -> None:
                other.open(_produce_resource, _prepare_nothing, _close_nothing)

            with pytest.raises(
                CustomReentryError, match=r"^open\(\) called from a bridge's own loop or thread$"
            ):
                bridge.call_sync(_open_from_here)
            assert other._thread is None, "the refused open started a bridge anyway"
        finally:
            bridge.close(_noop_closer)


class TestEventLoopGuard:
    """``open``/``close`` from a thread -- other than a bridge's own -- with a running loop."""

    def test_close_on_a_thread_with_a_running_loop_is_refused_and_touches_nothing(self) -> None:
        bridge = started_bridge()
        try:

            async def _try_close() -> None:
                bridge.close(_noop_closer)

            with pytest.raises(
                CustomEventLoopError,
                match=r"^close\(\) called from a thread with a running event loop$",
            ):
                asyncio.run(_try_close())

            # Nothing was touched: the bridge is still open and usable.
            assert bridge.call_sync(lambda: _identity(7)) == 7
        finally:
            bridge.close(_noop_closer)

    def test_open_on_a_thread_with_a_running_loop_is_refused_and_starts_nothing(self) -> None:
        bridge = make_bridge()

        async def _try_open() -> None:
            bridge.open(_produce_resource, _prepare_nothing, _close_nothing)

        with pytest.raises(
            CustomEventLoopError,
            match=r"^open\(\) called from a thread with a running event loop$",
        ):
            asyncio.run(_try_open())
        assert bridge._thread is None

    def test_default_event_loop_error_type(self) -> None:
        bridge: Bridge[str] = Bridge()
        bridge.start()
        bridge.open_gate()
        try:

            async def _try_close() -> None:
                bridge.close(_noop_closer)

            with pytest.raises(BridgeOnEventLoopError):
                asyncio.run(_try_close())
        finally:
            bridge.close(_noop_closer)


class TestConcurrencyIsNotTheBridgesOwn:
    """The bridge introduces no error or contention of its own."""

    def test_concurrent_calls_do_not_raise_a_bridge_error(self) -> None:
        bridge = started_bridge()
        try:

            async def _yield_and_return(i: int) -> int:
                await asyncio.sleep(0)
                return i

            async def _main() -> list[int]:
                return await asyncio.gather(
                    *(bridge.call(functools.partial(_yield_and_return, i)) for i in range(20))
                )

            assert asyncio.run(_main()) == list(range(20))
        finally:
            bridge.close(_noop_closer)


class TestCancellation:
    def test_cancelling_a_call_cancels_its_task_and_leaves_the_loop_usable(self) -> None:
        bridge = started_bridge()
        try:
            call_started = threading.Event()
            task_cancelled = threading.Event()

            async def _held() -> int:
                call_started.set()
                try:
                    await _wait_forever()
                except asyncio.CancelledError:
                    task_cancelled.set()
                    raise
                return 1

            async def _main() -> int:
                task = asyncio.ensure_future(bridge.call(_held))
                await asyncio.to_thread(call_started.wait)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                return await bridge.call(lambda: _identity(7))

            assert asyncio.run(_main()) == 7
            assert task_cancelled.wait(timeout=5), "the cancellation never reached the task"
        finally:
            bridge.close(_noop_closer)

    def test_a_call_cancelled_before_its_task_could_start_never_runs(self) -> None:
        """Cancelled while queued behind a loop-blocking call: never started, still drained."""
        bridge = started_bridge()
        hog_started = threading.Event()
        release_hog = threading.Event()
        ran: list[str] = []

        async def _hog() -> None:
            hog_started.set()
            # A synchronous block of the loop itself, held until released.
            release_hog.wait()

        async def _never() -> None:
            ran.append("ran")

        hog = threading.Thread(target=lambda: bridge.call_sync(_hog))
        hog.start()
        assert hog_started.wait(timeout=5)

        async def _cancel_while_queued() -> None:
            task = asyncio.ensure_future(bridge.call(_never))
            # One yield: the call task runs up to its await -- admitted and
            # submitted, but its own task cannot start behind the hog.
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_cancel_while_queued())
        assert len(bridge._in_flight) == 2, "the cancelled call must stay counted until it departs"

        release_hog.set()
        hog.join(timeout=5)
        bridge.close(_noop_closer)
        assert ran == []
        assert bridge._in_flight == set()

    def test_a_call_cancelled_on_the_loop_reaches_its_caller_as_a_cancellation(self) -> None:
        """Not cancelled by its caller: the task itself ended cancelled on the bridge loop."""
        bridge = started_bridge()
        try:

            async def _cancelled_on_the_loop() -> None:
                raise asyncio.CancelledError

            with pytest.raises(concurrent.futures.CancelledError):
                bridge.call_sync(_cancelled_on_the_loop)
            assert bridge._in_flight == set()
        finally:
            bridge.close(_noop_closer)


class TestAdmissionAccounting:
    """Admission registers a call once and it departs exactly once, however it fails."""

    def test_a_raising_coroutine_factory_leaves_nothing_in_flight(self) -> None:
        bridge = started_bridge()
        try:

            def _raising_factory() -> Coroutine[object, object, None]:
                msg = "factory boom"
                raise RuntimeError(msg)

            with pytest.raises(RuntimeError, match="factory boom"):
                bridge.call_sync(_raising_factory)
            assert bridge._in_flight == set()
        finally:
            bridge.close(_noop_closer)

    def test_a_reentrant_call_is_refused_before_it_is_admitted(self) -> None:
        bridge = started_bridge()
        try:
            counts: list[int] = []

            async def _sync_reenter_on_the_bridge_loop() -> None:
                counts.append(len(bridge._in_flight))
                with pytest.raises(CustomReentryError):
                    bridge.call_sync(_noop_closer)
                counts.append(len(bridge._in_flight))

            bridge.call_sync(_sync_reenter_on_the_bridge_loop)
            # Only the outer call's own admission -- the refused inner call
            # never registered at all.
            assert counts == [1, 1], counts
        finally:
            bridge.close(_noop_closer)

    def test_a_call_admitted_just_before_the_loop_died_gets_the_died_error(self) -> None:
        """Submitted onto a loop already closed: the future keeps the died error death set.

        A class-3 regression test: the loop dies of a collaborator's
        interrupt. That death already emptied the in-flight set, so this test
        says nothing about deregistration after a refused submission -- the
        live-bridge test below does.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        bridge_thread = bridge._thread

        def _factory_that_lets_the_loop_die_first() -> Coroutine[object, object, int]:
            # Runs after admission, before submission.
            inject_collaborator(bridge, _raise(KeyboardInterrupt))
            bridge_thread.join(timeout=5)
            assert not bridge_thread.is_alive()
            return _identity(1)

        with pytest.raises(CustomDiedError) as excinfo:
            bridge.call_sync(_factory_that_lets_the_loop_die_first)
        assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)

    def test_a_submission_the_live_loop_refuses_leaves_the_in_flight_set_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ordinary refusal on a live bridge: the call is released and deregistered."""
        bridge = started_bridge()
        held_started = threading.Event()
        release_held = threading.Event()

        async def _held_call() -> None:
            held_started.set()
            await asyncio.to_thread(release_held.wait)

        async def _refused_call() -> int:
            return 1

        held = threading.Thread(target=lambda: bridge.call_sync(_held_call))
        held.start()
        try:
            assert held_started.wait(timeout=5)
            before = set(bridge._in_flight)
            assert len(before) == 1
            refused = refuse_submissions(monkeypatch, of="_refused_call")
            with pytest.raises(RuntimeError, match="the loop refused the submission"):
                bridge.call_sync(_refused_call)
            assert refused == [_refused_call.__qualname__]
            assert not bridge._dead
            assert bridge._in_flight == before
        finally:
            release_held.set()
            held.join(timeout=5)
            stop_retained_loop(bridge)

    def test_a_task_factory_refusing_a_call_releases_its_caller_and_deregisters_it(
        self,
    ) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None

        async def _refused_call() -> int:
            return 1

        try:
            refused = refuse_tasks(bridge._loop, of="_refused_call")
            outcomes: list[object] = []
            caller = run_in_thread(lambda: bridge.call_sync(_refused_call), outcomes)
            caller.join(timeout=5)
            assert not caller.is_alive(), "the caller was left waiting"
            assert refused == [_refused_call.__qualname__]
            assert bridge._in_flight == set()
            assert len(outcomes) == 1
            assert isinstance(outcomes[0], RuntimeError)
            assert str(outcomes[0]) == "the task factory refused it"
            # The loop is still usable for everything else.
            assert bridge.call_sync(lambda: _identity(2)) == 2
        finally:
            stop_retained_loop(bridge)

    def test_a_task_factory_cancelling_a_call_releases_its_caller_as_a_cancellation(
        self,
    ) -> None:
        """Delivered exactly as a call whose task ended cancelled: the future is cancelled.

        Nothing is left in flight, so a later close completes.
        """
        bridge = started_bridge()
        assert bridge._loop is not None
        assert bridge._thread is not None

        async def _cancelled_call() -> int:
            return 1

        refused = refuse_tasks(bridge._loop, of="_cancelled_call", cancelled=True)
        outcomes: list[object] = []
        caller = run_in_thread(lambda: bridge.call_sync(_cancelled_call), outcomes)
        caller.join(timeout=5)
        assert not caller.is_alive(), "the caller was left waiting"
        assert refused == [_cancelled_call.__qualname__]
        assert bridge._in_flight == set()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], concurrent.futures.CancelledError)

        close_outcomes: list[object] = []
        closing = run_in_thread(lambda: bridge.close(_noop_closer), close_outcomes)
        closing.join(timeout=5)
        assert not closing.is_alive(), "close() never completed"
        assert close_outcomes == [None]
        assert not bridge._thread.is_alive()


class TestSettling:
    """Every completer checks first; one that loses the race keeps the first outcome."""

    class _FutureThatLooksPendingOnce(Future[object]):
        """A future whose first ``done()`` answer is stale, as if completed just after the check."""

        def __init__(self) -> None:
            super().__init__()
            self._answered = False

        def done(self) -> bool:
            if not self._answered:
                self._answered = True
                return False
            return super().done()

    def test_failing_a_future_completed_since_the_check_keeps_its_first_outcome(self) -> None:
        fut = self._FutureThatLooksPendingOnce()
        fut.cancel()
        _settle_exception(fut, RuntimeError("late"))
        assert fut.cancelled()

    def test_delivering_to_a_future_completed_since_the_check_keeps_its_first_outcome(self) -> None:
        bridge = make_bridge()
        loop = asyncio.new_event_loop()
        try:
            task = loop.create_task(_identity(5))
            loop.run_until_complete(task)
        finally:
            loop.close()
        fut = self._FutureThatLooksPendingOnce()
        fut.cancel()
        bridge._deliver(fut, task)
        assert fut.cancelled()


class TestAdmissionAndClose:
    """The shutdown contract: admission, draining, and repeated/concurrent close."""

    def test_call_before_open_gate_is_refused_without_touching_anything(self) -> None:
        bridge = make_bridge()
        bridge.start()
        try:
            with pytest.raises(CustomClosedError, match=r"^the store is closed$"):
                bridge.call_sync(_noop_closer)
            assert bridge._in_flight == set()
        finally:
            bridge.close(_noop_closer)

    def test_call_after_close_is_refused(self) -> None:
        bridge = started_bridge()
        bridge.close(_noop_closer)
        with pytest.raises(CustomClosedError):
            bridge.call_sync(_noop_closer)

    def test_a_death_landing_right_at_the_closers_own_submission_leaks_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Close's own two early dead-checks can both still see ``False``.

        Pins the gap after them shut: a death landing inside the
        submission call itself -- the same moment ``_track_and_submit``'s
        own locked check would see it -- must still end up with nothing
        left in ``_in_flight``, exactly as a death noticed earlier would.

        Expected: nothing is left in ``_in_flight`` after the death.
        Source: the bridge's documented contract: a death at any point
        after admission must still leave nothing in-flight.
        """
        bridge = started_bridge()
        original_track_and_submit = bridge._track_and_submit

        def _die_then_submit(
            coro_factory: Callable[[], Coroutine[object, object, None]], *, admitted: bool
        ) -> Future[None]:
            if not admitted:
                bridge._mark_dead(RuntimeError("died right at the closer's own submission"))
            return original_track_and_submit(coro_factory, admitted=admitted)

        monkeypatch.setattr(bridge, "_track_and_submit", _die_then_submit)

        with pytest.raises(CustomDiedError, match=r"^the bridge's own loop has already ended$"):
            bridge.close(_noop_closer)
        assert bridge._in_flight == set()

        assert bridge._loop is not None
        bridge._loop.call_soon_threadsafe(bridge._shutdown_signal.set)
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

    def test_admitted_call_still_running_completes_before_the_closer_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = started_bridge()
        events: list[str] = []
        call_started = threading.Event()
        release_call = threading.Event()

        async def _running() -> None:
            call_started.set()
            await asyncio.to_thread(release_call.wait)
            events.append("call-finished")

        async def _closer() -> None:
            events.append("closer-ran")

        caller = threading.Thread(target=lambda: bridge.call_sync(_running))
        caller.start()
        assert call_started.wait(timeout=5)

        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        closing = threading.Thread(target=lambda: bridge.close(_closer))
        closing.start()
        assert draining.wait(timeout=5)
        assert events == []

        release_call.set()
        closing.join(timeout=5)
        caller.join(timeout=5)
        assert events == ["call-finished", "closer-ran"]

    def test_admitted_call_still_queued_completes_before_the_closer_runs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Admitted before close began, but queued behind a call blocking the loop itself.

        The blocking call holds the loop synchronously until the test
        releases it -- no bounded window: the queued call cannot have
        started when close begins draining, however the threads are
        scheduled. Once it does start, it suspends on a second hold, so the
        closer -- queued on the loop right behind it -- would run in that
        gap unless close waits for the queued call to *finish*, not merely
        to start.
        """
        bridge = started_bridge()
        events: list[str] = []
        hog_started = threading.Event()
        release_hog = threading.Event()
        queued_admitted = threading.Event()
        queued_started = threading.Event()
        release_queued = threading.Event()

        async def _hog() -> None:
            hog_started.set()
            release_hog.wait()  # blocks the loop itself, not merely this task
            events.append("hog-finished")

        async def _queued() -> None:
            events.append("queued-started")
            queued_started.set()
            await asyncio.to_thread(release_queued.wait)
            events.append("queued-finished")

        def _queued_factory() -> Coroutine[object, object, None]:
            # Called right after this call's admission, in its caller's thread.
            queued_admitted.set()
            return _queued()

        async def _closer() -> None:
            events.append("closer-ran")

        hog = threading.Thread(target=lambda: bridge.call_sync(_hog))
        hog.start()
        assert hog_started.wait(timeout=5)
        queued = threading.Thread(target=lambda: bridge.call_sync(_queued_factory))
        queued.start()
        assert queued_admitted.wait(timeout=5)

        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        closing = threading.Thread(target=lambda: bridge.close(_closer))
        closing.start()
        assert draining.wait(timeout=5)
        assert events == []

        release_hog.set()
        assert queued_started.wait(timeout=5)
        release_queued.set()
        closing.join(timeout=5)
        hog.join(timeout=5)
        queued.join(timeout=5)
        assert events == ["hog-finished", "queued-started", "queued-finished", "closer-ran"]

    def test_thread_stays_alive_after_a_raising_close_since_the_loop_is_left_running(self) -> None:
        """Unlike a normal close, a raising close never stops the loop or joins the thread."""
        bridge = started_bridge()

        async def _failing_closer() -> None:
            msg = "boom"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="boom"):
            bridge.close(_failing_closer)
        assert bridge._thread is not None
        assert bridge._thread.is_alive()
        # Still serving: the loop runs a callback after the failed close.
        ran = threading.Event()
        assert bridge._loop is not None
        bridge._loop.call_soon_threadsafe(ran.set)
        assert ran.wait(timeout=5)
        stop_retained_loop(bridge)

    def test_second_close_returns_none_without_raising_again(self) -> None:
        bridge = started_bridge()

        async def _failing_closer() -> None:
            msg = "boom"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="boom"):
            bridge.close(_failing_closer)
        assert returned(lambda: bridge.close(_noop_closer)) is None
        stop_retained_loop(bridge)

    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_an_interrupted_first_close_still_finishes_on_its_closer_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A real SIGINT in the first close's wait: re-raised at once; closing carries on.

        A class-3 regression test of best-effort behaviour, not a guarantee:
        here the closer thread drains, runs the closer and tears the loop
        down without the interrupted caller, and a second close waits for
        that and returns ``None`` only once the closer has actually run.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        call_started = threading.Event()
        release_call = threading.Event()
        closer_ran = threading.Event()

        async def _held_call() -> None:
            call_started.set()
            await asyncio.to_thread(release_call.wait)

        async def _closer() -> None:
            closer_ran.set()

        outcomes: list[object] = []
        caller = run_in_thread(lambda: bridge.call_sync(_held_call), outcomes)
        assert call_started.wait(timeout=5)

        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        with (
            sigint_to_main_thread_when(draining, waiting_in="close"),
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.close(_closer)
        assert not closer_ran.is_set(), "the interrupt was meant to land while still draining"

        release_call.set()
        assert returned(lambda: bridge.close(_noop_closer)) is None
        assert closer_ran.is_set()
        assert not bridge._thread.is_alive()
        caller.join(timeout=5)
        assert outcomes == [None]

    def test_an_interrupt_on_the_closer_thread_is_delivered_to_the_first_closer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Recorded as the close's outcome, never re-raised on the closer thread itself.

        A class-3 regression test of current behaviour, not a recovery
        guarantee: the closer thread has no caller of its own, so the
        interrupt reaches the caller that asked for the close.
        """
        bridge = started_bridge()
        raised_on: list[str] = []

        def _interrupted_drain() -> None:
            raised_on.append(threading.current_thread().name)
            raise KeyboardInterrupt

        monkeypatch.setattr(bridge, "_wait_drained", _interrupted_drain)
        with (
            recorded_thread_exceptions() as thread_exceptions,
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.close(_noop_closer)
        assert raised_on == ["engrava-integrations-closer"]
        assert thread_exceptions == []
        stop_retained_loop(bridge)

    def test_concurrent_close_waits_for_the_first_and_returns_none(self) -> None:
        bridge = started_bridge()
        closer_started = threading.Event()
        release_closer = threading.Event()
        closer_finished = threading.Event()

        async def _held_closer() -> None:
            closer_started.set()
            await asyncio.to_thread(release_closer.wait)
            closer_finished.set()

        def _second_close() -> tuple[object, bool]:
            result = returned(lambda: bridge.close(_noop_closer))
            return result, closer_finished.is_set()

        first_outcomes: list[object] = []
        second_outcomes: list[object] = []
        first = run_in_thread(lambda: bridge.close(_held_closer), first_outcomes)
        assert closer_started.wait(timeout=5)
        second = run_in_thread(_second_close, second_outcomes)
        release_closer.set()
        first.join(timeout=5)
        second.join(timeout=5)
        assert first_outcomes == [None]
        # None, and only once the first close's closer had actually finished.
        assert second_outcomes == [(None, True)]

    def test_the_closer_thread_is_a_daemon(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A non-daemon closer thread would keep the process alive after close() returns.

        Expected: the closer thread is created as a daemon thread.
        Source: the bridge's documented contract: close() must not
        keep the process alive on its own.
        """
        bridge = started_bridge()
        captured: list[threading.Thread] = []
        original_start = threading.Thread.start

        def _start(thread: threading.Thread) -> None:
            if thread.name == "engrava-integrations-closer":
                captured.append(thread)
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", _start)
        bridge.close(_noop_closer)
        assert len(captured) == 1
        assert captured[0].daemon is True

    @pytest.mark.parametrize("failure", ["construct", "start"])
    def test_a_closer_thread_that_cannot_be_provided_runs_the_sequence_inline(
        self, monkeypatch: pytest.MonkeyPatch, failure: str
    ) -> None:
        """An ordinary failure to get the closer thread: the first close runs the sequence itself.

        The resource is still closed -- on the bridge loop -- and the loop is
        torn down; later closes return ``None``.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        bridge_thread = bridge._thread
        closed_on: list[threading.Thread] = []

        async def _closer() -> None:
            closed_on.append(threading.current_thread())

        if failure == "construct":

            class _RefusingThread(threading.Thread):
                def __init__(
                    self,
                    *args: Any,  # noqa: ANN401 -- a real forward has to accept whatever arrives
                    **kwargs: Any,  # noqa: ANN401 -- ditto; this wrapper copies no callee default
                ) -> None:
                    if kwargs.get("name") == "engrava-integrations-closer":
                        msg = "can't create new thread"
                        raise RuntimeError(msg)
                    super().__init__(*args, **kwargs)

            monkeypatch.setattr(threading, "Thread", _RefusingThread)
        else:
            original_start = threading.Thread.start

            def _start(thread: threading.Thread) -> None:
                if thread.name == "engrava-integrations-closer":
                    msg = "can't start new thread"
                    raise RuntimeError(msg)
                original_start(thread)

            monkeypatch.setattr(threading.Thread, "start", _start)

        assert returned(lambda: bridge.close(_closer)) is None
        assert closed_on == [bridge_thread]
        assert not bridge_thread.is_alive()
        assert returned(lambda: bridge.close(_noop_closer)) is None

    @pytest.mark.parametrize("refusal", ["loop", "task_factory"])
    def test_a_close_whose_resource_close_never_ran_is_not_counted_as_a_close(
        self, monkeypatch: pytest.MonkeyPatch, refusal: str
    ) -> None:
        """The loop refuses the resource's close: the first closer is told it never ran.

        Not reported as success, and not treated like a close that ran and
        raised: the loop is still running, no call is admitted, and a later
        close tries again -- and this time closes the resource.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        assert bridge._loop is not None
        bridge_thread = bridge._thread
        closed_on: list[threading.Thread] = []

        async def _closer() -> None:
            closed_on.append(threading.current_thread())

        if refusal == "loop":
            refused = refuse_submissions(monkeypatch, of="_run_closer")
        else:
            refused = refuse_tasks(bridge._loop, of="_run_closer")

        with pytest.raises(
            RuntimeError,
            match=r"^the resource's own close never ran, so it is still open "
            r"\(calling close\(\) again tries again\): ",
        ) as excinfo:
            bridge.close(_closer)
        assert closed_on == []
        assert len(refused) == 1
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert bridge_thread.is_alive()
        assert bridge._close_attempt is None
        with pytest.raises(CustomClosedError):
            bridge.call_sync(lambda: _identity(1))

        assert returned(lambda: bridge.close(_closer)) is None
        assert closed_on == [bridge_thread]
        assert not bridge_thread.is_alive()

    def test_a_death_that_lands_before_the_closers_task_ever_runs_is_the_died_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Unlike a refused submission, a dead loop is never "still open".

        The collaborator's raise is enqueued from inside the closer's own
        submission -- strictly before its task's own start callback, since
        both are queued from this same thread in that order -- so the loop
        ends it before ``_run_closer`` ever runs: the resource's close
        never started, exactly as a refused submission leaves it, but here
        the loop itself is gone, so the first closer gets the died error,
        not told it is still open.

        Expected: the first closer gets the died error, not "still
        open".
        Source: the bridge's documented contract: a dead loop is never
        "still open".
        """
        bridge = started_bridge()
        original_track_and_submit = bridge._track_and_submit

        def _raise_keyboard_interrupt() -> None:
            raise KeyboardInterrupt

        def _kill_the_loop_before_the_closer_starts(
            coro_factory: Callable[[], Coroutine[object, object, None]], *, admitted: bool
        ) -> Future[None]:
            if not admitted:
                assert bridge._loop is not None
                bridge._loop.call_soon_threadsafe(_raise_keyboard_interrupt)
            return original_track_and_submit(coro_factory, admitted=admitted)

        monkeypatch.setattr(bridge, "_track_and_submit", _kill_the_loop_before_the_closer_starts)

        with pytest.raises(CustomDiedError) as excinfo:
            bridge.close(_noop_closer)
        assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)

        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

    def test_every_closer_waiting_on_a_close_that_never_ran_is_told_it_is_still_open(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Not only the first closer: ``None`` would tell a waiting closer it was closed.

        A later closer joins the attempt while it is still draining; the
        loop then refuses the resource's close. Both closers get the error,
        each its own instance; a close after that starts a fresh attempt.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        bridge_thread = bridge._thread
        held_started = threading.Event()
        release_held = threading.Event()
        closed_on: list[threading.Thread] = []

        async def _held_call() -> None:
            held_started.set()
            await asyncio.to_thread(release_held.wait)

        async def _closer() -> None:
            closed_on.append(threading.current_thread())

        held_outcomes: list[object] = []
        held = run_in_thread(lambda: bridge.call_sync(_held_call), held_outcomes)
        assert held_started.wait(timeout=5)

        refused = refuse_submissions(monkeypatch, of="_run_closer")
        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        waiter_joined = threading.Event()
        original_begin_close = bridge._begin_close

        def _begin_close(
            closer: Callable[[], Coroutine[object, object, None]],
        ) -> tuple[object, bool]:
            attempt, first = original_begin_close(closer)
            if not first:
                waiter_joined.set()
            return attempt, first

        monkeypatch.setattr(bridge, "_begin_close", _begin_close)

        first_outcomes: list[object] = []
        waiter_outcomes: list[object] = []
        first = run_in_thread(lambda: bridge.close(_closer), first_outcomes)
        assert draining.wait(timeout=5)
        waiter = run_in_thread(lambda: bridge.close(_closer), waiter_outcomes)
        assert waiter_joined.wait(timeout=5)
        release_held.set()
        first.join(timeout=5)
        waiter.join(timeout=5)
        held.join(timeout=5)

        assert closed_on == []
        assert len(refused) == 1
        assert held_outcomes == [None]
        assert len(first_outcomes) == 1
        assert len(waiter_outcomes) == 1
        for outcome in (first_outcomes[0], waiter_outcomes[0]):
            assert isinstance(outcome, RuntimeError)
            assert str(outcome).startswith(
                "the resource's own close never ran, so it is still open "
                "(calling close() again tries again): "
            )
            assert str(outcome.__cause__) == "the loop refused the submission"
        assert waiter_outcomes[0] is not first_outcomes[0]
        assert str(waiter_outcomes[0]) == str(first_outcomes[0])

        # A close after the failed attempt starts a fresh one, and closes.
        assert returned(lambda: bridge.close(_closer)) is None
        assert closed_on == [bridge_thread]
        assert not bridge_thread.is_alive()

    def test_a_closer_factory_that_raises_never_ran_the_close_so_a_later_close_tries_again(
        self,
    ) -> None:
        bridge = started_bridge()
        assert bridge._thread is not None

        def _raising_closer_factory() -> Coroutine[object, object, None]:
            msg = "closer factory failed"
            raise RuntimeError(msg)

        with pytest.raises(
            RuntimeError,
            match=r"^the resource's own close never ran, so it is still open "
            r"\(calling close\(\) again tries again\): ",
        ) as excinfo:
            bridge.close(_raising_closer_factory)
        assert str(excinfo.value.__cause__) == "closer factory failed"
        assert bridge._thread.is_alive()
        assert returned(lambda: bridge.close(_noop_closer)) is None
        assert not bridge._thread.is_alive()

    def test_the_close_outcome_is_published_only_after_the_loop_teardown_finished(self) -> None:
        """Neither the first nor a later close returns while the teardown is still running."""
        bridge = started_bridge()
        assert bridge._thread is not None
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()
        leftovers: list[asyncio.Task[None]] = []

        async def _leftover_with_a_slow_cleanup() -> None:
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                cleanup_started.set()
                await asyncio.to_thread(release_cleanup.wait)
                raise

        async def _closer() -> None:
            leftovers.append(
                asyncio.get_running_loop().create_task(_leftover_with_a_slow_cleanup())
            )

        first_outcomes: list[object] = []
        second_outcomes: list[object] = []
        first = run_in_thread(lambda: bridge.close(_closer), first_outcomes)
        try:
            # The teardown is now inside the leftover's held cleanup.
            assert cleanup_started.wait(timeout=5)
            attempt = bridge._close_attempt
            assert attempt is not None
            assert not attempt.done.is_set(), "the outcome was published before the teardown"
            second = run_in_thread(lambda: bridge.close(_noop_closer), second_outcomes)
            assert first_outcomes == []
        finally:
            release_cleanup.set()
        first.join(timeout=5)
        second.join(timeout=5)
        assert first_outcomes == [None]
        assert second_outcomes == [None]
        assert not bridge._thread.is_alive()


class TestClosingWithABackgroundTask:
    """A closer that raises may still leave a task of its own running on the loop.

    The resource's own close can bound its wait and raise while its
    physical cleanup keeps running in the background. The rule here: the
    loop is left running, on purpose, rather than stopped out from under
    that task -- the error still reaches the caller at once, without
    waiting for it.
    """

    def test_the_error_arrives_at_once_and_the_background_task_still_finishes(self) -> None:
        bridge = started_bridge()
        release_background = threading.Event()
        background_finished = threading.Event()
        background_tasks: list[asyncio.Task[None]] = []

        async def _background_task() -> None:
            await asyncio.to_thread(release_background.wait)
            background_finished.set()

        async def _closer() -> None:
            # Mirrors the floor core's own pattern: close bounds its own
            # wait, raises, and leaves its physical cleanup running.
            background_tasks.append(asyncio.get_running_loop().create_task(_background_task()))
            msg = "simulated bounded-wait failure, physical close still running"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="simulated bounded-wait failure"):
            bridge.close(_closer)
        # The error arrived while the background task was still held.
        assert not background_finished.is_set()

        release_background.set()
        assert background_finished.wait(timeout=5)
        assert not background_tasks[0].cancelled()
        assert bridge._thread is not None
        assert bridge._thread.is_alive()
        stop_retained_loop(bridge)

    def test_a_second_closer_returns_once_the_first_raised_not_once_its_background_task_ends(
        self,
    ) -> None:
        bridge = started_bridge()
        release_background = threading.Event()
        background_tasks: list[asyncio.Task[bool]] = []

        async def _closer() -> None:
            background_tasks.append(
                asyncio.get_running_loop().create_task(asyncio.to_thread(release_background.wait))
            )
            msg = "simulated quarantine-style failure"
            raise RuntimeError(msg)

        with pytest.raises(RuntimeError, match="simulated quarantine-style failure"):
            bridge.close(_closer)

        # Returns while the background task is still held -- had it waited
        # for that task, this call would never return before the release.
        assert returned(lambda: bridge.close(_noop_closer)) is None
        assert not background_tasks[0].done()

        release_background.set()
        stop_retained_loop(bridge)


class TestNormalCloseCancelsALeftoverTask:
    """Runner teardown -- not a copy of it -- cancels whatever is left on the loop."""

    def test_a_task_still_on_the_loop_after_a_normal_close_is_cancelled(self) -> None:
        bridge = started_bridge()
        leftover_cancelled = threading.Event()
        leftovers: list[asyncio.Task[None]] = []

        async def _leftover() -> None:
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                leftover_cancelled.set()
                raise

        async def _closer() -> None:
            leftovers.append(asyncio.get_running_loop().create_task(_leftover()))

        bridge.close(_closer)  # a normal, non-raising close
        assert leftover_cancelled.is_set()
        assert bridge._thread is not None
        assert not bridge._thread.is_alive()


class TestTeardownFailure:
    """An exception from the Runner's own teardown is returned, never left unhandled."""

    @pytest.mark.parametrize("exception_type", [SystemExit, KeyboardInterrupt])
    def test_a_teardown_failure_reaches_the_first_closer(
        self, exception_type: type[BaseException]
    ) -> None:
        bridge = started_bridge()
        leftovers: list[asyncio.Task[None]] = []

        async def _leftover_raising_when_cancelled() -> None:
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                raise exception_type from None

        async def _closer() -> None:
            leftovers.append(
                asyncio.get_running_loop().create_task(_leftover_raising_when_cancelled())
            )

        with recorded_thread_exceptions() as thread_exceptions:
            with pytest.raises(exception_type):
                bridge.close(_closer)
            assert returned(lambda: bridge.close(_noop_closer)) is None
        assert thread_exceptions == []
        assert bridge._thread is not None
        assert not bridge._thread.is_alive()

    def test_an_ordinary_teardown_failure_reaches_the_first_closer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An ordinary failure: the operating system refuses the thread the teardown needs.

        The loop's default executor exists once a call has used it, and the
        Runner's teardown shuts it down on a thread of its own. Refusing that
        thread makes the teardown raise an ordinary ``RuntimeError``.
        """
        bridge = started_bridge()
        assert bridge._loop is not None
        assert bridge._thread is not None

        async def _use_the_default_executor() -> None:
            await asyncio.to_thread(lambda: None)

        bridge.call_sync(_use_the_default_executor)
        original_start = threading.Thread.start

        def _start(thread: threading.Thread) -> None:
            if getattr(getattr(thread, "_target", None), "__name__", None) == "_do_shutdown":
                msg = "cannot start executor shutdown thread"
                raise RuntimeError(msg)
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", _start)
        with (
            recorded_thread_exceptions() as thread_exceptions,
            pytest.raises(RuntimeError, match="cannot start executor shutdown thread"),
        ):
            bridge.close(_noop_closer)
        assert thread_exceptions == []
        assert not bridge._thread.is_alive()
        assert bridge._loop.is_closed()

    def test_a_failed_opens_teardown_failure_rides_on_the_original_exception(self) -> None:
        bridge = make_bridge()
        leftovers: list[asyncio.Task[None]] = []

        async def _leftover_raising_when_cancelled() -> None:
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                raise SystemExit from None

        async def _failing_open() -> str:
            leftovers.append(
                asyncio.get_running_loop().create_task(_leftover_raising_when_cancelled())
            )
            msg = "open failed"
            raise ValueError(msg)

        with (
            recorded_thread_exceptions() as thread_exceptions,
            pytest.raises(ValueError, match="open failed") as excinfo,
        ):
            bridge.open(_failing_open, _prepare_nothing, _close_nothing)
        assert thread_exceptions == []
        notes = getattr(excinfo.value, "__notes__", [])
        assert any("tearing down the bridge also raised" in note for note in notes), notes
        assert bridge._thread is not None
        assert not bridge._thread.is_alive()


class TestOpen:
    """The open step, at the bridge level: whatever the adapter's own tests cannot reach."""

    def test_a_successful_open_returns_the_resource_and_admits_calls(self) -> None:
        bridge = make_bridge()
        resource = bridge.open(_produce_resource, _prepare_nothing, _close_nothing)
        try:
            assert resource == "resource"
            assert bridge.call_sync(lambda: _identity(3)) == 3
        finally:
            bridge.close(_noop_closer)

    def test_a_prepare_raising_keyboard_interrupt_closes_the_resource_then_the_bridge_dies(
        self,
    ) -> None:
        """A class-3 regression test: best effort closes the resource before the loop dies."""
        bridge = make_bridge()
        closed: list[str] = []

        async def _interrupting_prepare(resource: str) -> None:
            raise KeyboardInterrupt

        async def _recording_close(resource: str) -> None:
            closed.append(resource)

        with recorded_thread_exceptions() as thread_exceptions:
            with pytest.raises(CustomDiedError, match=r"^the bridge's own loop ended$") as excinfo:
                bridge.open(_produce_resource, _interrupting_prepare, _recording_close)
            assert bridge._thread is not None
            bridge._thread.join(timeout=5)
        assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)
        assert closed == ["resource"]
        assert thread_exceptions == []
        assert not bridge._thread.is_alive()

    def test_a_death_at_the_open_steps_own_submission_does_not_also_ask_the_loop_to_stop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dead loop already stopped itself; the opener must not also tell it to.

        Unlike the loop-refused or cancelled cases above, nothing here is
        left for ``_stop_after_failed_open`` to do -- the death already
        ended the loop, on its own thread, by its own, unrelated path.

        Expected: the opener is released as for a death; the
        already-dead loop is not asked to stop a second time.
        Source: the bridge's documented contract: a death ends the
        loop once; nothing else may ask it to stop again.
        """
        bridge = make_bridge()
        original_track_and_submit = bridge._track_and_submit

        def _die_then_submit(
            coro_factory: Callable[[], Coroutine[object, object, str]], *, admitted: bool
        ) -> Future[str]:
            if not admitted:
                bridge._mark_dead(RuntimeError("died at the open step's own submission"))
            return original_track_and_submit(coro_factory, admitted=admitted)

        monkeypatch.setattr(bridge, "_track_and_submit", _die_then_submit)

        stop_calls: list[BaseException] = []
        original_stop = bridge._stop_after_failed_open

        def _stop_after_failed_open(exc: BaseException) -> None:
            stop_calls.append(exc)
            original_stop(exc)

        monkeypatch.setattr(bridge, "_stop_after_failed_open", _stop_after_failed_open)

        with pytest.raises(CustomDiedError):
            bridge.open(_produce_resource, _prepare_nothing, _close_nothing)
        assert stop_calls == []

        # The death was only ever logical (set directly, above): the real
        # loop and thread are still running and need a real shutdown.
        assert bridge._loop is not None
        bridge._loop.call_soon_threadsafe(bridge._shutdown_signal.set)
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

    def test_handing_an_open_to_a_bridge_that_already_ended_does_nothing(self) -> None:
        """An interrupted opener whose loop already closed has nothing left to hand over."""
        bridge = make_bridge()

        async def _failing_open() -> str:
            msg = "open failed"
            raise ValueError(msg)

        with pytest.raises(ValueError, match="open failed"):
            bridge.open(_failing_open, _prepare_nothing, _close_nothing)
        assert bridge._loop is not None
        assert bridge._loop.is_closed()
        bridge._hand_open_to_the_bridge(_close_nothing)


class TestFailedOpenStopsTheBridge:
    """Every ordinary end of a failed open step -- even one never run -- stops the bridge.

    Each open runs on a worker thread under a watchdog: the defect these
    guard against is an opener left waiting on a bridge nobody told to stop.
    """

    @staticmethod
    def _open_under_watchdog(
        bridge: Bridge[str],
        open_resource: Callable[[], Coroutine[object, object, str]],
        prepare: Callable[[str], Coroutine[object, object, None]],
        close_resource: Callable[[str], Coroutine[object, object, None]],
    ) -> object:
        outcomes: list[object] = []
        opener = run_in_thread(
            lambda: bridge.open(open_resource, prepare, close_resource), outcomes
        )
        opener.join(timeout=5)
        assert not opener.is_alive(), "open() is still waiting on a bridge never told to stop"
        assert len(outcomes) == 1
        return outcomes[0]

    @staticmethod
    def _assert_nothing_left(bridge: Bridge[str]) -> None:
        assert bridge._thread is not None
        assert not bridge._thread.is_alive()
        assert not bridge._admitting
        assert bridge._close_attempt is None, "a failed open is not a close"

    def test_a_loop_refusing_the_open_step_releases_the_opener_and_stops_the_bridge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = make_bridge()
        refused = refuse_submissions(monkeypatch, of="Bridge._open_step")
        outcome = self._open_under_watchdog(
            bridge, _produce_resource, _prepare_nothing, _close_nothing
        )
        assert refused == ["Bridge._open_step"]
        assert isinstance(outcome, RuntimeError)
        assert str(outcome) == "the loop refused the submission"
        self._assert_nothing_left(bridge)

    def test_an_open_step_cancelled_on_the_loop_releases_the_opener_and_stops_the_bridge(
        self,
    ) -> None:
        bridge = make_bridge()

        async def _cancelled_open() -> str:
            raise asyncio.CancelledError

        outcome = self._open_under_watchdog(
            bridge, _cancelled_open, _prepare_nothing, _close_nothing
        )
        assert isinstance(outcome, concurrent.futures.CancelledError)
        self._assert_nothing_left(bridge)

    def test_a_prepare_cancelled_on_the_loop_closes_the_resource_and_stops_the_bridge(
        self,
    ) -> None:
        bridge = make_bridge()
        closed: list[str] = []

        async def _cancelled_prepare(resource: str) -> None:
            raise asyncio.CancelledError

        async def _recording_close(resource: str) -> None:
            closed.append(resource)

        outcome = self._open_under_watchdog(
            bridge, _produce_resource, _cancelled_prepare, _recording_close
        )
        assert isinstance(outcome, concurrent.futures.CancelledError)
        assert closed == ["resource"]
        self._assert_nothing_left(bridge)

    def test_a_task_factory_cancelling_the_open_step_releases_the_opener_and_stops_the_bridge(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The open step's task is never created: the opener is released as for a cancelled step."""
        bridge = make_bridge()
        original_start = bridge.start
        refused: list[list[str]] = []

        def _start_then_cancel_the_open_step() -> None:
            original_start()
            assert bridge._loop is not None
            refused.append(refuse_tasks(bridge._loop, of="Bridge._open_step", cancelled=True))

        monkeypatch.setattr(bridge, "start", _start_then_cancel_the_open_step)
        outcome = self._open_under_watchdog(
            bridge, _produce_resource, _prepare_nothing, _close_nothing
        )
        assert refused == [["Bridge._open_step"]]
        assert isinstance(outcome, concurrent.futures.CancelledError)
        self._assert_nothing_left(bridge)

    def test_documents_an_opener_whose_running_loop_refuses_even_the_stop_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Documentation of current behaviour only, not part of the contract.

        asyncio defines no refusal of scheduling onto a loop that is still
        running; this patches one in. What the bridge does then is recorded
        here -- the opener is not left waiting, and its failure says the
        bridge could not be told to stop -- without asserting any end state
        of the bridge itself.
        """
        bridge = make_bridge()
        refuse_submissions(monkeypatch, of="Bridge._open_step")
        original = asyncio.base_events.BaseEventLoop.call_soon_threadsafe

        def _refusing_the_stop_request_too(
            loop: asyncio.base_events.BaseEventLoop,
            callback: Callable[..., object],
            *args: object,
            context: contextvars.Context | None = None,
        ) -> asyncio.Handle:
            if getattr(callback, "__self__", None) is bridge._shutdown_signal:
                msg = "the loop refused the stop request"
                raise RuntimeError(msg)
            return original(loop, callback, *args, context=context)

        monkeypatch.setattr(
            asyncio.base_events.BaseEventLoop,
            "call_soon_threadsafe",
            _refusing_the_stop_request_too,
        )
        outcome = self._open_under_watchdog(
            bridge, _produce_resource, _prepare_nothing, _close_nothing
        )
        assert isinstance(outcome, RuntimeError)
        notes = getattr(outcome, "__notes__", [])
        assert any(
            note
            == (
                "the bridge could not be told to stop, so its thread is left running: "
                "RuntimeError('the loop refused the stop request')"
            )
            for note in notes
        ), notes
        monkeypatch.undo()
        stop_retained_loop(bridge)


class TestAbandonedOpen:
    """An interrupt in the opener's wait: re-raised, and the bridge tries to finish the attempt.

    Class-3 regression tests of best-effort behaviour, not guarantees.
    """

    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_a_real_sigint_while_the_open_step_is_pending_hands_cleanup_to_the_bridge(
        self,
    ) -> None:
        bridge = make_bridge()
        release = threading.Event()
        open_step_started = threading.Event()
        events: list[str] = []

        async def _held_open() -> str:
            open_step_started.set()
            events.append("open-step-start")
            await asyncio.to_thread(release.wait)
            events.append("open-step-done")
            return "resource"

        async def _recording_close(resource: str) -> None:
            events.append(f"close-resource-ran:{resource}")

        with (
            sigint_to_main_thread_when(open_step_started, waiting_in="open"),
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.open(_held_open, _prepare_nothing, _recording_close)
        # The open step was still genuinely pending when the caller re-raised.
        assert events == ["open-step-start"]

        release.set()
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()
        assert events == ["open-step-start", "open-step-done", "close-resource-ran:resource"]

    @pytest.mark.real_signal
    def test_an_interrupt_noticed_only_after_the_open_step_finished_still_closes_its_result(
        self,
    ) -> None:
        """The opener's wait ends because the step finished, and only then sees the interrupt.

        ``_thread.interrupt_main`` is used here *because* it only sets a
        flag: armed while the opener is blocked, it is noticed only once the
        open step has returned and woken that wait -- so the step has
        already finished, result in hand, when the bridge learns its caller
        is gone. A real signal would interrupt the wait first instead (the
        test above).
        """
        bridge = make_bridge()
        open_step_started = threading.Event()
        interrupt_armed = threading.Event()
        closed: list[str] = []

        async def _open_once_armed() -> str:
            open_step_started.set()
            await asyncio.to_thread(interrupt_armed.wait)
            return "resource"

        async def _recording_close(resource: str) -> None:
            closed.append(resource)

        def _arm() -> None:
            assert open_step_started.wait(timeout=5)
            assert main_thread_is_blocked_in_a_wait(waiting_in="open")
            _thread.interrupt_main()
            interrupt_armed.set()

        armer = threading.Thread(target=_arm, daemon=True)
        armer.start()
        with pytest.raises(KeyboardInterrupt):
            bridge.open(_open_once_armed, _prepare_nothing, _recording_close)
        armer.join(timeout=5)

        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()
        assert closed == ["resource"]

    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_a_teardown_failure_after_an_abandoned_open_is_reported_to_the_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No open caller is left to raise to either: still reported, never unhandled.

        Expected: the teardown failure is reported to the loop's own
        handler, never left unhandled.
        Source: the bridge's documented contract: a failure with no
        caller left to raise to is still reported, never swallowed.
        """
        bridge = make_bridge()
        release = threading.Event()
        open_step_started = threading.Event()

        async def _held_open() -> str:
            open_step_started.set()
            await asyncio.to_thread(release.wait)
            return "resource"

        async def _close_resource(resource: str) -> None:
            return

        with (
            sigint_to_main_thread_when(open_step_started, waiting_in="open"),
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.open(_held_open, _prepare_nothing, _close_resource)

        reported: list[dict[str, object]] = []
        handler_installed = threading.Event()

        def _install_handler() -> None:
            assert bridge._loop is not None
            bridge._loop.set_exception_handler(lambda _loop, context: reported.append(context))
            handler_installed.set()

        assert bridge._loop is not None
        # Scheduled from this same thread, after open()'s own
        # call_soon_threadsafe(self._abandon_open, ...) above -- the loop
        # runs callbacks it is handed in that order, so this one running
        # confirms the abandon has already happened, with no sleep needed.
        bridge._loop.call_soon_threadsafe(_install_handler)
        assert handler_installed.wait(timeout=5)
        assert bridge._open_abandoned

        original_start = threading.Thread.start

        def _start(thread: threading.Thread) -> None:
            if getattr(getattr(thread, "_target", None), "__name__", None) == "_do_shutdown":
                msg = "cannot start executor shutdown thread"
                raise RuntimeError(msg)
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", _start)

        # The held open step's own asyncio.to_thread wait is what first used
        # the default executor -- the same mechanism the teardown's own
        # shutdown thread request now hits.
        release.set()
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

        teardown_reports = [
            context
            for context in reported
            if context.get("message") == "tearing down the bridge's loop raised"
        ]
        assert len(teardown_reports) == 1
        assert isinstance(teardown_reports[0]["exception"], RuntimeError)

    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_closing_an_abandoned_opens_resource_that_fails_is_reported_to_the_loop(
        self,
    ) -> None:
        """Best effort: the close's own failure finds no caller left to raise it to.

        Expected: the close's own failure is reported to the loop's
        own handler, never left unhandled.
        Source: the bridge's documented contract: a failure with no
        caller left to raise to is still reported, never swallowed.
        """
        bridge = make_bridge()
        release = threading.Event()
        open_step_started = threading.Event()

        async def _held_open() -> str:
            open_step_started.set()
            await asyncio.to_thread(release.wait)
            return "resource"

        async def _failing_close(resource: str) -> None:
            msg = "simulated abandoned-close failure"
            raise RuntimeError(msg)

        with (
            sigint_to_main_thread_when(open_step_started, waiting_in="open"),
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.open(_held_open, _prepare_nothing, _failing_close)

        reported: list[dict[str, object]] = []
        reported_once = threading.Event()
        handler_installed = threading.Event()

        def _install_handler() -> None:
            assert bridge._loop is not None

            def _handler(_loop: object, context: dict[str, object]) -> None:
                reported.append(context)
                reported_once.set()

            bridge._loop.set_exception_handler(_handler)
            handler_installed.set()

        assert bridge._loop is not None
        # Scheduled from this same thread, after open()'s own
        # call_soon_threadsafe(self._abandon_open, ...) above -- the loop
        # runs callbacks it is handed in that order, so this one running
        # confirms the abandon has already happened, with no sleep needed.
        bridge._loop.call_soon_threadsafe(_install_handler)
        assert handler_installed.wait(timeout=5)
        assert bridge._open_abandoned

        release.set()
        assert reported_once.wait(timeout=5)

        assert len(reported) == 1
        # Exact key and exact text: a renamed key or a reworded/reworked
        # message must fail this just as surely as a missing report would.
        assert reported[0]["message"] == (
            "closing a resource abandoned by an interrupted open() failed; its loop is retained"
        )
        assert isinstance(reported[0]["exception"], RuntimeError)
        assert str(reported[0]["exception"]) == "simulated abandoned-close failure"

        # A failed abandoned-close deliberately retains the loop (mirrors a
        # raising ordinary close) -- never stopped on its own, so this test
        # must stop it itself rather than leak a running thread.
        assert bridge._thread is not None
        bridge._loop.call_soon_threadsafe(bridge._shutdown_signal.set)
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()


class TestInterruptAtOpenSubmission:
    """A real SIGINT on the opener's thread while the open step is being handed to the loop.

    The opener gets the interrupt as itself -- the kept promise. The end
    state is best effort, asserted as a regression: the bridge closes what
    the step produced and shuts itself down.
    """

    @staticmethod
    def _open_interrupted_at_submission(
        bridge: Bridge[str],
        monkeypatch: pytest.MonkeyPatch,
        open_resource: Callable[[], Coroutine[object, object, str]],
        close_resource: Callable[[str], Coroutine[object, object, None]],
        phase: Callable[[Future[object]], object],
        *,
        again_at: Callable[[Callable[..., object]], bool] | None = None,
        instances: list[BaseException] | None = None,
    ) -> BaseException:
        original_start = bridge.start
        with contextlib.ExitStack() as stack:

            def _start_then_arm() -> None:
                original_start()
                assert bridge._loop is not None
                stack.enter_context(
                    real_sigint_at_submission(
                        bridge._loop,
                        of="Bridge._open_step",
                        queued=True,
                        phase=phase,
                        again_at=again_at,
                        instances=instances,
                    )
                )

            monkeypatch.setattr(bridge, "start", _start_then_arm)
            with pytest.raises(KeyboardInterrupt) as excinfo:
                bridge.open(open_resource, _prepare_nothing, close_resource)
        return excinfo.value

    def test_reaches_the_opener_even_when_the_open_step_already_completed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = make_bridge()
        closed: list[str] = []

        async def _recording_close(resource: str) -> None:
            closed.append(resource)

        interrupt = self._open_interrupted_at_submission(
            bridge, monkeypatch, _produce_resource, _recording_close, _until_done
        )
        assert interrupt.args == ("interrupt 1",)
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()
        assert closed == ["resource"]

    def test_reaches_the_opener_as_itself_while_the_open_step_runs_on_the_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = make_bridge()
        entered = threading.Event()
        release = threading.Event()
        closed: list[str] = []

        async def _busy_open() -> str:
            entered.set()
            # Executing, synchronously, on the bridge loop. Bounded: should the
            # opener ever wait on this loop, the block still ends.
            release.wait(timeout=5)
            return "resource"

        async def _recording_close(resource: str) -> None:
            closed.append(resource)

        try:
            interrupt = self._open_interrupted_at_submission(
                bridge, monkeypatch, _busy_open, _recording_close, lambda _fut: entered.wait(5)
            )
            assert interrupt.args == ("interrupt 1",)
        finally:
            release.set()
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()
        assert closed == ["resource"]

    def test_a_second_interrupt_during_the_open_hand_off_leaves_the_first_with_the_opener(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A regression test of best effort: the open's hand-off keeps the first interrupt."""
        bridge = make_bridge()
        instances: list[BaseException] = []
        interrupt = self._open_interrupted_at_submission(
            bridge,
            monkeypatch,
            _produce_resource,
            _close_nothing,
            _until_done,
            again_at=_is_the_open_hand_off,
            instances=instances,
        )
        assert [instance.args for instance in instances] == [("interrupt 1",), ("interrupt 2",)]
        assert interrupt is instances[0]
        stop_retained_loop(bridge)


class TestCloseWaitsForACancelledCallsUnwind:
    """A cancelled call's own unwind must finish before close runs the closer.

    Deregistration happens on the loop once the call's task has genuinely
    finished, never when its caller stops waiting -- which, for a cancelled
    caller, is at once, while the task may still be unwinding (a rollback,
    for one).
    """

    def test_close_waits_for_a_cancelled_calls_unwind_before_running_the_closer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bridge = started_bridge()
        events: list[str] = []
        call_started = threading.Event()
        unwind_started = threading.Event()
        release_unwind = threading.Event()

        async def _slow_unwinding_call() -> None:
            call_started.set()
            try:
                await _wait_forever()
            finally:
                events.append("unwind-start")
                unwind_started.set()
                await asyncio.to_thread(release_unwind.wait)
                events.append("unwind-finish")

        async def _closer() -> None:
            events.append("closer-ran")

        async def _cancel_once_started() -> None:
            task = asyncio.ensure_future(bridge.call(_slow_unwinding_call))
            await asyncio.to_thread(call_started.wait)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        # The caller's await is already over by the time this returns.
        asyncio.run(_cancel_once_started())
        assert unwind_started.wait(timeout=5)

        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        closing = threading.Thread(target=lambda: bridge.close(_closer))
        closing.start()
        assert draining.wait(timeout=5)
        assert events == ["unwind-start"]

        release_unwind.set()
        closing.join(timeout=5)
        assert events == ["unwind-start", "unwind-finish", "closer-ran"]


class TestDeadBridge:
    """A collaborator raising ``KeyboardInterrupt``/``SystemExit`` on the bridge loop kills it.

    asyncio lets both escape a loop by design, ending it with tasks still
    pending. The bridge records the exception rather than re-raising it on
    its own thread, and translates it: before any teardown, it stops
    admitting, fails every future it handed out and has not seen settle
    with the configured ``died_error`` chained to the original exception,
    and wakes every waiting closer. Class-3 regression tests of
    best-effort behaviour, not guarantees.
    """

    @pytest.mark.parametrize("exception_type", [KeyboardInterrupt, SystemExit])
    def test_a_waiting_call_a_later_call_and_close_all_finish_promptly(
        self, exception_type: type[BaseException]
    ) -> None:
        bridge = started_bridge()
        waiting_started = threading.Event()

        async def _waiting_call() -> None:
            waiting_started.set()
            await _wait_forever()

        outcomes: list[object] = []
        with recorded_thread_exceptions() as thread_exceptions:
            waiting = run_in_thread(lambda: bridge.call_sync(_waiting_call), outcomes)
            assert waiting_started.wait(timeout=5), "the waiting call never started"
            inject_collaborator(bridge, _raise(exception_type))
            waiting.join(timeout=5)
            assert not waiting.is_alive()

            # A later call is refused with the same error.
            with pytest.raises(CustomDiedError) as later_call_excinfo:
                bridge.call_sync(_noop_closer)

            # close() ends at once with the died error, to the first closer only.
            with pytest.raises(
                CustomDiedError, match=r"^the bridge's own loop had already ended$"
            ) as close_excinfo:
                bridge.close(_noop_closer)
            assert returned(lambda: bridge.close(_noop_closer)) is None

            assert bridge._thread is not None
            bridge._thread.join(timeout=5)
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], CustomDiedError)
        assert isinstance(outcomes[0].__cause__, exception_type)
        assert isinstance(later_call_excinfo.value.__cause__, exception_type)
        assert isinstance(close_excinfo.value.__cause__, exception_type)
        assert thread_exceptions == []
        assert not bridge._thread.is_alive()

    def test_default_died_error_type(self) -> None:
        bridge: Bridge[str] = Bridge()
        bridge.start()
        bridge.open_gate()
        waiting_started = threading.Event()

        async def _waiting_call() -> None:
            waiting_started.set()
            await _wait_forever()

        outcomes: list[object] = []
        waiting = run_in_thread(lambda: bridge.call_sync(_waiting_call), outcomes)
        assert waiting_started.wait(timeout=5)
        assert bridge._loop is not None
        asyncio.run_coroutine_threadsafe(_raise(KeyboardInterrupt), bridge._loop)
        waiting.join(timeout=5)

        assert len(outcomes) == 1
        assert isinstance(outcomes[0], BridgeDiedError)

    def test_a_waiter_is_released_while_its_tasks_cleanup_is_still_held(self) -> None:
        """No waiter's release depends on a task's cleanup finishing."""
        bridge = started_bridge()
        assert bridge._thread is not None
        call_started = threading.Event()
        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        async def _call_with_slow_cleanup() -> None:
            call_started.set()
            try:
                await _wait_forever()
            finally:
                cleanup_started.set()
                await asyncio.to_thread(release_cleanup.wait)

        outcomes: list[object] = []
        waiting = run_in_thread(lambda: bridge.call_sync(_call_with_slow_cleanup), outcomes)
        assert call_started.wait(timeout=5)
        inject_collaborator(bridge, _raise(KeyboardInterrupt))
        # The teardown is now inside the task's held cleanup.
        assert cleanup_started.wait(timeout=5)
        try:
            waiting.join(timeout=5)
            assert not waiting.is_alive(), "the waiter was held by the dead task's cleanup"
            assert bridge._thread.is_alive(), "the cleanup is meant to be held still"
        finally:
            release_cleanup.set()
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], CustomDiedError)
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

    def test_a_task_that_catches_its_cancellation_and_returns_still_yields_the_died_error(
        self,
    ) -> None:
        bridge = started_bridge()
        call_started = threading.Event()

        async def _stubborn_call() -> str:
            call_started.set()
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                return "survived teardown"
            return "unreachable"

        outcomes: list[object] = []
        waiting = run_in_thread(lambda: bridge.call_sync(_stubborn_call), outcomes)
        assert call_started.wait(timeout=5)
        inject_collaborator(bridge, _raise(SystemExit))
        waiting.join(timeout=5)
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], CustomDiedError)
        assert bridge._thread is not None
        bridge._thread.join(timeout=5)

    def test_a_collaborator_stopping_the_loop_is_a_death_too(self) -> None:
        """Any end of the loop other than the shutdown signal counts, not only an interrupt."""
        bridge = started_bridge()
        call_started = threading.Event()

        async def _waiting_call() -> None:
            call_started.set()
            await _wait_forever()

        async def _stop_the_loop() -> None:
            asyncio.get_running_loop().stop()

        outcomes: list[object] = []
        waiting = run_in_thread(lambda: bridge.call_sync(_waiting_call), outcomes)
        assert call_started.wait(timeout=5)
        inject_collaborator(bridge, _stop_the_loop())
        waiting.join(timeout=5)
        assert len(outcomes) == 1
        assert isinstance(outcomes[0], CustomDiedError)
        assert isinstance(outcomes[0].__cause__, RuntimeError)
        with pytest.raises(CustomDiedError):
            bridge.close(_noop_closer)

    def test_a_closer_raising_keyboard_interrupt_on_the_loop_gives_the_first_closer_died(
        self,
    ) -> None:
        bridge = started_bridge()
        with recorded_thread_exceptions() as thread_exceptions:
            with pytest.raises(CustomDiedError) as excinfo:
                bridge.close(lambda: _raise(KeyboardInterrupt))
            assert returned(lambda: bridge.close(_noop_closer)) is None
            assert bridge._thread is not None
            bridge._thread.join(timeout=5)
        assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)
        assert thread_exceptions == []

    def test_a_close_already_draining_notices_the_bridge_died(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Close can be the *first* closer, already draining, when the bridge dies under it.

        The admitted call it drains holds its own cleanup until the test
        releases it, so the close can only be released by the death itself,
        never by that call's eventual departure.
        """
        bridge = started_bridge()
        assert bridge._thread is not None
        admitted_started = threading.Event()
        release_cleanup = threading.Event()

        async def _admitted_call() -> None:
            admitted_started.set()
            try:
                await _wait_forever()
            finally:
                await asyncio.to_thread(release_cleanup.wait)

        admitted_outcomes: list[object] = []
        admitted = run_in_thread(lambda: bridge.call_sync(_admitted_call), admitted_outcomes)
        assert admitted_started.wait(timeout=5)

        draining = signal_when_close_starts_draining(bridge, monkeypatch)
        close_outcomes: list[object] = []
        closing = run_in_thread(lambda: bridge.close(_noop_closer), close_outcomes)
        assert draining.wait(timeout=5)

        inject_collaborator(bridge, _raise(KeyboardInterrupt))
        try:
            closing.join(timeout=5)
            admitted.join(timeout=5)
            # All checked while the cleanup is still held.
            assert not closing.is_alive(), "the close was held by the dead task's cleanup"
            assert len(close_outcomes) == 1
            assert isinstance(close_outcomes[0], CustomDiedError)
            assert str(close_outcomes[0]) == "the bridge's own loop ended while close was draining"
            # The admitted call was still in flight when the bridge died --
            # it fails too, rather than hanging forever undrained.
            assert len(admitted_outcomes) == 1
            assert isinstance(admitted_outcomes[0], CustomDiedError)
            assert bridge._thread.is_alive(), "the cleanup is meant to be held still"
        finally:
            release_cleanup.set()
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()

    def test_a_teardown_failure_after_death_is_reported_to_the_loop_not_left_unhandled(
        self,
    ) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None
        reported: list[dict[str, object]] = []
        handler_installed = threading.Event()

        def _install_handler() -> None:
            assert bridge._loop is not None
            bridge._loop.set_exception_handler(lambda _loop, context: reported.append(context))
            handler_installed.set()

        bridge._loop.call_soon_threadsafe(_install_handler)
        assert handler_installed.wait(timeout=5)

        call_started = threading.Event()

        async def _call_raising_when_torn_down() -> None:
            call_started.set()
            try:
                await _wait_forever()
            except asyncio.CancelledError:
                raise SystemExit from None

        outcomes: list[object] = []
        with recorded_thread_exceptions() as thread_exceptions:
            waiting = run_in_thread(
                lambda: bridge.call_sync(_call_raising_when_torn_down), outcomes
            )
            assert call_started.wait(timeout=5)
            inject_collaborator(bridge, _raise(KeyboardInterrupt))
            waiting.join(timeout=5)
            assert bridge._thread is not None
            bridge._thread.join(timeout=5)
        assert thread_exceptions == []
        assert isinstance(outcomes[0], CustomDiedError)
        teardown_reports = [
            context
            for context in reported
            if context.get("message") == "tearing down the bridge's loop raised"
        ]
        assert len(teardown_reports) == 1
        assert isinstance(teardown_reports[0]["exception"], SystemExit)


@contextlib.contextmanager
def real_sigint_at_submission(
    loop: asyncio.AbstractEventLoop,
    *,
    of: str,
    queued: bool,
    phase: Callable[[Future[object]], object] = lambda _fut: None,
    again_at: Callable[[Callable[..., object]], bool] | None = None,
    instances: list[BaseException] | None = None,
) -> Iterator[list[str]]:
    """Land a real SIGINT on the main thread at the submission of the call named ``of``.

    Wraps the bridge loop's own ``call_soon_threadsafe``, which still does
    the real scheduling -- it never refuses anything. With ``queued`` the
    real call queues the call first, ``phase(future)`` then establishes the
    call's state by a handshake, and the signal is raised before the
    wrapper returns: the interrupt lands at the return of the scheduling
    call. Without ``queued`` the signal is raised before the real call, so
    nothing is queued. ``again_at(callback)`` picks a later callback to
    raise a second one at, as it is handed to the loop. Every interrupt
    carries its own number, and is also appended to ``instances`` when
    given. The SIGINT handler is restored on exit.
    """
    original_handler = signal.getsignal(signal.SIGINT)
    raised: list[str] = []

    def _numbered_interrupt(signum: int, frame: object) -> None:
        raised.append(f"interrupt {len(raised) + 1}")
        interrupt = KeyboardInterrupt(raised[-1])
        if instances is not None:
            instances.append(interrupt)
        raise interrupt

    signal.signal(signal.SIGINT, _numbered_interrupt)
    original_call_soon_threadsafe = loop.call_soon_threadsafe

    def _call_soon_threadsafe(
        callback: Callable[..., object], *args: object, context: contextvars.Context | None = None
    ) -> asyncio.Handle:
        submitted = getattr(callback, "__func__", None) is Bridge._start_task
        # The submission object, or the coroutine and future as separate arguments.
        coro = getattr(args[0], "coro", args[0]) if args else None
        fut = getattr(args[0], "fut", None) if args else None
        if fut is None and len(args) > 1:
            fut = args[1]
        is_target = submitted and str(getattr(coro, "__qualname__", "")).endswith(of) and not raised
        is_hand_off = again_at is not None and len(raised) == 1 and again_at(callback)
        if (is_target and not queued) or is_hand_off:
            if is_target:
                assert fut is not None
                phase(fut)
            signal.raise_signal(signal.SIGINT)
        handle = original_call_soon_threadsafe(callback, *args, context=context)
        if is_target and queued:
            assert fut is not None
            phase(fut)
            signal.raise_signal(signal.SIGINT)
        return handle

    # An instance-level override of a bound method, not a class patch --
    # mypy's attribute-assignment check does not model this, so it goes
    # through setattr() instead, exactly as it would through
    # ``object.__setattr__`` at runtime.
    setattr(loop, "call_soon_threadsafe", _call_soon_threadsafe)  # noqa: B010
    try:
        yield raised
    finally:
        setattr(loop, "call_soon_threadsafe", original_call_soon_threadsafe)  # noqa: B010
        signal.signal(signal.SIGINT, original_handler)


def _is_the_disposal_hand_off(callback: Callable[..., object]) -> bool:
    return getattr(callback, "__func__", None) is Bridge._dispose_of_interrupted_submission


def _is_the_open_hand_off(callback: Callable[..., object]) -> bool:
    return getattr(callback, "__func__", None) is Bridge._abandon_open


def _until_done(fut: Future[object]) -> None:
    concurrent.futures.wait([fut], timeout=5)
    assert fut.done(), "the call never completed"


def close_under_watchdog(bridge: Bridge[str]) -> None:
    outcomes: list[object] = []
    closing = run_in_thread(lambda: bridge.close(_noop_closer), outcomes)
    closing.join(timeout=5)
    assert not closing.is_alive(), "close() never completed"
    assert outcomes == [None]
    assert bridge._thread is not None
    assert not bridge._thread.is_alive()


class _TakenCallLeftSuspended:
    """A call the loop took, left suspended on a closed loop; its cleanup raises.

    Built deterministically, with real scheduling throughout. The call
    suspends on the loop. A collaborator's interrupt ends the loop, and the
    teardown that follows cancels what is left: the call catches its
    cancellation and suspends again, and a second collaborator -- only once
    that has happened -- raises another interrupt, which cuts the teardown
    short. The loop closes anyway, with the call's coroutine suspended and
    its cleanup not yet run.
    """

    def __init__(self, bridge: Bridge[str]) -> None:
        self.bridge = bridge
        self.suspended = threading.Event()
        self.suspended_again = asyncio.Event()
        self.cutter_waiting = threading.Event()
        self.cleanup_raises = True
        self.cleanup_ran_on: list[str] = []
        self.coros: list[Coroutine[object, object, None]] = []
        self.tasks: list[asyncio.Task[object] | None] = []

    async def call(self) -> None:
        self.tasks.append(asyncio.current_task())
        self.suspended.set()
        try:
            await _wait_forever()
        except asyncio.CancelledError:
            self.suspended_again.set()
            try:
                await _wait_forever()
            except GeneratorExit:
                self.cleanup_ran_on.append(threading.current_thread().name)
                if self.cleanup_raises:
                    msg = "the call's cleanup raised"
                    raise RuntimeError(msg) from None
                raise

    def make_the_call(self) -> Coroutine[object, object, None]:
        self.coros.append(self.call())
        return self.coros[0]

    async def cut_the_teardown_short(self) -> None:
        self.tasks.append(asyncio.current_task())
        self.cutter_waiting.set()
        try:
            await _wait_forever()
        except asyncio.CancelledError:
            await self.suspended_again.wait()
            raise KeyboardInterrupt from None

    def close_the_loop_around_the_call(self, _fut: Future[object]) -> None:
        bridge = self.bridge
        assert bridge._thread is not None
        assert self.suspended.wait(timeout=5)
        inject_collaborator(bridge, self.cut_the_teardown_short())
        assert self.cutter_waiting.wait(timeout=5)
        inject_collaborator(bridge, _raise(KeyboardInterrupt))
        bridge._thread.join(timeout=5)
        assert not bridge._thread.is_alive()
        assert bridge._loop is not None
        assert bridge._loop.is_closed()
        assert inspect.getcoroutinestate(self.coros[0]) == inspect.CORO_SUSPENDED

    def end_quietly(self) -> None:
        """Left alone, the call would stay until the process exits; end it without the raise.

        Its task can never finish -- its loop is closed -- so it is told not
        to report itself as pending when collected; the collaborator's
        interrupt, which cut the teardown short, is read here.
        """
        self.cleanup_raises = False
        self.coros[0].close()
        assert self.cleanup_ran_on == [threading.current_thread().name]
        call_task, cutter_task = self.tasks
        assert call_task is not None
        assert cutter_task is not None
        assert not call_task.done()
        # A genuine CPython implementation attribute, not part of the public
        # Task API typeshed declares -- there is no supported way to silence
        # the "Task was destroyed but it is pending" warning otherwise.
        call_task._log_destroy_pending = False  # type: ignore[attr-defined]
        assert isinstance(cutter_task.exception(), KeyboardInterrupt)


class TestInterruptAtSubmission:
    """A real SIGINT on the caller's thread while a call is being handed to the loop.

    That the caller gets the interrupt as itself -- not the call's result,
    not another exception -- is the kept promise. What happens to the call
    afterwards is best effort, and asserted as a regression.
    """

    def test_reaches_the_caller_even_when_the_call_already_completed(self) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None

        async def _quick_call() -> str:
            return "a result nobody receives"

        with (
            real_sigint_at_submission(
                bridge._loop, of="_quick_call", queued=True, phase=_until_done
            ) as raised,
            pytest.raises(KeyboardInterrupt) as excinfo,
        ):
            bridge.call_sync(_quick_call)
        assert raised == ["interrupt 1"]
        assert excinfo.value.args == ("interrupt 1",)
        assert bridge._in_flight == set()
        close_under_watchdog(bridge)

    def test_reaches_the_caller_as_itself_while_the_call_runs_on_the_loop(self) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None
        entered = threading.Event()
        release = threading.Event()
        ran_on: list[str] = []

        async def _busy_call() -> str:
            try:
                entered.set()
                release.wait()  # executing, synchronously, on the bridge loop
                return "a result nobody receives"
            finally:
                ran_on.append(threading.current_thread().name)

        try:
            with (
                real_sigint_at_submission(
                    bridge._loop, of="_busy_call", queued=True, phase=lambda _fut: entered.wait(5)
                ) as raised,
                pytest.raises(KeyboardInterrupt) as excinfo,
            ):
                bridge.call_sync(_busy_call)
            assert raised == ["interrupt 1"]
            assert excinfo.value.args == ("interrupt 1",)
            assert ran_on == [], "the call's code ran on the caller's thread"
            assert len(bridge._in_flight) == 1, "the running call stays in flight"
        finally:
            release.set()
        close_under_watchdog(bridge)
        assert ran_on == ["engrava-integrations-bridge"]
        assert bridge._in_flight == set()

    def test_reaches_the_caller_when_nothing_was_queued_and_the_loop_disposes_of_the_call(
        self,
    ) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None
        hog_started = threading.Event()
        release_hog = threading.Event()

        async def _hog() -> None:
            hog_started.set()
            release_hog.wait()  # keeps the loop from running the hand-off yet

        coros: list[Coroutine[object, object, str]] = []

        async def _never_started() -> str:
            return "never"

        def _factory() -> Coroutine[object, object, str]:
            coros.append(_never_started())
            return coros[0]

        inject_collaborator(bridge, _hog())
        assert hog_started.wait(timeout=5)
        try:
            with (
                real_sigint_at_submission(
                    bridge._loop, of="_never_started", queued=False
                ) as raised,
                pytest.raises(KeyboardInterrupt) as excinfo,
            ):
                bridge.call_sync(_factory)
            assert raised == ["interrupt 1"]
            assert excinfo.value.args == ("interrupt 1",)
            # The caller's thread left the call alone: the loop disposes of it.
            assert inspect.getcoroutinestate(coros[0]) == inspect.CORO_CREATED
            assert len(bridge._in_flight) == 1
        finally:
            release_hog.set()
        handled = threading.Event()
        bridge._loop.call_soon_threadsafe(handled.set)  # runs after the hand-off
        assert handled.wait(timeout=5)
        assert inspect.getcoroutinestate(coros[0]) == inspect.CORO_CLOSED
        assert bridge._in_flight == set()
        close_under_watchdog(bridge)

    def test_the_caller_cleans_up_itself_only_when_the_loop_is_already_closed(self) -> None:
        """A class-3 regression: the hand-off cannot be scheduled on a closed loop."""
        bridge = started_bridge()
        assert bridge._loop is not None
        assert bridge._thread is not None
        bridge_thread = bridge._thread
        coros: list[Coroutine[object, object, str]] = []

        async def _never_started() -> str:
            return "never"

        def _factory() -> Coroutine[object, object, str]:
            coros.append(_never_started())
            return coros[0]

        def _end_the_loop(_fut: Future[object]) -> None:
            inject_collaborator(bridge, _raise(KeyboardInterrupt))
            bridge_thread.join(timeout=5)
            assert not bridge_thread.is_alive()

        with (
            real_sigint_at_submission(
                bridge._loop, of="_never_started", queued=False, phase=_end_the_loop
            ) as raised,
            pytest.raises(KeyboardInterrupt) as excinfo,
        ):
            bridge.call_sync(_factory)
        assert raised == ["interrupt 1"]
        assert excinfo.value.args == ("interrupt 1",)
        assert inspect.getcoroutinestate(coros[0]) == inspect.CORO_CLOSED
        assert bridge._in_flight == set()

    def test_the_closed_loop_self_cleanup_departs_the_submissions_own_future(self) -> None:
        """Isolated from the real-signal scenario above.

        That scenario's own death independently empties ``_in_flight``
        through ``_mark_dead``, so it cannot tell a real deregistration
        apart from one that never happened. Here the loop closes normally
        (an ordinary ``close()``), then a hand-off is disposed of against
        that already-closed loop directly: the one remaining way
        ``_in_flight`` could still hold this future afterward is this
        call's own failure to deregister it.

        Expected: the submission's own future is deregistered from
        ``_in_flight`` by this call's own cleanup.
        Source: the bridge's documented contract: ``_in_flight`` must
        not retain a future the caller's own cleanup already disposed
        of.
        """
        bridge = started_bridge()
        bridge.close(_noop_closer)
        assert bridge._loop is not None
        assert bridge._loop.is_closed()

        async def _never_started() -> str:
            return "never"

        coro = _never_started()
        fut: Future[str] = Future()
        submission = _Submission(coro, fut)
        bridge._in_flight.add(fut)

        bridge._hand_disposal_to_the_loop(bridge._loop, submission)

        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
        assert fut not in bridge._in_flight

    def test_a_second_interrupt_during_the_callers_own_cleanup_leaves_the_first_with_it(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A regression test of best effort: on a closed loop, the caller's cleanup keeps it too."""
        bridge = started_bridge()
        assert bridge._loop is not None
        assert bridge._thread is not None
        bridge_thread = bridge._thread
        coros: list[Coroutine[object, object, str]] = []
        original_depart = bridge._depart
        interrupted_in_depart: list[str] = []

        async def _never_started() -> str:
            return "never"

        def _factory() -> Coroutine[object, object, str]:
            coros.append(_never_started())
            return coros[0]

        def _end_the_loop(_fut: Future[object]) -> None:
            inject_collaborator(bridge, _raise(KeyboardInterrupt))
            bridge_thread.join(timeout=5)
            assert not bridge_thread.is_alive()

        def _depart_interrupted(fut: Future[object]) -> None:
            if not interrupted_in_depart:
                interrupted_in_depart.append(threading.current_thread().name)
                signal.raise_signal(signal.SIGINT)
            original_depart(fut)

        monkeypatch.setattr(bridge, "_depart", _depart_interrupted)
        instances: list[BaseException] = []
        with (
            real_sigint_at_submission(
                bridge._loop,
                of="_never_started",
                queued=False,
                phase=_end_the_loop,
                instances=instances,
            ) as raised,
            pytest.raises(KeyboardInterrupt) as excinfo,
        ):
            bridge.call_sync(_factory)
        assert raised == ["interrupt 1", "interrupt 2"]
        assert interrupted_in_depart == [threading.current_thread().name]
        assert excinfo.value is instances[0]
        assert inspect.getcoroutinestate(coros[0]) == inspect.CORO_CLOSED

    def test_on_a_closed_loop_a_call_the_loop_took_is_never_closed_from_the_callers_thread(
        self,
    ) -> None:
        """The loop took the call, then closed with its coroutine still suspended.

        The caller's own interrupt lands at the submission boundary after
        that: it gets that interrupt, the very object, and the call's
        cleanup -- which raises -- never runs on the caller's thread.
        """
        bridge = started_bridge()
        assert bridge._loop is not None
        scenario = _TakenCallLeftSuspended(bridge)
        instances: list[BaseException] = []
        with (
            real_sigint_at_submission(
                bridge._loop,
                of="_TakenCallLeftSuspended.call",
                queued=True,
                phase=scenario.close_the_loop_around_the_call,
                instances=instances,
            ) as raised,
            pytest.raises(KeyboardInterrupt) as excinfo,
        ):
            bridge.call_sync(scenario.make_the_call)
        assert raised == ["interrupt 1"]
        assert excinfo.value is instances[0]
        assert scenario.cleanup_ran_on == []
        assert inspect.getcoroutinestate(scenario.coros[0]) == inspect.CORO_SUSPENDED
        scenario.end_quietly()

    def test_a_second_interrupt_during_the_hand_off_leaves_the_first_with_the_caller(
        self,
    ) -> None:
        bridge = started_bridge()
        assert bridge._loop is not None

        async def _quick_call() -> str:
            return "a result nobody receives"

        with (
            real_sigint_at_submission(
                bridge._loop,
                of="_quick_call",
                queued=True,
                phase=_until_done,
                again_at=_is_the_disposal_hand_off,
            ) as raised,
            pytest.raises(KeyboardInterrupt) as excinfo,
        ):
            bridge.call_sync(_quick_call)
        assert raised == ["interrupt 1", "interrupt 2"]
        assert excinfo.value.args == ("interrupt 1",)
        assert bridge._in_flight == set()
        close_under_watchdog(bridge)

    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_an_interrupt_in_an_inline_closes_wait_reaches_that_closer_as_itself(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With no closer thread, the close runs on the caller's thread: its interrupt is its own.

        Interrupted while waiting for the resource's close, before that close
        has begun, the caller gets the interrupt itself -- not an error
        saying the close never ran.
        """
        bridge = started_bridge()
        assert bridge._loop is not None
        hog_started = threading.Event()
        release_hog = threading.Event()

        async def _hog() -> None:
            hog_started.set()
            release_hog.wait()  # the closer is queued behind this

        original_start = threading.Thread.start

        def _start(thread: threading.Thread) -> None:
            if thread.name == "engrava-integrations-closer":
                msg = "can't start new thread"
                raise RuntimeError(msg)
            original_start(thread)

        monkeypatch.setattr(threading.Thread, "start", _start)
        inject_collaborator(bridge, _hog())
        try:
            with (
                sigint_to_main_thread_when(hog_started, waiting_in="_close_sequence"),
                pytest.raises(KeyboardInterrupt),
            ):
                bridge.close(_noop_closer)
        finally:
            release_hog.set()
        monkeypatch.undo()
        stop_retained_loop(bridge)


class TestInterruptedSyncCaller:
    @pytest.mark.real_signal
    @requires_a_real_signal_to_one_thread
    def test_an_interrupted_sync_caller_returns_at_once_and_its_call_is_still_drained(
        self,
    ) -> None:
        """A real SIGINT in ``call_sync``'s wait: re-raised to the caller; the call runs on.

        A class-3 regression test of best-effort behaviour, not a guarantee.
        """
        bridge = started_bridge()
        call_started = threading.Event()
        release_call = threading.Event()
        finished: list[str] = []

        async def _held_call() -> str:
            call_started.set()
            # Only the interrupt ends the wait below. Should it never come, the call ends anyway
            # once the signal sender has certainly given up, so the test fails with the
            # sender's report instead of waiting for the suite's timeout.
            await asyncio.to_thread(
                release_call.wait, 2 * (WAIT_BUDGET_SECONDS + RETRY_BUDGET_SECONDS)
            )
            finished.append("finished")
            return "a result nobody receives"

        with (
            sigint_to_main_thread_when(call_started, waiting_in="call_sync"),
            pytest.raises(KeyboardInterrupt),
        ):
            bridge.call_sync(_held_call)
        assert finished == []
        assert len(bridge._in_flight) == 1, "still admitted: a close must drain it"

        release_call.set()
        bridge.close(_noop_closer)
        assert finished == ["finished"]


class TestGenericDefaults:
    def test_default_errors_are_the_generic_bridge_types(self) -> None:
        bridge: Bridge[str] = Bridge()
        bridge.start()
        try:
            with pytest.raises(BridgeClosedError):
                bridge.call_sync(_noop_closer)
        finally:
            bridge.close(_noop_closer)

    def test_default_reentry_error_type(self) -> None:
        bridge: Bridge[str] = Bridge()
        bridge.start()
        bridge.open_gate()
        try:

            async def _reenter() -> None:
                await bridge.call(_noop_closer)

            with pytest.raises(BridgeReentryError):
                bridge.call_sync(_reenter)
        finally:
            bridge.close(_noop_closer)


class TestPreconditionGuards:
    """Defensive guards against using the bridge before ``start()``."""

    def test_a_call_before_start_raises(self) -> None:
        bridge: Bridge[str] = Bridge()
        with pytest.raises(RuntimeError, match="start"):
            bridge.call_sync(_noop_closer)

    def test_close_before_start_raises(self) -> None:
        bridge: Bridge[str] = Bridge()
        with pytest.raises(RuntimeError, match="start"):
            bridge.close(_noop_closer)


class TestSyncReentry:
    """A synchronous collaborator on the bridge thread calling ``call_sync`` directly."""

    def test_call_sync_from_the_bridge_thread_is_refused(self) -> None:
        bridge = started_bridge()
        try:

            async def _run_sync_reenter_on_the_bridge_loop() -> None:
                bridge.call_sync(_noop_closer)

            with pytest.raises(CustomReentryError):
                bridge.call_sync(_run_sync_reenter_on_the_bridge_loop)
        finally:
            bridge.close(_noop_closer)
