"""A failed open leaves nothing behind -- except the one documented, retained case.

That is the guarantee for ordinary failures (and a cancelled open step).
Interrupts carry none: the tests that send one are regression tests of the
best-effort handling, and say so.

``open`` is synchronous only, so most tests below are plain ``def`` and call
it directly; those that need a real SIGINT must run on the main thread
anyway. Async tests offload ``open``/``close`` through ``asyncio.to_thread``
-- the README's own recipe for an async caller -- since both refuse a thread
with a running event loop.
"""

from __future__ import annotations

import _thread
import asyncio
import concurrent.futures
import sqlite3
import threading
from typing import TYPE_CHECKING
from unittest import mock

import pytest
from engrava import ConnectionQuarantinedError, SqliteEngravaCore

from engrava_integrations.openai_agents import (
    EngravaSessionStore,
    LifecycleOnEventLoopError,
    SessionReentryError,
    SessionStoreDiedError,
)
from tests.conftest import (
    main_thread_is_blocked_in_a_wait,
    refuse_submissions,
    requires_a_real_signal_to_one_thread,
    sigint_to_main_thread_when,
    write_config,
)
from tests.openai_agents import _reentry_producer

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


def _bridge_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "engrava-integrations-bridge"}


def _unopenable_config(tmp_path: Path) -> Path:
    """A config that parses fine but whose database path cannot be opened.

    ``load_config`` succeeds (the YAML is valid), so the bridge's thread and
    loop are started before ``SqliteEngravaCore.from_config`` fails trying to
    open the database file in a directory that does not exist.
    """
    missing_dir = tmp_path / "does-not-exist"
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f'database:\n  path: "{(missing_dir / "engrava.db").as_posix()}"\n  wal_mode: true\n',
        encoding="utf-8",
    )
    return config_path


def _track_core_closes(monkeypatch: pytest.MonkeyPatch) -> list[SqliteEngravaCore]:
    close_calls: list[SqliteEngravaCore] = []
    original_close = SqliteEngravaCore.close

    async def _tracking_close(self: SqliteEngravaCore) -> None:
        close_calls.append(self)
        await original_close(self)

    monkeypatch.setattr(SqliteEngravaCore, "close", _tracking_close)
    return close_calls


class _PendingPhysicalClose:
    """A core close that raises at once while its physical close keeps running on the loop.

    The floor core's own bounded close does this: its wait expires, it raises
    ``ConnectionQuarantinedError``, and the physical close it started keeps
    running in the background. Here that physical close is held until the
    test releases it, and records whether it finished or was cancelled.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, ends_cancelled: bool = False) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.ended = threading.Event()
        self.outcome: list[str] = []
        self.tasks: list[asyncio.Task[None]] = []
        original_close = SqliteEngravaCore.close

        async def _physical_close(core: SqliteEngravaCore) -> None:
            self.started.set()
            try:
                await asyncio.to_thread(self.release.wait)
            except asyncio.CancelledError:
                self.outcome.append("cancelled")
                self.ended.set()
                await original_close(core)
                raise
            await original_close(core)
            self.outcome.append("finished")
            self.ended.set()

        async def _close_leaving_physical_close_pending(core: SqliteEngravaCore) -> None:
            self.tasks.append(asyncio.get_running_loop().create_task(_physical_close(core)))
            if ends_cancelled:
                # The floor core's close can also end by propagating a
                # cancellation while its physical close is still pending.
                raise asyncio.CancelledError
            msg = "simulated bounded-close expiry"
            raise ConnectionQuarantinedError(msg)

        monkeypatch.setattr(SqliteEngravaCore, "close", _close_leaving_physical_close_pending)


def _hold_the_seed(
    monkeypatch: pytest.MonkeyPatch, *, then_fail: bool
) -> tuple[threading.Event, threading.Event]:
    """Hold the seed read on an explicit handshake; then run it, or fail it."""
    seed_started = threading.Event()
    release_seed = threading.Event()
    original_seed = EngravaSessionStore._seed_last_assigned

    async def _held_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        seed_started.set()
        await asyncio.to_thread(release_seed.wait)
        if then_fail:
            msg = "simulated seed-read failure"
            raise RuntimeError(msg)
        await original_seed(self, core)

    monkeypatch.setattr(EngravaSessionStore, "_seed_last_assigned", _held_seed)
    return seed_started, release_seed


def _fail_the_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _failing_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        msg = "simulated seed-read failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(EngravaSessionStore, "_seed_last_assigned", _failing_seed)


def _assert_reopens(config_path: Path) -> None:
    store = EngravaSessionStore.open(config_path)
    try:

        async def _read() -> None:
            assert await store.session("after-failure").get_items() == []

        asyncio.run(_read())
    finally:
        store.close()


# --- Ordinary failures: nothing left behind -------------------------------


def test_a_factory_failure_leaves_no_bridge_thread(tmp_path: Path) -> None:
    before = _bridge_threads()
    with pytest.raises(sqlite3.OperationalError):
        EngravaSessionStore.open(_unopenable_config(tmp_path))
    # Checked at once, not after waiting: open itself joined the thread.
    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()


def test_a_seed_failure_closes_the_core_and_leaves_no_bridge_thread(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls = _track_core_closes(monkeypatch)
    _fail_the_seed(monkeypatch)
    before = _bridge_threads()

    with pytest.raises(RuntimeError, match="simulated seed-read failure"):
        EngravaSessionStore.open(config_path)

    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
    assert len(close_calls) == 1
    monkeypatch.undo()
    _assert_reopens(config_path)


def test_a_disclosure_failure_closes_the_core_and_leaves_no_bridge_thread(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls = _track_core_closes(monkeypatch)

    def _raising_disclose(self: EngravaSessionStore, config: object, config_path: object) -> None:
        msg = "disclosure sink failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(EngravaSessionStore, "_disclose", _raising_disclose)
    before = _bridge_threads()

    with pytest.raises(RuntimeError, match="disclosure sink failed"):
        EngravaSessionStore.open(config_path)

    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
    assert len(close_calls) == 1
    monkeypatch.undo()
    _assert_reopens(config_path)


def _open_under_watchdog(config_path: Path) -> BaseException:
    """Open on a worker thread; fail rather than hang if the opener is left waiting."""
    outcomes: list[BaseException] = []

    def _open() -> None:
        try:
            EngravaSessionStore.open(config_path)
        except BaseException as exc:  # noqa: BLE001 -- captured for the caller's assertions
            outcomes.append(exc)

    opener = threading.Thread(target=_open, daemon=True)
    opener.start()
    opener.join(timeout=5)
    assert not opener.is_alive(), "open() never returned: it is still waiting on its bridge"
    assert len(outcomes) == 1
    return outcomes[0]


def test_a_loop_refusing_the_open_step_leaves_no_bridge_thread(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _bridge_threads()
    refused = refuse_submissions(monkeypatch, of="Bridge._open_step")

    outcome = _open_under_watchdog(config_path)

    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
    assert refused == ["Bridge._open_step"]
    assert isinstance(outcome, RuntimeError)
    monkeypatch.undo()
    _assert_reopens(config_path)


def test_a_seed_cancelled_on_the_loop_closes_the_core_and_leaves_no_bridge_thread(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls = _track_core_closes(monkeypatch)

    async def _cancelled_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(EngravaSessionStore, "_seed_last_assigned", _cancelled_seed)
    before = _bridge_threads()

    outcome = _open_under_watchdog(config_path)

    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
    assert len(close_calls) == 1
    assert isinstance(outcome, concurrent.futures.CancelledError)
    monkeypatch.undo()
    _assert_reopens(config_path)


# --- The one retained case: the cleanup close itself raises -----------------


def test_a_seed_failure_whose_cleanup_close_raises_keeps_the_seed_error_and_retains_the_attempt(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seed failure is raised, the close's error rides on it, and nothing is cut short."""
    _fail_the_seed(monkeypatch)
    pending = _PendingPhysicalClose(monkeypatch)
    before = _bridge_threads()

    with pytest.raises(RuntimeError, match="simulated seed-read failure") as excinfo:
        EngravaSessionStore.open(config_path)

    notes = list(getattr(excinfo.value, "__notes__", []))
    assert any("simulated bounded-close expiry" in note for note in notes), notes
    (attempt_thread,) = _bridge_threads() - before
    assert attempt_thread.is_alive(), "the attempt must be retained, not shut down"
    assert pending.started.wait(timeout=5)

    pending.release.set()
    assert pending.ended.wait(timeout=5)
    assert pending.outcome == ["finished"], "the pending physical close was cut short"
    assert attempt_thread.is_alive()


def test_a_seed_failure_whose_cleanup_close_ends_cancelled_keeps_the_seed_error_and_retains(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cleanup close ending in cancellation counts as one that raised.

    The seed failure is still the exception raised, with the cancellation
    attached as a note; the attempt is retained, never told to stop, so the
    close's pending physical close is not cancelled and finishes. The open
    runs under a watchdog: a bridge wrongly told to stop would wait, in its
    teardown, on the physical close the test holds.
    """
    _fail_the_seed(monkeypatch)
    pending = _PendingPhysicalClose(monkeypatch, ends_cancelled=True)
    before = _bridge_threads()
    try:
        outcome = _open_under_watchdog(config_path)

        assert isinstance(outcome, RuntimeError)
        assert str(outcome) == "simulated seed-read failure"
        notes = list(getattr(outcome, "__notes__", []))
        assert any("CancelledError" in note for note in notes), notes
        (attempt_thread,) = _bridge_threads() - before
        assert attempt_thread.is_alive(), "the attempt must be retained, not shut down"
        assert pending.started.wait(timeout=5)
        assert not pending.ended.is_set()
    finally:
        pending.release.set()
    assert pending.ended.wait(timeout=5)
    assert pending.outcome == ["finished"], "the pending physical close was cut short"
    assert attempt_thread.is_alive()


def test_a_disclosure_failure_whose_cleanup_close_raises_keeps_the_original_error_with_a_note(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _raising_disclose(self: EngravaSessionStore, config: object, config_path: object) -> None:
        msg = "disclosure sink failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(EngravaSessionStore, "_disclose", _raising_disclose)
    pending = _PendingPhysicalClose(monkeypatch)

    with pytest.raises(RuntimeError, match="disclosure sink failed") as excinfo:
        EngravaSessionStore.open(config_path)

    notes = list(getattr(excinfo.value, "__notes__", []))
    assert any("simulated bounded-close expiry" in note for note in notes), notes
    pending.release.set()
    assert pending.ended.wait(timeout=5)
    assert pending.outcome == ["finished"]


# --- Where open must refuse outright ----------------------------------------


def test_a_failure_building_the_bridge_loop_reaches_open_in_bounded_time(
    config_path: Path,
) -> None:
    """A failure inside the Runner's own loop construction, under a watchdog."""
    outcomes: list[BaseException] = []

    def _open() -> None:
        try:
            EngravaSessionStore.open(config_path)
        except BaseException as exc:  # noqa: BLE001 -- captured for the assertions below
            outcomes.append(exc)

    before = _bridge_threads()
    with mock.patch(
        "asyncio.events.new_event_loop", side_effect=OSError("loop construction failed")
    ):
        opener = threading.Thread(target=_open, daemon=True)
        opener.start()
        opener.join(timeout=5)
        assert not opener.is_alive(), "open() is still waiting for a loop never built"
    assert len(outcomes) == 1
    assert isinstance(outcomes[0], OSError)
    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()


async def test_open_on_a_thread_with_a_running_loop_raises_and_touches_nothing(
    config_path: Path,
) -> None:
    before = _bridge_threads()
    with pytest.raises(LifecycleOnEventLoopError):
        EngravaSessionStore.open(config_path)
    assert _bridge_threads() - before == set()

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        assert await store.session("after-event-loop-refusal").get_items() == []
    finally:
        await asyncio.to_thread(store.close)


async def test_open_from_a_bridge_thread_raises_the_reentry_error(tmp_path: Path) -> None:
    """A collaborator on one store's bridge loop opening a store: re-entry, not event-loop."""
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
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other_config = write_config(other_dir)
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        before = _bridge_threads()

        async def _open_from_the_bridge_loop() -> None:
            EngravaSessionStore.open(other_config)

        _reentry_producer.ReentryProducer.target = _open_from_the_bridge_loop
        await store.session("open-reentry").add_items([{"role": "user", "content": "x"}])

        assert isinstance(_reentry_producer.ReentryProducer.caught, SessionReentryError)
        assert _bridge_threads() - before == set()
    finally:
        _reentry_producer.ReentryProducer.target = None
        _reentry_producer.ReentryProducer.caught = None
        await asyncio.to_thread(store.close)


# --- An interrupt in the opener's wait: re-raised; the bridge tries the rest --
# Class-3 regression tests of best-effort behaviour, not guarantees.


def _open_interrupted_while(config_path: Path, phase: threading.Event) -> threading.Thread:
    """Open with a real SIGINT once ``phase`` is set; return the abandoned attempt's thread."""
    before = _bridge_threads()
    with (
        sigint_to_main_thread_when(phase, waiting_in="open"),
        pytest.raises(KeyboardInterrupt),
    ):
        EngravaSessionStore.open(config_path)
    (attempt_thread,) = _bridge_threads() - before
    return attempt_thread


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_a_real_sigint_while_the_seed_is_held_hands_cleanup_to_the_bridge(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls = _track_core_closes(monkeypatch)
    seed_started, release_seed = _hold_the_seed(monkeypatch, then_fail=False)

    attempt_thread = _open_interrupted_while(config_path, seed_started)
    # The caller re-raised while the seed was still held: nothing closed yet.
    assert close_calls == []

    release_seed.set()
    attempt_thread.join(timeout=5)
    assert not attempt_thread.is_alive()
    assert len(close_calls) == 1


@pytest.mark.real_signal
def test_an_interrupt_noticed_only_after_the_open_step_finished_still_closes_its_core(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The open step has already returned its core when the bridge learns the caller is gone.

    ``_thread.interrupt_main`` is used *because* it only sets a flag: armed
    while the opener is blocked, it is noticed only once the finished open
    step wakes that wait. A real signal would interrupt the wait first (the
    test above).
    """
    close_calls = _track_core_closes(monkeypatch)
    seed_started, release_seed = _hold_the_seed(monkeypatch, then_fail=False)

    def _arm_then_release() -> None:
        assert seed_started.wait(timeout=5)
        assert main_thread_is_blocked_in_a_wait(waiting_in="open")
        _thread.interrupt_main()
        release_seed.set()

    armer = threading.Thread(target=_arm_then_release, daemon=True)
    before = _bridge_threads()
    armer.start()
    with pytest.raises(KeyboardInterrupt):
        EngravaSessionStore.open(config_path)
    armer.join(timeout=5)

    (attempt_thread,) = _bridge_threads() - before
    attempt_thread.join(timeout=5)
    assert not attempt_thread.is_alive()
    assert len(close_calls) == 1


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_an_abandoned_opens_own_seed_failure_leaves_nothing_for_the_bridge_to_close(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    close_calls = _track_core_closes(monkeypatch)
    seed_started, release_seed = _hold_the_seed(monkeypatch, then_fail=True)

    attempt_thread = _open_interrupted_while(config_path, seed_started)
    release_seed.set()
    attempt_thread.join(timeout=5)

    assert not attempt_thread.is_alive()
    # The failing step closed its own core; the bridge closed nothing more.
    assert len(close_calls) == 1


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_an_abandoned_seed_failure_whose_cleanup_close_raises_is_retained_uncut(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Abandoned, then the seed fails and its cleanup close raises: retained, nothing cancelled."""
    seed_started, release_seed = _hold_the_seed(monkeypatch, then_fail=True)
    pending = _PendingPhysicalClose(monkeypatch)

    attempt_thread = _open_interrupted_while(config_path, seed_started)
    release_seed.set()
    assert pending.started.wait(timeout=5)
    assert attempt_thread.is_alive(), "the attempt must be retained, not shut down"

    pending.release.set()
    assert pending.ended.wait(timeout=5)
    assert pending.outcome == ["finished"], "the pending physical close was cut short"
    assert attempt_thread.is_alive()


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_an_abandoned_opens_core_whose_close_raises_is_reported_and_retained(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No caller is left to raise to: reported through the loop's handler, loop retained."""
    seed_started, release_seed = _hold_the_seed(monkeypatch, then_fail=False)
    pending = _PendingPhysicalClose(monkeypatch)
    reported: list[dict[str, object]] = []
    report_arrived = threading.Event()

    def _recording_handler(self: asyncio.AbstractEventLoop, context: dict[str, object]) -> None:
        reported.append(context)
        report_arrived.set()

    # The implementation lives on the concrete BaseEventLoop, not on the
    # abstract base an instance never reaches.
    monkeypatch.setattr(
        asyncio.base_events.BaseEventLoop, "call_exception_handler", _recording_handler
    )

    attempt_thread = _open_interrupted_while(config_path, seed_started)
    release_seed.set()
    assert report_arrived.wait(timeout=5)

    assert isinstance(reported[0]["exception"], ConnectionQuarantinedError)
    assert attempt_thread.is_alive(), "the attempt must be retained, not shut down"
    pending.release.set()
    assert pending.ended.wait(timeout=5)
    assert pending.outcome == ["finished"]


# --- A collaborator's interrupt on the loop itself (class 3, regression) -----


async def test_open_fails_promptly_with_died_error_when_the_seed_read_raises_keyboard_interrupt(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``KeyboardInterrupt`` raised *on the bridge loop* is the dead-bridge case.

    A class-3 regression test: best effort still closes the core before the
    loop ends, and the opener gets the translated died error.
    """
    close_calls = _track_core_closes(monkeypatch)

    async def _interrupting_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(EngravaSessionStore, "_seed_last_assigned", _interrupting_seed)

    with pytest.raises(SessionStoreDiedError) as excinfo:
        await asyncio.to_thread(EngravaSessionStore.open, config_path)
    assert isinstance(excinfo.value.__cause__, KeyboardInterrupt)
    assert len(close_calls) == 1

    monkeypatch.undo()
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        assert await store.session("after-dead-bridge").get_items() == []
    finally:
        await asyncio.to_thread(store.close)
