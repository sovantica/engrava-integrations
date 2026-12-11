"""The real-signal helper of ``tests.conftest`` delivers its signal until it is handled."""

from __future__ import annotations

import signal
import threading

import pytest

import tests.conftest as helpers
from tests.conftest import requires_a_real_signal_to_one_thread, sigint_to_main_thread_when

pytestmark = [pytest.mark.real_signal, requires_a_real_signal_to_one_thread]


def _waiting_here(release: threading.Event, timeout: float = 3) -> bool:
    """Park the main thread in an event wait, long enough to notice a signal that never comes."""
    return release.wait(timeout=timeout)


def _set_phase() -> threading.Event:
    phase = threading.Event()
    phase.set()
    return phase


def _sends_recorded(monkeypatch: pytest.MonkeyPatch, *, dropped: int) -> list[int]:
    """Record SIGINT sends through ``signal.pthread_kill``, dropping the first ``dropped``."""
    real_kill = signal.pthread_kill
    sends: list[int] = []

    def _pthread_kill(thread_id: int, signum: int) -> None:
        sends.append(signum)
        if len(sends) > dropped:
            real_kill(thread_id, signum)

    monkeypatch.setattr(signal, "pthread_kill", _pthread_kill)
    return sends


def test_a_dropped_first_signal_is_sent_again(monkeypatch: pytest.MonkeyPatch) -> None:
    """A signal that is lost while the wait is not yet parked must not leave the wait asleep.

    Expected: with the first send dropped, the main thread's wait still ends in a
    KeyboardInterrupt, after a second send.
    Source: the helper's contract: it delivers until the signal has been handled.
    """
    sends = _sends_recorded(monkeypatch, dropped=1)
    original = signal.getsignal(signal.SIGINT)
    with (
        sigint_to_main_thread_when(_set_phase(), waiting_in="_waiting_here") as record,
        pytest.raises(KeyboardInterrupt),
    ):
        _waiting_here(threading.Event(), timeout=10)
    assert len(sends) >= 2  # a retry before handling is legitimate on a loaded runner
    assert signal.getsignal(signal.SIGINT) is original
    assert record.sender is not None
    assert not record.sender.is_alive()


def test_nothing_is_sent_once_the_signal_has_been_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the interrupt lands, the main thread waits again where it was; no signal follows.

    Expected: back inside the same wait function, no send happens, and no second interrupt
    reaches the block or its cleanup.
    Source: the helper's contract: it never sends once the signal has been delivered.
    """
    sends = _sends_recorded(monkeypatch, dropped=0)
    with sigint_to_main_thread_when(_set_phase(), waiting_in="_waiting_here"):
        with pytest.raises(KeyboardInterrupt):
            _waiting_here(threading.Event())
        at_delivery = len(sends)
        assert at_delivery >= 1
        # The sender's predicate is true again here: only the delivered check can hold it back.
        assert _waiting_here(threading.Event(), timeout=1) is False
    assert len(sends) == at_delivery


def _interrupted_then_signalled_again() -> list[str]:
    """Wait until interrupted, then take a second SIGINT while still inside this function.

    Each interrupt is caught here and recorded, so a second one fails the test's assertion
    instead of ending the session.
    """
    interrupts: list[str] = []
    try:
        threading.Event().wait(timeout=10)
    except KeyboardInterrupt:
        interrupts.append("first")
    try:
        # The handler runs here, with this function on the interrupted stack.
        signal.raise_signal(signal.SIGINT)
    except KeyboardInterrupt:
        interrupts.append("second")
    return interrupts


def test_a_second_signal_inside_the_named_function_does_not_raise() -> None:
    """A second SIGINT that lands in ``waiting_in`` after the first was handled must not raise.

    Expected: the wait is interrupted once; a SIGINT sent by hand afterwards, from inside the
    same named function, runs the handler without a second KeyboardInterrupt.
    Source: the helper's contract: exactly one KeyboardInterrupt is visible.
    """
    with sigint_to_main_thread_when(
        _set_phase(), waiting_in="_interrupted_then_signalled_again"
    ) as record:
        assert _interrupted_then_signalled_again() == ["first"]
        assert record.handled >= 2
    assert record.delivered


def test_a_signal_outside_the_named_function_is_ignored() -> None:
    """A SIGINT that lands while the main thread is elsewhere must not raise.

    Expected: with the context active and the body outside ``waiting_in``, a signal sent by
    hand runs the handler, which does nothing; the original handler is back after the exit.
    Source: the helper's contract: it raises only for a signal interrupting ``waiting_in``.
    """
    original = signal.getsignal(signal.SIGINT)
    with sigint_to_main_thread_when(threading.Event(), waiting_in="_waiting_here") as record:
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            pytest.fail("the handler raised for a signal outside the named function")
        assert record.handled == 1
        assert not record.delivered
    assert signal.getsignal(signal.SIGINT) is original
    assert record.sender is not None
    assert not record.sender.is_alive()


def test_a_phase_reached_late_still_gets_its_whole_wait_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The time spent waiting for the phase must not eat the time for looking and sending.

    Expected: on a clock that reads 0 until the phase is reached and 5 from then on, a wait
    budget of 1 still delivers the signal, because it starts when the phase is reached.
    Source: the helper's contract: the phase wait and the send have separate budgets.
    """
    phase = threading.Event()
    reads_before_the_phase = 0
    in_the_phase_wait = threading.Event()

    def _clock() -> float:
        nonlocal reads_before_the_phase
        if phase.is_set():
            return 5.0
        reads_before_the_phase += 1
        # The sender reads once to start its budget, then once per turn of the phase wait.
        if reads_before_the_phase >= 3:
            in_the_phase_wait.set()
        return 0.0

    monkeypatch.setattr(helpers, "_monotonic", _clock)
    monkeypatch.setattr(helpers, "PHASE_BUDGET_SECONDS", 10.0)
    monkeypatch.setattr(helpers, "WAIT_BUDGET_SECONDS", 1.0)
    with sigint_to_main_thread_when(phase, waiting_in="_waiting_here") as record:
        assert in_the_phase_wait.wait(timeout=10)
        phase.set()
        with pytest.raises(KeyboardInterrupt):
            _waiting_here(threading.Event(), timeout=5)
    assert record.delivered


def test_a_send_lost_at_the_end_of_the_wait_budget_is_still_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding the wait late in the wait budget must not leave a lost first send unretried.

    Expected: on a clock that reads 0 until the first send and 2 from then on, past a wait
    budget of 1, the dropped first send is followed by a second one that interrupts the wait.
    Source: the helper's contract: the retries get their own budget from the first sighting.
    """
    sends = _sends_recorded(monkeypatch, dropped=1)
    monkeypatch.setattr(helpers, "_monotonic", lambda: 2.0 if sends else 0.0)
    monkeypatch.setattr(helpers, "WAIT_BUDGET_SECONDS", 1.0)
    with (
        sigint_to_main_thread_when(_set_phase(), waiting_in="_waiting_here") as record,
        pytest.raises(KeyboardInterrupt),
    ):
        _waiting_here(threading.Event(), timeout=5)
    assert len(sends) >= 2
    assert record.delivered
    assert not record.gave_up


def test_a_signal_never_delivered_fails_the_block(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sender that runs out of budget must fail the test, not leave it passing or waiting.

    Expected: with every send dropped and the clock past the retry budget after the first one,
    the sender gives up, and the block's exit raises an AssertionError saying so; the original
    handler is back and the sender has ended.
    Source: the helper's contract: an undelivered signal is a failure of the block.
    """
    sends = _sends_recorded(monkeypatch, dropped=1_000_000)
    monkeypatch.setattr(helpers, "_monotonic", lambda: 100.0 if sends else 0.0)
    original = signal.getsignal(signal.SIGINT)
    with (
        pytest.raises(AssertionError, match="SIGINT was never delivered"),
        sigint_to_main_thread_when(_set_phase(), waiting_in="_waiting_here") as record,
    ):
        assert _waiting_here(threading.Event(), timeout=2) is False
    assert record.gave_up
    assert not record.delivered
    assert sends
    assert signal.getsignal(signal.SIGINT) is original
    assert record.sender is not None
    assert not record.sender.is_alive()
