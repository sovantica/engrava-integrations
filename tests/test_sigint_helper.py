"""The real-signal helper of ``tests.conftest`` delivers its signal until it is handled."""

from __future__ import annotations

import contextlib
import signal
import threading

import pytest

from tests.conftest import requires_a_real_signal_to_one_thread, sigint_to_main_thread_when

pytestmark = [pytest.mark.real_signal, requires_a_real_signal_to_one_thread]


def _waiting_here(release: threading.Event, timeout: float = 3) -> bool:
    """Park the main thread in an event wait, long enough to notice a signal that never comes."""
    return release.wait(timeout=timeout)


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
    phase = threading.Event()
    phase.set()
    original = signal.getsignal(signal.SIGINT)
    with (
        sigint_to_main_thread_when(phase, waiting_in="_waiting_here"),
        pytest.raises(KeyboardInterrupt),
    ):
        _waiting_here(threading.Event(), timeout=10)  # outlasts the firer's 5 s budget
    assert len(sends) >= 2  # a retry before handling is legitimate on a loaded runner
    assert signal.getsignal(signal.SIGINT) is original
    assert not any("_fire" in thread.name for thread in threading.enumerate())


def test_nothing_is_sent_once_the_signal_has_been_handled(monkeypatch: pytest.MonkeyPatch) -> None:
    """After the interrupt lands, the main thread waits again where it was; no signal follows.

    Expected: back inside the same wait function, no send happens, and no second interrupt
    reaches the block or its cleanup.
    Source: the helper's contract: it never sends once the signal has been delivered.
    """
    sends = _sends_recorded(monkeypatch, dropped=0)
    phase = threading.Event()
    phase.set()
    with sigint_to_main_thread_when(phase, waiting_in="_waiting_here"):
        with pytest.raises(KeyboardInterrupt):
            _waiting_here(threading.Event())
        at_delivery = len(sends)
        assert at_delivery >= 1
        # The firer's predicate is true again here: only the delivered check can hold it back.
        assert _waiting_here(threading.Event(), timeout=1) is False
    assert len(sends) == at_delivery


def test_a_second_run_of_the_handler_does_not_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """A signal that is still pending after the first one is handled must not interrupt again.

    Expected: a SIGINT sent by hand after the helper's interrupt has landed is ignored.
    Source: the helper's contract: exactly one KeyboardInterrupt is visible.
    """
    phase = threading.Event()
    phase.set()
    with sigint_to_main_thread_when(phase, waiting_in="_waiting_here"):
        with pytest.raises(KeyboardInterrupt):
            _waiting_here(threading.Event())
        try:
            signal.raise_signal(signal.SIGINT)
            threading.Event().wait(0.05)
        except KeyboardInterrupt:
            pytest.fail("a second SIGINT raised a second KeyboardInterrupt")


def test_an_interrupt_that_lands_during_cleanup_still_joins_and_restores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first delivery may come while the block is already being left.

    Expected: the interrupt may propagate, but the firer thread has ended and the original
    handler is back by the time it does.
    Source: the helper's contract: cleanup always joins the firer, then restores the handler.
    """
    real_kill = signal.pthread_kill
    leave = threading.Event()

    def _kill_as_the_block_ends(thread_id: int, signum: int) -> None:
        leave.set()  # the main thread leaves the block, and waits for the firer's lock
        threading.Event().wait(0.2)
        real_kill(thread_id, signum)  # the signal is first delivered during the cleanup

    monkeypatch.setattr(signal, "pthread_kill", _kill_as_the_block_ends)
    phase = threading.Event()
    phase.set()
    original = signal.getsignal(signal.SIGINT)
    with (
        contextlib.suppress(KeyboardInterrupt),
        sigint_to_main_thread_when(phase, waiting_in="_waiting_here"),
    ):
        _waiting_here(leave, timeout=10)
    assert not any("_fire" in thread.name for thread in threading.enumerate())
    assert signal.getsignal(signal.SIGINT) is original
