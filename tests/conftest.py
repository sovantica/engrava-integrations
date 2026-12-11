"""Shared fixtures and helpers for the whole suite."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import signal
import sys
import threading
import time
from typing import TYPE_CHECKING, Any

import pytest

from engrava_integrations._bridge import Bridge

if TYPE_CHECKING:
    import contextvars
    from collections.abc import Callable, Coroutine, Iterator
    from pathlib import Path
    from types import FrameType

    from engrava_integrations.openai_agents import EngravaSessionStore

#: Per-adapter CI jobs select by one of these markers -- one job per
#: adapter, the shared tests plus that adapter's own, each within the
#: CI Linux runner's own 120 s budget. Auto-applied below by
#: a test file's own directory -- nothing under ``tests/`` needs to name
#: its own adapter by hand.
_ADAPTER_DIRECTORIES: dict[str, str] = {
    "openai_agents": "adapter_openai_agents",
    "google_adk": "adapter_google_adk",
    "langgraph": "adapter_langgraph",
}


#: The release tooling's tests run its scripts as subprocesses and read the repository's own
#: workflows and files, so each touches real local resources (the ``integration`` level).
_INTEGRATION_PATHS: frozenset[str] = frozenset({"release", "test_compatibility_record.py"})


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Mark every test under an adapter's own test directory with that adapter's marker.

    A test outside all three directories (the shared bridge/mapping
    tests, the replay gate, the upgrade path, the dependency-range and
    scope-unchanged checks) gets no adapter marker -- a per-adapter CI
    job's own ``-m`` selection below includes it by not excluding it.
    The release tooling's tests (``tests/release/`` and
    ``tests/test_compatibility_record.py``) are marked ``integration``.
    """
    for item in items:
        parts = item.nodeid.split("::", 1)[0].split("/")
        if len(parts) >= 2 and parts[0] == "tests":
            marker = _ADAPTER_DIRECTORIES.get(parts[1])
            if marker is not None:
                item.add_marker(getattr(pytest.mark, marker))
            if parts[1] in _INTEGRATION_PATHS:
                item.add_marker(pytest.mark.integration)


def returned(call: Callable[[], object]) -> object:
    """Call ``call`` and hand back whatever it returns, as plain ``object``.

    ``close()``'s own declared return type is ``None`` -- every real call
    site; using that call's result as a value anywhere (``assert ... is
    None``, an append, a tuple) is exactly what mypy's ``func-returns-value``
    check calls pointless, since the type alone already proves it. For a
    behavioural regression test that is the opposite of pointless: it is
    the check that a given call path still really returns ``None``, in
    place of an interrupt or any other value a defect could return
    instead (``Bridge``'s own close sequence returns an interrupt as a
    value internally; this is what confirms it never reaches a caller that
    way). Typing this helper's own parameter as ``Callable[[], object]``
    -- wider than the ``() -> None`` every caller here actually passes --
    is what erases the narrower, statically-known fact and lets the
    assertion stand.
    """
    return call()


def write_config(tmp_path: Path, *, extra_yaml: str = "") -> Path:
    """Write a minimal ``engrava.yaml`` under ``tmp_path`` and return its path."""
    config_path = tmp_path / "engrava.yaml"
    db_path = tmp_path / "engrava.db"
    config_path.write_text(
        f'database:\n  path: "{db_path.as_posix()}"\n  wal_mode: true\n{extra_yaml}',
        encoding="utf-8",
    )
    return config_path


@pytest.fixture
def config_path(tmp_path: Path) -> Path:
    """A minimal, valid ``engrava.yaml`` config file."""
    return write_config(tmp_path)


@pytest.fixture
def opened_store(
    config_path: Path, request: pytest.FixtureRequest
) -> Iterator[EngravaSessionStore]:
    """A synchronously-opened :class:`EngravaSessionStore`, closed on teardown.

    Opens a real on-disk database (``config_path``'s own ``engrava.db``),
    so every test that uses this fixture is marked ``integration`` -- it
    stays in the default selection; the marker only names what the test
    touches.
    """
    request.node.add_marker(pytest.mark.integration)
    from engrava_integrations.openai_agents import EngravaSessionStore

    store = EngravaSessionStore.open(config_path)
    try:
        yield store
    finally:
        store.close()


def _stack(frame: FrameType | None) -> list[FrameType]:
    frames = []
    while frame is not None:
        frames.append(frame)
        frame = frame.f_back
    return frames


def main_thread_is_blocked_in_a_wait(waiting_in: str, timeout: float = 5.0) -> bool:
    """Return ``True`` once the main thread is parked in a wait made inside ``waiting_in``.

    A blocked thread can set no event of its own, so this is the one phase
    a handshake cannot announce: it is observed instead, from the main
    thread's current stack -- its innermost frame must be
    ``threading.Condition.wait``, where every blocking wait of the lifecycle
    (``Future.result``, ``Event.wait``) parks, and a function named
    ``waiting_in`` must be on the stack above it. ``Thread.start`` waits the
    same way for a new thread to boot; a wait inside it is a different phase
    and does not count. Returns ``False`` if that never happens within
    ``timeout``.
    """
    main_ident = threading.main_thread().ident
    assert main_ident is not None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        frames = _stack(sys._current_frames().get(main_ident))
        if (
            frames
            and frames[0].f_code.co_name == "wait"
            and frames[0].f_code.co_filename == threading.__file__
            and not any(
                f.f_code.co_name == "start" and f.f_code.co_filename == threading.__file__
                for f in frames
            )
            and any(f.f_code.co_name == waiting_in for f in frames)
        ):
            return True
        time.sleep(0.001)
    return False


requires_a_real_signal_to_one_thread = pytest.mark.skipif(
    not hasattr(signal, "pthread_kill"),
    reason="signal.pthread_kill is not available on this platform (Windows)",
)
"""Apply to any test that uses :func:`sigint_to_main_thread_when`.

This skips at collection, before the test's own setup runs. Skipping only
once the test is already underway (inside the helper itself) is too late on
a platform with no ``signal.pthread_kill``: a test typically starts one or
more background threads, a collaborator holds, *then* enters the helper, so
a skip raised from inside it leaves those threads with no one left to
release them, and the ones that are not daemons then block process exit
forever. The helper's own internal check stays in place as a backstop for
any caller that reaches it without this marker.
"""


#: How long the sender waits for the phase to be reached, in seconds. A test may shorten it.
PHASE_BUDGET_SECONDS = 5.0
#: How long, once the phase is reached, the sender looks for the main thread's wait, in seconds.
WAIT_BUDGET_SECONDS = 10.0
#: How long, from the first time the wait is seen, the sender keeps resending, in seconds.
RETRY_BUDGET_SECONDS = 5.0
#: The clock the sender's budgets are measured on; a test of the helper replaces it.
_monotonic = time.monotonic


@dataclasses.dataclass
class SigintRecord:
    """What :func:`sigint_to_main_thread_when` did, for a test of the helper itself."""

    sender: threading.Thread | None = None
    """The thread that sends the signals."""
    handled: int = 0
    """How many times the handler ran, whether or not it raised."""
    delivered: bool = False
    """Whether the handler raised ``KeyboardInterrupt``, which it does once."""
    stopped: bool = False
    """Whether the block has ended, after which nothing is sent and nothing is raised."""
    gave_up: bool = False
    """Whether the sender ran out of budget before delivering, which fails the block's exit."""


def _stack_has(frame: FrameType | None, name: str) -> bool:
    return any(f.f_code.co_name == name for f in _stack(frame))


def _give_up(decision: threading.RLock, record: SigintRecord) -> None:
    with decision:
        if not record.delivered and not record.stopped:
            record.gave_up = True


def _send_until_handled(
    phase: threading.Event,
    waiting_in: str,
    main_ident: int,
    decision: threading.RLock,
    record: SigintRecord,
) -> None:
    """Send SIGINT to the main thread while it waits in ``waiting_in``, until it is handled.

    Three budgets in turn bound the polling, not lock acquisition or scheduling: the phase wait
    gets ``PHASE_BUDGET_SECONDS``; once the phase is reached, a fresh ``WAIT_BUDGET_SECONDS``
    covers looking for the wait; and the first time the wait is seen, a fresh
    ``RETRY_BUDGET_SECONDS`` covers the resends, so a first send lost at the very end of the
    look still has many retries behind it. Looks last at most 50 ms, so a stop is noticed at
    once. Running out of any budget before the signal is delivered is recorded as a give-up.
    The thread never waits on the main thread, only on ``decision``, which the main thread
    holds for a few statements at a time. The caller joins this thread so that no sender is
    alive when the original handler is restored, and makes no claim about how long that takes.
    """
    phase_deadline = _monotonic() + PHASE_BUDGET_SECONDS
    while not phase.wait(timeout=0.01):
        with decision:
            if record.stopped:
                return
        if _monotonic() >= phase_deadline:
            _give_up(decision, record)
            return
    deadline = _monotonic() + WAIT_BUDGET_SECONDS
    retrying = False
    while _monotonic() < deadline:
        with decision:
            if record.delivered or record.stopped:
                return
        # A short look, so that the loop returns to the stop check at least every 50 ms.
        if not main_thread_is_blocked_in_a_wait(waiting_in, timeout=0.05):
            continue
        if not retrying:
            retrying = True
            deadline = _monotonic() + RETRY_BUDGET_SECONDS
        with decision:
            if record.delivered or record.stopped:
                return
            signal.pthread_kill(main_ident, signal.SIGINT)
        time.sleep(0.2)
    _give_up(decision, record)


@contextlib.contextmanager
def sigint_to_main_thread_when(phase: threading.Event, waiting_in: str) -> Iterator[SigintRecord]:
    """Deliver a real SIGINT to the main thread once ``phase`` is set and it is parked in a wait.

    A real, OS-delivered signal -- not ``_thread.interrupt_main()``, which
    only sets a flag and so cannot interrupt a blocked lock acquisition. The
    test using this must run on the main thread (a plain ``def``), since a
    signal is only ever handled there. ``waiting_in`` names a function that is
    on the main thread's stack while it waits.

    The wait is observed from the main thread's Python frames, so the C-level
    lock acquire may not be parked yet when the signal is sent; a signal sent
    in that gap is only flagged, and the thread then sleeps through it. So the
    signal is re-sent every 0.2 s while the main thread is still blocked in
    ``waiting_in``, until it has been handled or the retry budget has run out.
    A sender that runs out of budget without delivering fails the block's exit
    with an ``AssertionError``, once the block has ended; a caller whose wait
    only the interrupt can end must bound that wait, or it is never reached.

    The handler raises ``KeyboardInterrupt`` once, and only if the interrupted
    stack holds a function named ``waiting_in``; a signal that lands anywhere
    else, such as during the cleanup, is ignored. Nothing is sent once it has
    raised or the block has ended. The original SIGINT handler is restored on
    exit, after the sender thread has ended. The yielded record exposes the
    sender thread and the handler's counters to a test of the helper itself.

    Skipped by name on a platform with no ``signal.pthread_kill`` (Windows):
    there is no equivalent way to deliver a real signal to a specific
    thread there, so a test built on this helper has nothing to run.
    """
    if not hasattr(signal, "pthread_kill"):
        pytest.skip("signal.pthread_kill is not available on this platform (Windows)")
    main_ident = threading.main_thread().ident
    assert main_ident is not None
    # Plain state, read and written under ``decision``. The handler must never touch an Event or
    # any other non-reentrant lock: Python may run it again while it runs, on the same thread.
    decision = threading.RLock()
    record = SigintRecord()

    def _handler(signum: int, frame: FrameType | None) -> None:
        with decision:
            record.handled += 1
            raises = not record.delivered and not record.stopped and _stack_has(frame, waiting_in)
            if raises:
                record.delivered = True
        if raises:
            raise KeyboardInterrupt

    sender = threading.Thread(
        target=_send_until_handled,
        args=(phase, waiting_in, main_ident, decision, record),
        daemon=True,
    )
    record.sender = sender
    original_handler = signal.signal(signal.SIGINT, _handler)
    try:
        sender.start()
        yield record
    finally:
        # Every path runs all three steps, in order: stop the sender, join it, restore the handler.
        try:
            with decision:
                record.stopped = True
        finally:
            try:
                if sender.ident is not None:  # it was started
                    sender.join()
            finally:
                signal.signal(signal.SIGINT, original_handler)
        # The sender has ended, so the record is final. Raised on every exit path: when the
        # body failed because the interrupt never came, that failure is this one's context.
        if record.gave_up:
            msg = (
                f"SIGINT was never delivered: the sender ran out of budget before the main "
                f"thread's wait in {waiting_in!r} was interrupted"
            )
            raise AssertionError(msg)


@contextlib.contextmanager
def recorded_thread_exceptions() -> Iterator[list[threading.ExceptHookArgs]]:
    """Record every unhandled thread exception raised inside the block, instead of reporting it."""
    calls: list[threading.ExceptHookArgs] = []
    original_excepthook = threading.excepthook
    threading.excepthook = calls.append
    try:
        yield calls
    finally:
        threading.excepthook = original_excepthook


def _qualname(coro: object) -> str:
    return str(getattr(coro, "__qualname__", ""))


def refuse_submissions(
    monkeypatch: pytest.MonkeyPatch, *, of: str, times: int | None = 1
) -> list[str]:
    """Make every bridge loop refuse to accept the coroutine whose name ends with ``of``.

    An ordinary failure at the loop's own boundary: ``call_soon_threadsafe``
    raises ``RuntimeError`` for that coroutine's submission -- ``times``
    times, or every time when ``None`` -- and accepts everything else.
    Returns the names refused so far.
    """
    original = asyncio.base_events.BaseEventLoop.call_soon_threadsafe
    refused: list[str] = []

    def _call_soon_threadsafe(
        loop: asyncio.base_events.BaseEventLoop,
        callback: Callable[..., object],
        *args: object,
        context: contextvars.Context | None = None,
    ) -> asyncio.Handle:
        submitted = getattr(callback, "__func__", None) is Bridge._start_task
        coro = getattr(args[0], "coro", None) if args else None
        if submitted and _qualname(coro).endswith(of) and (times is None or len(refused) < times):
            refused.append(_qualname(coro))
            msg = "the loop refused the submission"
            raise RuntimeError(msg)
        return original(loop, callback, *args, context=context)

    monkeypatch.setattr(
        asyncio.base_events.BaseEventLoop, "call_soon_threadsafe", _call_soon_threadsafe
    )
    return refused


def refuse_tasks(
    loop: asyncio.AbstractEventLoop, *, of: str, times: int = 1, cancelled: bool = False
) -> list[str]:
    """Install a task factory on ``loop`` that refuses the coroutine whose name ends with ``of``.

    The refusal raises ``RuntimeError``, or ``asyncio.CancelledError`` when
    ``cancelled``. Installed on the loop's own thread, through a handshake.
    Every other coroutine gets an ordinary task. Returns the names refused
    so far.
    """
    refused: list[str] = []
    installed = threading.Event()

    def _factory(
        factory_loop: asyncio.AbstractEventLoop,
        coro: Coroutine[object, object, object],
        # A real forwarding wrapper, not a fixed `context=`-only signature:
        # CPython has passed more keywords than `context` to a custom task
        # factory before (and a later 3.12/3.13 patch release could again),
        # so this accepts and forwards whatever is actually given rather
        # than silently dropping an argument this loop's own create_task()
        # expects to have reached Task's constructor. `Any` here is
        # deliberate -- the one way to keep the forward genuinely generic
        # under mypy --strict.
        **kwargs: Any,  # noqa: ANN401 -- a real forward has to accept whatever arrives
    ) -> asyncio.Task[object]:
        if _qualname(coro).endswith(of) and len(refused) < times:
            refused.append(_qualname(coro))
            if cancelled:
                raise asyncio.CancelledError
            msg = "the task factory refused it"
            raise RuntimeError(msg)
        return asyncio.Task(coro, loop=factory_loop, **kwargs)

    def _install() -> None:
        # The typeshed ``_TaskFactory`` protocol declares only the two
        # positional parameters (loop, coro); CPython's own
        # ``BaseEventLoop.create_task`` additionally passes ``context=`` as
        # a keyword when one is active, which this factory accepts and the
        # stub does not describe -- a known stub narrowness, not a type
        # error in this factory.
        loop.set_task_factory(_factory)  # type: ignore[arg-type]
        installed.set()

    loop.call_soon_threadsafe(_install)
    assert installed.wait(timeout=5)
    return refused
