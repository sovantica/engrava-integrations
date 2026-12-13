"""The shared concurrency bridge.

One long-lived event loop on one dedicated thread, for the lifetime of an
adapter-store instance, built and torn down by :class:`asyncio.Runner`. Every
call that must touch the underlying resource runs as one task on that loop,
and its outcome is marshalled back to whichever context called it -- a
synchronous caller, a worker thread, or the caller's own event loop -- through
a future the bridge itself owns.

This module owns no write-serialization, topology or atomicity claim: the
resource it bridges to (an Engrava store, for the first adapter) serializes
its own writes, and this module neither shortens nor extends that. What it
owns is the loop, the marshalling, collaborator residency, and the generic
open/admit/drain/close lifecycle every adapter needs around a resource that
must be opened once and closed once -- synchronously, on both ends.

Failures fall into three classes, kept apart on purpose. An ordinary
``Exception`` -- from the resource, a collaborator, the operating system or the
loop's own machinery -- gets the full lifecycle guarantees: its caller receives
it, and the bridge leaves nobody waiting and nothing admitting on a loop that is
gone. A cancelled async caller propagates into its call's task. A
``KeyboardInterrupt`` or ``SystemExit`` carries no recovery guarantee: on a
caller's thread it is re-raised to that caller, on the bridge loop it is
recorded and translated into the died error; every cleanup attempted around one
is best effort, and what it fails to reclaim stays until the process exits.

Private module -- reused by later framework adapters, each of which supplies
its own typed closed/re-entry/event-loop/died exceptions.
"""

from __future__ import annotations

import asyncio
import functools
import threading
from concurrent.futures import Future, InvalidStateError
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

T = TypeVar("T")
#: Independent of the class's own ``T`` (the resource the bridge opens):
#: ``call``/``call_sync`` schedule arbitrary calls against an already-open
#: resource, not only ones that return it.
R = TypeVar("R")

#: Interrupts: caught on a caller's thread only to hand work already under
#: way to the bridge, best effort, before re-raising them to that caller.
_INTERRUPTS = (KeyboardInterrupt, SystemExit)


class _BridgeThread(threading.Thread):
    """The dedicated thread a bridge runs its loop on.

    A type of its own so that any code can tell it is running on *some*
    bridge's thread -- a collaborator there that tries to open a new store
    is refused exactly like one calling back into its own bridge.
    """


def _running_event_loop_exists() -> bool:
    """Return whether the calling thread currently has a running event loop.

    Used by ``open``/``close``: both block, and blocking a thread whose own
    event loop is running would freeze that loop -- or, for ``close``, can
    deadlock outright if an admitted call needs that same loop to make
    progress.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _settle_exception(fut: Future[Any], exc: BaseException) -> None:
    """Fail ``fut`` with ``exc`` unless something else already completed it.

    The first completer wins: a future already settled -- its caller
    cancelled it, or the bridge's death failed it -- keeps that outcome.
    """
    if fut.done():
        return
    try:
        fut.set_exception(exc)
    except InvalidStateError:
        # Completed concurrently (its caller's own cancel) since the check.
        return


def _propagate_cancellation(task: asyncio.Task[Any], fut: Future[Any]) -> None:
    """Carry a caller's cancellation of ``fut`` into the task running its call.

    Registered on the caller-facing future once its task exists. Scheduled
    onto the task's own loop rather than called here, since this runs on
    whichever thread cancelled the future.
    """
    if fut.cancelled():
        task.get_loop().call_soon_threadsafe(task.cancel)


class BridgeClosedError(RuntimeError):
    """Raised when a call is attempted after the bridged resource has closed.

    Generic default; an adapter ordinarily supplies its own typed subclass to
    :class:`Bridge` so this error carries the adapter's own vocabulary.
    """


class BridgeReentryError(RuntimeError):
    """Raised when a call originates on a bridge's own loop or thread.

    A collaborator (an embedding provider, a hook, a producer) running on
    the bridge loop is doing so inside the task that already holds whatever
    lock the resource takes for the call it is part of -- a lock that is
    typically task-reentrant, so that same task could use the resource
    again directly. A call back into the bridge does not stay that task,
    though: the bridge always runs it as a *new* one, and task-reentrance
    does not extend to a different task merely because it runs on the same
    loop or thread. That new task would wait for the lock the collaborator's
    own task still holds, while that task waits on the new one to return --
    a deadlock neither can break on its own. Opening a new resource from any
    bridge's thread is refused the same way: it would block that bridge's
    loop for as long as the open takes. Generic default; an adapter
    ordinarily supplies its own typed subclass.
    """


class BridgeOnEventLoopError(RuntimeError):
    """Raised when ``open``/``close`` is called from a thread with a running event loop.

    Both block; on a thread whose own event loop is running, blocking would
    freeze it, and closing can deadlock outright when an admitted call needs
    that same loop to make progress. Called from a bridge's own thread,
    :class:`BridgeReentryError` is raised instead (see its own docstring).
    Generic default; an adapter ordinarily supplies its own typed subclass.
    """


class BridgeDiedError(RuntimeError):
    """Raised when the bridge's own loop ended for any reason other than an ordinary close.

    ``asyncio`` lets ``KeyboardInterrupt`` and ``SystemExit`` escape a loop
    by design -- a collaborator that raises one on the bridge loop ends that
    loop with tasks still pending on it. The bridge records that exception
    instead of re-raising it on its own thread, and translates it: before
    any teardown runs, it stops admitting and fails every call it had handed
    out and not yet seen finish with this error, chained (``__cause__``) to
    the original exception. A later call, and a later close, are refused the
    same way; ``close()`` on a dead bridge returns at once without touching
    the resource. This is best effort -- an interrupt carries no recovery
    guarantee -- but it is what the bridge attempts. Generic default; an
    adapter ordinarily supplies its own typed subclass.
    """


class _Submission(Generic[R]):
    """One call on its way to the loop: its coroutine and its caller-facing future.

    ``taken`` is set on the loop by the callback that starts the call's task.
    It is what tells a disposal handed over by an interrupted submission
    whether that callback ever ran -- the coroutine's own state cannot tell:
    a task whose first step has not run yet still holds a coroutine that has
    never started. It is read on the loop, and on the interrupted caller's
    own thread only once the loop is closed, when nothing can set it any more.
    """

    def __init__(self, coro: Coroutine[object, object, R], fut: Future[R]) -> None:
        self.coro = coro
        self.fut = fut
        self.taken = False


class _CloseAttempt:
    """One run of the close sequence, and its outcome for every close() waiting on it."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.error: BaseException | None = None
        # Set on the bridge loop once the resource's own close has begun;
        # read by the sequence only after the closer's future has settled.
        self.resource_close_started = False
        # Set when the attempt ended without the resource's close ever
        # running: then every closer waiting on it is told so, not just the
        # first, since the resource is still open.
        self.unrun_close_error: RuntimeError | None = None

    def outcome_for(self, *, first: bool) -> BaseException | None:
        """Return what one closer waiting on this finished attempt receives.

        The first closer receives the sequence's own exception, if any. A
        later closer receives ``None`` -- except when the resource's close
        never ran: then it receives the same error, as a fresh instance of
        its own, since one exception object is never raised on several
        threads at once.
        """
        if first:
            return self.error
        if self.unrun_close_error is None:
            return None
        error = RuntimeError(*self.unrun_close_error.args)
        error.__cause__ = self.unrun_close_error.__cause__
        return error


class Bridge(Generic[T]):
    """Owns one event loop on one dedicated thread, for one adapter-store instance.

    Type parameter ``T`` is the resource the bridge opens and closes (an
    Engrava store, for the first adapter) -- the bridge itself never inspects
    it; opening, preparing and closing it are supplied as coroutine
    factories by the caller. The loop itself is built and torn down by
    :class:`asyncio.Runner`, the standard library's own teardown rather than
    a copy of it: the bridge thread runs exactly one coroutine, which waits
    for an explicit shutdown signal.

    Every future this bridge hands to a caller is its own -- never the one
    :func:`asyncio.run_coroutine_threadsafe` would return -- so the bridge
    alone decides how it settles: by its call's own outcome, by its
    caller's cancellation, or by the loop's death, whichever comes first.
    """

    def __init__(
        self,
        *,
        closed_error: type[Exception] = BridgeClosedError,
        reentry_error: type[Exception] = BridgeReentryError,
        event_loop_error: type[Exception] = BridgeOnEventLoopError,
        died_error: type[Exception] = BridgeDiedError,
    ) -> None:
        """Construct an unstarted bridge.

        Args:
            closed_error: Exception type raised when a call is attempted
                after the resource has closed (or before it has opened).
            reentry_error: Exception type raised when a call originates on
                the bridge's own loop or thread, or ``open`` on any
                bridge's thread.
            event_loop_error: Exception type raised when ``open`` or
                ``close`` is called from a thread -- other than a bridge's
                own -- that currently has a running event loop.
            died_error: Exception type raised when the bridge's own loop
                ended for any reason other than an ordinary close.

        """
        self._closed_error = closed_error
        self._reentry_error = reentry_error
        self._event_loop_error = event_loop_error
        self._died_error = died_error
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: _BridgeThread | None = None
        # Not bound to any loop until the bridge loop first waits on it.
        self._shutdown_signal = asyncio.Event()
        # The lifecycle lock and its condition. They guard the state flags
        # and the in-flight set below and nothing else: never an await, a
        # submission or a store call.
        self._state_lock = threading.Lock()
        self._drain_cv = threading.Condition(self._state_lock)
        self._admitting = False
        self._dead = False
        # The close attempt under way or finished; ``None`` until the first
        # close, and again after an attempt whose resource close never ran.
        self._close_attempt: _CloseAttempt | None = None
        # Every future handed out and not yet settled by its own task: the
        # admitted calls a close drains, plus the open step and the closer.
        # Heterogeneous result types -- the set only ever fails or discards
        # these, never reads a result from one -- hence ``Any``.
        self._in_flight: set[Future[Any]] = set()
        self._dead_exception: BaseException | None = None
        self._teardown_error: BaseException | None = None
        # Loop-confined: read and written on the bridge thread only.
        self._open_abandoned = False
        self._open_retained = False
        self._open_result: tuple[T] | None = None
        self._abandoned_close_task: asyncio.Task[None] | None = None

    # -- thread and loop -------------------------------------------------

    def start(self) -> None:
        """Start the dedicated loop and thread, built by ``asyncio.Runner``.

        Call once, before any other method. Startup success or failure is
        reported back synchronously: this never waits for a loop that will
        not come.

        Raises:
            Exception: Whatever building the loop raised -- including a
                failure inside the Runner's own initialization, where the
                loop is constructed. The thread has already exited by the
                time this raises.

        """
        ready = threading.Event()
        startup_error: list[BaseException] = []
        thread = _BridgeThread(
            target=self._run,
            args=(ready, startup_error),
            daemon=True,
            name="engrava-integrations-bridge",
        )
        self._thread = thread
        thread.start()
        ready.wait()
        if startup_error:
            thread.join()
            raise startup_error[0]

    def _run(self, ready: threading.Event, startup_error: list[BaseException]) -> None:
        """Run the bridge thread: build the loop, run it until told to stop, tear it down."""
        runner = asyncio.Runner()
        try:
            # The Runner builds its loop lazily, here: a construction
            # failure raises from this call, before any loop exists.
            loop = runner.get_loop()
        except BaseException as exc:  # noqa: BLE001 -- reported to start(), which raises it
            startup_error.append(exc)
            ready.set()
            return
        self._loop = loop
        ready.set()
        try:
            runner.run(self._shutdown_signal.wait())
        except BaseException as exc:  # noqa: BLE001 -- recorded; reaches callers as a cause only
            # The loop ended some other way than the shutdown signal --
            # most plausibly a collaborator raising KeyboardInterrupt or
            # SystemExit on it, which asyncio lets escape a loop by design.
            # Re-raising it from this thread's target would make it an
            # unhandled thread exception.
            self._mark_dead(exc)
        try:
            # The standard teardown: cancel leftover tasks and run them to
            # completion, shut down async generators and the default
            # executor, close the loop.
            runner.close()
        except BaseException as exc:  # noqa: BLE001 -- returned to a closer or reported, never unhandled
            self._record_teardown_error(loop, exc)

    def _record_teardown_error(self, loop: asyncio.AbstractEventLoop, exc: BaseException) -> None:
        """Keep a teardown failure for the caller waiting to collect it, or report it.

        A normal close and a failed open each wait for this thread and
        collect what it left here. After the loop died, or after an open its
        caller abandoned, nobody is waiting: the failure goes to the loop's
        own exception handler instead, the place for a background failure
        with no caller left to raise it to.
        """
        if self._dead or self._open_abandoned:
            loop.call_exception_handler(
                {"message": "tearing down the bridge's loop raised", "exception": exc}
            )
            return
        self._teardown_error = exc

    def _started(self) -> tuple[asyncio.AbstractEventLoop, _BridgeThread]:
        """Return the running loop and its thread; refuse use before a successful start."""
        if self._loop is None or self._thread is None:
            msg = "Bridge.start() was not called"
            raise RuntimeError(msg)
        return self._loop, self._thread

    def on_bridge_thread(self) -> bool:
        """Return whether the current thread is this bridge's own dedicated thread."""
        return threading.current_thread() is self._thread

    def open_gate(self) -> None:
        """Start admitting ordinary calls, once the bridged resource is open."""
        with self._state_lock:
            self._admitting = True

    # -- death -----------------------------------------------------------

    def _died_error_chained(self, message: str) -> Exception:
        """Build a fresh ``died_error`` instance, chained to the recorded original exception."""
        died = self._died_error(message)
        died.__cause__ = self._dead_exception
        return died

    def _mark_dead(self, exc: BaseException) -> None:
        """Run on the bridge thread, right after its loop ended abnormally, before teardown.

        In this order: stop admitting, fail every future still in flight
        with its own chained died error, then wake every waiting closer. A
        task's cleanup runs only in the teardown after this, and whatever a
        task later returns or raises is discarded, since its future is
        already settled. Only an interrupt ends a loop this way, so this is
        best effort.
        """
        emptied: set[Future[Any]] = set()
        with self._state_lock:
            self._dead_exception = exc
            self._dead = True
            self._admitting = False
            pending, self._in_flight = self._in_flight, emptied
        for fut in pending:
            _settle_exception(fut, self._died_error_chained("the bridge's own loop ended"))
        with self._drain_cv:
            self._drain_cv.notify_all()

    # -- running one coroutine on the loop -------------------------------

    def _track_and_submit(
        self,
        coro_factory: Callable[[], Coroutine[object, object, R]],
        *,
        admitted: bool,
    ) -> Future[R]:
        """Register one future, then build its coroutine and schedule it on the loop.

        For an ``admitted`` call, registering is admission: it happens only
        while the gate is open, in the caller's thread, before the
        coroutine even exists. The open step and the closer are not
        admitted calls, but are tracked the same way, so the bridge's death
        fails them too.
        """
        loop, _ = self._started()
        fut: Future[R] = Future()
        with self._state_lock:
            dead = self._dead
            accepted = not dead and (self._admitting or not admitted)
            if accepted:
                self._in_flight.add(fut)
        if dead:
            msg = "the bridge's own loop has already ended"
            raise self._died_error_chained(msg)
        if not accepted:
            msg = "the store is closed"
            raise self._closed_error(msg)
        try:
            coro = coro_factory()
        except BaseException:
            # Nothing will ever run to deregister it.
            self._depart(fut)
            raise
        submission = _Submission(coro, fut)
        try:
            loop.call_soon_threadsafe(self._start_task, submission)
        except _INTERRUPTS:
            # The interrupt may have landed after the loop had already queued
            # the call -- it may even have run, or be running now. So this
            # thread no longer touches it: the loop disposes of it, best
            # effort, and the interrupt is re-raised as itself.
            self._hand_disposal_to_the_loop(loop, submission)
            raise
        except Exception as exc:  # noqa: BLE001 -- settled into the future the caller waits on
            # The loop refused it -- which asyncio does only before queuing
            # anything -- so it never starts: close it, deregister it, and
            # fail the future with the refusal, unless the bridge's death
            # failed it first, which a closed loop usually means.
            coro.close()
            self._depart(fut)
            _settle_exception(fut, exc)
        return fut

    def _hand_disposal_to_the_loop(
        self, loop: asyncio.AbstractEventLoop, submission: _Submission[R]
    ) -> None:
        """Run on an interrupted submitter's thread: ask the loop to dispose of the call.

        Nothing raised in here escapes it -- a second interrupt included -- so
        the interrupt the caller is about to get is kept, as far as the
        adapter can keep it. Only when the loop is already closed does this
        thread clean up itself, and only if the loop never took the call:
        that coroutine never started, so closing it runs none of its code. A
        call the loop did take is left as it is -- its coroutine is never
        closed from here -- and stays until the process exits.
        """
        try:
            try:
                loop.call_soon_threadsafe(self._dispose_of_interrupted_submission, submission)
            except RuntimeError:
                if loop.is_closed() and not submission.taken:
                    submission.coro.close()
                    self._depart(submission.fut)
        except BaseException:  # noqa: BLE001 -- the first interrupt is what the caller gets
            return

    def _dispose_of_interrupted_submission(self, submission: _Submission[R]) -> None:
        """Run on the loop: finish a call whose submission an interrupt cut short.

        Queued after the callback that starts the call's task, if that one
        was queued at all -- so if it was, it has run, and it owns the call:
        the call runs on and its outcome is discarded, exactly as after an
        interrupt in a caller's wait. Otherwise the call never started:
        close its coroutine and deregister it, here.
        """
        if submission.taken:
            return
        submission.coro.close()
        self._depart(submission.fut)

    def _start_task(self, submission: _Submission[R]) -> None:
        """Run on the loop: start the call's task, whose outcome settles its future."""
        submission.taken = True
        coro, fut = submission.coro, submission.fut
        if fut.done():
            # Its caller cancelled it before it could start: never run it.
            coro.close()
            self._depart(fut)
            return
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- settled, below
            # A task factory installed on this loop refused it: release the
            # caller with that failure, and deregister it, here on the loop.
            # A cancellation is delivered exactly as from a task that ended
            # cancelled -- the future is cancelled -- and an interrupt is
            # not caught here at all.
            coro.close()
            self._depart(fut)
            if isinstance(exc, asyncio.CancelledError):
                fut.cancel()
            else:
                _settle_exception(fut, exc)
            return
        task.add_done_callback(functools.partial(self._deliver, fut))
        fut.add_done_callback(functools.partial(_propagate_cancellation, task))

    def _deliver(self, fut: Future[R], task: asyncio.Task[R]) -> None:
        """Run on the loop once ``task`` finished: deregister, then settle ``fut`` if still open.

        Deregistered here, on the loop, only once the task has genuinely
        finished -- however it finished -- never when the caller's own wait
        ends: a cancelled caller stops waiting at once while its task may
        still be unwinding (a rollback, for one), and a close must keep
        draining until that unwind is done.
        """
        self._depart(fut)
        cancelled = task.cancelled()
        # Retrieved whether or not it is delivered, so asyncio never logs it
        # as an exception nobody retrieved.
        exc = None if cancelled else task.exception()
        if fut.done():
            # Cancelled by its caller, or failed when the loop died: this
            # outcome is discarded.
            return
        try:
            if cancelled:
                fut.cancel()
            elif exc is not None:
                fut.set_exception(exc)
            else:
                fut.set_result(task.result())
        except InvalidStateError:
            # Its caller cancelled it since the check above: discarded.
            return

    def _depart(self, fut: Future[Any]) -> None:
        with self._drain_cv:
            self._in_flight.discard(fut)
            if not self._in_flight:
                self._drain_cv.notify_all()

    def _admit_and_submit(
        self, coro_factory: Callable[[], Coroutine[object, object, R]]
    ) -> Future[R]:
        if self.on_bridge_thread():
            msg = "a collaborator called back into the bridge from its own loop or thread"
            raise self._reentry_error(msg)
        return self._track_and_submit(coro_factory, admitted=True)

    async def call(self, coro_factory: Callable[[], Coroutine[object, object, R]]) -> R:
        """Run one admitted call from an async caller: admit, submit, await.

        Cancelling the await cancels the call's task on the bridge loop; the
        call stays in flight -- a close keeps draining it -- until that task
        has actually finished. An interrupt while the call is being handed
        to the loop is re-raised as itself, and the loop disposes of the
        call, best effort.

        Args:
            coro_factory: Builds the coroutine to run on the bridge loop.
                Called only after admission succeeds.

        Returns:
            The coroutine's own result, marshalled back to the caller.

        Raises:
            Exception: the configured ``reentry_error`` if called from the
                bridge's own thread; the configured ``closed_error`` if the
                bridge is not currently admitting calls; the configured
                ``died_error`` if the bridge's loop has ended, before or
                during the call; whatever the coroutine itself raises
                otherwise.

        """
        return await asyncio.wrap_future(self._admit_and_submit(coro_factory))

    def call_sync(self, coro_factory: Callable[[], Coroutine[object, object, R]]) -> R:
        """Run one admitted call from a synchronous caller: admit, submit, block.

        An interrupt in the wait is re-raised to the caller; the call itself
        runs on to completion on the bridge loop, and its outcome is
        discarded. An interrupt while the call is being handed to the loop
        is re-raised as itself too, whatever state the call is already in,
        and the loop disposes of the call, best effort.

        Args:
            coro_factory: Builds the coroutine to run on the bridge loop.
                Called only after admission succeeds.

        Returns:
            The coroutine's own result, blocking this thread until it is
            available.

        Raises:
            Exception: the configured ``reentry_error`` if called from the
                bridge's own thread; the configured ``closed_error`` if the
                bridge is not currently admitting calls; the configured
                ``died_error`` if the bridge's loop has ended, before or
                during the call; whatever the coroutine itself raises
                otherwise.

        """
        return self._admit_and_submit(coro_factory).result()

    # -- open ------------------------------------------------------------

    def check_open_allowed_here(self) -> None:
        """Refuse a blocking open on a thread that must not block.

        Raises:
            Exception: the configured ``reentry_error`` on any bridge's own
                thread (checked first); otherwise the configured
                ``event_loop_error`` on a thread with a running event loop.

        """
        if isinstance(threading.current_thread(), _BridgeThread):
            msg = "open() called from a bridge's own loop or thread"
            raise self._reentry_error(msg)
        if _running_event_loop_exists():
            msg = "open() called from a thread with a running event loop"
            raise self._event_loop_error(msg)

    def open(
        self,
        open_resource: Callable[[], Coroutine[object, object, T]],
        prepare: Callable[[T], Coroutine[object, object, None]],
        close_resource: Callable[[T], Coroutine[object, object, None]],
    ) -> T:
        """Start the bridge and open the resource on its loop; all or nothing.

        On the bridge loop, as one step: ``open_resource`` produces the
        resource, then ``prepare`` readies it. Only once both succeed does
        the gate open and the resource reach the caller.

        **Any ordinary failure leaves nothing behind.** If ``open_resource``
        fails there is nothing to close; if ``prepare`` fails, the resource
        is closed. Either way -- and equally when the loop refuses the open
        step outright, or the step ends cancelled -- the bridge is told to
        shut down, this call waits for its thread to exit, and the original
        exception is raised, with a note attached if the loop's own teardown
        also raised. **The one exception:** if closing the resource after
        ``prepare`` failed itself raises -- or ends in cancellation -- that
        close may have left work running on the loop, so the attempt is
        retained: never told to stop, its loop keeps running on its daemon
        thread, exactly as after a raising :meth:`close`, and the original
        exception is raised with the close's outcome attached as a note.

        **An interrupt in this call's wait, or while the open step is being
        handed to the loop, is re-raised at once as itself, and the bridge
        tries to finish the attempt on its own** -- best effort, as for
        every interrupt: once the step finishes, it closes the resource
        if one was produced and shuts itself down, or retains itself under
        the same rule as above. A close failure there has no caller left to
        raise to and goes to the loop's own exception handler.

        Args:
            open_resource: Builds the coroutine that produces the resource.
            prepare: Builds the coroutine that readies a produced resource
                before any call is admitted.
            close_resource: Builds the coroutine that closes a produced
                resource the caller will never receive.

        Returns:
            The resource ``open_resource``'s coroutine produced.

        Raises:
            Exception: the configured ``reentry_error`` or
                ``event_loop_error`` (see :meth:`check_open_allowed_here`);
                whatever building the loop raised; whatever opening or
                preparing the resource raised; the configured ``died_error``
                if the bridge's loop died during the open step.
            KeyboardInterrupt: SystemExit: if this call's own wait was
                interrupted.

        """
        self.check_open_allowed_here()
        self.start()
        try:
            fut = self._track_and_submit(
                lambda: self._open_step(open_resource, prepare, close_resource), admitted=False
            )
            resource = fut.result()
        except _INTERRUPTS:
            self._hand_open_to_the_bridge(close_resource)
            raise
        except BaseException as exc:
            if not self._dead and not self._open_retained:
                self._stop_after_failed_open(exc)
            raise
        self.open_gate()
        return resource

    async def _open_step(
        self,
        open_resource: Callable[[], Coroutine[object, object, T]],
        prepare: Callable[[T], Coroutine[object, object, None]],
        close_resource: Callable[[T], Coroutine[object, object, None]],
    ) -> T:
        """Run on the loop: produce and prepare the resource, cleaning up any failure itself.

        However it fails -- an ordinary failure or a cancellation of this
        step -- the bridge is told to shut down, unless the resource's own
        close raised, or ended in cancellation, while cleaning up: then the
        attempt is retained instead, and the original failure is raised with
        the close's outcome attached as a note.
        """
        try:
            resource = await open_resource()
        except BaseException:
            # Nothing was produced, so nothing is left to close.
            self._shutdown_signal.set()
            raise
        try:
            await prepare(resource)
        except BaseException as exc:
            cleanup_error = await self._close_catching(resource, close_resource)
            if cleanup_error is None:
                self._shutdown_signal.set()
            else:
                exc.add_note(f"closing the just-opened resource also raised: {cleanup_error!r}")
                self._open_retained = True
            raise
        # No await between this check and the return: an abandonment
        # scheduled on this loop runs either before it (and is seen here)
        # or after it (and finds the result recorded below).
        if self._open_abandoned:
            await self._close_abandoned(resource, close_resource)
        else:
            self._open_result = (resource,)
        return resource

    @staticmethod
    async def _close_catching(
        resource: T, close_resource: Callable[[T], Coroutine[object, object, None]]
    ) -> BaseException | None:
        """Close ``resource``; return the close's own failure instead of raising it.

        A close that ends in cancellation counts as a failure too: it may
        have left work running on the loop exactly as a raising close may, so
        it is returned -- and the attempt retained -- rather than let through.
        """
        try:
            await close_resource(resource)
        except (Exception, asyncio.CancelledError) as exc:  # noqa: BLE001 -- returned, then reported
            return exc
        return None

    def _hand_open_to_the_bridge(
        self, close_resource: Callable[[T], Coroutine[object, object, None]]
    ) -> None:
        """Run on the interrupted opener's thread: tell the loop nobody will take the result.

        Nothing raised in here escapes it -- a second interrupt included -- so
        the interrupt the opener is about to get is kept, as far as the
        adapter can keep it. A loop already closed refuses the hand-off: the
        open step failed and the bridge shut down (or died) before this could
        be scheduled, so there is nothing left to hand over.
        """
        try:
            loop, _ = self._started()
            loop.call_soon_threadsafe(self._abandon_open, close_resource)
        except BaseException:  # noqa: BLE001 -- the first interrupt is what the opener gets
            return

    def _abandon_open(self, close_resource: Callable[[T], Coroutine[object, object, None]]) -> None:
        """Run on the loop: the open's caller is gone; close what it would have received."""
        self._open_abandoned = True
        if self._open_result is not None:
            # The open step had already finished successfully.
            (resource,) = self._open_result
            self._abandoned_close_task = asyncio.get_running_loop().create_task(
                self._close_abandoned(resource, close_resource)
            )

    async def _close_abandoned(
        self, resource: T, close_resource: Callable[[T], Coroutine[object, object, None]]
    ) -> None:
        cleanup_error = await self._close_catching(resource, close_resource)
        if cleanup_error is None:
            self._shutdown_signal.set()
            return
        # Mirrors a raising close: the loop is retained, not stopped, so
        # whatever the close left running is never cut short.
        asyncio.get_running_loop().call_exception_handler(
            {
                "message": "closing a resource abandoned by an interrupted open() failed; "
                "its loop is retained",
                "exception": cleanup_error,
            }
        )

    def _stop_after_failed_open(self, exc: BaseException) -> None:
        """Tell the loop to shut down, then wait for its thread -- unless it cannot be told.

        The open step asks for the shutdown itself whenever it ran; asking
        again here covers a step the loop refused to start. A loop that
        refuses this request too is either closed already -- its thread is
        finishing, so the wait ends -- or still running, and then nothing is
        waited on: the failure says so instead.
        """
        loop, thread = self._started()
        try:
            loop.call_soon_threadsafe(self._shutdown_signal.set)
        except RuntimeError as stop_error:
            if not loop.is_closed():
                exc.add_note(
                    "the bridge could not be told to stop, so its thread is left running: "
                    f"{stop_error!r}"
                )
                return
        thread.join()
        if self._teardown_error is not None:
            exc.add_note(f"tearing down the bridge also raised: {self._teardown_error!r}")

    # -- close -----------------------------------------------------------

    def close(self, closer: Callable[[], Coroutine[object, object, None]]) -> None:
        """Close synchronously: drain, run ``closer`` on the loop, then end the Runner.

        The first call starts one dedicated closer thread that runs the
        whole sequence and records its outcome; every call -- first or
        later -- then waits for that outcome, which is published only once
        the sequence has finished, cleanup included. The first caller
        receives the sequence's exception, if any; a later caller returns
        ``None``, except as said below for a close that never ran. If the
        operating system cannot provide the closer thread,
        the first call runs the same sequence on its own thread instead.

        The sequence: wait until every admitted call -- running or still
        queued -- has finished; run ``closer`` on the loop; then signal the
        Runner's waiting coroutine to finish, so the Runner tears the loop
        down the standard way (a task still on the loop at that point is a
        leftover and is cancelled, not awaited -- cleanup that matters must
        already have been awaited inside ``closer``), and join the thread.
        An exception from that teardown is the close's exception.

        If ``closer`` ran and raised, that is the close's exception, and the
        loop is deliberately left running on its daemon thread for the rest
        of the process: this never stops it, so it never cuts short
        whatever ``closer`` chose to leave running in the background. If
        ``closer`` never ran at all -- the loop refused it, or could not
        start it -- the close's exception says the resource is still open,
        and every caller waiting on that attempt receives it, not only the
        first, since ``None`` would say the resource was closed. The attempt
        ends without counting as a close: a later call to this method tries
        again.

        If the bridge's own loop has ended for any other reason (the
        configured ``died_error`` case), the sequence ends at once without
        touching the resource -- its connection belonged to the dead loop --
        and the close's exception is the configured ``died_error``, chained
        to whatever ended the loop.

        An interrupt in a caller's wait is re-raised to that caller; the
        closer thread carries on, best effort. An interrupt raised on the
        closer thread itself is delivered to the first closer, never
        re-raised on that thread.

        Args:
            closer: Closes the bridged resource; run on the bridge loop, by
                the close sequence -- unless the bridge is already dead, in
                which case this is never called.

        Raises:
            Exception: the configured ``reentry_error`` if called from the
                bridge's own thread; the configured ``event_loop_error`` if
                called from any other thread with a running event loop;
                otherwise, to the first caller only, whatever ``closer`` or
                the loop's teardown raised, or the configured
                ``died_error``; to every caller waiting on the attempt, a
                ``RuntimeError`` saying the resource was never closed.
            RuntimeError: if :meth:`start` never succeeded.

        """
        if self.on_bridge_thread():
            msg = "close() called from the bridge's own loop or thread"
            raise self._reentry_error(msg)
        if _running_event_loop_exists():
            msg = "close() called from a thread with a running event loop"
            raise self._event_loop_error(msg)
        self._started()
        attempt, first = self._begin_close(closer)
        attempt.done.wait()
        error = attempt.outcome_for(first=first)
        if error is not None:
            raise error

    def _begin_close(
        self, closer: Callable[[], Coroutine[object, object, None]]
    ) -> tuple[_CloseAttempt, bool]:
        """Close admission, then join the close attempt under way or start one.

        Returns the attempt, and whether this call started it.
        """
        fresh = _CloseAttempt()
        with self._state_lock:
            current = self._close_attempt
            if current is None:
                self._close_attempt = fresh
            self._admitting = False
        if current is not None:
            return current, False
        try:
            closer_thread = threading.Thread(
                target=self._run_close_sequence,
                args=(fresh, closer),
                daemon=True,
                name="engrava-integrations-closer",
            )
            closer_thread.start()
        except Exception:  # noqa: BLE001 -- recovered by running the same sequence here
            # The operating system could not provide the closer thread: run
            # the sequence on this caller's own thread instead. The
            # resource's close itself still runs on the bridge loop.
            self._run_close_sequence(fresh, closer)
        return fresh, True

    def _run_close_sequence(
        self, attempt: _CloseAttempt, closer: Callable[[], Coroutine[object, object, None]]
    ) -> None:
        """Run the close sequence, record its outcome, then release every waiting closer.

        Whatever the sequence raises -- an interrupt included -- is recorded
        as the close's outcome and so delivered to the first closer, the
        caller that asked for the close; it is never re-raised on the closer
        thread, which is the adapter's own and has no caller of its own.
        """
        try:
            attempt.error = self._close_sequence(attempt, closer)
        except BaseException as exc:  # noqa: BLE001 -- returned to the first closer, never unhandled
            attempt.error = exc
        finally:
            attempt.done.set()

    def _close_sequence(
        self, attempt: _CloseAttempt, closer: Callable[[], Coroutine[object, object, None]]
    ) -> BaseException | None:
        if self._dead:
            return self._died_error_chained("the bridge's own loop had already ended")
        self._wait_drained()
        if self._dead:
            return self._died_error_chained("the bridge's own loop ended while close was draining")
        fut = self._track_and_submit(lambda: self._run_closer(attempt, closer), admitted=False)
        try:
            fut.result()
        except BaseException as exc:  # noqa: BLE001 -- the close's own outcome, returned to the first closer
            # An interrupt -- in this wait on the first closer's own thread,
            # when the sequence runs there -- is returned as itself, never
            # wrapped. Otherwise the loop is not stopped here: whatever the
            # closer left running keeps running.
            if isinstance(exc, _INTERRUPTS) or self._dead or attempt.resource_close_started:
                return exc
            return self._reopen_after_unrun_close(attempt, exc)
        loop, thread = self._started()
        loop.call_soon_threadsafe(self._shutdown_signal.set)
        thread.join()
        return self._teardown_error

    @staticmethod
    async def _run_closer(
        attempt: _CloseAttempt, closer: Callable[[], Coroutine[object, object, None]]
    ) -> None:
        """Run on the loop: record that the resource's own close has begun, then run it."""
        resource_close = closer()
        attempt.resource_close_started = True
        await resource_close

    def _reopen_after_unrun_close(self, attempt: _CloseAttempt, exc: BaseException) -> Exception:
        """End an attempt whose resource close never ran without counting it as a close."""
        with self._state_lock:
            if self._close_attempt is attempt:
                self._close_attempt = None
        msg = (
            "the resource's own close never ran, so it is still open "
            f"(calling close() again tries again): {exc!r}"
        )
        error = RuntimeError(msg)
        error.__cause__ = exc
        attempt.unrun_close_error = error
        return error

    def _wait_drained(self) -> None:
        """Block until every admitted call -- running or still queued -- has finished.

        A ``threading.Condition`` wait: no timeout, no executor involved.
        Also ends if the bridge dies mid-wait: the death empties the
        in-flight set -- having failed every future in it, since a dead loop
        can never finish them -- and wakes this wait.
        """
        with self._drain_cv:
            while self._in_flight:
                self._drain_cv.wait()
