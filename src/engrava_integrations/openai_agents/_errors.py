"""Typed exceptions for the OpenAI Agents SDK session adapter."""

from __future__ import annotations

from engrava_integrations._bridge import (
    BridgeClosedError,
    BridgeDiedError,
    BridgeOnEventLoopError,
    BridgeReentryError,
)


class SessionStoreClosedError(BridgeClosedError):
    """Raised when a session operation is attempted after the store has closed."""


class SessionReentryError(BridgeReentryError):
    """Raised when a collaborator calls back into the adapter from a bridge's own loop/thread.

    An embedding provider, a hook or a producer configured on the underlying
    store runs inside the task that already holds the store's write lock
    for the call it is part of -- that lock is task-reentrant, so the *same*
    task could use the store again directly without blocking on itself. A
    call back into a ``Session`` method or the store's own ``close`` does
    not stay that task, though: the bridge always runs it as a new one. That
    new task needs the same lock the collaborator's own task is still
    holding (it has not released it; it is waiting on the collaborator to
    return), and the lock's task-reentrance does not extend to a different
    task merely because it runs on the same loop or thread -- so the two
    would wait on each other forever. This is raised instead of letting that
    happen. ``EngravaSessionStore.open`` called from any store's bridge
    thread is refused the same way: it would block that store's loop for as
    long as the open takes.
    """


class LifecycleOnEventLoopError(BridgeOnEventLoopError):
    """Raised when ``open``/``close`` is called from a thread with a running event loop.

    Both block for as long as opening or closing takes. On a thread whose
    own event loop is currently running, blocking it would freeze that loop
    for the duration; for ``close`` specifically, it can deadlock outright
    if an admitted call still needs that same loop to make progress before
    it can finish draining. Neither method guesses whether that risk is
    real for a given caller -- both refuse unconditionally, before doing
    anything else, whenever a running loop is found on the calling thread.
    Called from the store's own bridge thread instead -- or, for ``open``,
    from any store's bridge thread -- :class:`SessionReentryError` is raised,
    matching ordinary collaborator re-entry.

    To call ``open``/``close`` from inside a running event loop, offload
    through a worker thread (``await asyncio.to_thread(EngravaSessionStore.open,
    path)``) -- see the README for the two async usage patterns and what
    each one costs.
    """


class SessionStoreDiedError(BridgeDiedError):
    """Raised when the store's own bridge loop ended for a reason other than an ordinary close.

    ``asyncio`` lets ``KeyboardInterrupt`` and ``SystemExit`` escape an event
    loop by design: a collaborator (an embedding provider, a hook, a
    producer) that raises one directly on the bridge loop ends that loop
    with work still pending on it. The adapter records that exception rather
    than re-raising it on its background thread, and translates it: every
    call still in flight fails with this error, chained (``__cause__``) to
    the exception that ended the loop, and whatever such a call's task does
    afterwards is discarded. A later call on the same store, and a later
    ``close()``, are refused the same way; ``close()`` on a store whose
    bridge has already died returns at once without touching the underlying
    connection at all. Interrupts carry no recovery guarantee, so this is
    best effort -- but it is what the adapter attempts.
    """


class InvalidSessionIdError(ValueError):
    """Raised when a session id is empty or cannot be encoded as UTF-8."""


class SessionWriteVetoedError(RuntimeError):
    """Raised when the underlying store refuses to remove one of a session's items.

    ``clear_session`` deletes the session's items in one transaction, in
    thought-id order. When the store reports that one of those deletes
    removed nothing (a trigger that ignores it, for one; from engrava 0.8.0
    also a refused retirement of a reflection the item fed), the transaction
    is rolled back and every item of the session is still there. If that
    rollback itself fails, engrava may quarantine the store, as for any
    failed write, and the rollback's own error may reach the caller on its
    own, as this error's ``__cause__``, or not at all. Once the store is
    quarantined, every later call that reaches it raises engrava's
    ``ConnectionQuarantinedError``, the quarantine does not stop ``close``,
    which raises only for reasons of its own, and the store must be
    replaced.
    """
