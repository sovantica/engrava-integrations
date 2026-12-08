"""Typed exceptions for the Google ADK memory service adapter."""

from __future__ import annotations

from engrava_integrations._bridge import (
    BridgeClosedError,
    BridgeDiedError,
    BridgeOnEventLoopError,
    BridgeReentryError,
)


class MemoryServiceClosedError(BridgeClosedError):
    """Raised when a memory-service operation is attempted after the store has closed."""


class MemoryServiceReentryError(BridgeReentryError):
    """Raised when a collaborator calls back into the adapter from a bridge's own loop/thread.

    An embedding provider, a hook or a producer configured on the
    underlying store runs inside the task that already holds the store's
    write lock for the call it is part of -- that lock is task-reentrant,
    so the *same* task could use the store again directly without blocking
    on itself. A call back into one of the service's four methods, or into
    the store's own ``close``, does not stay that task though: the bridge
    always runs it as a new one, which would wait on the lock the
    collaborator's own task is still holding -- a deadlock neither can
    break on its own. Raised instead. ``EngravaMemoryService.open`` called
    from any store's bridge thread is refused the same way.
    """


class LifecycleOnEventLoopError(BridgeOnEventLoopError):
    """Raised when ``open``/``close`` is called from a thread with a running event loop.

    Both block for as long as opening or closing takes, which would freeze
    a running loop on the calling thread -- and ``close`` can deadlock
    outright if an admitted call still needs that loop to make progress.
    Called from the service's own bridge thread instead -- or, for
    ``open``, from any service's bridge thread -- :class:`MemoryServiceReentryError`
    is raised, matching ordinary collaborator re-entry.
    """


class MemoryServiceDiedError(BridgeDiedError):
    """Raised when the service's own bridge loop ended for a reason other than an ordinary close.

    ``asyncio`` lets ``KeyboardInterrupt`` and ``SystemExit`` escape an
    event loop by design: a collaborator (an embedding provider, a hook, a
    producer) that raises one directly on the bridge loop ends that loop
    with work still pending on it. The adapter records that exception
    rather than re-raising it on its background thread, and translates it:
    every call still in flight fails with this error, chained
    (``__cause__``) to the exception that ended the loop. A later call, and
    a later ``close()``, are refused the same way. Interrupts carry no
    recovery guarantee, so this is best effort -- but it is what the
    adapter attempts.
    """


class InvalidMemoryEventError(ValueError):
    """Raised when an event (or the call's own ``app_name``/``user_id``) fails validation.

    Covers the whole call: a lone-surrogate string, a non-finite or
    out-of-range timestamp, an empty ``app_name``/``user_id``, or metadata
    that would not fit Engrava's 64 KiB cap. Nothing in the batch is
    written when this is raised.
    """


class InvalidMemoryEntryError(ValueError):
    """Raised when a ``MemoryEntry`` (or the call's own ``app_name``/``user_id``) fails validation.

    Covers the whole call: an entry with no eligible text, a
    lone-surrogate string, custom metadata outside the strict JSON domain
    or that the storage codec rejects, or metadata that would not fit
    Engrava's 64 KiB cap. Nothing in the batch is written when this is
    raised.
    """


class MemoryWriteVetoedError(RuntimeError):
    """Raised when the store itself refuses to delete a record ``add_session_to_memory`` removes.

    ``add_session_to_memory`` deletes the record of an event a rewind
    took back. When the store reports that such a delete removed nothing
    (a trigger that ignores it, for one), the call's transaction is rolled
    back and nothing of the call is stored. If that rollback itself fails,
    engrava may quarantine the store, as for any failed write, and the
    rollback's own error may reach the caller as this error's
    ``__cause__``, in its place, or not at all. Once the store is
    quarantined, every later call that reaches it raises engrava's
    ``ConnectionQuarantinedError``, the quarantine does not stop
    ``close``, which raises only for reasons of its own, and the store
    must be replaced.
    """
