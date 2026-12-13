"""Typed exceptions for the LangGraph store adapter."""

from __future__ import annotations

from engrava_integrations._bridge import (
    BridgeClosedError,
    BridgeDiedError,
    BridgeOnEventLoopError,
    BridgeReentryError,
)


class StoreClosedError(BridgeClosedError):
    """Raised when a store operation is attempted after the store has closed."""


class StoreReentryError(BridgeReentryError):
    """Raised when a collaborator calls back into the adapter from a bridge's own loop/thread.

    An embedding provider or a hook configured on the underlying store
    runs inside the task that already holds the store's write lock for
    the call it is part of -- that lock is task-reentrant, so the *same*
    task could use the store again directly without blocking on itself. A
    call back into the store's own ``batch``/``abatch``/``close`` does not
    stay that task though: the bridge always runs it as a new one, which
    would wait on the lock the collaborator's own task is still holding --
    a deadlock neither can break on its own. Raised instead.
    ``EngravaStore.open`` called from any store's bridge thread is refused
    the same way.
    """


class StoreOnEventLoopError(BridgeOnEventLoopError):
    """Raised when ``open``/``close``, or a sync ``batch``, runs on a thread with a loop.

    ``open``/``close`` both block for as long as the call takes, which
    would freeze a running loop on the calling thread -- and ``close`` can
    deadlock outright if an admitted call still needs that loop to make
    progress. A synchronous ``batch`` call is refused the same way, before
    admission, naming ``abatch`` instead: blocking the caller's own loop
    would stall it. Called from the store's own bridge thread,
    :class:`StoreReentryError` is raised instead.
    """


class StoreDiedError(BridgeDiedError):
    """Raised when the store's own bridge loop ended for a reason other than an ordinary close.

    ``asyncio`` lets ``KeyboardInterrupt`` and ``SystemExit`` escape an
    event loop by design: a collaborator that raises one directly on the
    bridge loop ends that loop with work still pending on it. The adapter
    records that exception rather than re-raising it on its background
    thread, and translates it: every call still in flight fails with this
    error, chained (``__cause__``) to the exception that ended the loop. A
    later call, and a later ``close()``, are refused the same way.
    Interrupts carry no recovery guarantee, so this is best effort -- but
    it is what the adapter attempts.
    """


class InvalidStoreOperationError(ValueError):
    """Raised when a batch contains an operation that fails validation.

    Covers the whole batch: no statement reaches the underlying store when
    this is raised -- the batch is validated whole, before anything is
    touched.
    """


class StoreWriteVetoedError(RuntimeError):
    """Raised when the underlying store itself refuses to remove an existing row.

    When this is raised, nothing of the batch is stored. Either the whole
    batch was rolled back, or the rollback itself failed: engrava may then
    have quarantined the store, and the rollback's own error may be this
    error's ``__cause__``. Once the store is quarantined, every later batch
    that reaches it raises engrava's ``ConnectionQuarantinedError``, the
    quarantine does not stop ``close``, which raises only for reasons of its
    own, and the store must be replaced. See the adapter's documented
    write-ordering contract.
    """


class UnsupportedStoreConfigurationError(ValueError):
    """Raised at ``open`` when the host store's search configuration is not supported.

    Specifically: graph expansion is enabled with a seed count times a
    per-seed source ceiling above the bound the adapter's own search
    statements are sized for. See the adapter's documented search
    contract for the exact bound and why it exists.
    """
