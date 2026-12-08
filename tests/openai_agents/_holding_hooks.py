"""Hooks that hold a batch write at a known point, for the cancellation tests.

Importable by dotted path (``hooks.class``), like every other fixture hooks
class in this suite. Both classes run on the store's own bridge loop,
so the hold itself is a plain ``asyncio.Event`` native to that loop -- an
``asyncio.to_thread``-wrapped wait would block a real OS thread that
``Task.cancel()`` cannot preempt once it has started, which would turn a
cancellation test into a hang rather than a cancellation. Only the
*cross-thread* signal back to the test -- that the hold has begun -- needs a
``threading.Event``, following the pattern ``_reentry_producer.py`` already
uses: a class-level attribute the test sets before opening the store, since
the test has no other way to reach the instance engrava constructs
internally.

Each hold fires once: engrava builds one instance per store open, and its
own ``_armed`` flag disarms on first use, so a test that reuses the same
store for a later call is not held again.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    import threading
    from collections.abc import Sequence

    from engrava import DeriveContext, DerivedRecord, ThoughtRecord


class HoldBeforeCommitHooks(DefaultEngravaHooks):
    """Holds ``add_items`` before its commit, once, at the SECOND thought of the batch.

    The first thought's own ``on_store`` call passes straight through, so
    it is already inserted inside ``bulk_store``'s own transaction by the
    time the hold begins -- "the batch's own items are not stored" after a
    cancellation landed here then genuinely depends on the adapter's own
    rollback of that first, already-run insert, not merely on the second
    one never having started.
    """

    started: ClassVar[threading.Event | None] = None
    ended: ClassVar[threading.Event | None] = None
    outcome: ClassVar[list[str] | None] = None

    def __init__(self) -> None:
        """Start armed; disarmed after the first hold, per the class docstring."""
        self._armed = True
        self._count = 0

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Pass the first thought straight through; hold once, at the second.

        There is no release for the held call: every test using this class
        cancels it while it is parked here, before the batch's commit.
        ``outcome`` records "cancelled" or "timed out" -- a hang-guard
        timeout firing here, rather than the caller's own cancellation,
        means that cancellation never actually reached this hold, which the
        core's own catch-all rollback (any ``BaseException``) would
        otherwise hide.
        """
        self._count += 1
        if not self._armed or self._count < 2:
            return thought
        self._armed = False
        if HoldBeforeCommitHooks.started is not None:
            HoldBeforeCommitHooks.started.set()
        try:
            # Bounded even though the only intended release is a
            # cancellation: a lost cancellation must fail the test, not
            # hang it forever -- but reaching this timeout, rather than
            # being cancelled, is itself the failure signal recorded below.
            await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        except asyncio.CancelledError:
            if HoldBeforeCommitHooks.outcome is not None:
                HoldBeforeCommitHooks.outcome.append("cancelled")
            if HoldBeforeCommitHooks.ended is not None:
                HoldBeforeCommitHooks.ended.set()
            raise
        except TimeoutError:
            if HoldBeforeCommitHooks.outcome is not None:
                HoldBeforeCommitHooks.outcome.append("timed out")
            if HoldBeforeCommitHooks.ended is not None:
                HoldBeforeCommitHooks.ended.set()
            raise
        return thought  # pragma: no cover -- unreachable; the wait above always raises


class HoldAfterCommitProducer(DefaultEngravaHooks):
    """Holds a batch after its commit, once: derivation runs post-commit, so this holds there."""

    started: ClassVar[threading.Event | None] = None
    ended: ClassVar[threading.Event | None] = None
    outcome: ClassVar[list[str] | None] = None

    def __init__(self) -> None:
        """Start armed; disarmed after the first hold, per the class docstring."""
        self._armed = True

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        """Hold once, after the commit; pass every later call straight through.

        There is no release for the held call: every test using this class
        cancels it while it is parked here, after the source's own commit.
        ``outcome`` records "cancelled" or "timed out", for the same reason
        :meth:`HoldBeforeCommitHooks.on_store` does.
        """
        if not self._armed:
            return []
        self._armed = False
        if HoldAfterCommitProducer.started is not None:
            HoldAfterCommitProducer.started.set()
        try:
            # Bounded even though the only intended release is a
            # cancellation: a lost cancellation must fail the test, not
            # hang it forever -- but reaching this timeout, rather than
            # being cancelled, is itself the failure signal recorded below.
            await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        except asyncio.CancelledError:
            if HoldAfterCommitProducer.outcome is not None:
                HoldAfterCommitProducer.outcome.append("cancelled")
            if HoldAfterCommitProducer.ended is not None:
                HoldAfterCommitProducer.ended.set()
            raise
        except TimeoutError:
            if HoldAfterCommitProducer.outcome is not None:
                HoldAfterCommitProducer.outcome.append("timed out")
            if HoldAfterCommitProducer.ended is not None:
                HoldAfterCommitProducer.ended.set()
            raise
        return []  # pragma: no cover -- unreachable; the wait above always raises
