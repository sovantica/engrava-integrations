"""Hooks that hold a batch write at a known point, for the cancellation tests.

Importable by dotted path (the engrava ``hooks.class`` config key), like
every other fixture hooks class in this suite. Runs on the service's own
bridge loop, so the hold itself is a plain ``asyncio.Event`` native to that
loop -- a cross-thread signal back to the test that the hold has begun
uses a ``threading.Event`` class attribute, since the test has no other
way to reach the instance engrava constructs internally.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    import threading

    from engrava import ThoughtRecord


class HoldBeforeCommitHooks(DefaultEngravaHooks):
    """Holds a batch before its commit, once, at the SECOND thought inserted.

    The first inserted thought's own ``on_store`` call passes straight
    through, so it is already inside the transaction by the time the hold
    begins -- whether the batch's items end up stored after a cancellation
    genuinely depends on the rollback, not merely on nothing having run
    yet.
    """

    started: ClassVar[threading.Event | None] = None
    ended: ClassVar[threading.Event | None] = None
    outcome: ClassVar[list[str] | None] = None

    def __init__(self) -> None:
        """Start armed; disarmed after the first hold, per the class docstring."""
        self._armed = True
        self._count = 0

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Pass the first inserted thought straight through; hold once, at the second.

        There is no release for the held call: every test using this
        class cancels it while it is parked here. ``outcome`` records
        "cancelled" or "timed out" -- a hang-guard timeout firing here,
        rather than the caller's own cancellation, means the cancellation
        never actually reached this hold.
        """
        self._count += 1
        if not self._armed or self._count < 2:
            return thought
        self._armed = False
        if HoldBeforeCommitHooks.started is not None:
            HoldBeforeCommitHooks.started.set()
        try:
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
