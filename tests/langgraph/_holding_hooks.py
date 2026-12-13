"""A hold used only by the sync-interrupt test: holds, then commits normally.

Unlike ``tests.openai_agents._holding_hooks.HoldBeforeCommitHooks`` (held
until cancelled or a 10s hang-guard fires, both of which end by raising,
with nothing of the batch stored), this hold is released by nothing but an
explicit signal from the test itself: a signal delivered to a caller's
blocking wait never reaches the bridge loop this hook runs on, so there is
no cancellation to hold for, and no sleep-based duration can stand in for
"the interrupt has actually been observed" -- the signal helper's own wait
for the main thread to park in its blocking wait is itself unbounded (up to
its own timeout), so a fixed hold risks releasing before the interrupt ever
lands. The test sets ``released`` only after catching the real
``KeyboardInterrupt`` on the main thread, which is the one way to know the
interrupt was actually observed before this hold's own commit proceeds.

Progress is signalled from inside the hold itself, never inferred from
time: ``waiting`` is set inside the wait loop, after the hook has seen
``released`` unset -- so a test that waits for it knows the hold is in
effect -- and ``after_hold`` once the loop has exited.

Importable by dotted path (``hooks.class``), like every other fixture hooks
class in this suite.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    import threading

    from engrava import ThoughtRecord


class HoldUntilReleasedThenCommitHooks(DefaultEngravaHooks):
    """Holds ``on_store`` at the SECOND thought of the batch, until explicitly released.

    Each hold fires once: engrava builds one instance per store open, and
    its own ``_armed`` flag disarms on first use, so a test that reuses the
    same store for a later call is not held again.
    """

    started: ClassVar[threading.Event | None] = None
    released: ClassVar[threading.Event | None] = None
    #: Set inside the wait loop below, after the hook has itself observed
    #: ``released`` unset -- the one signal that the hold is genuinely in
    #: effect. ``started`` fires before the loop is reached, so a hook
    #: whose loop were missing would still fire it; this one would never
    #: be set at all.
    waiting: ClassVar[threading.Event | None] = None
    #: Set once the wait loop below has exited.
    after_hold: ClassVar[threading.Event | None] = None
    #: How often this waits on ``released`` before checking again -- not a
    #: hold duration, just the polling grain of a wait that is otherwise
    #: bounded only by ``_max_wait_seconds`` below.
    _poll_seconds: ClassVar[float] = 0.01
    #: An upper bound on the wait, not a hold duration either: a test bug
    #: that never calls ``released.set()`` (for example, raising before it
    #: reaches that line) must fail this one batch with a clear timeout,
    #: never hang the bridge loop -- and therefore every later ``close()``
    #: and the whole test session -- forever.
    _max_wait_seconds: ClassVar[float] = 10.0

    def __init__(self) -> None:
        """Start armed; disarmed after the first hold, per the class docstring."""
        self._armed = True
        self._count = 0

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Pass the first thought straight through; hold the second until released.

        There is no cancel-or-timeout race here (contrast
        ``HoldBeforeCommitHooks``): the only release is the test's own
        explicit signal, set only once the interrupt has actually been
        observed, so whatever interrupted a caller elsewhere cannot race
        this hold's own release.
        """
        self._count += 1
        if not self._armed or self._count < 2:
            return thought
        self._armed = False
        cls = HoldUntilReleasedThenCommitHooks
        if cls.started is not None:
            cls.started.set()
        released = cls.released
        assert released is not None, "released must be set before the batch runs"
        # threading.Event, not asyncio.Event: this is set from the test's
        # own main thread, not from this hook's own event loop, so it is
        # not an asyncio.Event's own thread-unsafe set() that the linter's
        # suggestion assumes. A blocking Event.wait here would stall the
        # whole bridge loop; polled in short slices via asyncio.sleep
        # instead, so the loop keeps serving other admitted work while
        # this one hold waits.
        deadline = asyncio.get_event_loop().time() + cls._max_wait_seconds
        while not released.is_set():
            if cls.waiting is not None:
                cls.waiting.set()
            if asyncio.get_event_loop().time() >= deadline:
                msg = (
                    f"HoldUntilReleasedThenCommitHooks waited over "
                    f"{cls._max_wait_seconds}s for released -- a test bug, "
                    f"not a real hold"
                )
                raise TimeoutError(msg)
            await asyncio.sleep(cls._poll_seconds)
        if cls.after_hold is not None:
            cls.after_hold.set()
        return thought
