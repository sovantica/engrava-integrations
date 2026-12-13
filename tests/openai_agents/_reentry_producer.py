"""A deliberately misbehaving producer, for the re-entry test.

``DerivedRecordProducerProtocol`` requires a producer to never resolve or
use a store handle -- this one violates that on purpose, simulating the
collaborator a misbehaving hook, provider, or producer running on the bridge
loop that calls back into the session), to prove the call is refused rather
than deadlocking.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from engrava import DeriveContext, DerivedRecord, ThoughtRecord


class ReentryProducer(DefaultEngravaHooks):
    """Calls back into whatever coroutine factory the test installs, and records the outcome."""

    target: ClassVar[Callable[[], Awaitable[object]] | None] = None
    caught: ClassVar[BaseException | None] = None

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        if ReentryProducer.target is not None:
            try:
                await ReentryProducer.target()
            except BaseException as exc:  # noqa: BLE001 -- captured for the test to inspect
                ReentryProducer.caught = exc
        return []
