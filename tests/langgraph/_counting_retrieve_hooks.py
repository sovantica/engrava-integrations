"""A hooks class counting ``on_retrieve`` calls, for the retrieve-hook-avoidance tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    from engrava import ThoughtRecord


class CountingRetrieveHooks(DefaultEngravaHooks):
    """Counts ``on_retrieve`` calls across the whole store's life."""

    on_retrieve_calls: ClassVar[int] = 0

    async def on_retrieve(self, thought: ThoughtRecord) -> ThoughtRecord:
        CountingRetrieveHooks.on_retrieve_calls += 1
        return thought
