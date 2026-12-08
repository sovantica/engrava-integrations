"""A hooks class, importable by dotted path, that records whether each seam ran.

Both ``on_store`` (the on-store hook) and ``derive_records`` (the
derived-records producer) are implemented on the same class and record
their own call count on class-level attributes the test reads after the
call -- the test has no other way to reach the instance engrava
constructs internally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import DeriveContext, DerivedRecord, ThoughtRecord


class TrackingHooks(DefaultEngravaHooks):
    """Counts ``on_store`` and ``derive_records`` calls across the whole store's life."""

    on_store_calls: ClassVar[int] = 0
    derive_records_calls: ClassVar[int] = 0

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        TrackingHooks.on_store_calls += 1
        return thought

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        TrackingHooks.derive_records_calls += 1
        return []
