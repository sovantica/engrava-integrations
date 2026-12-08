"""A hooks class, importable by dotted path, whose producer really derives a record.

``derive_records`` returns one ``OBSERVATION`` record for every source
thought it is given, so a derivation that runs leaves a derived thought and
its ``DERIVED_FROM`` edge in storage; ``on_store`` and ``derive_records``
each count their own calls on class-level attributes, the only way a test
can reach the instance engrava constructs internally.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks, DerivedRecord, Priority, ThoughtType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import DeriveContext, ThoughtRecord


class DerivingHooks(DefaultEngravaHooks):
    """Counts ``on_store`` and ``derive_records`` calls; derives one record per source."""

    on_store_calls: ClassVar[int] = 0
    derive_records_calls: ClassVar[int] = 0

    @classmethod
    def reset(cls) -> None:
        """Zero both counters."""
        cls.on_store_calls = 0
        cls.derive_records_calls = 0

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        DerivingHooks.on_store_calls += 1
        return thought

    async def derive_records(
        self, thought: ThoughtRecord, ctx: DeriveContext
    ) -> Sequence[DerivedRecord]:
        DerivingHooks.derive_records_calls += 1
        return [
            DerivedRecord(
                content=f"derived from {thought.thought_id}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
            )
        ]
