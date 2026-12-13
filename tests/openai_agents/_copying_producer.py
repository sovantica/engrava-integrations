"""A hooks class, importable by dotted path, that copies the source's metadata.

Simulates the "ordinary way to keep a derived record in its source's scope"
a producer that propagates the source's metadata verbatim
onto the child, including this package's own namespace key. Used by
``test_derived_records.py`` to prove the read path excludes it anyway (the
child's metadata carries the *parent's* ``thought_id``, not its own).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import DefaultEngravaHooks, DerivedRecord, Priority, ThoughtType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import DeriveContext, ThoughtRecord


class MetadataCopyingProducer(DefaultEngravaHooks):
    """Derives one child per source thought, copying the source's metadata verbatim."""

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=f"copy of {thought.thought_id}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                metadata=dict(thought.metadata),
                attach_provenance_edge=False,
            )
        ]
