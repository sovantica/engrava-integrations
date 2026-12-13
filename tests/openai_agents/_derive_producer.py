"""A hooks class importable by dotted path, for tests that need `derive.enabled`.

Not a test module itself -- a fixture Engrava's `hooks_class` config loads by
dotted import path (`importlib.import_module` + `rsplit(".", 1)`), which
needs a real, importable module rather than a class defined inline in a test
function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import DefaultEngravaHooks, DerivedRecord, Priority, ThoughtType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import DeriveContext, ThoughtRecord


class OneObservationChildProducer(DefaultEngravaHooks):
    """Derives exactly one ``OBSERVATION`` child per source thought.

    The child carries no copy of the source's ``engrava_integrations``
    metadata -- this producer is for the slow-step-boundary test, not the
    copies-not-forgeries test (see ``_copying_producer.py`` for that one).
    """

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        return [
            DerivedRecord(
                content=f"derived from {thought.thought_id}",
                thought_type=ThoughtType.OBSERVATION,
                priority=Priority.P3,
                attach_provenance_edge=False,
            )
        ]
