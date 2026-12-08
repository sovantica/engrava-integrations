"""A hooks class that calls back into the store from the bridge's own loop, for the reentry test.

Mirrors ``tests/openai_agents/_reentry_producer.py``'s own pattern: a
collaborator (here, ``on_store``, which ``bulk_store`` calls per thought,
on the bridge's own loop/thread) calling back into the store it is part
of must be refused, not deadlock.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    from engrava import ThoughtRecord

    from engrava_integrations.langgraph import EngravaStore


class ReenteringHooks(DefaultEngravaHooks):
    """Calls ``target_store.get(...)`` from inside ``on_store``, and records what that raised."""

    target_store: ClassVar[EngravaStore | None] = None
    captured_error: ClassVar[BaseException | None] = None

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        if ReenteringHooks.target_store is not None:
            try:
                ReenteringHooks.target_store.get(("reentry-probe",), "k")
            except BaseException as exc:  # noqa: BLE001 -- captured for the test to inspect
                ReenteringHooks.captured_error = exc
        return thought
