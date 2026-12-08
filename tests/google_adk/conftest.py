"""Shared fixtures and helpers for the Google ADK memory service test suite."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from engrava import MindQLCommand, MindQLQuery
from google.adk.events.event import Event
from google.genai import types

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from engrava import (
        HybridSearchResult,
        MindQLResult,
        SqliteEngravaCore,
        ThoughtRecord,
    )

    from engrava_integrations.google_adk import EngravaMemoryService


@pytest.fixture
def opened_memory_service(
    config_path: Path, request: pytest.FixtureRequest
) -> Iterator[EngravaMemoryService]:
    """A synchronously-opened :class:`EngravaMemoryService`, closed on teardown.

    Opens a real on-disk database (``config_path``'s own ``engrava.db``),
    so every test that uses this fixture is marked ``integration``.
    """
    request.node.add_marker(pytest.mark.integration)
    from engrava_integrations.google_adk import EngravaMemoryService

    service = EngravaMemoryService.open(config_path)
    try:
        yield service
    finally:
        service.close()


def make_event(
    text: str | None = "hello",
    *,
    event_id: str | None = None,
    force_empty_id: bool = False,
    author: str = "user",
    role: str | None = "user",
    timestamp: float = 1_700_000_000.0,
    thought: bool = False,
    extra_parts: list[types.Part] | None = None,
) -> Event:
    """Build an ADK ``Event`` carrying one text part (plus any ``extra_parts``).

    ``text=None`` builds an event with no text part at all (only
    ``extra_parts``, if given) -- useful for "thought-only" or
    "non-text-only" scenarios.

    ADK's own ``Event`` auto-assigns a fresh random id at construction
    whenever none is given, so an "id-less" event (the adapter's own
    fallback-id path) is never reachable through ``Event(...)`` alone;
    ``force_empty_id=True`` clears it back to ``""`` afterward, the way a
    caller outside that constructor's own validator could still produce
    one.
    """
    parts: list[types.Part] = []
    if text is not None:
        parts.append(types.Part(text=text, thought=thought))
    if extra_parts:
        parts.extend(extra_parts)
    content = types.Content(role=role, parts=parts) if parts else None
    kwargs: dict[str, object] = {"author": author, "timestamp": timestamp, "content": content}
    if event_id is not None:
        kwargs["id"] = event_id
    event = Event(**kwargs)  # type: ignore[arg-type]
    if force_empty_id:
        event.id = ""
    return event


async def whole_thought_table(core: SqliteEngravaCore) -> list[dict[str, object]]:
    """The store's own ``thought`` table as ``SELECT *`` returns it, ordered by thought id.

    Every column of every row, so two reads compare equal only when nothing
    in the table changed between them. Read on the caller's own task: inside
    a ``suspend_auto_commit`` scope it sees that scope's uncommitted writes.
    """
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT, raw_sql="SELECT * FROM thought ORDER BY thought_id"
        )
    )
    return [dict(row) for row in result.rows]


def spy_core(core: SqliteEngravaCore) -> dict[str, list[Any]]:
    """Wrap ``execute_mindql``, ``bulk_store``, ``update_thought`` and ``recall`` to count calls."""
    calls: dict[str, list[Any]] = {
        "execute_mindql": [],
        "bulk_store": [],
        "update_thought": [],
        "recall": [],
    }
    original_execute = core.execute_mindql
    original_bulk = core.bulk_store
    original_update = core.update_thought
    original_recall = core.recall

    async def _execute(
        query: MindQLQuery, *, extensions: dict[str, Any] | None = None
    ) -> MindQLResult:
        calls["execute_mindql"].append(query)
        return await original_execute(query, extensions=extensions)

    async def _bulk(
        thoughts: list[ThoughtRecord], *, deduplicate: bool = False
    ) -> list[ThoughtRecord]:
        calls["bulk_store"].append(thoughts)
        return await original_bulk(thoughts, deduplicate=deduplicate)

    async def _update(thought_id: str, **changes: object) -> ThoughtRecord:
        calls["update_thought"].append((thought_id, changes))
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_update(thought_id, **changes)  # type: ignore[arg-type, unused-ignore]

    async def _recall(query: str, **kwargs: object) -> HybridSearchResult:
        calls["recall"].append(query)
        return await original_recall(query, **kwargs)  # type: ignore[arg-type]

    core.execute_mindql = _execute  # type: ignore[method-assign]
    core.bulk_store = _bulk  # type: ignore[method-assign]
    core.update_thought = _update  # type: ignore[method-assign]
    core.recall = _recall  # type: ignore[method-assign]
    return calls
