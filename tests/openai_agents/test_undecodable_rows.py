"""Window-doubling in ``get_items`` and pop-and-skip in ``pop_item``, against
a real undecodable row.

A row this package wrote always round-trips; an undecodable row can still
appear on disk from something else that wrote into this namespace, or from
external corruption. Both ``get_items`` and ``pop_item`` skip it with a
``WARNING`` rather than raising or returning it, and ``get_items`` with a
positive limit widens its fetch window until it has found enough
*decodable* items -- the same algorithm ``SQLiteSession`` itself uses.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations._mapping import session_item_metadata

if TYPE_CHECKING:
    import agents

    from engrava_integrations.openai_agents import EngravaSessionStore

pytestmark = pytest.mark.integration


_LOGGER_NAME = "engrava_integrations.openai_agents"
_UNDECODABLE_THOUGHT_ID = "undecodable-row"


async def _insert_undecodable_newest_row(store: EngravaSessionStore, session_id: str) -> None:
    """Write one row, under this session's own namespace, whose content is not JSON."""
    core = store._core
    record = ThoughtRecord(
        thought_id=_UNDECODABLE_THOUGHT_ID,
        thought_type=ThoughtType.NOTE,
        essence="undecodable",
        content="{not valid json",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="openai-agents-session",
        pinned=True,
        # Far larger than any order a real add_items call could have
        # assigned by now, so this row sorts as the newest.
        # MetadataValue isn't exported; see _store.py's own comment.
        metadata=session_item_metadata(  # type: ignore[arg-type]
            session_id=session_id,
            thought_id=_UNDECODABLE_THOUGHT_ID,
            order=time.time_ns() * 10,
        ),
    )
    # _core is Optional; always set once the fixture has opened it.
    await core.bulk_store([record], deduplicate=False)  # type: ignore[union-attr]


async def test_get_items_widens_its_window_past_an_undecodable_newest_row(
    opened_store: EngravaSessionStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: with an undecodable newest row beside three valid items, get_items(limit=3)
    returns the three valid items and logs the skipped row as a WARNING with this exact message.

    Source: this module's contract: get_items skips an undecodable row with a WARNING rather
    than raising or returning it, and widens its window until it has found enough decodable items.
    """
    session = opened_store.session("undecodable-get-items")
    valid_items: list[agents.TResponseInputItem] = [
        {"role": "user", "content": f"item-{i}"} for i in range(3)
    ]
    await session.add_items(valid_items)
    await _insert_undecodable_newest_row(opened_store, "undecodable-get-items")

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        result = await session.get_items(limit=3)

    assert result == valid_items
    assert any(
        r.levelno == logging.WARNING
        and r.getMessage()
        == f"Skipped a session item with undecodable content (thought_id={_UNDECODABLE_THOUGHT_ID})"
        for r in caplog.records
    ), [(r.levelno, r.getMessage()) for r in caplog.records]


async def test_pop_item_skips_an_undecodable_newest_row(
    opened_store: EngravaSessionStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Expected: with an undecodable newest row, pop_item returns the newest valid item, logs the
    dropped row as a WARNING with this exact message, and removes that row.

    Source: this module's contract: pop_item skips an undecodable row with a WARNING rather than
    raising or returning it, and consumes it.
    """
    session = opened_store.session("undecodable-pop")
    newest_valid: agents.TResponseInputItem = {"role": "user", "content": "the real newest item"}
    await session.add_items([{"role": "user", "content": "older"}, newest_valid])
    await _insert_undecodable_newest_row(opened_store, "undecodable-pop")

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        popped = await session.pop_item()

    assert popped == newest_valid
    assert any(
        r.levelno == logging.WARNING
        and r.getMessage()
        == (
            "Dropped a session item with undecodable content on pop "
            f"(thought_id={_UNDECODABLE_THOUGHT_ID}, session_id=undecodable-pop)"
        )
        for r in caplog.records
    ), [(r.levelno, r.getMessage()) for r in caplog.records]

    # The undecodable row was consumed (deleted) by the loop, not left behind.
    core = opened_store._core
    # _core is Optional; always set once the fixture has opened it.
    result = await core.execute_mindql(  # type: ignore[union-attr]
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
    )
    remaining_ids = {row["thought_id"] for row in result.rows}
    assert _UNDECODABLE_THOUGHT_ID not in remaining_ids


async def test_get_items_limit_widens_its_window_by_doubling_exactly(
    opened_store: EngravaSessionStore,
) -> None:
    """The window doubles on a failed read: 1, 2, 4, ... never 1, 3, 9 or any other factor.

    The sequence of windows actually requested is asserted directly, on
    a fixture small enough that only the growth factor itself can
    produce a different sequence: a single undecodable newest row,
    then one real item, with limit=1.

    Expected: the requested window sequence is exactly [1, 2].
    Source: the adapter's documented windowing algorithm (doubles
    after any failed read).
    """
    session_id = "window-doubling-exact"
    session = opened_store.session(session_id)
    await session.add_items([{"role": "user", "content": "the only decodable item"}])
    await _insert_undecodable_newest_row(opened_store, session_id)

    windows_requested: list[object] = []
    original_select = opened_store._select

    async def _tracking_select(
        core: object, sql: str, select_session_id: str, *extra_params: object
    ) -> object:
        if extra_params:
            windows_requested.append(extra_params[-1])
        return await original_select(core, sql, select_session_id, *extra_params)  # type: ignore[arg-type]

    opened_store._select = _tracking_select  # type: ignore[assignment]

    items = await session.get_items(limit=1)
    assert items == [{"role": "user", "content": "the only decodable item"}]
    assert windows_requested == [1, 2]
