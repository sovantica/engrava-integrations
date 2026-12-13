"""The ordering key survives across two lifetimes of the store, store-wide.

At open, before any call is admitted, the adapter raises its ordering
counter to the maximum ``order`` stored anywhere in the file -- across every
session, not only the one about to be written to. A wall clock that stepped
backwards between two lifetimes of the store cannot place new items before
old ones, even in a session that has never been written before.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import TYPE_CHECKING

import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations._mapping import (
    ORDER_JSON_EXPR,
    session_item_metadata,
    session_items_where_params,
)
from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    import agents


pytestmark = pytest.mark.integration


async def test_a_second_store_lifetime_seeds_from_the_file_s_stored_maximum(
    config_path: Path,
) -> None:
    first_batch: list[agents.TResponseInputItem] = [{"role": "user", "content": "first lifetime"}]
    second_batch: list[agents.TResponseInputItem] = [{"role": "user", "content": "second lifetime"}]

    store_one = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        await store_one.session("cross-lifetime").add_items(first_batch)
    finally:
        await asyncio.to_thread(store_one.close)

    store_two = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store_two.session("cross-lifetime")
        await session.add_items(second_batch)
        assert await session.get_items() == [*first_batch, *second_batch]
    finally:
        await asyncio.to_thread(store_two.close)


async def test_the_seed_is_store_wide_not_per_session(config_path: Path) -> None:
    """A session with no history of its own still seeds past another session's far order.

    A per-session seed (the design this replaced) would find nothing for a
    session written for the first time and would not raise the counter --
    exactly the gap a store-wide seed closes.
    """
    store_one = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    # Comfortably "far future" relative to a real `order` without
    # overflowing SQLite's 64-bit INTEGER storage (unlike `* 1000`, which
    # silently loses precision past that range).
    far_future_order = time.time_ns() + 10**15
    try:
        core = store_one._core
        thought_id = "far-future-row"
        far_future_record = ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType.NOTE,
            essence="far future",
            content='{"role": "user", "content": "far future"}',
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="openai-agents-session",
            pinned=True,
            # MetadataValue isn't exported; see _store.py's own comment.
            metadata=session_item_metadata(  # type: ignore[arg-type]
                session_id="other-session",
                thought_id=thought_id,
                order=far_future_order,
            ),
        )
        # _core is Optional; always set once the fixture has opened it.
        await core.bulk_store([far_future_record], deduplicate=False)  # type: ignore[union-attr]
    finally:
        await asyncio.to_thread(store_one.close)

    store_two = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        # "brand-new-session" has no history of its own in this file at all.
        session = store_two.session("brand-new-session")
        await session.add_items([{"role": "user", "content": "first ever item here"}])

        core = store_two._core
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=f"SELECT {ORDER_JSON_EXPR} AS order_value FROM thought "  # noqa: S608
            "WHERE json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
            "AND json_extract(metadata_json, '$.engrava_integrations.session_id') = ?",
            select_params=session_items_where_params("brand-new-session"),
        )
        # _core is Optional; always set once the fixture has opened it.
        result = await core.execute_mindql(query)  # type: ignore[union-attr]
        assert len(result.rows) == 1
        new_order = result.rows[0]["order_value"]
        assert isinstance(new_order, int)
        assert new_order > far_future_order
    finally:
        await asyncio.to_thread(store_two.close)


async def test_the_seed_never_lowers_a_fresh_stores_floor_below_zero(config_path: Path) -> None:
    """A store-wide maximum at or below a fresh store's own floor never lowers it.

    The floor only ever starts at zero; a file whose only row predates
    that -- a negative order, reachable only through a hand-crafted row,
    never through this adapter's own writes -- must not pull it down.

    Expected: the seed never lowers a fresh store's own floor below zero.
    Source: the adapter's documented contract: the order-key floor
    starts at zero and a stale seed can only raise it, never lower it.
    """
    store_one = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        core = store_one._core
        thought_id = "negative-order-row"
        negative_order_record = ThoughtRecord(
            thought_id=thought_id,
            thought_type=ThoughtType.NOTE,
            essence="negative order",
            content='{"role": "user", "content": "negative order"}',
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="openai-agents-session",
            pinned=True,
            # MetadataValue isn't exported; see _store.py's own comment.
            metadata=session_item_metadata(  # type: ignore[arg-type]
                session_id="other-session",
                thought_id=thought_id,
                order=-1,
            ),
        )
        # _core is Optional; always set once the fixture has opened it.
        await core.bulk_store([negative_order_record], deduplicate=False)  # type: ignore[union-attr]
    finally:
        await asyncio.to_thread(store_one.close)

    store_two = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        assert store_two._last_assigned == 0
    finally:
        await asyncio.to_thread(store_two.close)


async def test_a_backward_clock_assigns_exactly_the_store_wide_maximum_plus_one(
    opened_store: EngravaSessionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The adapter's own formula: ``max(now, last_assigned + 1)``.

    With the clock patched far behind the counter, ``now`` never wins, so
    the stored key is exactly one more than the floor it started from --
    not some other fixed increment, which a backward clock would also
    leave "still increasing" but would not match this specific formula.

    Expected: the stored order key is exactly the store-wide maximum
    plus one, not merely "still increasing".
    Source: the adapter's documented contract:
    ``max(now, last_assigned + 1)``.
    """
    import engrava_integrations.openai_agents._store as store_module

    class _FarBehindClock:
        @staticmethod
        def time_ns() -> int:
            return 100

    monkeypatch.setattr(store_module, "time", _FarBehindClock)

    opened_store._last_assigned = 1000
    session = opened_store.session("backward-clock-order-key")
    await session.add_items([{"role": "user", "content": "x"}])

    core = opened_store._core
    assert core is not None
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=(
            "SELECT json_extract(metadata_json, '$.engrava_integrations.order') "
            "AS order_value FROM thought"
        ),
    )
    result = await opened_store._bridge.call(lambda: core.execute_mindql(query))
    assert len(result.rows) == 1
    assert int(str(result.rows[0]["order_value"])) == 1001
    assert opened_store._last_assigned == 1001


async def test_the_open_time_seed_read_runs_inside_suspend_auto_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every read, including the once-at-open seed, runs under the read barrier."""
    original_suspend_auto_commit = SqliteEngravaCore.suspend_auto_commit
    original_execute_mindql = SqliteEngravaCore.execute_mindql
    depth = 0
    scope_active_during_execute: list[bool] = []

    @contextlib.asynccontextmanager
    async def tracking_suspend_auto_commit(self: SqliteEngravaCore) -> AsyncIterator[None]:
        nonlocal depth
        depth += 1
        try:
            async with original_suspend_auto_commit(self):
                yield
        finally:
            depth -= 1

    async def tracking_execute_mindql(self: SqliteEngravaCore, query: MindQLQuery) -> object:
        scope_active_during_execute.append(depth > 0)
        return await original_execute_mindql(self, query)

    monkeypatch.setattr(SqliteEngravaCore, "suspend_auto_commit", tracking_suspend_auto_commit)
    monkeypatch.setattr(SqliteEngravaCore, "execute_mindql", tracking_execute_mindql)

    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        # The seed read is the first (and, before any session operation,
        # only) execute_mindql call made during open.
        assert scope_active_during_execute
        assert all(scope_active_during_execute)
    finally:
        await asyncio.to_thread(store.close)
