"""A store default TTL on session records: stamped at write, kept by cleanup, ignored by reads.

Every session record is pinned, so engrava's own TTL cleanup keeps it under both strategies, and
the session's own reads do not consult a record's expiry. A TTL therefore has no visible effect on
a session. Time is moved without waiting: a row's expiry is set into the past with the core's own
``update_thought``, and the cleanup is called with an instant of the test's choosing.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, TypeVar

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore
from tests._ttl_support import (
    CONTROL_ID,
    DEFAULT_TTL,
    PAST_EXPIRY,
    STRATEGIES,
    expected_cleanup,
    expiry_offset,
    move_expiry_into_the_past,
    read_rows,
    rows_after_cleanup,
    run_cleanup,
    ttl_config_yaml,
    with_past_expiry,
    write_control_row,
)
from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine
    from pathlib import Path

    from agents import TResponseInputItem
    from engrava import SqliteEngravaCore

pytestmark = pytest.mark.integration

T = TypeVar("T")

_FIRST_TURN: list[TResponseInputItem] = [
    {"role": "user", "content": "ttl journey question"},
    {"role": "assistant", "content": "ttl journey answer"},
]
_SECOND_TURN: list[TResponseInputItem] = [{"role": "user", "content": "ttl journey follow-up"}]

#: What every record this adapter writes reads as right after the write: pinned, active, and
#: expiring the store's default TTL after its own creation.
_STAMPED = (1, "ACTIVE", DEFAULT_TTL)


@contextlib.asynccontextmanager
async def _opened_store(
    tmp_path: Path, strategy: str, *, check_every_n_operations: int = 0
) -> AsyncIterator[EngravaSessionStore]:
    """A store on a fresh database with a default TTL, ``strategy`` and the given cadence."""
    config_path = write_config(
        tmp_path,
        extra_yaml=ttl_config_yaml(strategy, check_every_n_operations=check_every_n_operations),
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        yield store
    finally:
        await asyncio.to_thread(store.close)


async def _on_core(
    store: EngravaSessionStore, work: Callable[[SqliteEngravaCore], Coroutine[object, object, T]]
) -> T:
    """Run ``work`` against the store's core, on the store's own loop."""
    core = store._core
    assert core is not None
    return await store._bridge.call(lambda: work(core))


async def test_without_a_default_ttl_a_session_record_has_no_expiry(tmp_path: Path) -> None:
    """Expected: with no default TTL configured, each session record is stored pinned and active,
    with no expiry at all.

    Source: the README's TTL passage for the session store: this adapter sets no expiry of its
    own; only a store default TTL gives a record one.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        await store.session("no-default-ttl").add_items(_FIRST_TURN)

        rows = read_rows(tmp_path / "engrava.db")
        assert [
            (row["pinned"], row["lifecycle_status"], row["expires_at"]) for row in rows.values()
        ] == [(1, "ACTIVE", None)] * len(_FIRST_TURN)
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_expired_session_records_are_still_read_before_any_cleanup(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL, each session record is stored pinned and active, expiring the
    default TTL after its own creation; once those expiries are past and no cleanup has run,
    get_items and a windowed get_items still return the items in order, a further add_items leaves
    the old rows' expiry as it was and is read after them, and pop_item returns every item, newest
    first, and removes its row.

    Source: the README's TTL passage for the session store: it sets no expiry of its own, a store
    default TTL gives each new record one at write time, and the session's own reads do not
    consult it, so an expired record is returned like any other.
    """
    database = tmp_path / "engrava.db"
    async with _opened_store(tmp_path, strategy) as store:
        session = store.session("default-ttl-before-cleanup")
        await session.add_items(_FIRST_TURN)

        written = read_rows(database)
        assert [
            (row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in written.values()
        ] == [_STAMPED] * len(_FIRST_TURN)

        await _on_core(store, lambda core: move_expiry_into_the_past(core, written))

        assert read_rows(database) == with_past_expiry(written, written)
        assert await session.get_items() == _FIRST_TURN
        assert await session.get_items(limit=1) == _FIRST_TURN[-1:]

        await session.add_items(_SECOND_TURN)

        after_add = read_rows(database)
        added = [row for thought_id, row in after_add.items() if thought_id not in written]
        assert {thought_id: after_add[thought_id] for thought_id in written} == with_past_expiry(
            written, written
        )
        assert [(row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in added] == [
            _STAMPED
        ] * len(_SECOND_TURN)
        assert await session.get_items() == [*_FIRST_TURN, *_SECOND_TURN]

        popped = [await session.pop_item() for _ in range(len(_FIRST_TURN) + len(_SECOND_TURN) + 1)]
        assert popped == [_SECOND_TURN[0], _FIRST_TURN[1], _FIRST_TURN[0], None]
        assert read_rows(database) == {}


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_cleanup_keeps_every_session_record_and_reads_still_return_them(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL, once every session record's expiry is past, engrava's cleanup
    -- under either strategy -- reports exactly one record processed (an unpinned row written
    through the core, which it archives or deletes by strategy) and the session's records kept;
    every session row is still stored, unchanged; get_items still returns every item in order; a
    further add_items leaves every earlier row as it was, expiry included, stores the new row with
    the default expiry, and is read after the old items; and pop_item returns them newest first.

    Source: the README's TTL passage for the session store: engrava's TTL cleanup keeps every
    record this adapter writes, under both strategies, because all of them are pinned, and the
    session's own reads do not consult the expiry, so a TTL has no visible effect on a session.
    """
    database = tmp_path / "engrava.db"
    async with _opened_store(tmp_path, strategy) as store:
        session = store.session("default-ttl-after-cleanup")
        await session.add_items(_FIRST_TURN)
        written = read_rows(database)
        assert [
            (row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in written.values()
        ] == [_STAMPED] * len(_FIRST_TURN)

        await _on_core(store, lambda core: move_expiry_into_the_past(core, written))
        await _on_core(store, write_control_row)
        await _on_core(store, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
        before_cleanup = read_rows(database)
        assert before_cleanup == {
            **with_past_expiry(written, written),
            CONTROL_ID: {
                **before_cleanup[CONTROL_ID],
                "pinned": 0,
                "lifecycle_status": "ACTIVE",
                "expires_at": PAST_EXPIRY,
            },
        }

        result = await _on_core(store, run_cleanup)

        after_cleanup = rows_after_cleanup(strategy, before_cleanup)
        assert result == expected_cleanup(strategy, pinned_kept_count=len(_FIRST_TURN))
        assert read_rows(database) == after_cleanup
        assert await session.get_items() == _FIRST_TURN

        await session.add_items(_SECOND_TURN)

        after_add = read_rows(database)
        added_ids = set(after_add) - set(after_cleanup)
        added = [after_add[thought_id] for thought_id in added_ids]
        assert {
            thought_id: row for thought_id, row in after_add.items() if thought_id not in added_ids
        } == after_cleanup
        assert [(row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in added] == [
            _STAMPED
        ] * len(_SECOND_TURN)
        assert await session.get_items() == [*_FIRST_TURN, *_SECOND_TURN]
        popped = [await session.pop_item() for _ in range(len(_FIRST_TURN) + len(_SECOND_TURN) + 1)]
        assert popped == [_SECOND_TURN[0], _FIRST_TURN[1], _FIRST_TURN[0], None]


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_the_write_cadence_cleans_up_an_unpinned_row_and_keeps_the_session_record(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL and the cleanup cadence set to every operation, a write through
    the session runs engrava's cleanup: an expired unpinned row written through the core is
    archived or deleted by strategy, while the session's own expired record is kept, unchanged,
    and still returned beside the new one.

    Source: the README's TTL passage for the session store: engrava runs its TTL cleanup
    automatically every ``ttl.check_every_n_operations`` operations when the host sets it, and the
    cleanup keeps every record this adapter writes, because all of them are pinned.
    """
    database = tmp_path / "engrava.db"
    async with _opened_store(tmp_path, strategy, check_every_n_operations=1) as store:
        session = store.session("default-ttl-cadence")
        await session.add_items(_FIRST_TURN[:1])
        record = read_rows(database)
        await _on_core(store, write_control_row)
        await _on_core(store, lambda core: move_expiry_into_the_past(core, record))
        await _on_core(store, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
        # Each update excludes only its own row from the cleanup it triggers, so the control
        # row, updated last, has not been cleaned up yet.
        before_write = read_rows(database)
        assert before_write == {
            **with_past_expiry(record, record),
            CONTROL_ID: {
                **before_write[CONTROL_ID],
                "pinned": 0,
                "lifecycle_status": "ACTIVE",
                "expires_at": PAST_EXPIRY,
            },
        }

        await session.add_items(_SECOND_TURN)

        after_write = read_rows(database)
        added_ids = set(after_write) - set(before_write)
        added = [after_write[thought_id] for thought_id in added_ids]
        assert {
            thought_id: row
            for thought_id, row in after_write.items()
            if thought_id not in added_ids
        } == rows_after_cleanup(strategy, before_write)
        assert [(row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in added] == [
            _STAMPED
        ] * len(_SECOND_TURN)
        assert await session.get_items() == [_FIRST_TURN[0], *_SECOND_TURN]
