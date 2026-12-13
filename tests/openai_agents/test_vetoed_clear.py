"""A clear the store refuses: SessionWriteVetoedError, and the whole clear undone."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore, SessionWriteVetoedError
from tests.conftest import write_config
from tests.openai_agents._clear_support import (
    hand_out_unsorted_ids,
    record_deletes,
    select_clear_ids_in,
    thought_table,
)

if TYPE_CHECKING:
    from pathlib import Path

    from agents import TResponseInputItem
    from engrava import SqliteEngravaCore

pytestmark = pytest.mark.integration

#: Five items, stored with the ids ``hand_out_unsorted_ids`` hands out, so their thought-id order
#: differs from their insertion order and from its reverse.
_ITEMS: list[TResponseInputItem] = [
    {"role": "user", "content": "first of five"},
    {"role": "assistant", "content": "second of five"},
    {"role": "user", "content": "third of five"},
    {"role": "assistant", "content": "fourth of five"},
    {"role": "user", "content": "fifth of five"},
]


async def _veto_the_delete_of(core: SqliteEngravaCore, thought_id: str) -> None:
    """Install a trigger that ignores the delete of ``thought_id``, so the core reports ``False``.

    The trigger is created on the core's own connection, as a host's migration would leave one.
    """

    def _create() -> None:
        conn = core._db._conn
        # A trigger body takes no bound parameters; the id is a UUID the store itself generated.
        conn.execute(
            "CREATE TRIGGER veto_one_delete BEFORE DELETE ON thought "
            f"WHEN OLD.thought_id = '{thought_id}' BEGIN SELECT RAISE(IGNORE); END"
        )
        conn.commit()

    # engrava's private _execute helper is untyped; it runs the statement on the core's worker.
    await core._db._execute(_create)  # type: ignore[no-untyped-call]


@pytest.mark.parametrize("vetoed", ["last", "first"])
async def test_a_vetoed_delete_undoes_the_whole_clear(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vetoed: str
) -> None:
    """Expected: with a trigger ignoring the delete of one of a session's five records,
    clear_session raises SessionWriteVetoedError naming that record, the thought table is exactly
    as before the call, and get_items returns the five items. The deletes ran in thought-id order
    up to the refused one: with the record that sorts last vetoed, the four deletes before it ran
    and are undone; with the one that sorts first vetoed, the clear stops at its first delete.

    Source: SessionWriteVetoedError's contract (the deletes run in thought-id order in one
    transaction; a refused one rolls the whole clear back) and the README's "A clear the store
    refuses is undone whole". Counter-state: the veto check removed, under which the call returns
    with the other records gone; the deletes committed on their own, under which the records
    deleted before the veto stay deleted; or the deletes run in the order the select returns them
    (made insertion order here), or newest first.
    """
    inserted = hand_out_unsorted_ids(monkeypatch)
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        session = store.session("vetoed-clear")
        await session.add_items(_ITEMS)
        core = store._core
        assert core is not None
        before = await store._bridge.call(lambda: thought_table(core))
        ids = [str(row["thought_id"]) for row in before]
        assert ids == sorted(inserted)
        target = ids[-1] if vetoed == "last" else ids[0]
        await store._bridge.call(lambda: _veto_the_delete_of(core, target))
        select_clear_ids_in(monkeypatch, store, inserted)
        deletes = record_deletes(core)

        with pytest.raises(SessionWriteVetoedError, match=target):
            await session.clear_session()

        assert deletes == ids[: ids.index(target) + 1]
        assert await store._bridge.call(lambda: thought_table(core)) == before
        assert await session.get_items() == _ITEMS
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("deletable_first", [True, False], ids=["after-a-delete", "first-write"])
async def test_a_vetoed_delete_whose_rollback_fails_quarantines_the_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, deletable_first: bool
) -> None:
    """Expected: with SQLite refusing ROLLBACK and a trigger ignoring one record's delete,
    clear_session raises SessionWriteVetoedError caused by SQLite's "not authorized"
    DatabaseError when a delete succeeded first, or that DatabaseError itself when the refused
    delete is the clear's first; either way a later get_items raises engrava's
    ConnectionQuarantinedError, close() returns normally, and a fresh connection reads exactly the
    five records stored before the call.

    Source: SessionWriteVetoedError's docstring. Counter-state: a veto raised outside the
    transaction, which leaves the store open with the clear's deletes durable.
    """
    from engrava import ConnectionQuarantinedError

    from tests._rollback_support import (
        QUARANTINED_MESSAGE,
        REFUSED_ROLLBACK_CAUSE,
        durable_rows,
        refuse_rollback,
    )
    from tests.conftest import returned

    inserted = hand_out_unsorted_ids(monkeypatch)
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        session = store.session("vetoed-clear-failed-rollback")
        await session.add_items(_ITEMS)
        core = store._core
        assert core is not None
        before = await store._bridge.call(lambda: thought_table(core))
        ids = [str(row["thought_id"]) for row in before]
        target = ids[-1] if deletable_first else ids[0]
        await store._bridge.call(lambda: _veto_the_delete_of(core, target))
        await store._bridge.call(lambda: refuse_rollback(core))
        select_clear_ids_in(monkeypatch, store, inserted)

        expected = SessionWriteVetoedError if deletable_first else sqlite3.DatabaseError
        with pytest.raises(expected) as raised:
            await session.clear_session()
        failure = raised.value.__cause__ if deletable_first else raised.value
        assert (type(failure), str(failure)) == REFUSED_ROLLBACK_CAUSE

        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await session.get_items()
        assert await asyncio.to_thread(returned, store.close) is None
    finally:
        await asyncio.to_thread(store.close)

    durable = sorted(
        str(thought_id)
        for (thought_id,) in durable_rows(tmp_path / "engrava.db", "SELECT thought_id FROM thought")
    )
    assert durable == ids
