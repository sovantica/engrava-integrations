"""A write whose own rollback fails: the store is quarantined and nothing of the write is stored."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore
from tests._rollback_support import (
    QUARANTINED_MESSAGE,
    REFUSED_ROLLBACK_CAUSE,
    durable_rows,
    refuse_rollback,
)
from tests.conftest import returned, write_config

if TYPE_CHECKING:
    from pathlib import Path

    from agents import TResponseInputItem

pytestmark = pytest.mark.integration

_KEPT: TResponseInputItem = {"role": "user", "content": "kept before the failure"}
_INSERTED_THEN_REFUSED: list[TResponseInputItem] = [
    {"role": "user", "content": "inserted, then undone"},
    {"role": "user", "content": "poison-insert-marker"},
]


async def test_a_failed_write_whose_rollback_fails_quarantines_the_store_and_stores_nothing(
    tmp_path: Path,
) -> None:
    """Expected: with SQLite refusing ROLLBACK on the core's connection, an add_items whose second
    item an insert trigger refuses, after its first was inserted, raises the trigger's own
    IntegrityError with SQLite's "not authorized" DatabaseError as its cause; a later get_items and
    a later add_items each raise engrava's ConnectionQuarantinedError for the failed rollback;
    close() returns normally; and after it, a fresh read-only sqlite3 connection reads exactly the
    one item stored before the failed write.

    Source: the README's guarantee for a failed batch write: nothing of the write is stored -- when
    the rollback itself fails, engrava quarantines the store, the write's own error is raised, every
    later call that reaches the store raises ConnectionQuarantinedError, close still succeeds, and
    the store must be replaced. Counter-state: a failed rollback that raises its own DatabaseError
    and leaves the store open, with the write's changes pending for the next write to commit.
    """
    config_path = write_config(
        tmp_path, extra_yaml='manifests:\n  - "tests.langgraph._poison_insert_manifest:MANIFEST"\n'
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("failed-rollback")
        await session.add_items([_KEPT])
        core = store._core
        assert core is not None
        await store._bridge.call(lambda: refuse_rollback(core))

        with pytest.raises(sqlite3.IntegrityError, match="poison_note_insert") as raised:
            await session.add_items(_INSERTED_THEN_REFUSED)
        cause = raised.value.__cause__
        assert (type(cause), str(cause)) == REFUSED_ROLLBACK_CAUSE

        from engrava import ConnectionQuarantinedError

        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await session.get_items()
        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await session.add_items([{"role": "user", "content": "too late"}])
        assert await asyncio.to_thread(returned, store.close) is None
    finally:
        await asyncio.to_thread(store.close)

    durable = [
        json.loads(str(content))
        for (content,) in durable_rows(tmp_path / "engrava.db", "SELECT content FROM thought")
    ]
    assert durable == [_KEPT]
