"""A write whose own rollback fails: the store is quarantined and nothing of the write is stored."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.google_adk import EngravaMemoryService
from tests._rollback_support import (
    QUARANTINED_MESSAGE,
    REFUSED_ROLLBACK_CAUSE,
    durable_rows,
    refuse_rollback,
)
from tests.conftest import returned, write_config
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

_APP = "rollback-app"
_USER = "rollback-user"

_KEPT_TEXT = "kept before the failure"
_KEPT = make_event(_KEPT_TEXT, event_id="kept")
_INSERTED_THEN_REFUSED = [
    make_event("inserted, then undone", event_id="undone"),
    make_event("poison-insert-marker", event_id="refused"),
]


async def test_a_failed_write_whose_rollback_fails_quarantines_the_store_and_stores_nothing(
    tmp_path: Path,
) -> None:
    """Expected: with SQLite refusing ROLLBACK on the core's connection, an add_events_to_memory
    whose second memory an insert trigger refuses, after its first was inserted, raises the
    trigger's own IntegrityError with SQLite's "not authorized" DatabaseError as its cause; a later
    search_memory and a later add_events_to_memory each raise engrava's ConnectionQuarantinedError
    for the failed rollback; close() returns normally; and after it, a fresh read-only sqlite3
    connection reads exactly the one memory stored before the failed write.

    Source: the README's guarantee for a failed batch write: nothing of the write is stored -- when
    the rollback itself fails, engrava quarantines the store, the write's own error is raised, every
    later call that reaches the store raises ConnectionQuarantinedError, close still succeeds, and
    the store must be replaced. Counter-state: a failed rollback that raises its own DatabaseError
    and leaves the store open, with the write's changes pending for the next write to commit.
    """
    config_path = write_config(
        tmp_path, extra_yaml='manifests:\n  - "tests.langgraph._poison_insert_manifest:MANIFEST"\n'
    )
    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        await service.add_events_to_memory(
            app_name=_APP, user_id=_USER, events=[_KEPT], session_id="failed-rollback"
        )
        core = service._core
        assert core is not None
        await service._bridge.call(lambda: refuse_rollback(core))

        with pytest.raises(sqlite3.IntegrityError, match="poison_note_insert") as raised:
            await service.add_events_to_memory(
                app_name=_APP,
                user_id=_USER,
                events=_INSERTED_THEN_REFUSED,
                session_id="failed-rollback",
            )
        cause = raised.value.__cause__
        assert (type(cause), str(cause)) == REFUSED_ROLLBACK_CAUSE

        from engrava import ConnectionQuarantinedError

        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await service.search_memory(app_name=_APP, user_id=_USER, query="kept")
        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await service.add_events_to_memory(
                app_name=_APP,
                user_id=_USER,
                events=[make_event("too late", event_id="late")],
                session_id="failed-rollback",
            )
        assert await asyncio.to_thread(returned, service.close) is None
    finally:
        await asyncio.to_thread(service.close)

    durable = [
        str(content)
        for (content,) in durable_rows(tmp_path / "engrava.db", "SELECT content FROM thought")
    ]
    assert durable == [_KEPT_TEXT]
