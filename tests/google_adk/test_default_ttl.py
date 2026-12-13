"""A store default TTL on memory records: stamped at write, kept by cleanup, excluded from search.

Every memory record is pinned, so engrava's own TTL cleanup keeps it under both strategies, while
recall leaves out a record whose expiry is past. An expired memory therefore stays out of
``search_memory``, and adding its session again does not restore it. Time is moved without
waiting: a row's expiry is set into the past with the core's own ``update_thought``, and the
cleanup is called with an instant of the test's choosing.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import TYPE_CHECKING, TypeVar

import pytest

from engrava_integrations.google_adk import EngravaMemoryService
from tests._rollback_support import durable_rows
from tests._ttl_support import (
    CONTROL_ID,
    DEFAULT_TTL,
    PAST_EXPIRY,
    STRATEGIES,
    expected_cleanup,
    expiry_offset,
    move_expiry_into_the_past,
    read_rows,
    restore_expiry,
    rows_after_cleanup,
    run_cleanup,
    ttl_config_yaml,
    with_past_expiry,
    write_control_row,
)
from tests.conftest import write_config
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Coroutine
    from pathlib import Path

    from engrava import SqliteEngravaCore
    from google.adk.events.event import Event

pytestmark = pytest.mark.integration

T = TypeVar("T")

_APP = "ttl-app"
_USER = "ttl-user"
_QUERY = "ttlmarker"

_FIRST_TEXT = "ttlmarker alpha entry"
_SECOND_TEXT = "ttlmarker beta entry"
_FIRST_CHANGED_TEXT = "ttlmarker alpha entry, reworded"
_FIRST = make_event(_FIRST_TEXT, event_id="ttl-first")
_SECOND = make_event(_SECOND_TEXT, event_id="ttl-second")
_FIRST_CHANGED = make_event(_FIRST_CHANGED_TEXT, event_id="ttl-first")

#: What every record this adapter writes reads as right after the write: pinned, active, and
#: expiring the store's default TTL after its own creation.
_STAMPED = (1, "ACTIVE", DEFAULT_TTL)


@contextlib.asynccontextmanager
async def _opened_service(
    tmp_path: Path, strategy: str, *, check_every_n_operations: int = 0
) -> AsyncIterator[EngravaMemoryService]:
    """A service on a fresh database with a default TTL, ``strategy`` and the given cadence."""
    config_path = write_config(
        tmp_path,
        extra_yaml=ttl_config_yaml(strategy, check_every_n_operations=check_every_n_operations),
    )
    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        yield service
    finally:
        await asyncio.to_thread(service.close)


async def _on_core(
    service: EngravaMemoryService, work: Callable[[SqliteEngravaCore], Coroutine[object, object, T]]
) -> T:
    """Run ``work`` against the service's core, on the service's own loop."""
    core = service._core
    assert core is not None
    return await service._bridge.call(lambda: work(core))


async def _add(service: EngravaMemoryService, *events: Event) -> None:
    """Add ``events`` to the memory service, as one session."""
    await service.add_events_to_memory(
        app_name=_APP, user_id=_USER, events=list(events), session_id="ttl-session"
    )


async def _found(service: EngravaMemoryService) -> list[tuple[str, str]]:
    """What ``search_memory`` returns for the shared query, as ``(memory id, text)`` by text."""
    response = await service.search_memory(app_name=_APP, user_id=_USER, query=_QUERY)
    found: list[tuple[str, str]] = []
    for memory in response.memories:
        assert memory.id is not None
        found.extend((memory.id, part.text) for part in (memory.content.parts or []) if part.text)
    return sorted(found, key=lambda pair: pair[1])


def _contents(database: Path) -> dict[str, str]:
    """Every memory row's content, by thought id, leaving out the control row."""
    return {
        str(thought_id): str(content)
        for thought_id, content in durable_rows(database, "SELECT thought_id, content FROM thought")
        if thought_id != CONTROL_ID
    }


async def test_without_a_default_ttl_a_memory_record_has_no_expiry(tmp_path: Path) -> None:
    """Expected: with no default TTL configured, each memory record is stored pinned and active,
    with no expiry at all.

    Source: the README's TTL passage for the memory service: this adapter sets no expiry of its
    own; only a store default TTL gives a record one.
    """
    service = await asyncio.to_thread(EngravaMemoryService.open, write_config(tmp_path))
    try:
        await _add(service, _FIRST, _SECOND)

        rows = read_rows(tmp_path / "engrava.db")
        assert [
            (row["pinned"], row["lifecycle_status"], row["expires_at"]) for row in rows.values()
        ] == [(1, "ACTIVE", None)] * 2
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_an_expired_memory_stays_out_of_search_and_a_re_add_does_not_restore_it(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL, each memory record is stored pinned and active, expiring the
    default TTL after its own creation, and search_memory returns both; once those expiries are past
    and no cleanup has run, search_memory returns nothing, and adding the session again --
    unchanged, then with one memory's text changed -- leaves every row's lifecycle and expiry as
    they were, updates only the changed memory's content, and search_memory still returns nothing;
    giving that memory an expiry in the future through the core makes search_memory return it.

    Source: the README's TTL passage for the memory service: it sets no expiry of its own, a store
    default TTL gives each new record one at write time, an expired memory stays out of search,
    adding its session again does not bring it back, and restoring it with Engrava's own tools does.
    """
    database = tmp_path / "engrava.db"
    async with _opened_service(tmp_path, strategy) as service:
        await _add(service, _FIRST, _SECOND)

        written = read_rows(database)
        assert [
            (row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in written.values()
        ] == [_STAMPED] * 2
        found = await _found(service)
        assert {memory_id for memory_id, _ in found} == set(written)
        assert [text for _, text in found] == [_FIRST_TEXT, _SECOND_TEXT]

        await _on_core(service, lambda core: move_expiry_into_the_past(core, written))

        assert read_rows(database) == with_past_expiry(written, written)
        assert await _found(service) == []

        await _add(service, _FIRST, _SECOND)

        assert read_rows(database) == with_past_expiry(written, written)
        assert _contents(database) == dict(found)
        assert await _found(service) == []

        await _add(service, _FIRST_CHANGED)

        first_id = found[0][0]
        assert read_rows(database) == with_past_expiry(written, written)
        assert _contents(database) == {first_id: _FIRST_CHANGED_TEXT, found[1][0]: _SECOND_TEXT}
        assert await _found(service) == []

        await _on_core(service, lambda core: restore_expiry(core, first_id))

        assert await _found(service) == [(first_id, _FIRST_CHANGED_TEXT)]


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_cleanup_keeps_every_memory_record_and_a_re_add_still_does_not_restore_it(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL, once every memory record's expiry is past, engrava's cleanup
    -- under either strategy -- reports exactly one record processed (an unpinned row written
    through the core, which it archives or deletes by strategy) and the memory records kept; every
    memory row is still stored, unchanged; search_memory still returns nothing; and adding the
    session again, unchanged and then with one memory's text changed, leaves every row's lifecycle
    and expiry as they were, changes only the changed memory's content, and search_memory still
    returns nothing.

    Source: the README's TTL passage for the memory service: engrava's TTL cleanup keeps every
    record this adapter writes, under both strategies, because all of them are pinned, and an
    expired memory stays out of search for good: adding its session again never brings it back.
    """
    database = tmp_path / "engrava.db"
    async with _opened_service(tmp_path, strategy) as service:
        await _add(service, _FIRST, _SECOND)
        written = read_rows(database)
        assert [
            (row["pinned"], row["lifecycle_status"], expiry_offset(row)) for row in written.values()
        ] == [_STAMPED] * 2
        found = await _found(service)
        assert {memory_id for memory_id, _ in found} == set(written)

        await _on_core(service, lambda core: move_expiry_into_the_past(core, written))
        await _on_core(service, write_control_row)
        await _on_core(service, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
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

        result = await _on_core(service, run_cleanup)

        assert result == expected_cleanup(strategy, pinned_kept_count=2)
        after_cleanup = rows_after_cleanup(strategy, before_cleanup)
        assert read_rows(database) == after_cleanup
        assert await _found(service) == []

        await _add(service, _FIRST, _SECOND)

        assert read_rows(database) == after_cleanup
        assert _contents(database) == dict(found)
        assert await _found(service) == []

        await _add(service, _FIRST_CHANGED)

        assert read_rows(database) == after_cleanup
        assert _contents(database) == {found[0][0]: _FIRST_CHANGED_TEXT, found[1][0]: _SECOND_TEXT}
        assert await _found(service) == []


@pytest.mark.parametrize("strategy", STRATEGIES)
async def test_the_write_cadence_cleans_up_an_unpinned_row_and_keeps_the_memory_record(
    tmp_path: Path, strategy: str
) -> None:
    """Expected: with a default TTL and the cleanup cadence set to every operation, a write through
    the service runs engrava's cleanup: an expired unpinned row written through the core is
    archived or deleted by strategy, while the service's own expired memory is kept, unchanged,
    and stays out of search_memory, which returns only the memory written after it.

    Source: the README's TTL passage for the memory service: engrava runs its TTL cleanup
    automatically every ``ttl.check_every_n_operations`` operations when the host sets it, and the
    cleanup keeps every record this adapter writes, because all of them are pinned.
    """
    database = tmp_path / "engrava.db"
    async with _opened_service(tmp_path, strategy, check_every_n_operations=1) as service:
        await _add(service, _FIRST)
        record = read_rows(database)
        await _on_core(service, write_control_row)
        await _on_core(service, lambda core: move_expiry_into_the_past(core, record))
        await _on_core(service, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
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

        await _add(service, _SECOND)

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
        ]
        assert await _found(service) == [(next(iter(added_ids)), _SECOND_TEXT)]
