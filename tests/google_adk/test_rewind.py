"""Rewinds: ``add_session_to_memory`` keeps only the events a rewind left live."""

from __future__ import annotations

import asyncio
import importlib.util
from typing import TYPE_CHECKING

import pytest
from google.adk.events.event_actions import EventActions
from google.adk.sessions.session import Session
from hypothesis import given, settings
from hypothesis import strategies as st

from engrava_integrations.google_adk import EngravaMemoryService, MemoryWriteVetoedError
from engrava_integrations.google_adk._store import live_events
from tests.google_adk.conftest import make_event, whole_thought_table

if TYPE_CHECKING:
    from pathlib import Path

    from google.adk.events.event import Event
    from google.adk.memory.base_memory_service import BaseMemoryService

_APP = "rewind-app"
_USER = "rewind-user"
_SESSION = "rewind-session"

_HAS_UPSTREAM_REWINDS = importlib.util.find_spec("google.adk.events._rewind_events") is not None

requires_upstream_rewinds = pytest.mark.skipif(
    not _HAS_UPSTREAM_REWINDS,
    reason="the memory services apply rewinds from google-adk 2.14.0",
)


def _event(text: str | None, *, invocation: str, event_id: str) -> Event:
    event = make_event(text, event_id=event_id)
    event.invocation_id = invocation
    return event


def _rewind(*, invocation: str, target: str, event_id: str) -> Event:
    event = make_event(None, event_id=event_id)
    event.invocation_id = invocation
    event.actions = EventActions(rewind_before_invocation_id=target)
    return event


def _ids(events: list[Event]) -> list[str]:
    return [event.id for event in events]


def _session(events: list[Event]) -> Session:
    return Session(id=_SESSION, app_name=_APP, user_id=_USER, events=events)


async def _texts(service: BaseMemoryService, query: str) -> list[str]:
    response = await service.search_memory(app_name=_APP, user_id=_USER, query=query)
    return sorted(
        part.text
        for memory in response.memories
        if memory.content.parts
        for part in memory.content.parts
        if part.text
    )


# -- live_events ----------------------------------------------------------------


def test_live_events_without_a_rewind_is_the_same_list() -> None:
    """Expected: with no rewind marker, live_events returns every event, in order.

    Source: google-adk 2.14's _apply_rewinds fast path. Counter-state: a walk that reverses or drops
    events when nothing was rewound.
    """
    events = [
        _event("a", invocation="i1", event_id="a"),
        _event("b", invocation="i2", event_id="b"),
    ]
    assert _ids(live_events(events)) == ["a", "b"]


def test_a_rewind_drops_its_target_invocation_through_itself() -> None:
    """Expected: a rewind naming invocation i2 drops i2's events, everything after them and the
    rewind itself; the events before i2 and after the rewind stay, in order.

    Source: google-adk 2.14's _apply_rewinds docstring. Counter-state: dropping only the target
    invocation's own events, or keeping the rewind marker.
    """
    events = [
        _event("a", invocation="i1", event_id="a"),
        _event("b", invocation="i2", event_id="b"),
        _event("c", invocation="i3", event_id="c"),
        _rewind(invocation="i4", target="i2", event_id="r"),
        _event("d", invocation="i5", event_id="d"),
    ]
    assert _ids(live_events(events)) == ["a", "d"]


def test_a_rewind_naming_no_earlier_invocation_drops_only_itself() -> None:
    """Expected: a rewind naming an unknown invocation, or its own, drops only the marker.

    Source: google-adk 2.14's _apply_rewinds (rewind_idx is None, or not before the marker).
    Counter-state: a walk that drops everything before an unresolvable rewind.
    """
    events = [
        _event("a", invocation="i1", event_id="a"),
        _rewind(invocation="i2", target="missing", event_id="r1"),
        _rewind(invocation="i3", target="i3", event_id="r2"),
    ]
    assert _ids(live_events(events)) == ["a"]


_EVENT_SHAPES = st.lists(
    st.tuples(st.sampled_from(["i0", "i1", "i2", "i3"]), st.sampled_from([None, "i0", "i1", "i2"])),
    max_size=12,
)


@requires_upstream_rewinds
@settings(max_examples=300, deadline=None)
@given(shapes=_EVENT_SHAPES)
def test_live_events_agrees_with_google_adk_on_every_history(
    shapes: list[tuple[str, str | None]],
) -> None:
    """Expected: for any history of up to 12 events over four invocations, each event a rewind to
    one of three invocations or none, live_events keeps exactly the events google-adk's own
    _apply_rewinds keeps.

    Source: google-adk 2.14 memory services apply _apply_rewinds in add_session_to_memory; the
    adapter reimplements it because the module is private and absent below 2.14. Counter-state: any
    deviation in the walk, such as resuming at the rewind index instead of before it.
    """
    from google.adk.events._rewind_events import _apply_rewinds

    events = [
        _rewind(invocation=invocation, target=target, event_id=f"e{index}")
        if target
        else _event(f"t{index}", invocation=invocation, event_id=f"e{index}")
        for index, (invocation, target) in enumerate(shapes)
    ]
    assert _ids(live_events(events)) == _ids(_apply_rewinds(events))


# -- add_session_to_memory ------------------------------------------------------------


def _history() -> list[Event]:
    return [
        _event("rewindkeep first", invocation="i1", event_id="keep-1"),
        _event("rewindgone second", invocation="i2", event_id="gone-2"),
        _event("rewindgone third", invocation="i3", event_id="gone-3"),
        _rewind(invocation="i4", target="i2", event_id="marker"),
        _event("rewindkeep fourth", invocation="i5", event_id="keep-5"),
    ]


async def test_add_session_stores_only_the_live_events(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: after add_session_to_memory of a session whose rewind took back i2 and i3, a search
    finds the two live events and neither rewound one.

    Source: google-adk 2.14 SqliteMemoryService.add_session_to_memory ("Stores live events").
    Counter-state: storing session.events whole, as the adapter did before.
    """
    await opened_memory_service.add_session_to_memory(_session(_history()))
    assert await _texts(opened_memory_service, "rewindkeep") == [
        "rewindkeep first",
        "rewindkeep fourth",
    ]
    assert await _texts(opened_memory_service, "rewindgone") == []


async def test_add_session_deletes_what_an_earlier_call_stored_for_rewound_events(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: a session stored before its rewind, then stored again after it, keeps no record of
    the rewound events: their records are deleted, and the live ones are kept.

    Source: google-adk 2.14 SqliteMemoryService.add_session_to_memory ("deletes those a rewind took
    back"). Counter-state: skipping the rewound events without deleting their earlier records.
    """
    history = _history()
    await opened_memory_service.add_session_to_memory(_session(history[:3]))
    assert await _texts(opened_memory_service, "rewindgone") == [
        "rewindgone second",
        "rewindgone third",
    ]

    await opened_memory_service.add_session_to_memory(_session(history))
    assert await _texts(opened_memory_service, "rewindgone") == []
    assert await _texts(opened_memory_service, "rewindkeep") == [
        "rewindkeep first",
        "rewindkeep fourth",
    ]


async def test_add_session_deletes_the_record_of_a_rewound_event_without_an_id(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: an id-less event stored under the adapter's fallback id, then taken back by a
    rewind, has its record deleted when the session is stored again.

    Source: the README's Rewinds paragraph (the adapter deletes the fallback-keyed record, which
    google-adk 2.14 does not, as it deletes by the raw event id). Counter-state: the rewound
    record's id derived from ``event.id`` alone, which is empty here and matches nothing.
    """
    idless = make_event("rewindidless taken back", force_empty_id=True)
    idless.invocation_id = "i2"
    stored = [_event("rewindkeep first", invocation="i1", event_id="keep-1"), idless]
    await opened_memory_service.add_session_to_memory(_session(stored))
    assert await _texts(opened_memory_service, "rewindidless") == ["rewindidless taken back"]

    marker = _rewind(invocation="i3", target="i2", event_id="marker")
    await opened_memory_service.add_session_to_memory(_session([*stored, marker]))
    assert await _texts(opened_memory_service, "rewindidless") == []


async def test_a_live_event_without_text_still_protects_its_record(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: a stored record stays when its event is rewound but a later live event with the
    same id carries no eligible text: the record of a live event's id is never deleted.

    Source: google-adk 2.14 deletes only the rewound ids that are not live ids, eligible or not.
    Counter-state: protecting only the ids of live events with eligible text, under which the
    record is deleted and nothing writes it again.
    """
    seeded = _event("sharedtextless seeded", invocation="i1", event_id="shared")
    await opened_memory_service.add_session_to_memory(_session([seeded]))
    textless = _event(None, invocation="i3", event_id="shared")
    marker = _rewind(invocation="i2", target="i1", event_id="marker")
    await opened_memory_service.add_session_to_memory(_session([seeded, marker, textless]))
    assert await _texts(opened_memory_service, "sharedtextless") == ["sharedtextless seeded"]


async def test_add_events_to_memory_does_not_apply_rewinds(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: add_events_to_memory stores every eligible event of the delta, a rewind marker
    in it notwithstanding.

    Source: google-adk 2.14 applies rewinds in add_session_to_memory only; add_events_to_memory
    writes the given events. Counter-state: rewinds applied to an explicit delta too.
    """
    await opened_memory_service.add_events_to_memory(
        app_name=_APP, user_id=_USER, events=_history(), session_id=_SESSION
    )
    assert await _texts(opened_memory_service, "rewindgone") == [
        "rewindgone second",
        "rewindgone third",
    ]


@pytest.mark.integration
async def test_a_vetoed_delete_undoes_the_whole_call(tmp_path: Path) -> None:
    """Expected: with a trigger that ignores the delete of one marked record, add_session_to_memory
    of the rewound history raises MemoryWriteVetoedError naming that record, and the thought table
    is exactly as the earlier call left it: the delete that succeeded before the vetoed one is
    undone, and the live event the call would have added is not stored.

    Source: MemoryWriteVetoedError's contract (nothing of the call is stored); the deletes, in
    thought-id order, and the upserts run in one transaction. Counter-state: the veto check
    removed, under which the marked content silently stays; the deletes committed on their own,
    under which the first rewound record stays deleted; or the upserts committed before the deletes.
    """
    from engrava_integrations.google_adk import _mapping
    from tests.conftest import write_config

    config_path = write_config(
        tmp_path, extra_yaml='manifests:\n  - "tests.google_adk._veto_marked_manifest:MANIFEST"\n'
    )
    deletable = _event("rewindgone deletable", invocation="i2", event_id="gone-b")
    vetoed = _event("rewindgone vetoeddelete", invocation="i3", event_id="gone-a")
    history = [
        _event("rewindkeep first", invocation="i1", event_id="keep-1"),
        deletable,
        vetoed,
        _rewind(invocation="i4", target="i2", event_id="marker"),
        _event("rewindkeep fourth", invocation="i5", event_id="keep-5"),
    ]
    ids = [
        _mapping.event_thought_id(
            app_name=_APP, user_id=_USER, session_id=_SESSION, event_id=event.id
        )
        for event in (deletable, vetoed)
    ]
    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        await service.add_session_to_memory(_session(history[:3]))
        core = service._core
        assert core is not None
        before = await service._bridge.call(lambda: whole_thought_table(core))
        # The deletes run in thought-id order (_delete_existing sorts them): the ids are chosen
        # so that the deletable record is the one deleted first.
        assert ids == sorted(ids)

        with pytest.raises(MemoryWriteVetoedError, match=ids[1]):
            await service.add_session_to_memory(_session(history))

        assert await service._bridge.call(lambda: whole_thought_table(core)) == before
        assert await _texts(service, "fourth") == []
    finally:
        await asyncio.to_thread(service.close)


@pytest.mark.integration
async def test_a_record_a_live_event_maps_to_is_never_deleted(tmp_path: Path) -> None:
    """Expected: with a trigger that ignores every delete, re-adding a session whose rewound event
    shares its id with a live event raises nothing: no delete of that stored record is attempted,
    and the record holds the live event's text.

    Source: google-adk 2.14 deletes only the rewound ids that are not live ids. Counter-state: the
    live ids not subtracted, under which the stored record is deleted (here: vetoed) and written
    again.
    """
    from tests.conftest import write_config

    config_path = write_config(
        tmp_path, extra_yaml='manifests:\n  - "tests.openai_agents._veto_manifest:MANIFEST"\n'
    )
    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        live = _event("sharedid live", invocation="i3", event_id="shared")
        await service.add_session_to_memory(_session([live]))
        rewound = _event("sharedid rewound", invocation="i1", event_id="shared")
        marker = _rewind(invocation="i2", target="i1", event_id="marker")
        await service.add_session_to_memory(_session([rewound, marker, live]))
        assert await _texts(service, "sharedid") == ["sharedid live"]
    finally:
        await asyncio.to_thread(service.close)


# -- oracle: google-adk's own SqliteMemoryService --------------------------------------


@requires_upstream_rewinds
async def test_after_a_rewind_both_services_find_the_same_events(
    opened_memory_service: EngravaMemoryService, tmp_path: Path
) -> None:
    """Expected: google-adk's SqliteMemoryService and this adapter, given the same session before
    and after its rewind, find the same texts for the live and the rewound words.

    Source: google-adk 2.14 SqliteMemoryService, the reference this adapter is held to.
    Counter-state: any difference in which events survive a rewind.
    """
    from google.adk.memory import SqliteMemoryService

    reference = SqliteMemoryService(str(tmp_path / "reference.db"))
    history = _history()
    for service in (reference, opened_memory_service):
        await service.add_session_to_memory(_session(history[:3]))
        await service.add_session_to_memory(_session(history))
    for query in ("rewindkeep", "rewindgone"):
        assert await _texts(opened_memory_service, query) == await _texts(reference, query)


@pytest.mark.integration
@pytest.mark.parametrize("deletable_first", [True, False], ids=["after-a-delete", "first-write"])
async def test_a_vetoed_delete_whose_rollback_fails_quarantines_the_store(
    tmp_path: Path, *, deletable_first: bool
) -> None:
    """Expected: with SQLite refusing ROLLBACK and a trigger ignoring a marked record's delete,
    add_session_to_memory raises MemoryWriteVetoedError caused by SQLite's "not authorized"
    DatabaseError when a delete succeeded first, or that DatabaseError itself when the refused
    delete is the call's first write; either way a later search_memory raises engrava's
    ConnectionQuarantinedError, close() returns normally, and a fresh read-only connection reads
    exactly the records stored before the call.

    Source: MemoryWriteVetoedError's docstring. Counter-state: a veto raised outside the
    transaction, which leaves the store open with the call's deletes durable.
    """
    import sqlite3

    from engrava import ConnectionQuarantinedError

    from tests._rollback_support import (
        QUARANTINED_MESSAGE,
        REFUSED_ROLLBACK_CAUSE,
        durable_rows,
        refuse_rollback,
    )
    from tests.conftest import returned, write_config

    config_path = write_config(
        tmp_path, extra_yaml='manifests:\n  - "tests.google_adk._veto_marked_manifest:MANIFEST"\n'
    )
    rewound = [_event("rewindgone vetoeddelete", invocation="i2", event_id="gone-a")]
    if deletable_first:
        # gone-b's record sorts before gone-a's (see the test above), so it is deleted first.
        rewound.append(_event("rewindgone deletable", invocation="i2", event_id="gone-b"))
    stored = [_event("rewindkeep first", invocation="i1", event_id="keep-1"), *rewound]
    history = [
        *stored,
        _rewind(invocation="i3", target="i2", event_id="marker"),
        _event("rewindkeep fourth", invocation="i4", event_id="keep-4"),
    ]
    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        await service.add_session_to_memory(_session(stored))
        core = service._core
        assert core is not None
        await service._bridge.call(lambda: refuse_rollback(core))

        expected = MemoryWriteVetoedError if deletable_first else sqlite3.DatabaseError
        with pytest.raises(expected) as raised:
            await service.add_session_to_memory(_session(history))
        failure = raised.value.__cause__ if deletable_first else raised.value
        assert (type(failure), str(failure)) == REFUSED_ROLLBACK_CAUSE

        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            await service.search_memory(app_name=_APP, user_id=_USER, query="rewindkeep")
        assert await asyncio.to_thread(returned, service.close) is None
    finally:
        await asyncio.to_thread(service.close)

    durable = sorted(
        str(content)
        for (content,) in durable_rows(tmp_path / "engrava.db", "SELECT content FROM thought")
    )
    assert durable == sorted(text for text in _texts_of(stored))


def _texts_of(events: list[Event]) -> list[str]:
    return [
        part.text
        for event in events
        if event.content and event.content.parts
        for part in event.content.parts
        if part.text
    ]
