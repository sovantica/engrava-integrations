"""Store operations: adding sessions, events and entries, and ``search_memory``.

Plain async functions over an already-open ``SqliteEngravaCore`` -- no
state of their own, unlike the OpenAI adapter's store (which carries the
ordering counter). Called by :class:`~engrava_integrations.google_adk._service.EngravaMemoryService`
through the shared bridge, each as one coroutine on the bridge loop.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    ThoughtRecord,
    ThoughtType,
)
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.google_adk import _mapping
from engrava_integrations.google_adk._errors import (
    InvalidMemoryEntryError,
    InvalidMemoryEventError,
    MemoryWriteVetoedError,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from engrava import SqliteEngravaCore
    from google.adk.events.event import Event

logger = logging.getLogger(__name__)

#: One MindQL SELECT-passthrough result row: an ordered ``{column: value}``
#: mapping, exactly as ``engrava.MindQLResult.rows`` defines it.
MindQLRow = dict[str, object]


@dataclass(frozen=True)
class _Candidate:
    """One memory record on its way to being inserted or updated."""

    thought_id: str
    content: str
    essence: str
    metadata: dict[str, object]


def _require_scope(app_name: str, user_id: str, *, error: type[ValueError]) -> None:
    _mapping.require_non_empty_utf8(app_name, what="app_name", error=error)
    _mapping.require_non_empty_utf8(user_id, what="user_id", error=error)


# -- add_events_to_memory / add_session_to_memory ---------------------------


def _validate_event(event: Event) -> None:
    """Validate one event's own fields, independent of eligibility."""
    if event.id:
        _mapping.require_utf8(event.id, what="event.id", error=InvalidMemoryEventError)
    _mapping.require_utf8(event.author, what="event.author", error=InvalidMemoryEventError)
    role = _mapping.role_of(event.content)
    if role is not None:
        _mapping.require_utf8(role, what="event.content.role", error=InvalidMemoryEventError)
    for part in _mapping.eligible_text_parts(event.content):
        _mapping.require_utf8(part, what="an event text part", error=InvalidMemoryEventError)
    _mapping.require_finite_timestamp(
        event.timestamp, what="event.timestamp", error=InvalidMemoryEventError
    )


def _event_candidate(
    *, app_name: str, user_id: str, session_id: str | None, event: Event
) -> _Candidate | None:
    """Project and build one event's candidate record, or ``None`` if ineligible."""
    text_parts = _mapping.eligible_text_parts(event.content)
    if not _mapping.has_eligible_text(text_parts):
        return None
    role = _mapping.role_of(event.content)
    event_id = event.id or _mapping.fallback_event_id(
        author=event.author, timestamp=event.timestamp, role=role, text_parts=text_parts
    )
    thought_id = _mapping.event_thought_id(
        app_name=app_name, user_id=user_id, session_id=session_id, event_id=event_id
    )
    content = _mapping.join_text_parts(text_parts)
    metadata = _mapping.event_metadata(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        event_id=event_id,
        role=role,
        author=event.author,
        timestamp=event.timestamp,
        text_parts=text_parts,
        thought_id=thought_id,
    )
    _mapping.ensure_metadata_fits(metadata, error=InvalidMemoryEventError)
    return _Candidate(thought_id, content, _mapping.derive_essence(content), metadata)


def _event_thought_id(*, app_name: str, user_id: str, session_id: str | None, event: Event) -> str:
    """Return the id of the record an event maps to, whether or not it is eligible."""
    text_parts = _mapping.eligible_text_parts(event.content)
    event_id = event.id or _mapping.fallback_event_id(
        author=event.author,
        timestamp=event.timestamp,
        role=_mapping.role_of(event.content),
        text_parts=text_parts,
    )
    return _mapping.event_thought_id(
        app_name=app_name, user_id=user_id, session_id=session_id, event_id=event_id
    )


def live_events(events: Sequence[Event]) -> list[Event]:
    """Return ``events`` without the ones a rewind took back, in their original order.

    The same walk as google-adk 2.14's ``_apply_rewinds``, which its own
    memory services apply in ``add_session_to_memory``. Walking backward,
    an event whose ``actions.rewind_before_invocation_id`` names an
    invocation is dropped together with every event from that
    invocation's first event up to it; a rewind that names no earlier
    invocation drops only itself.
    """
    if not any(event.actions and event.actions.rewind_before_invocation_id for event in events):
        return list(events)
    first_index: dict[str, int] = {}
    for index, event in enumerate(events):
        if event.invocation_id and event.invocation_id not in first_index:
            first_index[event.invocation_id] = index
    kept: list[Event] = []
    index = len(events) - 1
    while index >= 0:
        event = events[index]
        target = event.actions.rewind_before_invocation_id if event.actions else None
        if target:
            rewind_index = first_index.get(target)
            if rewind_index is not None and rewind_index < index:
                index = rewind_index
        else:
            kept.append(event)
        index -= 1
    kept.reverse()
    return kept


async def _delete_existing(core: SqliteEngravaCore, thought_ids: Iterable[str]) -> None:
    """Delete each existing record among ``thought_ids``, in id order, in the open transaction."""
    ids = list(thought_ids)
    if not ids:
        return
    for thought_id in sorted(await _select_existing(core, ids)):
        if not await core.delete_thought(thought_id):
            msg = f"the store refused to remove thought {thought_id!r}"
            raise MemoryWriteVetoedError(msg)


async def add_session_to_memory(
    core: SqliteEngravaCore,
    *,
    app_name: str,
    user_id: str,
    events: Sequence[Event],
    session_id: str,
) -> None:
    """Implement ``add_session_to_memory``: keep the live events, delete the rewound ones.

    Validates the whole call first, as :func:`add_events_to_memory` does.
    The events a rewind took back (:func:`live_events`) are not stored,
    and a record an earlier call stored for one of them is deleted,
    unless a live event of the same session maps to the same record. The
    deletes and the upserts run in one core transaction.
    """
    _require_scope(app_name, user_id, error=InvalidMemoryEventError)
    if session_id:
        _mapping.require_utf8(session_id, what="session_id", error=InvalidMemoryEventError)
    for event in events:
        _validate_event(event)

    live = live_events(events)
    live_identities = {id(event) for event in live}
    candidates: dict[str, _Candidate] = {}
    for event in live:
        candidate = _event_candidate(
            app_name=app_name, user_id=user_id, session_id=session_id, event=event
        )
        if candidate is not None:
            candidates[candidate.thought_id] = candidate
    live_ids = {
        _event_thought_id(app_name=app_name, user_id=user_id, session_id=session_id, event=event)
        for event in live
    }
    rewound = {
        _event_thought_id(app_name=app_name, user_id=user_id, session_id=session_id, event=event)
        for event in events
        if id(event) not in live_identities
    } - live_ids

    if not candidates and not rewound:
        return
    async with core.suspend_auto_commit():
        await _delete_existing(core, sorted(rewound))
        if candidates:
            await _apply_candidates(core, candidates)


async def add_events_to_memory(
    core: SqliteEngravaCore,
    *,
    app_name: str,
    user_id: str,
    events: Sequence[Event],
    session_id: str | None,
) -> None:
    """Implement ``add_events_to_memory`` (and, through its caller, ``add_session_to_memory``).

    Validates the whole call first; projects and applies ADK's own
    eligibility rule (an event with no non-empty text part is skipped
    silently); duplicate ids in the call collapse to their last eligible
    occurrence; then inserts, updates or leaves untouched each record in
    one core transaction.
    """
    _require_scope(app_name, user_id, error=InvalidMemoryEventError)
    if session_id:
        _mapping.require_utf8(session_id, what="session_id", error=InvalidMemoryEventError)
    for event in events:
        _validate_event(event)

    candidates: dict[str, _Candidate] = {}
    for event in events:
        candidate = _event_candidate(
            app_name=app_name, user_id=user_id, session_id=session_id, event=event
        )
        if candidate is not None:
            candidates[candidate.thought_id] = candidate

    if not candidates:
        return
    async with core.suspend_auto_commit():
        await _apply_candidates(core, candidates)


# -- add_memory ---------------------------------------------------------------


def _validate_entry(entry: MemoryEntry) -> tuple[list[str], str | None]:
    """Validate one entry's own fields and eligibility.

    Returns ``(text_parts, custom_metadata_json)`` for use by
    :func:`_entry_candidate`, built here so it is not re-derived twice.
    """
    if entry.id:
        _mapping.require_utf8(entry.id, what="entry.id", error=InvalidMemoryEntryError)
    if entry.author is not None:
        _mapping.require_utf8(entry.author, what="entry.author", error=InvalidMemoryEntryError)
    if entry.timestamp is not None:
        _mapping.require_utf8(
            entry.timestamp, what="entry.timestamp", error=InvalidMemoryEntryError
        )
    role = _mapping.role_of(entry.content)
    if role is not None:
        _mapping.require_utf8(role, what="entry.content.role", error=InvalidMemoryEntryError)
    text_parts = _mapping.eligible_text_parts(entry.content)
    for part in text_parts:
        _mapping.require_utf8(part, what="an entry text part", error=InvalidMemoryEntryError)
    if not _mapping.has_eligible_text(text_parts):
        msg = "a MemoryEntry must have at least one non-empty text part"
        raise InvalidMemoryEntryError(msg)
    custom_metadata_json = _mapping.encode_custom_metadata(entry.custom_metadata)
    return text_parts, custom_metadata_json


def _entry_candidate(
    *,
    app_name: str,
    user_id: str,
    entry: MemoryEntry,
    text_parts: list[str],
    custom_metadata_json: str | None,
) -> _Candidate:
    role = _mapping.role_of(entry.content)
    entry_key = entry.id or _mapping.fallback_entry_key(
        author=entry.author,
        timestamp=entry.timestamp,
        role=role,
        text_parts=text_parts,
        custom_metadata_json=custom_metadata_json,
    )
    thought_id = _mapping.entry_thought_id(app_name=app_name, user_id=user_id, entry_key=entry_key)
    content = _mapping.join_text_parts(text_parts)
    metadata = _mapping.entry_metadata(
        app_name=app_name,
        user_id=user_id,
        entry_key=entry_key,
        role=role,
        author=entry.author,
        timestamp=entry.timestamp,
        text_parts=text_parts,
        custom_metadata_json=custom_metadata_json,
        thought_id=thought_id,
    )
    _mapping.ensure_metadata_fits(metadata, error=InvalidMemoryEntryError)
    return _Candidate(thought_id, content, _mapping.derive_essence(content), metadata)


async def add_memory(
    core: SqliteEngravaCore,
    *,
    app_name: str,
    user_id: str,
    memories: Sequence[MemoryEntry],
) -> None:
    """Implement ``add_memory``: validate the whole call, then upsert, in one transaction."""
    _require_scope(app_name, user_id, error=InvalidMemoryEntryError)
    validated = [(entry, *_validate_entry(entry)) for entry in memories]

    candidates: dict[str, _Candidate] = {}
    for entry, text_parts, custom_metadata_json in validated:
        candidate = _entry_candidate(
            app_name=app_name,
            user_id=user_id,
            entry=entry,
            text_parts=text_parts,
            custom_metadata_json=custom_metadata_json,
        )
        candidates[candidate.thought_id] = candidate

    if not candidates:
        return
    async with core.suspend_auto_commit():
        await _apply_candidates(core, candidates)


def _select_by_ids_sql(count: int) -> str:
    """Build ``SELECT ... WHERE thought_id IN (?, ?, ...)`` for ``count`` bound ids.

    The column list and table name are fixed module literals; every
    caller-supplied value travels as a bound ``?`` parameter, never
    interpolated -- so this is not the string-built, caller-shaped query
    S608 warns about.
    """
    placeholders = ",".join("?" for _ in range(count))
    return (
        "SELECT thought_id, content, metadata_json "  # noqa: S608
        f"FROM thought WHERE thought_id IN ({placeholders})"
    )


# -- shared upsert ------------------------------------------------------------


async def _select_existing(
    core: SqliteEngravaCore, thought_ids: Iterable[str]
) -> dict[str, tuple[str, dict[str, object]]]:
    """Batched read of the current (content, metadata) for the given ids, if present."""
    ids = list(thought_ids)
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=_select_by_ids_sql(len(ids)),
        select_params=tuple(ids),
    )
    result = await core.execute_mindql(query)
    existing: dict[str, tuple[str, dict[str, object]]] = {}
    for row in result.rows:
        thought_id = str(row["thought_id"])
        content = str(row["content"])
        # Engrava's own writer always stores a valid JSON object here; the
        # except clause and the isinstance fallback below are defensive
        # only and not reachable through any public write path.
        try:
            metadata = json.loads(str(row["metadata_json"]))
        except json.JSONDecodeError:  # pragma: no cover
            metadata = {}
        existing[thought_id] = (
            content,
            metadata if isinstance(metadata, dict) else {},  # pragma: no cover
        )
    return existing


def _candidate_kind(metadata: dict[str, object]) -> object:
    """Return the ``kind`` a candidate's own metadata declares, or ``None`` if absent/malformed."""
    namespace = metadata.get(NAMESPACE_KEY)
    if not isinstance(namespace, dict):  # pragma: no cover -- see _select_existing's own note
        return None
    return namespace.get("kind")


def _comparable_metadata_fields(metadata: dict[str, object], *, kind: object) -> tuple[object, ...]:
    """Return the upsert-equality payload: content's siblings, not the whole metadata object.

    Per the adapter's documented upsert contract, the fields that decide
    whether an existing record is left untouched or replaced depend on
    kind: an event compares only ``text_part_lengths``, ``role``,
    ``author`` and ``timestamp``; an entry compares those same four
    fields plus ``custom_metadata_json`` (events never carry that key in
    the first place, but an event record forged with a stray one must
    still be ignored for equality, not just absent by convention). The
    mapping stamp and any other key present in the stored object never
    decide equality -- changing only one of those must never trigger an
    update.

    ``kind`` is always the caller's choice, never read from ``metadata``
    itself: deciding it independently per side would let a stored
    record whose own ``kind`` was changed (the only field this
    comparison must *not* react to) be judged against a different field
    list -- or a different-length tuple that can never compare equal --
    than the incoming candidate it is being compared to. The caller
    reads the incoming candidate's own kind once and applies it to both
    sides.
    """
    namespace = metadata.get(NAMESPACE_KEY)
    if not isinstance(namespace, dict):  # pragma: no cover -- see _select_existing's own note
        return ()
    fields: tuple[object, ...] = (
        namespace.get("text_part_lengths"),
        namespace.get("role"),
        namespace.get("author"),
        namespace.get("timestamp"),
    )
    if kind == _mapping.ENTRY_KIND:
        fields = (*fields, namespace.get("custom_metadata_json"))
    return fields


def _build_thought_record(candidate: _Candidate) -> ThoughtRecord:
    return ThoughtRecord(
        thought_id=candidate.thought_id,
        thought_type=ThoughtType.NOTE,
        essence=candidate.essence,
        content=candidate.content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=_mapping.SOURCE_LABEL,
        pinned=True,
        # engrava's own MetadataValue recursive alias is not exported from
        # its public top-level surface (see the OpenAI adapter's own
        # _store.py for the same note); this dict is exactly the shape it
        # allows -- str-keyed, scalar or nested-dict leaves.
        metadata=cast("dict[str, Any]", candidate.metadata),
    )


async def _apply_candidates(core: SqliteEngravaCore, candidates: dict[str, _Candidate]) -> None:
    """Insert, update or leave untouched every candidate, inside the caller's own transaction.

    Absent -> inserted (batched into one ``bulk_store`` call, so inserts
    run the store's on-store hooks). Present with the same ``content``
    and the same comparable fields (see :func:`_comparable_metadata_fields`)
    -> untouched, no write; the mapping stamp and any other metadata key
    never trigger a write on their own. Present with a difference ->
    replaced through ``update_thought``, which runs no on-store hook.
    """
    existing = await _select_existing(core, candidates.keys())
    to_insert: list[ThoughtRecord] = []
    for thought_id, candidate in candidates.items():
        current = existing.get(thought_id)
        if current is None:
            to_insert.append(_build_thought_record(candidate))
        elif (
            current[0],
            _comparable_metadata_fields(current[1], kind=_candidate_kind(candidate.metadata)),
        ) != (
            candidate.content,
            _comparable_metadata_fields(
                candidate.metadata, kind=_candidate_kind(candidate.metadata)
            ),
        ):
            await core.update_thought(
                thought_id,
                content=candidate.content,
                essence=candidate.essence,
                metadata=cast("dict[str, Any]", candidate.metadata),
            )
    if to_insert:
        await core.bulk_store(to_insert, deduplicate=False)


# -- search_memory ------------------------------------------------------------


async def _select_by_ids(core: SqliteEngravaCore, ids: Sequence[str]) -> dict[str, MindQLRow]:
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=_select_by_ids_sql(len(ids)),
        select_params=tuple(ids),
    )
    result = await core.execute_mindql(query)
    return {str(row["thought_id"]): row for row in result.rows}


def _skip_undecodable(thought_id: str) -> None:
    logger.warning(
        "Skipped a memory record with undecodable stored data (thought_id=%s)", thought_id
    )


def _decode_row(row: MindQLRow, thought_id: str) -> MemoryEntry | None:  # noqa: PLR0911
    """Decode one stored row into the ``MemoryEntry`` ``search_memory`` returns.

    Returns ``None`` -- logging a warning naming only the thought id -- for
    any row whose stored fields do not decode, and silently (no warning:
    this is documented, expected behaviour, not corruption) for a row
    whose own stamped ``thought_id`` does not match this row's real
    primary key -- a copy of another record's metadata, excluded the same
    way the OpenAI Agents SDK session adapter excludes one.
    """
    content = str(row["content"])
    # The next two checks are defensive only: engrava's own ThoughtRecord
    # always carries a dict metadata field, so its writer always produces
    # valid-JSON, always-a-dict metadata_json -- not reachable through any
    # public write path.
    try:
        metadata = json.loads(str(row["metadata_json"]))
    except json.JSONDecodeError:  # pragma: no cover
        _skip_undecodable(thought_id)
        return None
    if not isinstance(metadata, dict):  # pragma: no cover
        _skip_undecodable(thought_id)
        return None
    namespace = metadata.get(NAMESPACE_KEY)
    # Reachable in principle (a record whose own `engrava_integrations` key
    # holds a non-dict scalar is valid per engrava's own metadata
    # validator), but such a row's `kind` path does not resolve, so the
    # scope filter's own `kind IN (...)` predicate already excludes it from
    # recall()'s candidate set before it reaches here.
    if not isinstance(namespace, dict):  # pragma: no cover
        _skip_undecodable(thought_id)
        return None
    if namespace.get("thought_id") != thought_id:
        return None  # a copy, not a forgery -- documented, not an error

    text_parts = _mapping.split_content(content, namespace.get("text_part_lengths"))
    if text_parts is None:
        _skip_undecodable(thought_id)
        return None
    role = namespace.get("role")
    if role is not None and not isinstance(role, str):
        _skip_undecodable(thought_id)
        return None
    genai_content = types.Content(role=role, parts=[types.Part(text=part) for part in text_parts])

    kind = namespace.get("kind")
    if kind == _mapping.EVENT_KIND:
        return _decode_event_row(namespace, thought_id, genai_content)
    if kind == _mapping.ENTRY_KIND:
        return _decode_entry_row(namespace, thought_id, genai_content)
    # Defensive only: the scope filter's own `kind IN (EVENT_KIND,
    # ENTRY_KIND)` predicate, using these same two constants, already
    # keeps any other kind out of recall()'s candidate set before a row
    # ever reaches here.
    _skip_undecodable(thought_id)  # pragma: no cover
    return None  # pragma: no cover


def _decode_event_row(
    namespace: dict[str, object], thought_id: str, content: types.Content
) -> MemoryEntry | None:
    timestamp = namespace.get("timestamp")
    if not isinstance(timestamp, int | float) or isinstance(timestamp, bool):
        _skip_undecodable(thought_id)
        return None
    try:
        # No tz argument: matches SqliteMemoryService's own
        # ``_utils.format_timestamp`` (naive local time), which this
        # adapter's README documents as ADK's own formatting.
        iso_timestamp = dt.datetime.fromtimestamp(timestamp).isoformat()  # noqa: DTZ006
    except (OverflowError, OSError, ValueError):
        _skip_undecodable(thought_id)
        return None
    author = namespace.get("author")
    if author is not None and not isinstance(author, str):
        _skip_undecodable(thought_id)
        return None
    event_id = namespace.get("event_id")
    if not isinstance(event_id, str):
        _skip_undecodable(thought_id)
        return None
    session_id = namespace.get("session_id", _mapping.UNKNOWN_SESSION_ID)
    if not isinstance(session_id, str):
        _skip_undecodable(thought_id)
        return None
    return MemoryEntry(
        id=thought_id,
        content=content,
        author=author,
        timestamp=iso_timestamp,
        custom_metadata={"session_id": session_id, "event_id": event_id},
    )


def _decode_entry_row(
    namespace: dict[str, object], thought_id: str, content: types.Content
) -> MemoryEntry | None:
    entry_key = namespace.get("entry_key")
    if not isinstance(entry_key, str):
        _skip_undecodable(thought_id)
        return None
    author = namespace.get("author")
    if author is not None and not isinstance(author, str):
        _skip_undecodable(thought_id)
        return None
    timestamp_value = namespace.get("timestamp")
    if timestamp_value is not None and not isinstance(timestamp_value, str):
        _skip_undecodable(thought_id)
        return None
    if "custom_metadata_json" in namespace:
        custom_metadata = _mapping.decode_custom_metadata(namespace.get("custom_metadata_json"))
        if custom_metadata is None:
            _skip_undecodable(thought_id)
            return None
    else:
        custom_metadata = {}
    return MemoryEntry(
        id=entry_key,
        content=content,
        author=author,
        timestamp=timestamp_value,
        custom_metadata=custom_metadata,
    )


async def search_memory(
    core: SqliteEngravaCore,
    *,
    app_name: str,
    user_id: str,
    query: str,
    max_results: int,
) -> SearchMemoryResponse:
    """Implement ``search_memory``: neutralise, recall once, read once, decode in order."""
    neutralized = _mapping.neutralize_query(query)
    if not neutralized.strip():
        return SearchMemoryResponse()

    filters = _mapping.scope_filter(app_name=app_name, user_id=user_id)
    async with core.suspend_auto_commit():
        result = await core.recall(neutralized, top_k=max_results, filters=filters)
        ids_in_order = [thought_id for thought_id, _score in result.results]
        rows_by_id = await _select_by_ids(core, ids_in_order) if ids_in_order else {}

    memories: list[MemoryEntry] = []
    for thought_id in ids_in_order:
        row = rows_by_id.get(thought_id)
        if row is None:  # pragma: no cover
            # Defensive only: recall() and the batched read run inside one
            # suspend_auto_commit scope on this task, so nothing can delete
            # a row recall() just returned before the read sees it too.
            continue
        entry = _decode_row(row, thought_id)
        if entry is not None:
            memories.append(entry)
    return SearchMemoryResponse(memories=memories)
