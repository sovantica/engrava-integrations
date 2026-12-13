"""Version 0.1.0's own memory read contract for the Google ADK adapter -- frozen.

This file is an archived reader, not a live one: it must not import
anything from ``engrava_integrations``. Importing today's mapping would
make this an alias for *today's* contract rather than 0.1.0's own, and
the replay gate would stop proving that this released version can still
read records a newer release wrote. Every value below is literal text,
frozen at the point this version shipped; a later mapping revision
changes the live code and a new version's own frozen copy, never this
one.
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

_NAMESPACE_KEY = "engrava_integrations"
_EVENT_KIND = "google_adk_memory_event"
_ENTRY_KIND = "google_adk_memory_entry"
_UNKNOWN_SESSION_ID = "__unknown_session_id__"


def scope_predicates(app_name: str, user_id: str) -> tuple[tuple[str, str, object], ...]:
    """The scope predicate, as frozen data: ``(key, op, value)`` triples, AND'd together."""
    return (
        ("kind", "IN", (_EVENT_KIND, _ENTRY_KIND)),
        ("app_name", "EQ", app_name),
        ("user_id", "EQ", user_id),
    )


def matches_scope(metadata: dict[str, Any], *, app_name: str, user_id: str) -> bool:
    """Return whether a record's own metadata falls inside the (app_name, user_id) scope."""
    namespace = metadata.get(_NAMESPACE_KEY)
    if not isinstance(namespace, dict):
        return False
    for key, op, value in scope_predicates(app_name, user_id):
        actual = namespace.get(key)
        if op == "IN":
            if actual not in value:  # type: ignore[operator]
                return False
        elif actual != value:
            return False
    return True


def _decode_lengths(lengths_json: object) -> list[int] | None:
    if not isinstance(lengths_json, str):
        return None
    try:
        lengths = json.loads(lengths_json)
    except (ValueError, RecursionError):
        return None
    if not isinstance(lengths, list) or not lengths:
        return None
    if not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in lengths):
        return None
    return lengths


def _assemble_parts(content: str, lengths: list[int]) -> list[str] | None:
    parts: list[str] = []
    pos = 0
    last_index = len(lengths) - 1
    for index, length in enumerate(lengths):
        end = pos + length
        if end > len(content):
            return None
        parts.append(content[pos:end])
        pos = end
        if index != last_index:
            if pos >= len(content) or content[pos] != "\n":
                return None
            pos += 1
    return parts if pos == len(content) else None


def _split_content(content: str, lengths_json: object) -> list[str] | None:
    lengths = _decode_lengths(lengths_json)
    if lengths is None:
        return None
    return _assemble_parts(content, lengths)


def _decode_custom_metadata(encoded: object) -> dict[str, Any] | None:
    if not isinstance(encoded, str):
        return None
    try:
        decoded = json.loads(encoded)
    except (ValueError, RecursionError):
        return None
    if not isinstance(decoded, dict):
        return None
    return decoded


def _is_valid_event_timestamp(timestamp: object) -> bool:
    if not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool):
        return False
    try:
        dt.datetime.fromtimestamp(timestamp)  # noqa: DTZ006
    except (OverflowError, OSError, ValueError):
        return False
    return True


def _decode_event_row(
    namespace: dict[str, Any], parts: list[str], role: str | None
) -> dict[str, Any] | None:
    timestamp = namespace.get("timestamp")
    if not _is_valid_event_timestamp(timestamp):
        return None
    author = namespace.get("author")
    if author is not None and not isinstance(author, str):
        return None
    event_id = namespace.get("event_id")
    if not isinstance(event_id, str):
        return None
    session_id = namespace.get("session_id", _UNKNOWN_SESSION_ID)
    if not isinstance(session_id, str):
        return None
    return {
        "kind": _EVENT_KIND,
        "text_parts": tuple(parts),
        "role": role,
        "author": author,
        "timestamp": timestamp,
        "session_id": session_id,
        "event_id": event_id,
    }


def _decode_entry_row(
    namespace: dict[str, Any], parts: list[str], role: str | None
) -> dict[str, Any] | None:
    entry_key = namespace.get("entry_key")
    if not isinstance(entry_key, str):
        return None
    author = namespace.get("author")
    if author is not None and not isinstance(author, str):
        return None
    timestamp_value = namespace.get("timestamp")
    if timestamp_value is not None and not isinstance(timestamp_value, str):
        return None
    if "custom_metadata_json" in namespace:
        custom_metadata_json = namespace.get("custom_metadata_json")
        if _decode_custom_metadata(custom_metadata_json) is None:
            return None
    return {
        "kind": _ENTRY_KIND,
        "text_parts": tuple(parts),
        "role": role,
        "author": author,
        "timestamp": timestamp_value,
        "entry_key": entry_key,
        "custom_metadata_json": namespace.get("custom_metadata_json"),
    }


def decode_row(  # noqa: PLR0911
    thought_id: str, content: str, metadata: dict[str, Any]
) -> dict[str, Any] | None:
    """Decode one stored row into this version's own comparable field set, or ``None``.

    ``None`` covers "undecodable" (including a rejected timestamp or
    rejected ``custom_metadata_json``, the same two rejections the live
    decoder applies) and "a copy of another record's metadata" (the row's
    own stamped ``thought_id`` does not match its real primary key) -- the
    replay gate only needs the matched set, not the distinction between
    the different ways a row can fail to decode.
    """
    namespace = metadata.get(_NAMESPACE_KEY)
    if not isinstance(namespace, dict):
        return None
    if namespace.get("thought_id") != thought_id:
        return None
    parts = _split_content(content, namespace.get("text_part_lengths"))
    if parts is None:
        return None
    role = namespace.get("role")
    if role is not None and not isinstance(role, str):
        return None
    kind = namespace.get("kind")
    if kind == _EVENT_KIND:
        return _decode_event_row(namespace, parts, role)
    if kind == _ENTRY_KIND:
        return _decode_entry_row(namespace, parts, role)
    return None
