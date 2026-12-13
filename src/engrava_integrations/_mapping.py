"""Mapping v1: the per-record stamp, the namespace, and the session-item predicate.

One OpenAI Agents SDK ``Session`` item is one Engrava thought. This module
holds everything about *how* that is written and matched, shared between the
adapter's own read/write paths, its test suite and the replay gate that
proves an older and a newer release keep reading each other's records.
Nothing here is public API: a mapping revision is a one-way door once
released, and this module is where it would change.

``mapping`` is a version stamp recorded for a future migration. It is
written on every record this package creates and **read nowhere**: not
here, not at open, not in any predicate below.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Final

MAPPING_VERSION: Final[int] = 1
NAMESPACE_KEY: Final[str] = "engrava_integrations"
SESSION_ITEM_KIND: Final[str] = "openai_agents_session_item"

#: The ``source`` value stamped on every session-item record -- lets a user
#: tell these records apart from the rest of their store in their own tools.
SOURCE_LABEL: Final[str] = "openai-agents-session"

_ESSENCE_MAX_LENGTH: Final[int] = 200
_ESSENCE_FALLBACK: Final[str] = "session item"
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_REPLACEMENT_CHAR: Final[str] = "�"

#: The WHERE predicate for the logical request "items of session S". Matches
#: a row whose metadata carries this package's namespace under *this row's
#: own* ``thought_id`` -- which is what excludes a derived child that merely
#: copied its source's metadata verbatim under its own, different id (a
#: copy, not a forgery, of that metadata -- see the README). Two bound
#: parameters, in order: the session-item kind, then the session id.
SESSION_ITEMS_WHERE_SQL: Final[str] = (
    "json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
    "AND json_extract(metadata_json, '$.engrava_integrations.session_id') = ? "
    "AND json_extract(metadata_json, '$.engrava_integrations.thought_id') = thought_id"
)

#: Bare column read for a record's own stamped ``order`` key, used to build
#: ``ORDER BY`` clauses and the first-write seed read. Never bound as a
#: parameter -- it is SQL text, not a value.
ORDER_JSON_EXPR: Final[str] = "json_extract(metadata_json, '$.engrava_integrations.order')"


def session_items_where_params(session_id: str) -> tuple[str, str]:
    """Bound parameters for :data:`SESSION_ITEMS_WHERE_SQL`, for one session."""
    return (SESSION_ITEM_KIND, session_id)


#: The WHERE predicate for "every session item in this file, any session" --
#: :data:`SESSION_ITEMS_WHERE_SQL` without the session-id clause. Used only
#: for the store-wide ordering seed read done once at open (see the
#: README's ordering guarantee); every ordinary read still narrows by
#: session id with the predicate above. One bound parameter: the
#: session-item kind.
ALL_SESSION_ITEMS_WHERE_SQL: Final[str] = (
    "json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
    "AND json_extract(metadata_json, '$.engrava_integrations.thought_id') = thought_id"
)


def all_session_items_where_params() -> tuple[str]:
    """Bound parameters for :data:`ALL_SESSION_ITEMS_WHERE_SQL`."""
    return (SESSION_ITEM_KIND,)


def session_item_metadata(*, session_id: str, thought_id: str, order: int) -> dict[str, object]:
    """Build the metadata object stamped on every session-item record.

    Args:
        session_id: The ``Session.session_id`` this item belongs to, verbatim.
        thought_id: This record's own ``thought_id`` (repeated inside the
            metadata so the predicate can exclude a copy under a different
            row).
        order: This record's ordering key (see the README's ordering guarantee).

    Returns:
        The metadata object to store verbatim on the ``ThoughtRecord``.

    """
    return {
        NAMESPACE_KEY: {
            "mapping": MAPPING_VERSION,
            "kind": SESSION_ITEM_KIND,
            "session_id": session_id,
            "thought_id": thought_id,
            "order": order,
        }
    }


def encode_content(item: object) -> str:
    """Encode a session item the way every version of this mapping must.

    ``json.dumps(item, ensure_ascii=False)``, so ordinary non-ASCII text
    stays literal. When that text cannot itself be encoded as UTF-8 (a lone
    surrogate in some string), the same item is re-encoded with
    ``ensure_ascii=True`` instead -- still valid JSON, still
    ``json.loads(content) == item``.

    Raises:
        TypeError: If ``item`` is not JSON-serializable at all -- the same
            error the SDK's own ``SQLiteSession`` raises, before anything in
            the batch is written.

    """
    text = json.dumps(item, ensure_ascii=False)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(item, ensure_ascii=True)
    return text


def _is_utf8_safe(character: str) -> bool:
    try:
        character.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _essence_source_text(item: object) -> str:
    """Pick the display text ``essence`` is derived from, before cleanup."""
    if not isinstance(item, Mapping):
        return _ESSENCE_FALLBACK
    role = item.get("role")
    content = item.get("content")
    if isinstance(role, str) and isinstance(content, str):
        return f"{role}: {content}"
    if isinstance(content, list):
        text_parts = [
            part["text"]
            for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text"), str) and part["text"]
        ]
        if text_parts:
            return " ".join(text_parts)
    item_type = item.get("type")
    if isinstance(item_type, str) and item_type:
        return item_type
    return _ESSENCE_FALLBACK


def derive_essence(item: object) -> str:
    """Derive the display text stamped on every session-item record.

    In this exact order, because only this order gives the same result for
    every input regardless of size: whitespace is collapsed over the whole
    source text (one compiled-regex pass, so this costs little even for a
    huge item); the result is stripped and truncated to 200 characters;
    *then* every character that cannot be encoded as UTF-8 is replaced with
    U+FFFD. Replacement is one-for-one, so it commutes with truncation --
    doing it last bounds that per-character check to at most 200 characters
    without changing the output. Collapsing before truncating, not after, is
    required: a long run of whitespace must collapse to one space and still
    leave room for real text after it (truncating a long run of raw
    whitespace first could discard the real text that follows it entirely).
    The result is never empty.
    """
    text = _essence_source_text(item)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = text[:_ESSENCE_MAX_LENGTH]
    text = "".join(ch if _is_utf8_safe(ch) else _REPLACEMENT_CHAR for ch in text)
    return text or _ESSENCE_FALLBACK
