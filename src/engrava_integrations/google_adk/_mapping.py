"""Mapping v1: identity, projection, essence and the scope filter for ADK memories.

One Google ADK memory event or entry becomes one Engrava thought. This
module holds everything about *how* that is written, matched and decoded,
shared between the adapter's own read/write paths, its test suite and the
replay gate that proves an older and a newer release keep reading each
other's records.

A memory keeps only the **text** of what it came from -- its non-thought
text parts, verbatim -- plus its role, author and time. This is a
deliberate difference from ADK's own ``SqliteMemoryService``, which stores
the whole ``genai.types.Content``: Engrava's per-record metadata is capped
at 64 KiB and rejects lists, and text is what Engrava indexes. The README
explains the consequence for ``preload_memory``.

``mapping`` is a version stamp recorded for a future migration. It is
written on every record this module's callers create and **read
nowhere** -- not here, not at open, not in any predicate below.

Nothing here is public API: a mapping revision is a one-way door once
released, and this module is where it would change.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final
from uuid import UUID, uuid5

from engrava import FieldOp, FieldPredicate, MetadataFilter

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.google_adk._errors import InvalidMemoryEntryError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from google.genai import types

#: Per-kind mapping stamp, written on every record and read nowhere.
#: Independent of the OpenAI adapter's own stamp -- each kind's mapping
#: version is its own one-way door once released.
MAPPING_VERSION: Final[int] = 1

EVENT_KIND: Final[str] = "google_adk_memory_event"
ENTRY_KIND: Final[str] = "google_adk_memory_entry"

#: Stamped on every record this adapter writes -- lets a user tell these
#: records apart from the rest of their store in their own tools.
SOURCE_LABEL: Final[str] = "google-adk-memory"

#: The namespace this adapter's identity derivation is rooted at. Frozen;
#: never changes once released (changing it would silently re-derive every
#: id).
_IDENTITY_NAMESPACE: Final[UUID] = UUID("09c1ac8b-34e9-485a-b0ce-bb7abd74cbbd")

#: ADK's own placeholder for "no session", reused verbatim in the metadata
#: a search returns -- matches what ``SqliteMemoryService`` returns.
UNKNOWN_SESSION_ID: Final[str] = "__unknown_session_id__"

_ESSENCE_MAX_LENGTH: Final[int] = 200
_ESSENCE_FALLBACK: Final[str] = "memory"
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")
_REPLACEMENT_CHAR: Final[str] = "�"

#: Six characters the search-query neutraliser removes (frozen): a double
#: quote (phrases), an asterisk (prefixes), a caret, a colon (column
#: filters) and the two parentheses (grouping). See
#: :func:`neutralize_query`.
_NEUTRALIZED_CHARACTERS: Final[str] = '"*^:()'

#: Engrava's own hard rejection threshold for serialized metadata (64 KiB),
#: duplicated here so the adapter can check -- and raise its own typed
#: error for the whole call -- before any write is attempted, rather than
#: let the failure surface lazily from inside the write transaction.
METADATA_MAX_BYTES: Final[int] = 64 * 1024


# -- UTF-8 and scalar validation -------------------------------------------


def is_utf8_safe(text: str) -> bool:
    """Return whether ``text`` encodes as UTF-8 (no lone surrogates)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def require_utf8(text: str, *, what: str, error: type[ValueError]) -> None:
    """Raise ``error`` naming ``what`` if ``text`` cannot be encoded as UTF-8."""
    if not is_utf8_safe(text):
        msg = f"{what} must be encodable as UTF-8"
        raise error(msg)


def require_non_empty_utf8(text: str, *, what: str, error: type[ValueError]) -> None:
    """Raise ``error`` naming ``what`` if ``text`` is empty or not UTF-8 safe."""
    if not text:
        msg = f"{what} must not be empty"
        raise error(msg)
    require_utf8(text, what=what, error=error)


def require_finite_timestamp(value: float, *, what: str, error: type[ValueError]) -> float:
    """Raise ``error`` if ``value`` is not finite or not accepted by ``datetime.fromtimestamp``."""
    if not math.isfinite(value):
        msg = f"{what} must be a finite number"
        raise error(msg)
    try:
        # No tz argument: this mirrors the naive-local-time read the
        # search path's own decoder uses (matching SqliteMemoryService's
        # own timestamp formatting), so a timestamp accepted here is
        # accepted there too.
        dt.datetime.fromtimestamp(value)  # noqa: DTZ006
    except (OverflowError, OSError, ValueError) as exc:
        msg = f"{what} is out of range for datetime.fromtimestamp"
        raise error(msg) from exc
    return value


# -- projection and eligibility --------------------------------------------


def eligible_text_parts(content: types.Content | None) -> list[str]:
    """Return the non-thought, non-empty-text parts of ``content``, verbatim, in order.

    A part counts when its ``text`` is a non-empty string and its
    ``thought`` flag is not ``True`` (``None``/``False``/absent all count
    as "not true"). Whitespace-only text still counts here -- eligibility
    (at least one part non-empty *after* ``strip()``) is a separate check,
    :func:`has_eligible_text`.
    """
    if content is None or not content.parts:
        return []
    parts: list[str] = []
    for part in content.parts:
        text = part.text
        if isinstance(text, str) and text and getattr(part, "thought", None) is not True:
            parts.append(text)
    return parts


def has_eligible_text(text_parts: Sequence[str]) -> bool:
    """Return whether at least one projected text part is non-empty after ``strip()``."""
    return any(part.strip() for part in text_parts)


def role_of(content: types.Content | None) -> str | None:
    """Return ``content.role``, or ``None`` when there is no content."""
    return content.role if content is not None else None


# -- essence ----------------------------------------------------------------


def derive_essence(content: str) -> str:
    """Derive the display text stamped on every memory record.

    Whitespace runs are collapsed to one space over the whole source text,
    then the result is stripped and truncated to 200 characters, then every
    character that cannot be encoded as UTF-8 is replaced with U+FFFD --
    the same order the OpenAI Agents SDK session adapter's own essence
    helper uses, and for the same reason: replacement is one-for-one, so
    it commutes with truncation, while collapsing must happen *before*
    truncation so a long run of raw whitespace cannot consume the whole
    budget. The result is never empty.
    """
    text = _WHITESPACE_RE.sub(" ", content).strip()
    text = text[:_ESSENCE_MAX_LENGTH]
    text = "".join(ch if is_utf8_safe(ch) else _REPLACEMENT_CHAR for ch in text)
    return text or _ESSENCE_FALLBACK


# -- content encoding / decoding --------------------------------------------


def join_text_parts(text_parts: Sequence[str]) -> str:
    """Join text parts the way every record's ``content`` column is built."""
    return "\n".join(text_parts)


def text_part_lengths_json(text_parts: Sequence[str]) -> str:
    r"""Encode the character lengths of ``text_parts``, in order, as a JSON string.

    A JSON **string**, not a list: Engrava's metadata rejects lists at
    every depth. Paired with the ``"\n"`` separators used by
    :func:`join_text_parts`, this is what lets :func:`split_content` take
    the joined ``content`` back apart into its exact original parts, even
    when a part's own text contains a literal newline.
    """
    return json.dumps([len(part) for part in text_parts], separators=(",", ":"))


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _decode_lengths(lengths_json: object) -> list[int] | None:
    """Decode and validate the lengths JSON string; ``None`` if malformed.

    ``json.loads`` itself can raise a plain ``ValueError`` for input its
    scanner accepts syntactically but whose parsed value overflows a
    limit of its own -- for example a digit run beyond Python's
    integer-to-string conversion limit -- not only ``JSONDecodeError``
    (itself a ``ValueError`` subclass) for malformed syntax. A deeply
    nested stored array or object instead exhausts the decoder's own
    recursive descent and raises ``RecursionError``. All three count as
    undecodable here, never as a reason to abort the whole search.
    """
    if not isinstance(lengths_json, str):
        return None
    try:
        lengths = json.loads(lengths_json)
    except (ValueError, RecursionError):
        return None
    if not isinstance(lengths, list) or not lengths or not all(map(_is_non_negative_int, lengths)):
        return None
    return lengths


def _assemble_parts(content: str, lengths: list[int]) -> list[str] | None:
    r"""Slice ``content`` into ``lengths``-sized parts separated by a single ``"\n"`` each.

    ``None`` if the lengths (plus their separators) do not exactly account
    for ``content``.
    """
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


def split_content(content: str, lengths_json: object) -> list[str] | None:
    r"""Split ``content`` back into its original parts using encoded lengths.

    Returns ``None`` -- rather than raising -- when ``lengths_json`` is not
    a well-formed JSON array of non-negative integers, or the lengths do
    not exactly account for ``content`` (including its ``"\n"``
    separators): both mean the row is undecodable, and the caller skips it
    with a warning rather than raising.
    """
    lengths = _decode_lengths(lengths_json)
    if lengths is None:
        return None
    return _assemble_parts(content, lengths)


# -- identity ----------------------------------------------------------------


def _frozen_json(value: object) -> str:
    """Encode ``value`` the one way every identity derivation uses, frozen forever."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _short_hash(value: object) -> str:
    return hashlib.sha256(_frozen_json(value).encode("utf-8")).hexdigest()[:32]


def fallback_event_id(
    *, author: str | None, timestamp: float, role: str | None, text_parts: Sequence[str]
) -> str:
    """Derive an event id for an event with no explicit ``event.id``.

    The first 32 hex digits of the sha256 of the frozen JSON of
    ``[author, timestamp, role, text_parts]``. Deliberately not a
    colon-joined string (``SqliteMemoryService``'s own scheme), which
    collides: ``"a:b"+"c"`` and ``"a"+"b:c"`` would hash the same.
    """
    return _short_hash([author, timestamp, role, list(text_parts)])


def fallback_entry_key(
    *,
    author: str | None,
    timestamp: str | None,
    role: str | None,
    text_parts: Sequence[str],
    custom_metadata_json: str | None,
) -> str:
    """Derive an entry key for a ``MemoryEntry`` with no non-empty ``id``.

    Same scheme as :func:`fallback_event_id`, over
    ``[author, timestamp, role, text_parts, custom_metadata_json]``.
    """
    return _short_hash([author, timestamp, role, list(text_parts), custom_metadata_json])


def event_thought_id(*, app_name: str, user_id: str, session_id: str | None, event_id: str) -> str:
    """Derive the deterministic ``thought_id`` for one memory event record.

    ``session_key`` is the given ``session_id`` when it is a non-empty
    string, and JSON ``null`` when it is ``None`` or ``""`` -- both mean
    "no session", as ADK's own services treat them, and must collide to
    the same identity.
    """
    session_key = session_id or None
    key = ["event", app_name, user_id, session_key, event_id]
    return str(uuid5(_IDENTITY_NAMESPACE, _frozen_json(key)))


def entry_thought_id(*, app_name: str, user_id: str, entry_key: str) -> str:
    """Derive the deterministic ``thought_id`` for one memory entry record."""
    key = ["entry", app_name, user_id, entry_key]
    return str(uuid5(_IDENTITY_NAMESPACE, _frozen_json(key)))


# -- metadata objects --------------------------------------------------------


def _base_namespace(
    *, kind: str, app_name: str, user_id: str, text_parts: Sequence[str], thought_id: str
) -> dict[str, object]:
    """Build the fields every memory record's namespace carries, event or entry alike.

    The one place the per-kind mapping stamp literal is written; both
    :func:`event_metadata` and :func:`entry_metadata` build on this.
    """
    return {
        "mapping": MAPPING_VERSION,
        "kind": kind,
        "app_name": app_name,
        "user_id": user_id,
        "text_part_lengths": text_part_lengths_json(text_parts),
        "thought_id": thought_id,
    }


def event_metadata(
    *,
    app_name: str,
    user_id: str,
    session_id: str | None,
    event_id: str,
    role: str | None,
    author: str | None,
    timestamp: float,
    text_parts: Sequence[str],
    thought_id: str,
) -> dict[str, object]:
    """Build the metadata object stamped on one memory **event** record."""
    namespace = _base_namespace(
        kind=EVENT_KIND,
        app_name=app_name,
        user_id=user_id,
        text_parts=text_parts,
        thought_id=thought_id,
    )
    namespace["event_id"] = event_id
    namespace["timestamp"] = timestamp
    if session_id:
        namespace["session_id"] = session_id
    if role is not None:
        namespace["role"] = role
    if author is not None and author != "":
        namespace["author"] = author
    return {NAMESPACE_KEY: namespace}


def entry_metadata(
    *,
    app_name: str,
    user_id: str,
    entry_key: str,
    role: str | None,
    author: str | None,
    timestamp: str | None,
    text_parts: Sequence[str],
    custom_metadata_json: str | None,
    thought_id: str,
) -> dict[str, object]:
    """Build the metadata object stamped on one memory **entry** record."""
    namespace = _base_namespace(
        kind=ENTRY_KIND,
        app_name=app_name,
        user_id=user_id,
        text_parts=text_parts,
        thought_id=thought_id,
    )
    namespace["entry_key"] = entry_key
    if role is not None:
        namespace["role"] = role
    if author is not None:
        namespace["author"] = author
    if timestamp is not None:
        namespace["timestamp"] = timestamp
    if custom_metadata_json is not None:
        namespace["custom_metadata_json"] = custom_metadata_json
    return {NAMESPACE_KEY: namespace}


def ensure_metadata_fits(metadata: Mapping[str, object], *, error: type[ValueError]) -> None:
    """Raise ``error`` if ``metadata`` would not fit Engrava's 64 KiB cap.

    Checked by the adapter itself, before any write is attempted, so a
    record that would be rejected lazily inside the core's own write
    transaction instead fails the whole call up front with a typed error
    and nothing written.
    """
    serialized = json.dumps(metadata, ensure_ascii=False)
    size = len(serialized.encode("utf-8"))
    if size > METADATA_MAX_BYTES:
        msg = f"serialized metadata size {size} bytes exceeds the maximum {METADATA_MAX_BYTES}"
        raise error(msg)


# -- custom_metadata: the strict JSON domain and its codec -------------------


def _validate_custom_metadata_float(value: float, *, path: str) -> None:
    if not math.isfinite(value):
        msg = f"custom_metadata value at {path} must be a finite number, got {value!r}"
        raise InvalidMemoryEntryError(msg)


@dataclass(frozen=True)
class _PendingValue:
    """A value still to validate, at the path it would be reported under."""

    value: object
    path: str


@dataclass(frozen=True)
class _PendingKey:
    """A dict key still to validate, paired with the value it would unlock next.

    Kept separate from :class:`_PendingValue` so the key's own type/UTF-8
    check runs at exactly the point the original recursive walk ran it --
    immediately before descending into that key's value, not batched
    with its siblings.
    """

    key: object
    nested: object
    container_path: str


#: Either kind of pending work, or a container's own ``id()``, pushed right
#: before its children and popped once every one of them has been pushed --
#: see :func:`validate_custom_metadata_domain`.
_PendingWork = _PendingValue | _PendingKey | int


def _enter_container(container: object, path: str, *, open_containers: set[int]) -> int:
    """Raise on a cycle, else mark ``container`` open and return its id.

    The caller still owes the matching ``stack.append(container_id)``
    *after* pushing every one of the container's own children, so the
    id only leaves ``open_containers`` once its whole subtree is done.
    """
    container_id = id(container)
    if container_id in open_containers:
        msg = f"custom_metadata value at {path} contains a cycle"
        raise InvalidMemoryEntryError(msg)
    open_containers.add(container_id)
    return container_id


def _handle_pending_key(task: _PendingKey, *, stack: list[_PendingWork]) -> None:
    """Validate one dict key, then queue its value at the point the key itself unlocks."""
    key, nested, container_path = task.key, task.nested, task.container_path
    if not isinstance(key, str):
        msg = f"custom_metadata key at {container_path} must be str, got {type(key).__name__}"
        raise InvalidMemoryEntryError(msg)
    require_utf8(
        key, what=f"custom_metadata key at {container_path}", error=InvalidMemoryEntryError
    )
    stack.append(_PendingValue(nested, f"{container_path}.{key}"))


def _handle_pending_value(
    task: _PendingValue, *, open_containers: set[int], stack: list[_PendingWork]
) -> None:
    """Validate one scalar, or queue one container's children, depth-first."""
    current, current_path = task.value, task.path
    if current is None or isinstance(current, bool):
        return
    if isinstance(current, str):
        require_utf8(
            current, what=f"custom_metadata value at {current_path}", error=InvalidMemoryEntryError
        )
        return
    if isinstance(current, int):
        return
    if isinstance(current, float):
        _validate_custom_metadata_float(current, path=current_path)
        return
    if isinstance(current, list):
        stack.append(_enter_container(current, current_path, open_containers=open_containers))
        for index, item in reversed(list(enumerate(current))):
            stack.append(_PendingValue(item, f"{current_path}[{index}]"))
        return
    if isinstance(current, dict):
        stack.append(_enter_container(current, current_path, open_containers=open_containers))
        for key, nested in reversed(list(current.items())):
            stack.append(_PendingKey(key, nested, current_path))
        return
    msg = (
        f"custom_metadata value at {current_path} has type {type(current).__name__}, not allowed; "
        "allowed: str, bool, None, int, float, list, dict"
    )
    raise InvalidMemoryEntryError(msg)


def validate_custom_metadata_domain(value: object, *, path: str = "$") -> None:
    """Validate ``value`` against the admitted custom-metadata domain.

    Every dict key must be ``str``; every value must be ``str``, ``bool``,
    ``None``, ``int``, a finite ``float``, a ``list`` of admitted values or
    a ``dict`` of admitted values; every string (keys included) must
    encode as UTF-8. Tuples, sets, non-string keys, NaN/infinity and lone
    surrogates raise :class:`InvalidMemoryEntryError`, naming ``path``.

    Walked with an explicit stack, not Python's own call stack, in the
    same left-to-right, depth-first order the original recursive walk
    used -- so a deep but valid, acyclic structure (hundreds of nested
    containers) is admitted exactly when the storage codec would also
    admit it, instead of overflowing the interpreter's recursion limit.
    A dict or list that contains itself, directly or through any chain
    of other containers, is detected the same way and raises the same
    typed error instead of recursing forever.
    """
    stack: list[_PendingWork] = [_PendingValue(value, path)]
    open_containers: set[int] = set()
    while stack:
        task = stack.pop()
        if isinstance(task, int):
            open_containers.discard(task)
        elif isinstance(task, _PendingKey):
            _handle_pending_key(task, stack=stack)
        else:
            _handle_pending_value(task, open_containers=open_containers, stack=stack)


def encode_custom_metadata(custom_metadata: Mapping[str, object]) -> str | None:
    """Encode ``custom_metadata`` as the stored JSON string, or ``None`` when empty.

    Validates the strict JSON domain first (:func:`validate_custom_metadata_domain`),
    then attempts the exact storage codec -- ``json.dumps`` with
    ``sort_keys=True`` and ``allow_nan=False`` -- which can still fail a
    value the type-domain check admitted (for example an integer beyond
    Python's integer-to-string conversion limit, or a structure deep
    enough to overflow the codec's own recursion even though the
    iterative domain check admitted it). Any such codec failure raises
    :class:`InvalidMemoryEntryError` too.
    """
    if not custom_metadata:
        return None
    validate_custom_metadata_domain(dict(custom_metadata))
    try:
        return json.dumps(
            custom_metadata,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
            allow_nan=False,
        )
    except (ValueError, TypeError, RecursionError) as exc:
        msg = f"custom_metadata could not be encoded: {exc}"
        raise InvalidMemoryEntryError(msg) from exc


def decode_custom_metadata(encoded: object) -> dict[str, object] | None:
    """Decode a stored ``custom_metadata_json`` value, or ``None`` if malformed.

    ``None`` signals an undecodable row to the caller -- never raises.
    Catches the same codec failures :func:`_decode_lengths` does: a
    syntactically malformed ``JSONDecodeError``, a plain ``ValueError``
    from a value that overflows one of the scanner's own limits (for
    example an over-long digit run), and a ``RecursionError`` from a
    deeply nested stored array or object -- all equally undecodable.
    """
    if not isinstance(encoded, str):
        return None
    try:
        decoded = json.loads(encoded)
    except (ValueError, RecursionError):
        return None
    if not isinstance(decoded, dict):
        return None
    return decoded


# -- scope -------------------------------------------------------------------


def scope_filter(*, app_name: str, user_id: str) -> MetadataFilter:
    """Build the ``MetadataFilter`` for "memories of this app and user".

    ``kind`` is restricted to this module's two kinds; ``session_id``
    partitions identity but never search -- like ADK's own services, a
    search sees every session of the user.
    """
    return MetadataFilter(
        [
            FieldPredicate(f"$.{NAMESPACE_KEY}.kind", FieldOp.IN, (EVENT_KIND, ENTRY_KIND)),
            FieldPredicate(f"$.{NAMESPACE_KEY}.app_name", FieldOp.EQ, app_name),
            FieldPredicate(f"$.{NAMESPACE_KEY}.user_id", FieldOp.EQ, user_id),
        ]
    )


# -- query neutralisation -----------------------------------------------------


def neutralize_query(query: str) -> str:
    """Apply the frozen query neutraliser.

    Lower-cases the query, then replaces every character in
    :data:`_NEUTRALIZED_CHARACTERS` with a space. Lower-casing removes the
    operator meaning of ``AND``/``OR``/``NOT`` (the words stay, as literal
    search terms); dropping the six characters removes phrases, prefixes,
    column filters and grouping. The result is Engrava's bare-text OR
    matching for every query.
    """
    lowered = query.lower()
    return lowered.translate({ord(ch): " " for ch in _NEUTRALIZED_CHARACTERS})
