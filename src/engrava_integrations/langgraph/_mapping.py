"""Mapping v1: identity, codec, record shape and the decoder for store items.

One LangGraph store item (namespace, key, value) is one Engrava thought.
This module holds everything about *how* that is written and read back,
shared between the adapter's own read/write paths, its test suite and the
replay gate that proves an older and a newer release keep reading each
other's records.

Identity is a pure function of ``(namespace, key)`` -- unlike the other two
adapters in this package, nothing else varies it. That is what lets a get
turn into a point lookup and lets the decoder detect a copy (made by
Engrava's own maintenance machinery) without comparing a stored id field at
all: a copy's own row id can never equal the identity recomputed from its
stored namespace and key, because that identity already belongs to the row
it was copied from.

``mapping_version`` is a version stamp recorded for a future migration. It
is written on every record this module's callers create and **read
nowhere** -- not here, not at open, not in any predicate below.

Nothing here is public API: a mapping revision is a one-way door once
released, and this module is where it would change.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Final
from uuid import UUID, uuid5

from engrava_integrations._mapping import NAMESPACE_KEY

MAPPING_VERSION: Final[int] = 1
KIND: Final[str] = "langgraph_store_item"

#: Stamped on every record this adapter writes -- lets a user tell these
#: records apart from the rest of their store in their own tools.
SOURCE_LABEL: Final[str] = "langgraph-store"

#: Frozen forever: the namespace this adapter's identity derivation is
#: rooted at. Changing it would silently re-derive every id.
_IDENTITY_NAMESPACE: Final[UUID] = UUID("c50e5a30-8a8f-4d12-ac14-5388b7539933")

#: A namespace or key put through the store must stay inside this many
#: labels; a search prefix may use the empty namespace too (see
#: MIN_SEARCH_PREFIX_LABELS).
MAX_NAMESPACE_LABELS: Final[int] = 32
MIN_WRITABLE_NAMESPACE_LABELS: Final[int] = 1
MIN_SEARCH_PREFIX_LABELS: Final[int] = 0

#: LangGraph's own reserved root label (its convenience methods refuse it
#: before ``batch`` is ever reached; a direct ``batch`` call does not).
RESERVED_ROOT_LABEL: Final[str] = "langgraph"

_ESSENCE_MAX_LENGTH: Final[int] = 200

#: The stored ``content`` (and essence source) for an unindexed item.
#: Public within the package: the batch module stamps it directly on a
#: put whose index text comes out empty.
FALLBACK_CONTENT: Final[str] = "langgraph store item"
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+")

#: The writer's exact timestamp shape: microseconds always present (even
#: when zero), a literal ``+00:00`` offset -- never ``Z``, never omitted
#: fractional seconds. The decoder's own regex below must accept exactly
#: this shape and nothing looser.
_TIMESTAMP_RE: Final[re.Pattern[str]] = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$"
)


def format_timestamp(when: datetime) -> str:
    """Format ``when`` the one way every record's timestamps are written.

    ``isoformat(timespec="microseconds")``, never ``strftime("%Y...")``:
    ``strftime``'s own ``%Y`` is not guaranteed to zero-pad a year below
    1000 (glibc's own implementation does not on this platform), so a
    genuinely valid year-1 timestamp would round-trip as ``"1-01-01..."``
    -- one to three digits short of the decoder's frozen regex, making an
    otherwise-valid row undecodable. ``timespec="microseconds"`` gives
    the rest of the shape the decoder's regex requires: always six
    fractional digits and a literal ``+00:00`` offset, which plain
    ``isoformat()`` would drop when the microsecond component happens to
    be exactly zero.
    """
    as_utc = when.astimezone(UTC)
    return as_utc.isoformat(timespec="microseconds")


def parse_timestamp(text: str) -> datetime | None:
    """Parse a timestamp written by :func:`format_timestamp`, or ``None`` if malformed."""
    if not isinstance(text, str) or not _TIMESTAMP_RE.fullmatch(text):
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


# -- UTF-8 safety -------------------------------------------------------------


def is_utf8_safe(text: str) -> bool:
    """Return whether ``text`` encodes as UTF-8 (no lone surrogates)."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


# -- codec --------------------------------------------------------------------


def frozen_json(value: object) -> str:
    """Encode ``value`` the one way every identity and value encoding uses, frozen forever."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class ValueDomainError(ValueError):
    """Raised by :func:`normalize_value` when a value cannot be stored.

    Never raised directly to a caller of the store -- the adapter wraps it
    in its own typed validation error.
    """


#: A belt-and-suspenders recursion bound well inside the default stack
#: limit, so deep nesting raises predictably rather than racing the
#: interpreter's own stack check against whatever else is on it.
_MAX_NORMALIZE_DEPTH: Final[int] = 1000


def _normalize_scalar(
    node: bool | float | str | None,  # noqa: FBT001 -- a JSON scalar value, not a behaviour flag
) -> bool | int | float | str | None:
    if isinstance(node, str) and not is_utf8_safe(node):
        msg = "value contains a string that is not encodable as UTF-8"
        raise ValueDomainError(msg)
    if isinstance(node, float) and not math.isfinite(node):
        msg = "value contains a non-finite number"
        raise ValueDomainError(msg)
    return node


def _normalize_mapping(node: Mapping[object, object], *, depth: int) -> dict[str, object]:
    normalized: dict[str, object] = {}
    for key, item in node.items():
        if not isinstance(key, str):
            msg = f"value contains a non-string key: {key!r}"
            raise ValueDomainError(msg)
        if not is_utf8_safe(key):
            msg = "value contains a key that is not encodable as UTF-8"
            raise ValueDomainError(msg)
        normalized[key] = _normalize(item, depth=depth + 1)
    return normalized


def _normalize(node: object, *, depth: int) -> object:
    """Recursively normalize one node: ``Mapping`` -> ``dict``, ``tuple`` -> ``list``.

    Also validates, inline, every leaf and key against the admitted domain
    (``str`` keys, ``None``/``bool``/``int``/finite ``float``/``str``
    leaves, every string UTF-8 safe) -- so a value that fails is rejected
    at the point of failure rather than after a second walk.

    Raises:
        ValueDomainError: If a key or leaf is outside the admitted domain.
        RecursionError: If ``node`` nests deeper than Python's own call
            stack allows; the caller treats this as a domain failure too.

    """
    if depth > _MAX_NORMALIZE_DEPTH:
        msg = "value nests too deeply"
        raise ValueDomainError(msg)
    if node is None or isinstance(node, bool | int | float | str):
        return _normalize_scalar(node)
    if isinstance(node, Mapping):
        return _normalize_mapping(node, depth=depth)
    if isinstance(node, tuple | list):
        return [_normalize(item, depth=depth + 1) for item in node]
    msg = f"value contains an unsupported type: {type(node).__name__}"
    raise ValueDomainError(msg)


def normalize_value(value: Mapping[str, object]) -> dict[str, object]:
    """Normalize and validate a put's value against the storage domain (frozen).

    Every ``Mapping`` at any depth becomes a ``dict`` (keys in the
    mapping's own iteration order); every ``tuple`` becomes a ``list``;
    nothing else is converted. Every key must be ``str`` and every leaf
    one of ``None``/``bool``/``int``/finite ``float``/``str``, each string
    (keys included) encodable as UTF-8. The normalized result must then
    round-trip through :func:`frozen_json`: this additionally catches an
    integer beyond Python's own string-conversion limit and nesting that
    overflows the encoder's own recursion, neither of which the structural
    walk above can see on its own.

    Raises:
        ValueDomainError: If ``value`` is not a ``Mapping``, or fails any
            rule above, or its own top-level keys are not every one
            ``str``.

    """
    if not isinstance(value, Mapping):
        msg = f"a put value must be a mapping or None, got {type(value).__name__}"
        raise ValueDomainError(msg)
    try:
        normalized = _normalize(value, depth=0)
    except RecursionError as exc:
        msg = "value nests too deeply"
        raise ValueDomainError(msg) from exc
    assert isinstance(normalized, dict)  # noqa: S101 -- value is a Mapping, so _normalize returns dict
    try:
        encoded = frozen_json(normalized)
    except (TypeError, ValueError, RecursionError) as exc:
        msg = f"value could not be encoded: {exc}"
        raise ValueDomainError(msg) from exc
    # No defensive try/except here: frozen_json's own successful output,
    # re-parsed by the one JSON decoder that matches its own encoder,
    # cannot itself fail to parse, including well past the write side's
    # own 1000-deep bound. None is kept "just in case", per this
    # repository's own "no dead code" rule: a bare ValueError or
    # RecursionError from this call, if one were ever genuinely reached,
    # propagates as itself.
    decoded = json.loads(encoded)
    if decoded != normalized:
        msg = "value does not round-trip through its own codec"  # pragma: no cover
        raise ValueDomainError(msg)  # pragma: no cover
    return normalized


# -- namespace domains ---------------------------------------------------------


def is_writable_namespace(namespace: Sequence[str]) -> bool:
    """Return whether ``namespace`` may hold a value (the writable domain).

    1-32 labels, every label a ``str``, the first not ``"langgraph"``. UTF-8
    encodability of the labels is checked separately by the caller (the
    write path), since the decoder applies this same structural check to
    stored data where that would already be guaranteed.
    """
    if not (MIN_WRITABLE_NAMESPACE_LABELS <= len(namespace) <= MAX_NAMESPACE_LABELS):
        return False
    if not all(isinstance(label, str) for label in namespace):
        return False
    return namespace[0] != RESERVED_ROOT_LABEL


def is_search_prefix_domain(prefix: Sequence[str]) -> bool:
    """Return whether ``prefix`` is in the search-prefix domain (0-32 labels, UTF-8 safe)."""
    if not (MIN_SEARCH_PREFIX_LABELS <= len(prefix) <= MAX_NAMESPACE_LABELS):
        return False
    return all(isinstance(label, str) and is_utf8_safe(label) for label in prefix)


# -- identity -------------------------------------------------------------------


def thought_id(namespace: Sequence[str], key: str) -> str:
    """Derive the deterministic ``thought_id`` for one store item.

    A pure function of ``(namespace, key)`` alone -- the one-way door this
    mapping is built on (see the module docstring).
    """
    payload = frozen_json(["item", list(namespace), key])
    return str(uuid5(_IDENTITY_NAMESPACE, payload))


# -- essence --------------------------------------------------------------------


def derive_essence(index_text: str) -> str:
    """Derive the display text stamped on every store-item record.

    Every run of whitespace collapsed to one space, stripped, then cut to
    its first 200 characters; the empty-text fallback otherwise. No
    replacement-character pass is needed here (unlike the other two
    adapters): a value that reaches this point has already round-tripped
    through the UTF-8-safe codec above, so every string in it -- and
    therefore every string LangGraph's own ``get_text_at_path`` can
    extract from it -- is already UTF-8 safe.
    """
    text = _WHITESPACE_RE.sub(" ", index_text).strip()
    text = text[:_ESSENCE_MAX_LENGTH]
    return text or FALLBACK_CONTENT


# -- metadata object ------------------------------------------------------------


def build_metadata(
    *,
    namespace: Sequence[str],
    key: str,
    row_id: str,
    value_json: str,
    indexed: bool,
    created_at: str,
    updated_at: str,
) -> dict[str, object]:
    """Build the metadata object stamped on every store-item record."""
    ns = {f"l{i}": label for i, label in enumerate(namespace)}
    namespace_obj: dict[str, object] = {
        "mapping_version": MAPPING_VERSION,
        "kind": KIND,
        "thought_id": row_id,
        "namespace_json": frozen_json(list(namespace)),
        "ns": ns,
        "ns_depth": len(namespace),
        "key": key,
        "value_json": value_json,
        "indexed": indexed,
        "created_at": created_at,
        "updated_at": updated_at,
    }
    return {NAMESPACE_KEY: namespace_obj}


class DecodedRecord:
    """A store item's fields, decoded from one row's stamped metadata."""

    __slots__ = ("created_at", "indexed", "key", "namespace", "updated_at", "value")

    def __init__(
        self,
        *,
        namespace: tuple[str, ...],
        key: str,
        value: dict[str, object],
        created_at: datetime,
        updated_at: datetime,
        indexed: bool,
    ) -> None:
        self.namespace = namespace
        self.key = key
        self.value = value
        self.created_at = created_at
        self.updated_at = updated_at
        self.indexed = indexed


def _strict_json_loads(text: str) -> object:
    """Parse JSON, refusing non-finite values by any route.

    Two distinct ways JSON text can carry a non-finite float, both
    refused here: the ``NaN``/``Infinity``/``-Infinity`` *tokens*
    (a documented ``json.loads`` extension beyond the JSON grammar,
    intercepted by ``parse_constant``), and a syntactically ordinary
    *number* whose magnitude overflows Python's float parser to
    ``inf`` (for example ``1e400`` -- valid JSON number syntax,
    which ``parse_constant`` never sees since it only fires for the
    three literal tokens, intercepted by ``parse_float``). Neither
    :func:`frozen_json` (``allow_nan=False``) nor the write-side
    normalizer (finite-float check) ever produces either shape, so a
    row carrying one is forged or corrupt, not merely old.
    """

    def _reject_constant(token: str) -> float:
        msg = f"non-finite constant {token!r} is not an accepted JSON value"
        raise ValueError(msg)

    def _reject_non_finite_float(token: str) -> float:
        parsed = float(token)
        if not math.isfinite(parsed):
            msg = f"non-finite number {token!r} is not an accepted JSON value"
            raise ValueError(msg)
        return parsed

    return json.loads(text, parse_constant=_reject_constant, parse_float=_reject_non_finite_float)


def _ns_fields_agree(namespace_obj: dict[str, object], namespace: tuple[str, ...]) -> bool:
    expected_ns = {f"l{i}": label for i, label in enumerate(namespace)}
    depth_agrees = namespace_obj.get("ns_depth") == len(namespace)
    return namespace_obj.get("ns") == expected_ns and depth_agrees


def _decode_namespace(namespace_obj: dict[str, object]) -> tuple[str, ...] | None:
    namespace_json = namespace_obj.get("namespace_json")
    if not isinstance(namespace_json, str):
        return None
    try:
        decoded_namespace = _strict_json_loads(namespace_json)
    except (ValueError, RecursionError):
        return None
    if not isinstance(decoded_namespace, list) or not is_writable_namespace(decoded_namespace):
        return None
    return tuple(decoded_namespace)


def _decode_namespace_and_key(
    namespace_obj: dict[str, object], *, row_id: str
) -> tuple[tuple[str, ...], str] | None:
    """Decode the namespace/key pair and cross-check identity, self-id and ``ns``/``ns_depth``.

    UTF-8 safety is checked here, before :func:`thought_id` is ever
    called on a decoded namespace/key: that function encodes its payload
    through ``uuid5``, which raises ``UnicodeEncodeError`` on a lone
    surrogate rather than returning a value -- a row carrying one must
    decode as undecodable, not raise.
    """
    namespace = _decode_namespace(namespace_obj)
    if namespace is None or not all(is_utf8_safe(label) for label in namespace):
        return None
    key = namespace_obj.get("key")
    if not isinstance(key, str) or not is_utf8_safe(key):
        return None
    if thought_id(namespace, key) != row_id:
        return None
    # The stored self-id, independently of the recomputed identity --
    # the adapter's documented liveness rule requires both "kind and
    # self-id": a row whose recomputed identity happens to agree with
    # its own row id, but whose own
    # stamped "thought_id" field does not, is not live. The recomputed-
    # identity check above is what catches a maintenance copy (whose own
    # stamped fields still belong to the row it was copied from, so
    # recomputing from them lands back on the *original's* id, not the
    # copy's); this check is the separate, independent one the frozen
    # schema itself names -- the stamped self-id must agree with the row
    # it is actually found on.
    if namespace_obj.get("thought_id") != row_id:
        return None
    if not _ns_fields_agree(namespace_obj, namespace):
        return None
    return namespace, key


def _decode_value(namespace_obj: dict[str, object]) -> dict[str, object] | None:
    """Decode ``value_json`` to a JSON object, or ``None`` if it is not one.

    The frozen rule "a JSON object whose keys are strings at every depth"
    needs no walk of its own: a JSON object key is a string by the JSON
    grammar itself, so every dict ``json.loads`` builds has ``str`` keys
    at every depth, and the object check below is the whole rule.
    """
    value_json = namespace_obj.get("value_json")
    if not isinstance(value_json, str):
        return None
    try:
        decoded_value = _strict_json_loads(value_json)
    except (ValueError, RecursionError):
        # RecursionError: json.loads's own parser raising while parsing
        # deeply nested JSON -- a row this deep is undecodable, not fatal.
        return None
    if not isinstance(decoded_value, dict):
        return None
    return decoded_value


def _decode_timestamps(namespace_obj: dict[str, object]) -> tuple[datetime, datetime] | None:
    created_at = parse_timestamp(namespace_obj.get("created_at"))  # type: ignore[arg-type]
    updated_at = parse_timestamp(namespace_obj.get("updated_at"))  # type: ignore[arg-type]
    if created_at is None or updated_at is None:
        return None
    return created_at, updated_at


def _decode_value_and_meta(
    namespace_obj: dict[str, object],
) -> tuple[dict[str, object], datetime, datetime, bool] | None:
    decoded_value = _decode_value(namespace_obj)
    if decoded_value is None:
        return None
    timestamps = _decode_timestamps(namespace_obj)
    if timestamps is None:
        return None
    indexed = namespace_obj.get("indexed")
    if not isinstance(indexed, bool):
        return None
    created_at, updated_at = timestamps
    return decoded_value, created_at, updated_at, indexed


def decode_record(*, row_id: str, namespace_obj: object) -> DecodedRecord | None:
    """Decode one row's own ``engrava_integrations`` namespace object (the frozen schema).

    Returns ``None`` -- never raises -- for any row that fails a rule:
    see the module-level design note on what each rule guards against.
    ``row_id`` is the row's real primary key, read independently of
    anything inside ``namespace_obj``.
    """
    if not isinstance(namespace_obj, dict):
        return None
    identity = _decode_namespace_and_key(namespace_obj, row_id=row_id)
    if identity is None:
        return None
    rest = _decode_value_and_meta(namespace_obj)
    if rest is None:
        return None
    namespace, key = identity
    value, created_at, updated_at, indexed = rest
    return DecodedRecord(
        namespace=namespace,
        key=key,
        value=value,
        created_at=created_at,
        updated_at=updated_at,
        indexed=indexed,
    )


def row_is_own_kind(namespace_obj: object) -> bool:
    """Return whether a row's own metadata namespace declares this adapter's kind.

    Checked before :func:`decode_record` so a row of another kind (or
    another adapter's records) is never considered, let alone decoded.
    """
    return isinstance(namespace_obj, dict) and namespace_obj.get("kind") == KIND
