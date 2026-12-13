"""Version 0.1.0's own store read contract for the LangGraph store adapter -- frozen.

This file is an archived reader, not a live one: it must not import
anything from ``engrava_integrations``. Importing today's mapping would
make this an alias for *today's* contract rather than 0.1.0's own, and
the replay gate would stop proving that this released version can still
read records a newer release wrote. Every value below is literal text or
logic, frozen at the point this version shipped; a later mapping
revision changes the live code and a new version's own frozen copy,
never this one.

Five things, each named once in the module docstring so the gate test
can refer to all of them by name: the **get lookup** (an id, by pure
function of namespace+key), the **candidate statement** for a namespace
prefix, the **listing statement** (every own-kind row, undecoded), the
**liveness and copy rules** (archived/expired exclusion; a copy's own
stamped identity never matches its real row id), and the **decoder**.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from typing import Any
from uuid import UUID, uuid5

_NAMESPACE_KEY = "engrava_integrations"
_KIND = "langgraph_store_item"
_IDENTITY_NAMESPACE = UUID("c50e5a30-8a8f-4d12-ac14-5388b7539933")
_MAX_NAMESPACE_LABELS = 32
_RESERVED_ROOT_LABEL = "langgraph"
#: The writer's exact timestamp shape: microseconds always present, a
#: literal ``+00:00`` offset -- never ``Z``, never omitted fractional
#: seconds.
_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}\+00:00$")


def _frozen_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _is_utf8_safe(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _strict_json_loads(text: str) -> object:
    """Parse JSON, refusing non-finite values by any route.

    Two distinct ways JSON text can carry a non-finite float, both
    refused here: the ``NaN``/``Infinity``/``-Infinity`` *tokens* (a
    documented ``json.loads`` extension, intercepted by
    ``parse_constant``), and a syntactically ordinary *number* whose
    magnitude overflows Python's float parser to ``inf`` (for example
    ``1e400`` -- valid JSON number syntax, which ``parse_constant``
    never sees, intercepted by ``parse_float``). This version's own
    writer (``allow_nan=False`` in :func:`_frozen_json`, plus its own
    finite-float check) never produces either shape, so a row carrying
    one is forged or corrupt, not merely old -- it must decode as
    undecodable, not as a value containing a non-finite number.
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


def thought_id(namespace: list[str], key: str) -> str:
    """This version's identity derivation: a pure function of (namespace, key)."""
    payload = _frozen_json(["item", list(namespace), key])
    return str(uuid5(_IDENTITY_NAMESPACE, payload))


def get_lookup_id(namespace: list[str], key: str) -> str:
    """The **get lookup**: the id a point ``get`` resolves to, as frozen data."""
    return thought_id(namespace, key)


def candidate_statement(prefix: list[str]) -> tuple[str, tuple[object, ...]]:
    """The **candidate statement**: the SQL this version issues for a namespace prefix."""
    label_clauses = "".join(
        f" AND json_extract(metadata_json, '$.{_NAMESPACE_KEY}.ns.l{i}') = ?"
        for i in range(len(prefix))
    )
    sql = (
        "SELECT thought_id, metadata_json, lifecycle_status, expires_at FROM thought "  # noqa: S608
        "WHERE json_valid(metadata_json) "
        f"AND json_extract(metadata_json, '$.{_NAMESPACE_KEY}.kind') = ? "
        f"AND json_extract(metadata_json, '$.{_NAMESPACE_KEY}.ns_depth') >= ?"
        f"{label_clauses}"
    )
    params: tuple[object, ...] = (_KIND, len(prefix), *prefix)
    return sql, params


def listing_statement() -> tuple[str, tuple[object, ...]]:
    """The **listing statement**: every own-kind row, undecoded (the decoder runs after)."""
    sql = (
        "SELECT thought_id, metadata_json, lifecycle_status, expires_at FROM thought "  # noqa: S608
        "WHERE json_valid(metadata_json) "
        f"AND json_extract(metadata_json, '$.{_NAMESPACE_KEY}.kind') = ?"
    )
    return sql, (_KIND,)


def recall_filter_predicates(prefix: list[str]) -> tuple[tuple[str, str, object], ...]:
    """The predicate set a recall-backed search issues for a prefix, as frozen data.

    ``(json path, op, value)`` triples, AND'd together -- the replay
    gate executes the live code's own equivalent as real SQL and
    compares its result against :func:`matches_recall_filter`'s own
    independent evaluation of these same triples; it also compares
    this shape against the live predicate builder's own output
    directly, as an additional check.
    """
    return (
        (f"$.{_NAMESPACE_KEY}.kind", "EQ", _KIND),
        (f"$.{_NAMESPACE_KEY}.indexed", "EQ", True),
        *((f"$.{_NAMESPACE_KEY}.ns.l{i}", "EQ", label) for i, label in enumerate(prefix)),
    )


def matches_recall_filter(metadata: dict[str, Any], prefix: list[str]) -> bool:
    """Whether raw ``metadata`` is recall-eligible for ``prefix``, evaluated directly.

    This version's own independent oracle for :func:`recall_filter_predicates`'s
    own ``(json path, op, value)`` triples -- walked here against
    already-fetched metadata instead of compiled to SQL, so the replay
    gate has a result to compare the live predicates' own *executed* SQL
    against. Deliberately does not require full decodability (unlike
    :func:`decode_record`): a real recall call filters on raw metadata,
    before any row is decoded, so a row recall would consider eligible
    but the decoder would reject is a real, independently reachable
    case this function must still say "eligible" for.
    """
    namespace_obj = metadata.get(_NAMESPACE_KEY)
    if not isinstance(namespace_obj, dict):
        return False
    if namespace_obj.get("kind") != _KIND:
        return False
    if namespace_obj.get("indexed") is not True:
        return False
    ns = namespace_obj.get("ns")
    if not isinstance(ns, dict):
        return False
    return all(ns.get(f"l{i}") == label for i, label in enumerate(prefix))


def _parse_timestamp_loose(text: object) -> dt.datetime | None:
    if not isinstance(text, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.UTC)
    return parsed


def _parse_timestamp_strict(text: str) -> dt.datetime | None:
    """Parse a timestamp written by this version's own writer, or ``None`` if malformed.

    The regex alone only checks the shape (microseconds present, a
    literal ``+00:00`` offset) -- not that the value is a real calendar
    date; ``datetime.fromisoformat`` rejects an impossible date (month
    99, day 99) that the regex alone would still accept.
    """
    if not _TIMESTAMP_RE.fullmatch(text):
        return None
    try:
        return dt.datetime.fromisoformat(text)
    except ValueError:
        return None


def is_live(*, lifecycle_status: object, expires_at: object, now: dt.datetime) -> bool:
    """The **liveness rule**: not archived, and not expired as of ``now``."""
    if lifecycle_status == "ARCHIVED":
        return False
    if expires_at is not None:
        parsed = _parse_timestamp_loose(expires_at)
        if parsed is None or parsed <= now:
            return False
    return True


def _is_writable_namespace(namespace: object) -> bool:
    if not isinstance(namespace, list) or not (1 <= len(namespace) <= _MAX_NAMESPACE_LABELS):
        return False
    if not all(isinstance(label, str) for label in namespace):
        return False
    return namespace[0] != _RESERVED_ROOT_LABEL


def decode_record(  # noqa: C901, PLR0911, PLR0912 -- kept flat; see the docstring below
    thought_id_value: str, metadata: dict[str, Any]
) -> dict[str, Any] | None:
    """The **decoder**: one row's metadata into this version's comparable field set, or ``None``.

    ``None`` covers every rejection rule at once (including **the copy
    rule**: a copy's own stamped identity, recomputed from its namespace
    and key, never matches the real row id it was copied onto) -- the
    replay gate only needs the matched set and the matched fields, not
    which rule rejected an unmatched row. Kept as one flat sequence of
    independent early returns, deliberately not split into several
    smaller functions the way the live decoder is -- a frozen reader is
    read once, at the version that shipped it, and never edited again;
    the live decoder's own split exists for a codebase under ongoing
    change, which this one-shot copy is not.
    """
    namespace_obj = metadata.get(_NAMESPACE_KEY)
    if not isinstance(namespace_obj, dict):
        return None
    if namespace_obj.get("kind") != _KIND:
        return None
    namespace_json = namespace_obj.get("namespace_json")
    if not isinstance(namespace_json, str):
        return None
    try:
        namespace = _strict_json_loads(namespace_json)
    except (ValueError, RecursionError):
        return None
    if not _is_writable_namespace(namespace):
        return None
    if not all(_is_utf8_safe(label) for label in namespace):
        return None
    key = namespace_obj.get("key")
    if not isinstance(key, str) or not _is_utf8_safe(key):
        return None
    # Identity recomputation encodes the decoded namespace/key through
    # uuid5, which raises on a lone surrogate -- the UTF-8 checks just
    # above must run first, or this call itself can raise instead of
    # this row simply failing to match.
    if thought_id(namespace, key) != thought_id_value:
        return None
    # The stored self-id, independently of the recomputed identity --
    # the frozen schema names both "kind and self-id"; the recomputed
    # check above is what catches a maintenance copy (whose own stamped
    # fields still belong to the row it was copied from), this is the
    # separate, independent one.
    if namespace_obj.get("thought_id") != thought_id_value:
        return None
    expected_ns = {f"l{i}": label for i, label in enumerate(namespace)}
    if namespace_obj.get("ns") != expected_ns or namespace_obj.get("ns_depth") != len(namespace):
        return None
    value_json = namespace_obj.get("value_json")
    if not isinstance(value_json, str):
        return None
    try:
        value = _strict_json_loads(value_json)
    except (ValueError, RecursionError):
        # RecursionError: the parser itself raising on deeply nested JSON.
        return None
    # A JSON object key is a string by the JSON grammar itself, so an
    # object here already has string keys at every depth.
    if not isinstance(value, dict):
        return None
    created_at = namespace_obj.get("created_at")
    updated_at = namespace_obj.get("updated_at")
    if not isinstance(created_at, str) or _parse_timestamp_strict(created_at) is None:
        return None
    if not isinstance(updated_at, str) or _parse_timestamp_strict(updated_at) is None:
        return None
    indexed = namespace_obj.get("indexed")
    if not isinstance(indexed, bool):
        return None
    return {
        "namespace": list(namespace),
        "key": key,
        "value": value,
        "created_at": created_at,
        "updated_at": updated_at,
        "indexed": indexed,
    }
