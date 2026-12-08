"""One batch, one transaction: validation, then reads, then writes.

Plain async functions over an already-open ``SqliteEngravaCore`` -- no
state of their own. Called by
:class:`~engrava_integrations.langgraph._store.EngravaStore` through the
shared bridge, the whole batch as one coroutine on the bridge loop.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from engrava import (
    FieldOp,
    FieldPredicate,
    LifecycleStatus,
    MetadataFilter,
    MindQLCommand,
    MindQLQuery,
    Priority,
    ThoughtRecord,
    ThoughtType,
)
from langgraph.store.base import GetOp, Item, ListNamespacesOp, PutOp, SearchItem, SearchOp
from langgraph.store.base.embed import get_text_at_path

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.langgraph import _filters, _mapping
from engrava_integrations.langgraph._errors import (
    InvalidStoreOperationError,
    StoreWriteVetoedError,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from engrava import SqliteEngravaCore
    from langgraph.store.base import MatchCondition, Op, Result

logger = logging.getLogger(__name__)

#: SQLite's own per-statement bound-parameter ceiling, chunked under
#: conservatively (900, not 999) the same way the other adapters do.
_ID_CHUNK_SIZE = 900

#: Recall's own ranking window never exceeds this many ids. Capped at one
#: arm's own default pool (50), not the two arms' union (100): each arm's own
#: pool is raised to at least top_k, so a window above 50 would let each arm
#: return up to that many candidates, breaking the at-most-100-candidate
#: bound the graph-expansion variable budget relies on.
_MAX_RANKING_WINDOW = 50


# -- validated plan -------------------------------------------------------------


@dataclass(frozen=True)
class _PutCandidate:
    """One put's would-be record, built and size-checked during validation."""

    thought_id: str
    namespace: tuple[str, ...]
    key: str
    content: str
    essence: str
    indexed: bool
    value_json: str


@dataclass(frozen=True)
class _PutAction:
    """One (namespace, key)'s resolved write action, in first-occurrence order."""

    thought_id: str
    delete: bool
    candidate: _PutCandidate | None


@dataclass
class _Plan:
    """Everything one batch needs after validation, before any statement runs."""

    results: list[Any] = field(default_factory=list)
    get_indices: dict[int, str] = field(default_factory=dict)
    search_indices: dict[int, SearchOp] = field(default_factory=dict)
    listing_indices: dict[int, ListNamespacesOp] = field(default_factory=dict)
    # Ordered by first occurrence of (namespace, key); a later put for the
    # same pair overwrites the value in place, which in a plain dict
    # keeps the original position -- exactly the ordering the store's
    # own documented write contract requires.
    puts: dict[tuple[tuple[str, ...], str], _PutAction] = field(default_factory=dict)
    # Every undecodable row's own id, from every read and write in this
    # batch, collected (not logged) as each is found -- see
    # ``_decode_live_row``'s own docstring for why aggregation, not
    # per-row logging, is what the store's documented one-warning-per-batch
    # rule requires.
    undecodable_ids: set[str] = field(default_factory=set)


def _require(condition: bool, message: str) -> None:  # noqa: FBT001
    if not condition:
        raise InvalidStoreOperationError(message)


def _is_tuple_of_str(value: object) -> bool:
    return isinstance(value, tuple) and all(isinstance(item, str) for item in value)


def _is_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _require_namespace_shape(namespace: object, *, what: str) -> None:
    _require(_is_tuple_of_str(namespace), f"{what} must be a tuple of str, got {namespace!r}")


def _validate_filter_tree(filter_: object) -> None:
    _require(
        _filters.validate_filter_domain(filter_),
        f"search filter must be a mapping with str keys or None, got {filter_!r}",
    )
    # Operator syntax only ever applies one level below a field name --
    # `matches()`'s own top-level keys are always field names, never
    # operators (a top-level filter like {"$cost": 5} means the field
    # literally named "$cost", not an operator attempt). Starting the
    # operator-mapping check on `filter_` itself would wrongly reject
    # that; start on each top-level value instead, the same point
    # `_compare` itself first asks whether a value is an operator mapping.
    if isinstance(filter_, Mapping):
        for value in filter_.values():
            _validate_filter_operators(value)


def _validate_filter_operators(node: object) -> None:
    # `Mapping`, not `dict`: validated independently of the mapping
    # implementation (the filter's documented domain check names "a mapping",
    # not a literal dict), so a non-dict Mapping (a UserDict, say) carrying an
    # unsupported operator key is caught here too, instead of silently
    # skipping validation because it fails an `isinstance(..., dict)` test.
    if isinstance(node, Mapping):
        starred = [k for k in node if isinstance(k, str) and k.startswith("$")]
        if starred:
            unsupported = set(node) - _filters.OPERATORS
            message = f"filter operator mapping uses an unsupported operator: {unsupported!r}"
            _require(not unsupported, message)
            return
        for value in node.values():
            _validate_filter_operators(value)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _validate_filter_operators(item)


def _resolve_index_paths(op_index: object, *, store_index_fields: list[str]) -> list[str]:
    if op_index is False:
        return []
    if op_index is None:
        return store_index_fields
    return list(cast("list[str]", op_index))


def _build_index_text(value: Mapping[str, object], index_paths: list[str]) -> str:
    texts: list[str] = []
    for path in index_paths:
        texts.extend(get_text_at_path(value, path))
    if not texts or all(text == "" for text in texts):
        return ""
    return "\n".join(texts)


def _build_put_candidate(
    op: PutOp,
    *,
    store_index_fields: list[str],
    metadata_max_bytes: int,
) -> _PutCandidate:
    if not isinstance(op.value, Mapping):
        message = f"a put value must be a mapping or None, got {op.value!r}"
        raise InvalidStoreOperationError(message)
    try:
        normalized = _mapping.normalize_value(op.value)
    except _mapping.ValueDomainError as exc:
        raise InvalidStoreOperationError(str(exc)) from exc

    index_paths = _resolve_index_paths(op.index, store_index_fields=store_index_fields)
    index_text = _build_index_text(normalized, index_paths)
    indexed = index_text != ""
    content = index_text if indexed else _mapping.FALLBACK_CONTENT
    essence = _mapping.derive_essence(content)
    value_json = _mapping.frozen_json(normalized)

    thought_id = _mapping.thought_id(op.namespace, op.key)
    # A size estimate using placeholder timestamps: both are the writer's
    # fixed-width format, so their real values never change the encoded
    # byte count -- this lets the whole-batch size check run before the
    # batch's own time is struck.
    probe_metadata = _mapping.build_metadata(
        namespace=op.namespace,
        key=op.key,
        row_id=thought_id,
        value_json=value_json,
        indexed=indexed,
        created_at=_mapping.format_timestamp(datetime.now(UTC)),
        updated_at=_mapping.format_timestamp(datetime.now(UTC)),
    )
    size = len(json.dumps(probe_metadata, ensure_ascii=False).encode("utf-8"))
    _require(
        size <= metadata_max_bytes,
        f"serialized metadata size {size} bytes exceeds the maximum {metadata_max_bytes}",
    )
    return _PutCandidate(
        thought_id=thought_id,
        namespace=tuple(op.namespace),
        key=op.key,
        content=content,
        essence=essence,
        indexed=indexed,
        value_json=value_json,
    )


def _in_writable_domain(namespace: Sequence[str], key: str) -> bool:
    """Return whether ``(namespace, key)`` lies in the writable domain (frozen).

    1-32 labels, the first not ``"langgraph"``, every label and the key
    encodable as UTF-8 -- the whole domain, not only the label-count and
    reserved-root part :func:`_mapping.is_writable_namespace` checks on
    its own (its own docstring says the UTF-8 half is the caller's job).
    Checked *before* computing an identity anywhere a delete or a get
    needs it: ``thought_id`` encodes the raw namespace/key through
    ``uuid5``, which raises ``UnicodeEncodeError`` on a lone surrogate --
    a domain check must exclude that case, not let it reach the identity
    function at all.
    """
    return (
        _mapping.is_writable_namespace(namespace)
        and all(_mapping.is_utf8_safe(label) for label in namespace)
        and _mapping.is_utf8_safe(key)
    )


def validate_batch(
    ops: Sequence[Op],
    *,
    store_index_fields: list[str],
    metadata_max_bytes: int,
) -> _Plan:
    """Validate every op in ``ops`` and build the whole batch's execution plan.

    Raises :class:`InvalidStoreOperationError` on the first violation,
    before any statement reaches the store. A delete or get outside the
    writable namespace domain is not a violation -- it answers as empty,
    excluded from the plan before an identity is ever computed for it (see
    :func:`_in_writable_domain`), rather than relying on
    ``delete_thought``/the get lookup to find nothing by chance of what
    else might occupy that row id.
    """
    plan = _Plan(results=[None] * len(ops))
    for index, op in enumerate(ops):
        if isinstance(op, GetOp):
            _require_namespace_shape(op.namespace, what="a get namespace")
            _require(isinstance(op.key, str), f"a get key must be a str, got {op.key!r}")
            if _in_writable_domain(op.namespace, op.key):
                plan.get_indices[index] = _mapping.thought_id(op.namespace, op.key)
            # else: outside the domain -- guaranteed not found; leave
            # unset, so the result stays None (the plan's own default).
        elif isinstance(op, SearchOp):
            _require_namespace_shape(op.namespace_prefix, what="a search namespace_prefix")
            _require(
                _is_non_negative_int(op.limit),
                f"search limit must be a non-negative int, got {op.limit!r}",
            )
            _require(
                _is_non_negative_int(op.offset),
                f"search offset must be a non-negative int, got {op.offset!r}",
            )
            _require(
                op.query is None or isinstance(op.query, str),
                f"search query must be a str or None, got {op.query!r}",
            )
            _validate_filter_tree(op.filter)
            plan.search_indices[index] = op
        elif isinstance(op, ListNamespacesOp):
            _validate_listing(op)
            plan.listing_indices[index] = op
        elif isinstance(op, PutOp):
            _validate_put_shape(op)
            key = (tuple(op.namespace), op.key)
            if op.value is None:
                if _in_writable_domain(op.namespace, op.key):
                    thought_id = _mapping.thought_id(op.namespace, op.key)
                    plan.puts[key] = _PutAction(thought_id=thought_id, delete=True, candidate=None)
                else:
                    # Outside the domain: a delete here finds nothing, by
                    # the writable-domain contract -- excluded from the plan
                    # entirely, before any identity is computed, rather
                    # than letting delete_thought reach a row that
                    # happens to occupy this namespace/key's derived id
                    # for some unrelated reason. Nothing to remove here:
                    # every path that inserts into plan.puts requires
                    # this same in-domain check to have already passed,
                    # so this exact out-of-domain key can never already
                    # be in plan.puts by the time this branch runs.
                    pass
            else:
                _require(
                    _in_writable_domain(op.namespace, op.key),
                    f"a value put must use a namespace and key in the writable domain, got "
                    f"namespace={op.namespace!r} key={op.key!r}",
                )
                thought_id = _mapping.thought_id(op.namespace, op.key)
                candidate = _build_put_candidate(
                    op,
                    store_index_fields=store_index_fields,
                    metadata_max_bytes=metadata_max_bytes,
                )
                plan.puts[key] = _PutAction(
                    thought_id=thought_id, delete=False, candidate=candidate
                )
        else:
            message = f"unsupported operation type: {type(op).__name__}"
            raise InvalidStoreOperationError(message)
    return plan


def _validate_put_shape(op: PutOp) -> None:
    _require_namespace_shape(op.namespace, what="a put namespace")
    _require(isinstance(op.key, str), f"a put key must be a str, got {op.key!r}")
    ttl_message = f"this store does not support TTL; put ttl must be None, got {op.ttl!r}"
    _require(op.ttl is None, ttl_message)
    index_is_path_list = isinstance(op.index, list) and all(isinstance(p, str) for p in op.index)
    _require(
        op.index is False or op.index is None or index_is_path_list,
        f"put index must be None, False or a list of str, got {op.index!r}",
    )


def _validate_listing(op: ListNamespacesOp) -> None:
    for condition in op.match_conditions or ():
        _require(
            condition.match_type in ("prefix", "suffix"),
            f"match_type must be 'prefix' or 'suffix', got {condition.match_type!r}",
        )
        _require_namespace_shape(condition.path, what="a listing match condition path")
    _require(
        op.max_depth is None or _is_non_negative_int(op.max_depth),
        f"max_depth must be a non-negative int or None, got {op.max_depth!r}",
    )
    _require(
        _is_non_negative_int(op.limit),
        f"listing limit must be a non-negative int, got {op.limit!r}",
    )
    _require(
        _is_non_negative_int(op.offset),
        f"listing offset must be a non-negative int, got {op.offset!r}",
    )


# -- raw row fetch --------------------------------------------------------------

_RawRow = dict[str, object]


def _chunks(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


async def _select_by_ids(core: SqliteEngravaCore, ids: list[str]) -> dict[str, _RawRow]:
    """Fetch raw rows by id, chunked. No ``json_valid`` guard: the caller decodes in Python."""
    rows: dict[str, _RawRow] = {}
    for chunk in _chunks(ids, _ID_CHUNK_SIZE):
        placeholders = ",".join("?" for _ in chunk)
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=(
                "SELECT thought_id, metadata_json, lifecycle_status, expires_at "  # noqa: S608
                f"FROM thought WHERE thought_id IN ({placeholders})"
            ),
            select_params=tuple(chunk),
        )
        result = await core.execute_mindql(query)
        for row in result.rows:
            rows[str(row["thought_id"])] = dict(row)
    return rows


async def _select_candidates(core: SqliteEngravaCore, prefix: tuple[str, ...]) -> list[_RawRow]:
    """Fetch every own-kind row whose namespace begins with ``prefix`` (one statement)."""
    label_clauses = "".join(
        f" AND json_extract(metadata_json, '$.{NAMESPACE_KEY}.ns.l{i}') = ?"
        for i in range(len(prefix))
    )
    sql = (
        "SELECT thought_id, metadata_json, lifecycle_status, expires_at FROM thought "  # noqa: S608
        "WHERE json_valid(metadata_json) "
        f"AND json_extract(metadata_json, '$.{NAMESPACE_KEY}.kind') = ? "
        f"AND json_extract(metadata_json, '$.{NAMESPACE_KEY}.ns_depth') >= ?"
        f"{label_clauses}"
    )
    params: tuple[object, ...] = (_mapping.KIND, len(prefix), *prefix)
    query = MindQLQuery(command=MindQLCommand.SELECT, raw_sql=sql, select_params=params)
    result = await core.execute_mindql(query)
    return [dict(row) for row in result.rows]


async def _select_all_own_kind(core: SqliteEngravaCore) -> list[_RawRow]:
    sql = (
        "SELECT thought_id, metadata_json, lifecycle_status, expires_at FROM thought "  # noqa: S608
        "WHERE json_valid(metadata_json) "
        f"AND json_extract(metadata_json, '$.{NAMESPACE_KEY}.kind') = ?"
    )
    query = MindQLQuery(command=MindQLCommand.SELECT, raw_sql=sql, select_params=(_mapping.KIND,))
    result = await core.execute_mindql(query)
    return [dict(row) for row in result.rows]


def _parse_core_timestamp(text: object) -> datetime | None:
    """Parse a timestamp in whatever aware/naive ISO-8601 shape the core itself writes.

    A naive result is read as UTC (the core documents its own timestamps
    as UTC-normalised). Returns ``None`` -- never raises -- for anything
    that does not parse, which the caller treats as "cannot prove live".
    """
    if not isinstance(text, str):
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


_UNDECODABLE_WARNING = "Skipped %d store record(s) with undecodable stored data (thought_ids=%s)"


def _decode_live_row(
    row: _RawRow, *, now: datetime, undecodable: set[str]
) -> _mapping.DecodedRecord | None:
    """Decode one raw row into a live :class:`DecodedRecord`, or ``None`` if not live/decodable.

    Checked in this order: own kind, not archived, not expired, decodes.
    A row failing any of these is treated identically by every caller
    (absent from every read), never distinguished further.

    An undecodable row's id is added to ``undecodable`` rather than
    logged here directly -- the store's documented rule is one warning per
    batch that names their thought ids only, so the same row read more
    than once in one batch
    (by a get and a search, say, or by two overlapping search prefixes)
    must not produce more than one warning record for that batch, and a
    batch skipping several different rows must name all of them in that
    one record. ``run_batch`` emits the one aggregated warning, once,
    after every read and write in the batch has had its chance to add
    to this same set.
    """
    thought_id_value = str(row["thought_id"])
    try:
        metadata = json.loads(str(row["metadata_json"]))
    except (ValueError, RecursionError):
        # The outer metadata_json column itself is not valid JSON at all --
        # still an undecodable row the documented one-warning-per-batch
        # rule must name: a get (which, unlike candidate/listing SQL, has
        # no json_valid() guard of its own) can reach exactly this row,
        # and skipping it without recording the id here would silently
        # exclude it from the very warning that promises to name it.
        undecodable.add(thought_id_value)
        return None
    if not isinstance(metadata, dict):
        undecodable.add(thought_id_value)
        return None
    namespace_obj = metadata.get(NAMESPACE_KEY)
    if not _mapping.row_is_own_kind(namespace_obj):
        return None
    if row.get("lifecycle_status") == LifecycleStatus.ARCHIVED.value:
        return None
    expires_at = row.get("expires_at")
    if expires_at is not None:
        parsed_expiry = _parse_core_timestamp(expires_at)
        if parsed_expiry is None or parsed_expiry <= now:
            return None
    record = _mapping.decode_record(row_id=thought_id_value, namespace_obj=namespace_obj)
    if record is None:
        undecodable.add(thought_id_value)
    return record


# -- reads ----------------------------------------------------------------------


def _to_item(record: _mapping.DecodedRecord) -> Item:
    return Item(
        value=record.value,
        key=record.key,
        namespace=record.namespace,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _to_search_item(record: _mapping.DecodedRecord, *, score: float | None) -> SearchItem:
    return SearchItem(
        namespace=record.namespace,
        key=record.key,
        value=record.value,
        created_at=record.created_at,
        updated_at=record.updated_at,
        score=score,
    )


async def _apply_gets(core: SqliteEngravaCore, plan: _Plan, *, now: datetime) -> None:
    if not plan.get_indices:
        return
    ids = list(dict.fromkeys(plan.get_indices.values()))
    rows = await _select_by_ids(core, ids)
    for index, thought_id in plan.get_indices.items():
        row = rows.get(thought_id)
        record = (
            _decode_live_row(row, now=now, undecodable=plan.undecodable_ids)
            if row is not None
            else None
        )
        plan.results[index] = _to_item(record) if record is not None else None


def _order_for_no_query(candidates: dict[str, _mapping.DecodedRecord]) -> list[str]:
    by_tiebreak = sorted(candidates.items(), key=lambda kv: (kv[1].namespace, kv[1].key))
    ordered = sorted(by_tiebreak, key=lambda kv: kv[1].updated_at, reverse=True)
    return [thought_id for thought_id, _record in ordered]


def recall_filter_predicates(prefix: Sequence[str]) -> list[FieldPredicate]:
    """Build the ``MetadataFilter`` predicates a recall-backed search scopes itself with.

    Called by :func:`_run_search` for every query search that reaches
    ``recall``, and by the store replay gate, which runs this exact
    function's output as SQL and compares it with the frozen contract's
    own ``recall_filter_predicates`` -- the predicates a real search
    builds, not a hand-reconstructed duplicate of them.
    """
    return [
        FieldPredicate(f"$.{NAMESPACE_KEY}.kind", FieldOp.EQ, _mapping.KIND),
        # `True` here is the JSON value this predicate matches, not a
        # behaviour flag -- FieldPredicate's own domain allows it.
        FieldPredicate(f"$.{NAMESPACE_KEY}.indexed", FieldOp.EQ, True),  # noqa: FBT003
        *(
            FieldPredicate(f"$.{NAMESPACE_KEY}.ns.l{i}", FieldOp.EQ, label)
            for i, label in enumerate(prefix)
        ),
    ]


async def _run_search(
    core: SqliteEngravaCore,
    op: SearchOp,
    *,
    now: datetime,
    collapse_pool_factor: int,
    undecodable: set[str],
) -> list[SearchItem]:
    prefix = tuple(op.namespace_prefix)
    if not _mapping.is_search_prefix_domain(prefix):
        return []
    rows = await _select_candidates(core, prefix)
    candidates: dict[str, _mapping.DecodedRecord] = {}
    for row in rows:
        record = _decode_live_row(row, now=now, undecodable=undecodable)
        if record is None:
            continue
        if _filters.matches(record.value, op.filter):
            candidates[str(row["thought_id"])] = record

    no_query_order = _order_for_no_query(candidates)
    query = op.query
    if query is None or not query.strip():
        page_ids = no_query_order[op.offset : op.offset + op.limit]
        return [_to_search_item(candidates[tid], score=None) for tid in page_ids]

    num_indexed = sum(1 for record in candidates.values() if record.indexed)
    # The three bounds, literally: the number of indexed candidates, one
    # ranking arm's own default-pool ceiling (50), and the host's own
    # widened fallback bound (935 bound ids, divided by its
    # collapse-pool factor).
    window = min(num_indexed, _MAX_RANKING_WINDOW, 935 // max(collapse_pool_factor, 1))

    ranked_ids: list[str] = []
    scores: dict[str, float] = {}
    if window > 0:
        predicates = recall_filter_predicates(prefix)
        result = await core.recall(query, top_k=window, filters=MetadataFilter(predicates))
        for thought_id, score in result.results:
            if thought_id in candidates and thought_id not in scores:
                ranked_ids.append(thought_id)
                scores[thought_id] = score

    unranked_ids = [tid for tid in no_query_order if tid not in scores]
    page_ids = (ranked_ids + unranked_ids)[op.offset : op.offset + op.limit]
    return [_to_search_item(candidates[tid], score=scores.get(tid)) for tid in page_ids]


async def _apply_searches(
    core: SqliteEngravaCore, plan: _Plan, *, now: datetime, collapse_pool_factor: int
) -> None:
    for index, op in plan.search_indices.items():
        plan.results[index] = await _run_search(
            core,
            op,
            now=now,
            collapse_pool_factor=collapse_pool_factor,
            undecodable=plan.undecodable_ids,
        )


async def _run_listing(
    core: SqliteEngravaCore, op: ListNamespacesOp, *, now: datetime, undecodable: set[str]
) -> list[tuple[str, ...]]:
    rows = await _select_all_own_kind(core)
    namespaces: set[tuple[str, ...]] = set()
    for row in rows:
        record = _decode_live_row(row, now=now, undecodable=undecodable)
        if record is not None:
            namespaces.add(record.namespace)

    conditions: tuple[MatchCondition, ...] = op.match_conditions or ()
    if conditions:
        namespaces = {
            ns
            for ns in namespaces
            if all(
                _filters.namespace_matches_condition(ns, match_type=c.match_type, path=c.path)
                for c in conditions
            )
        }

    if op.max_depth is not None:
        namespaces = {ns[: op.max_depth] for ns in namespaces}

    ordered = sorted(namespaces)
    return ordered[op.offset : op.offset + op.limit]


async def _apply_listings(core: SqliteEngravaCore, plan: _Plan, *, now: datetime) -> None:
    for index, op in plan.listing_indices.items():
        plan.results[index] = await _run_listing(
            core, op, now=now, undecodable=plan.undecodable_ids
        )


# -- writes -----------------------------------------------------------------


def _build_thought_record(
    candidate: _PutCandidate, *, created_at: str, updated_at: str
) -> ThoughtRecord:
    metadata = _mapping.build_metadata(
        namespace=candidate.namespace,
        key=candidate.key,
        row_id=candidate.thought_id,
        value_json=candidate.value_json,
        indexed=candidate.indexed,
        created_at=created_at,
        updated_at=updated_at,
    )
    return ThoughtRecord(
        thought_id=candidate.thought_id,
        thought_type=ThoughtType.NOTE,
        essence=candidate.essence,
        content=candidate.content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=_mapping.SOURCE_LABEL,
        pinned=True,
        metadata=cast("dict[str, Any]", metadata),
    )


def _update_metadata(
    candidate: _PutCandidate, *, created_at: str, updated_at: str
) -> dict[str, Any]:
    return cast(
        "dict[str, Any]",
        _mapping.build_metadata(
            namespace=candidate.namespace,
            key=candidate.key,
            row_id=candidate.thought_id,
            value_json=candidate.value_json,
            indexed=candidate.indexed,
            created_at=created_at,
            updated_at=updated_at,
        ),
    )


async def _apply_writes(core: SqliteEngravaCore, plan: _Plan, *, batch_time: datetime) -> None:
    if not plan.puts:
        return
    ids = [action.thought_id for action in plan.puts.values()]
    existing = await _select_by_ids(core, list(dict.fromkeys(ids)))
    updated_at_text = _mapping.format_timestamp(batch_time)

    to_insert: list[ThoughtRecord] = []
    for action in plan.puts.values():
        raw_row = existing.get(action.thought_id)
        existed = raw_row is not None
        live_record = (
            _decode_live_row(raw_row, now=batch_time, undecodable=plan.undecodable_ids)
            if raw_row is not None
            else None
        )

        if action.delete:
            if existed:
                deleted = await core.delete_thought(action.thought_id)
                if not deleted:
                    msg = f"the store refused to remove thought {action.thought_id!r}"
                    raise StoreWriteVetoedError(msg)
            continue

        candidate = action.candidate
        assert candidate is not None  # noqa: S101 -- a non-delete action always carries one
        if not existed:
            to_insert.append(
                _build_thought_record(
                    candidate, created_at=updated_at_text, updated_at=updated_at_text
                )
            )
        elif live_record is not None:
            await core.update_thought(
                action.thought_id,
                content=candidate.content,
                essence=candidate.essence,
                metadata=_update_metadata(
                    candidate,
                    created_at=_mapping.format_timestamp(live_record.created_at),
                    updated_at=updated_at_text,
                ),
            )
        else:
            deleted = await core.delete_thought(action.thought_id)
            if not deleted:
                msg = f"the store refused to remove thought {action.thought_id!r}"
                raise StoreWriteVetoedError(msg)
            to_insert.append(
                _build_thought_record(
                    candidate, created_at=updated_at_text, updated_at=updated_at_text
                )
            )

    if to_insert:
        await core.bulk_store(to_insert, deduplicate=False)


# -- entry point --------------------------------------------------------------


def _now() -> datetime:
    """Return the batch clock's current time, behind its own seam.

    One ``datetime.now(UTC)`` call per invocation. A thin, directly
    monkeypatchable indirection (not ``datetime.now`` itself, which would
    also touch anything else this module uses the ``datetime`` class for)
    -- the one way a test can control successive batches' own timestamps
    deterministically, without a real sleep gambling on wall-clock
    resolution to separate them.
    """
    return datetime.now(UTC)


async def run_batch(
    core: SqliteEngravaCore,
    ops: Sequence[Op],
    *,
    store_index_fields: list[str],
    metadata_max_bytes: int,
    collapse_pool_factor: int,
) -> list[Result]:
    """Validate, then run, one whole batch: reads against the pre-batch state, then writes."""
    plan = validate_batch(
        ops, store_index_fields=store_index_fields, metadata_max_bytes=metadata_max_bytes
    )
    batch_time = _now()
    async with core.suspend_auto_commit():
        await _apply_gets(core, plan, now=batch_time)
        await _apply_searches(core, plan, now=batch_time, collapse_pool_factor=collapse_pool_factor)
        await _apply_listings(core, plan, now=batch_time)
        await _apply_writes(core, plan, batch_time=batch_time)
    # One aggregated warning for the whole batch, per the store's
    # documented one-warning-per-batch rule, not one per row read --
    # every read and write above added to the same set, instead of
    # logging as each one was found.
    if plan.undecodable_ids:
        logger.warning(
            _UNDECODABLE_WARNING,
            len(plan.undecodable_ids),
            ", ".join(sorted(plan.undecodable_ids)),
        )
    return cast("list[Result]", plan.results)
