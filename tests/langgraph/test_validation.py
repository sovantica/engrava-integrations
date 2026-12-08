"""Validation: every refused case fails the whole batch before any statement runs."""

from __future__ import annotations

import json
import math
import re
from collections import UserDict
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING

import pytest
from langgraph.store.base import GetOp, ListNamespacesOp, MatchCondition, PutOp, SearchOp

from engrava_integrations.langgraph import InvalidStoreOperationError, _mapping
from tests.langgraph.conftest import (
    FIXED_INSTANT_TEXT,
    NO_CORE_ACCESS,
    RANKING_BRANCHES,
    core_of,
    get_dicts,
    item_dict,
    observe_core_access,
    recall_directly,
    search_dicts,
    search_item_dict,
    store_on_ranking_branch,
    whole_database,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

#: What a batch whose only op is a no-op delete does to the core: it enters the
#: batch's own transaction scope (taking the write lock once) and nothing else --
#: no SQL statement, no other core call.
_SCOPE_ENTRY_ONLY: dict[str, object] = {
    "statements": [],
    "calls": ["suspend_auto_commit"],
    "write_lock_entries": 1,
}


class _NotAnOp:
    """An op type validate_batch's own exhaustive dispatch must still refuse cleanly."""


def _deeply_nested_value() -> dict[str, object]:
    value: dict[str, object] = {"x": 1}
    for _ in range(2000):
        value = {"x": value}
    return value


def _namespace_of_33_labels() -> tuple[str, ...]:
    return tuple(f"l{i}" for i in range(33))


#: Every batch this module expects InvalidStoreOperationError to refuse, paired with its
#: pinned message -- one table, so the single test below can assert the SAME zero-core-calls
#: property that "a batch is validated whole before the store is touched" promises, over
#: every refusal path this file otherwise only checks state (not the core itself) for.
#: Each entry is (id, ops, message regex).
_REFUSED_BATCH_CASES: list[tuple[str, list[object], str]] = [
    (
        "namespace_33_labels",
        [PutOp(_namespace_of_33_labels(), "k", {"v": 1})],
        r"^a value put must use a namespace and key in the writable domain, got namespace=",
    ),
    (
        "mixed_batch_one_bad_op_among_good_ones",
        [PutOp(("ok",), "k1", {"v": 1}), PutOp(_namespace_of_33_labels(), "bad", {"v": 2})],
        r"^a value put must use a namespace and key in the writable domain, got namespace=",
    ),
    (
        "huge_integer_value",
        [PutOp(("ns",), "k", {"n": 10**5000})],
        re.escape(
            "value could not be encoded: Exceeds the limit (4300 digits) for integer "
            "string conversion; use sys.set_int_max_str_digits() to increase the limit"
        ),
    ),
    (
        "deeply_nested_value",
        [PutOp(("ns",), "k", _deeply_nested_value())],
        r"^value nests too deeply$",
    ),
    (
        "put_value_not_a_mapping",
        [PutOp(("ns",), "k", [1, 2, 3])],  # type: ignore[arg-type]
        re.escape("a put value must be a mapping or None, got [1, 2, 3]"),
    ),
    (
        "put_value_non_finite_number",
        [PutOp(("ns",), "k", {"n": math.nan})],
        r"^value contains a non-finite number$",
    ),
    (
        "put_set_valued_field",
        [PutOp(("ns",), "k", {"s": {1, 2}})],
        r"^value contains an unsupported type: set$",
    ),
    (
        "put_non_utf8_namespace",
        [PutOp(("\ud800",), "k", {"v": 1})],
        r"^a value put must use a namespace and key in the writable domain, got namespace=",
    ),
    (
        "put_non_utf8_key",
        [PutOp(("ns",), "\ud800", {"v": 1})],
        r"^a value put must use a namespace and key in the writable domain, got namespace=",
    ),
    (
        "put_key_not_a_str",
        [PutOp(("ns",), 123, {"v": 1})],  # type: ignore[arg-type]
        r"^a put key must be a str, got 123$",
    ),
    (
        "put_ttl_rejected",
        [PutOp(("ns",), "k", {"v": 1}, ttl=60.0)],
        r"^this store does not support TTL; put ttl must be None, got 60\.0$",
    ),
    (
        "put_index_wrong_type",
        [PutOp(("ns",), "k", {"v": 1}, index=123)],  # type: ignore[arg-type]
        r"^put index must be None, False or a list of str, got 123$",
    ),
    (
        "search_filter_not_a_mapping",
        [SearchOp((), filter="not-a-mapping")],  # type: ignore[arg-type]
        re.escape("search filter must be a mapping with str keys or None, got 'not-a-mapping'"),
    ),
    (
        "search_filter_unsupported_operator_nested_in_mapping",
        [SearchOp((), filter={"a": {"b": {"$regex": "x"}}})],
        re.escape("filter operator mapping uses an unsupported operator: {'$regex'}"),
    ),
    (
        "search_filter_unsupported_operator_nested_in_list",
        [SearchOp((), filter={"a": [{"$regex": "x"}]})],
        re.escape("filter operator mapping uses an unsupported operator: {'$regex'}"),
    ),
    (
        "search_filter_unsupported_operator_through_a_non_dict_mapping",
        [SearchOp((), filter={"n": __import__("collections").UserDict({"$regex": "x"})})],
        re.escape("filter operator mapping uses an unsupported operator: {'$regex'}"),
    ),
    (
        "listing_match_type_invalid",
        [ListNamespacesOp(match_conditions=(MatchCondition(match_type="contains", path=("a",)),))],  # type: ignore[arg-type]
        re.escape("match_type must be 'prefix' or 'suffix', got 'contains'"),
    ),
    (
        "listing_match_condition_path_not_a_tuple",
        [
            ListNamespacesOp(
                match_conditions=(MatchCondition(match_type="prefix", path="not-a-tuple"),)  # type: ignore[arg-type]
            )
        ],
        re.escape("a listing match condition path must be a tuple of str, got 'not-a-tuple'"),
    ),
    (
        "listing_max_depth_negative",
        [ListNamespacesOp(max_depth=-1)],
        re.escape("max_depth must be a non-negative int or None, got -1"),
    ),
    (
        "listing_limit_negative",
        [ListNamespacesOp(limit=-1)],
        re.escape("listing limit must be a non-negative int, got -1"),
    ),
    (
        "listing_offset_negative",
        [ListNamespacesOp(offset=-1)],
        re.escape("listing offset must be a non-negative int, got -1"),
    ),
    (
        "get_namespace_not_a_tuple",
        [GetOp(["ns"], "k")],  # type: ignore[arg-type]
        re.escape("a get namespace must be a tuple of str, got ['ns']"),
    ),
    (
        "search_namespace_prefix_not_a_tuple",
        [SearchOp(["ns"])],  # type: ignore[arg-type]
        re.escape("a search namespace_prefix must be a tuple of str, got ['ns']"),
    ),
    (
        "put_namespace_not_a_tuple",
        [PutOp(["ns"], "k", {"v": 1})],  # type: ignore[arg-type]
        re.escape("a put namespace must be a tuple of str, got ['ns']"),
    ),
    (
        "get_key_not_a_str",
        [GetOp(("ns",), 123)],  # type: ignore[arg-type]
        re.escape("a get key must be a str, got 123"),
    ),
    (
        "unsupported_op_type",
        [_NotAnOp()],
        re.escape("unsupported operation type: _NotAnOp"),
    ),
    (
        "search_query_wrong_type",
        [SearchOp((), query=123)],  # type: ignore[arg-type]
        re.escape("search query must be a str or None, got 123"),
    ),
    (
        "search_offset_negative",
        [SearchOp((), offset=-1)],
        re.escape("search offset must be a non-negative int, got -1"),
    ),
    (
        "search_limit_negative",
        [SearchOp((), limit=-1)],
        re.escape("search limit must be a non-negative int, got -1"),
    ),
    (
        "metadata_cap_refused",
        [PutOp(("capcheck",), "k", {"s": "a" * 100_000})],
        r"^serialized metadata size \d+ bytes exceeds the maximum 65536$",
    ),
]


@pytest.mark.parametrize(
    ("case_name", "ops", "message"),
    _REFUSED_BATCH_CASES,
    ids=[case[0] for case in _REFUSED_BATCH_CASES],
)
def test_every_refused_batch_case_touches_the_core_zero_times(
    opened_store: EngravaStore,
    case_name: str,
    ops: list[object],
    message: str,
) -> None:
    """Expected: every refused batch case raises InvalidStoreOperationError with its own
    pinned message, and the batch reached the core at no entry point at all: SQLite itself
    executed no statement, no public core method was called -- the core's transaction scope,
    ``suspend_auto_commit``, included -- and the core's write lock was never taken.

    Source: "a batch is validated whole before the store is touched" --
    observed at every entry point a batch can reach the core through:
    ``sqlite3``'s own trace callback on the real connection (every
    statement SQLite actually executes, by any route), every public
    method of the core instance (any read, write or scope entry,
    including ``get_thought``), and the core's write lock (the gate both
    the transaction scope and every guarded write pass through) -- for
    every distinct refusal path this suite has, in one table, plus the
    mixed-batch case and the metadata-cap refusal. Counter-state:
    validation run inside the core's transaction scope, which raises
    the same error and still runs no SQL statement.
    """
    del case_name  # carried only for the readable parametrize id
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match=message),
    ):
        opened_store.batch(ops)  # type: ignore[arg-type]
    assert access.as_dict() == NO_CORE_ACCESS


def test_33_label_namespace_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a put whose namespace has 33 labels is refused with InvalidStoreOperationError,
    and the batch reached the core at no entry point (no SQL statement, no core call, no
    write-lock entry).

    Source: the writable namespace domain is 1-32 labels, validated
    before the store is touched.
    """
    namespace = tuple(f"l{i}" for i in range(33))
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match="writable domain"),
    ):
        opened_store.batch([PutOp(namespace, "k", {"v": 1})])
    assert access.as_dict() == NO_CORE_ACCESS


def test_32_label_namespace_is_accepted_and_searchable_by_its_full_prefix(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a put at the 32-label boundary is accepted; a get returns the complete
    item, and a search by its own full 32-label prefix returns exactly that complete item.

    Source: the writable namespace domain's upper boundary is 32 labels
    inclusive.
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = tuple(f"l{i}" for i in range(32))
    assert opened_store.batch([PutOp(namespace, "k", {"v": 1})]) == [None]
    assert get_dicts(opened_store.batch([GetOp(namespace, "k")])) == [
        item_dict(namespace, "k", {"v": 1})
    ]
    assert search_dicts(opened_store.search(namespace)) == [
        search_item_dict(namespace, "k", {"v": 1})
    ]


def test_batch_with_one_invalid_op_writes_nothing_from_the_valid_ops_either(
    opened_store: EngravaStore,
) -> None:
    """Expected: a batch whose second op is invalid is refused whole with
    InvalidStoreOperationError, and reached the core at no entry point -- not even for its
    valid first put (no SQL statement, no core call, no write-lock entry).

    Source: "A batch is validated whole before the store is touched; one
    invalid op fails the batch."
    """
    namespace = tuple(f"l{i}" for i in range(33))
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match="writable domain"),
    ):
        opened_store.batch(
            [
                PutOp(("ok",), "k1", {"v": 1}),
                PutOp(namespace, "bad", {"v": 2}),
            ]
        )
    assert access.as_dict() == NO_CORE_ACCESS


def _stored_value_json(store: EngravaStore, thought_id: str) -> str:
    """The ``value_json`` text stored in one ``thought`` row's own ``metadata_json``, read raw."""
    rows = store._bridge.call_sync(lambda: whole_database(core_of(store)))["thought"]
    (row,) = [row for row in rows if row["thought_id"] == thought_id]
    return str(json.loads(str(row["metadata_json"]))["engrava_integrations"]["value_json"])


@pytest.mark.parametrize(
    ("value", "expected_value", "expected_text"),
    [
        (
            UserDict({"z": [MappingProxyType({"m": None})], "a": UserDict({"y": (1, "t")})}),
            {"z": [{"m": None}], "a": {"y": [1, "t"]}},
            '{"z":[{"m":null}],"a":{"y":[1,"t"]}}',
        ),
        (
            MappingProxyType({"b": MappingProxyType({"y": True}), "a": [UserDict({"x": "t"})]}),
            {"b": {"y": True}, "a": [{"x": "t"}]},
            '{"b":{"y":true},"a":[{"x":"t"}]}',
        ),
    ],
    ids=["userdict_top_level", "mappingproxy_top_level"],
)
def test_non_dict_mapping_value_normalizes_and_is_accepted(
    opened_store: EngravaStore,
    batch_clock: BatchClock,
    value: Mapping[str, object],
    expected_value: dict[str, object],
    expected_text: str,
) -> None:
    """Expected: a put whose value is a ``UserDict`` or a ``MappingProxyType`` (neither a
    ``dict`` subclass), with more of both nested inside a list and inside a mapping, returns
    ``[None]``; the row's stored ``value_json`` is exactly the hand-written text; a get
    returns the complete item holding the plain value.

    Source: "a put value is None or a Mapping"; normalize_value turns
    every Mapping, at any depth, into a dict, and every tuple into a list.
    Counter-state: both normalizers testing ``isinstance(value, dict)``
    where the Mapping check stands.
    """
    del batch_clock  # every batch below reads the fixed instant
    assert opened_store.batch([PutOp(("ns",), "k", value)]) == [None]
    thought_id = _mapping.thought_id(("ns",), "k")
    assert _stored_value_json(opened_store, thought_id) == expected_text
    assert get_dicts(opened_store.batch([GetOp(("ns",), "k")])) == [
        item_dict(("ns",), "k", expected_value)
    ]


def test_huge_integer_value_is_refused(opened_store: EngravaStore) -> None:
    """Expected: an integer beyond Python's own string-conversion limit is refused with
    InvalidStoreOperationError, and the batch reached the core at no entry point.

    Source: normalize_value's round-trip through frozen_json, before the
    store is touched.
    """
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match=r"^value could not be encoded: "),
    ):
        opened_store.batch([PutOp(("ns",), "k", {"n": 10**5000})])
    assert access.as_dict() == NO_CORE_ACCESS


def test_deeply_nested_value_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a value nested far beyond any reasonable depth is refused with
    InvalidStoreOperationError, and the batch reached the core at no entry point.

    Source: normalize_value's own recursion bound, before the store is
    touched.
    """
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match=r"^value nests too deeply$"),
    ):
        opened_store.batch([PutOp(("ns",), "k", _deeply_nested_value())])
    assert access.as_dict() == NO_CORE_ACCESS


def test_metadata_cap_boundary_largest_accepted_smallest_refused(
    opened_store: EngravaStore,
) -> None:
    """Expected: at the metadata size boundary, the largest accepted string value is accepted
    again, and one character more is refused by the adapter itself -- InvalidStoreOperationError
    with its pinned size message, not engrava's own error.

    Source: engrava's own 65536-byte metadata_json cap, checked by the
    adapter before any write. The boundary is found by a binary search
    over real puts in which any refusal (the adapter's, or engrava's own
    ValueError should the adapter's check be missing) counts as refused,
    so the search itself never fails; only the final refusal's own type
    and message tell the two apart.
    """
    low, high = 0, 70_000

    def _ok(n: int) -> bool:
        try:
            opened_store.batch([PutOp(("cap",), "probe", {"s": "a" * n})])
        except ValueError:
            return False
        return True

    while low < high:
        mid = (low + high + 1) // 2
        if _ok(mid):
            low = mid
        else:
            high = mid - 1
    largest_accepted = low
    assert _ok(largest_accepted)
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^serialized metadata size \d+ bytes exceeds the maximum 65536$",
    ):
        opened_store.batch([PutOp(("cap",), "probe2", {"s": "a" * (largest_accepted + 1)})])


def test_put_value_not_a_mapping_is_refused_with_the_pinned_message(
    opened_store: EngravaStore,
) -> None:
    """Expected: a put whose value is not a mapping (e.g. a list) is refused, naming the
    real value in the message.

    Source: _build_put_candidate's own "a put value must be a mapping
    or None" check (validate_batch only excludes the None case before
    reaching it).
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=re.escape("a put value must be a mapping or None, got [1, 2, 3]"),
    ):
        opened_store.batch([PutOp(("ns",), "k", [1, 2, 3])])  # type: ignore[arg-type]


def test_put_value_domain_error_is_wrapped_with_its_own_real_message(
    opened_store: EngravaStore,
) -> None:
    """Expected: a put whose value fails normalize_value's own domain check is refused
    with the UNDERLYING ValueDomainError's own message wrapped in, not a blanked one.

    Source: _build_put_candidate wraps normalize_value's ValueDomainError
    as "raise InvalidStoreOperationError(str(exc)) from exc" -- the
    outer message must actually carry the inner one.
    """
    with pytest.raises(InvalidStoreOperationError, match=r"^value contains a non-finite number$"):
        opened_store.batch([PutOp(("ns",), "k", {"n": math.nan})])


def _probe_metadata_size(namespace: tuple[str, ...], key: str, value: dict[str, object]) -> int:
    """Independently compute the exact byte size of an index=False put's probe metadata.

    Uses the same ``_mapping.build_metadata`` the function under test
    calls, with a placeholder timestamp of the same fixed-width format
    (``format_timestamp``'s output length never varies with the real
    instant) -- so this size is byte-identical to what
    ``_build_put_candidate`` computes internally for the same put,
    without reading any private internal state.
    """
    thought_id = _mapping.thought_id(namespace, key)
    placeholder_ts = _mapping.format_timestamp(datetime.now(UTC))
    value_json = _mapping.frozen_json(_mapping.normalize_value(value))
    probe = _mapping.build_metadata(
        namespace=namespace,
        key=key,
        row_id=thought_id,
        value_json=value_json,
        indexed=False,
        created_at=placeholder_ts,
        updated_at=placeholder_ts,
    )
    return len(json.dumps(probe, ensure_ascii=False).encode("utf-8"))


def test_metadata_size_check_boundary_is_inclusive_and_uses_the_real_indexed_flag() -> None:
    """Expected: a put whose metadata serializes to EXACTLY metadata_max_bytes is accepted
    (the check is <=, not <); one byte under that exact size is refused with the pinned
    message naming the real size -- and that real size reflects the put's own actual
    indexed=False flag (serialized "false", 5 bytes), not a placeholder like None
    (serialized "null", 4 bytes, which would silently shift this boundary by one byte).

    Source: "serialized metadata size... exceeds the maximum" -- its own
    boundary operator, its own message, and the size-estimating probe's
    own indexed flag, all three only distinguishable at an EXACT byte
    boundary (a value safely under or over the cap, as the
    boundary-search test above uses, cannot tell <= from <, or a real
    flag's length from a placeholder's).
    """
    from engrava_integrations.langgraph import _batch

    namespace, key = ("size-bound",), "k"
    value: dict[str, object] = {"text": "whatever, never indexed"}
    op = PutOp(namespace, key, value, index=False)
    exact_size = _probe_metadata_size(namespace, key, value)

    # Exactly at the boundary: accepted.
    candidate = _batch._build_put_candidate(
        op, store_index_fields=["$"], metadata_max_bytes=exact_size
    )
    assert candidate.thought_id == _mapping.thought_id(namespace, key)

    # One byte under: refused, with the pinned message naming the real size.
    with pytest.raises(
        InvalidStoreOperationError,
        match=(
            rf"^serialized metadata size {exact_size} bytes exceeds the maximum "
            rf"{exact_size - 1}$"
        ),
    ):
        _batch._build_put_candidate(op, store_index_fields=["$"], metadata_max_bytes=exact_size - 1)


def test_delete_outside_writable_domain_is_a_no_op_not_an_error(opened_store: EngravaStore) -> None:
    """Expected: a delete whose namespace starts with "langgraph" returns ``None`` (no error),
    and the batch did nothing to the core beyond entering its own transaction scope -- no
    SQL statement, no other core call.

    Source: a delete outside the writable domain cannot find anything,
    and is therefore never an error -- it is answered with no data lookup
    or mutation, while its batch still enters the core's transaction scope.
    """
    with observe_core_access(opened_store) as access:
        assert opened_store.batch([PutOp(("langgraph", "x"), "k", None)]) == [None]
    assert access.as_dict() == _SCOPE_ENTRY_ONLY


def test_delete_outside_writable_domain_never_removes_an_existing_row(
    opened_store: EngravaStore,
) -> None:
    """Expected: a delete whose namespace starts with "langgraph" returns ``None`` even when a
    row with that exact derived identity already exists, does nothing to the core beyond
    entering its own transaction scope (no SQL statement, no other core call), and leaves
    the whole database (every table read raw, the full-text index's own tables included)
    unchanged.

    Source: "a delete or get outside [the writable domain] is not an
    error: no item can exist there, so a delete is a no-op" -- the
    guarantee is that nothing is ever removed, not merely that no error
    is raised. A row is written directly through the core first (one
    could never reach that namespace through this adapter's own writer),
    so a delete that computed an identity for this out-of-domain
    namespace and reached delete_thought with it would remove it.
    """
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    namespace = ("langgraph", "x")
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(namespace=namespace, key=key)

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_do)
    before = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))

    with observe_core_access(opened_store) as access:
        assert opened_store.batch([PutOp(namespace, key, None)]) == [None]
    assert access.as_dict() == _SCOPE_ENTRY_ONLY
    after = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))
    assert after == before


def test_get_outside_writable_domain_returns_none(opened_store: EngravaStore) -> None:
    """Expected: a get whose namespace starts with "langgraph" returns None, not an error --
    and not merely because nothing happens to live there: a row with a correct identity is
    written directly through the core first (one could never reach that namespace through
    this adapter's own writer), so a get that decoded it anyway, instead of excluding it by
    namespace, would find it.

    Source: same as the delete case above.
    """
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record
    from tests.langgraph.conftest import core_of

    namespace = ("langgraph",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(namespace=namespace, key=key)

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_do)

    result = opened_store.batch([GetOp(namespace, key)])
    assert result == [None]


def test_search_prefix_longer_than_32_labels_returns_empty(opened_store: EngravaStore) -> None:
    """Expected: a search prefix with 33 labels returns [], not an error -- and not merely
    because nothing happens to live there: an item is put under its own first 32 labels
    (a writable namespace, 32 being the accepted boundary) so a prefix excluded only in
    name, but actually truncated and searched anyway, would find it.

    Source: the search-prefix domain is 0-32 labels; a longer prefix
    returns [].
    """
    prefix = tuple(f"l{i}" for i in range(33))
    opened_store.put(prefix[:32], "k", {"v": 1})
    result = opened_store.batch([SearchOp(prefix)])
    assert result == [[]]


def test_search_prefix_with_non_utf8_label_returns_empty(opened_store: EngravaStore) -> None:
    """Expected: a search prefix with a lone-surrogate label returns [], not an error.

    Source: the search-prefix domain requires UTF-8-safe labels, avoiding
    a crash when binding the label as a SQL parameter.
    """
    result = opened_store.batch([SearchOp(("\ud800",))])
    assert result == [[]]


def test_get_with_non_utf8_namespace_or_key_returns_none(opened_store: EngravaStore) -> None:
    """Expected: a get whose namespace OR key is non-UTF-8-safe answers None, not a crash.

    Source: the writable domain requires every label and the key to be
    encodable as UTF-8, and a get outside the domain answers None -- so
    the domain check must run before identity computation, whose own
    encoding (uuid5's payload) raises UnicodeEncodeError on a lone
    surrogate; a get, delete or put given one is answered, no-oped or
    refused cleanly instead of crashing.
    """
    assert opened_store.get(("ns",), "\ud800") is None
    assert opened_store.get(("\ud800",), "k") is None


def test_delete_with_non_utf8_namespace_or_key_is_a_no_op(opened_store: EngravaStore) -> None:
    """Expected: a delete whose key, and one whose namespace, is not UTF-8-safe each return
    ``None`` (no crash), and their batch did nothing to the core beyond entering its own
    transaction scope -- no SQL statement, no other core call.

    Source: domain validation (UTF-8 safety) must run before identity
    computation; a delete outside the writable domain answers with no
    data lookup or mutation, while its batch still enters the core's
    transaction scope.
    """
    with observe_core_access(opened_store) as access:
        assert opened_store.batch(
            [PutOp(("ns",), "\ud800", None), PutOp(("\ud800",), "k", None)]
        ) == [None, None]
    assert access.as_dict() == _SCOPE_ENTRY_ONLY


def test_put_with_non_utf8_namespace_or_key_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a put whose namespace OR key is non-UTF-8-safe is refused cleanly, with the
    pinned domain message -- not a raw UnicodeEncodeError from identity computation.

    Source: the same domain-before-identity order as the get/delete
    cases above, the put side -- a put must actually write something, so
    (unlike get/delete) a non-UTF-8-safe target is refused outright, not
    silently excluded.
    """
    with pytest.raises(InvalidStoreOperationError, match="writable domain"):
        opened_store.put(("ns",), "\ud800", {"v": 1})
    with pytest.raises(InvalidStoreOperationError, match="writable domain"):
        opened_store.put(("\ud800",), "k", {"v": 1})


def test_put_key_must_be_a_str(opened_store: EngravaStore) -> None:
    """Expected: a PutOp whose key is not a str is refused, with the exact pinned message.

    Source: a put key must be a str.
    """
    with pytest.raises(InvalidStoreOperationError, match=r"^a put key must be a str, got 123$"):
        opened_store.batch([PutOp(("ns",), 123, {"v": 1})])  # type: ignore[arg-type]


def test_put_ttl_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a direct PutOp with a non-None ttl is refused (TTL is unsupported), with
    the exact pinned message.

    Source: this store does not support LangGraph's own TTL; no version
    validates this inside batch(), so the adapter must.
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^this store does not support TTL; put ttl must be None, got 60\.0$",
    ):
        opened_store.batch([PutOp(("ns",), "k", {"v": 1}, ttl=60.0)])


def test_a_convenience_put_with_a_ttl_raises_and_writes_nothing(opened_store: EngravaStore) -> None:
    """Expected: ``put(..., ttl=60)`` raises NotImplementedError (LangGraph's own refusal for a
    store whose ``supports_ttl`` is false), the whole database (every table read raw) is as
    before it, and a get then returns ``None``.

    Source: "supports_ttl is false: LangGraph's put(..., ttl=...) raises".
    """
    before = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))
    with pytest.raises(NotImplementedError):
        opened_store.put(("ttl",), "refused", {"v": 1}, ttl=60)
    after = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))
    assert after == before
    assert opened_store.batch([GetOp(("ttl",), "refused")]) == [None]


#: A known expiry, far in the future of both the controlled batch clock and
#: the real one, written out by hand.
_FAR_EXPIRY = "2999-01-02T03:04:05.000006+00:00"


@pytest.mark.parametrize("branch", RANKING_BRANCHES)
def test_refresh_ttl_is_ignored_by_every_read_and_changes_no_stored_row(
    tmp_path: Path, batch_clock: BatchClock, branch: str
) -> None:
    """Expected: with two live rows stored with a known future ``expires_at``, every read --
    batch ``GetOp``s, no-query ``SearchOp``s and query ``SearchOp``s with ``refresh_ttl``
    True and False, the convenience ``get``, no-query ``search`` and query ``search`` with
    ``refresh_ttl`` True, False and left to its default -- returns the complete items (a
    query search: both rows, in the order and with the scores engrava's own recall gives
    them); a get and a search outside their domains, ``refresh_ttl`` True, return ``None``
    and ``[]``; and the whole database afterwards (every ``thought`` column, ``expires_at``
    included, and every other table) is exactly as it was before the reads. Checked on each
    of engrava's three ranking branches a query search can take: full-text, fallback, semantic.

    Source: "supports_ttl is False: a put(..., ttl=...) raises, and
    refresh_ttl is ignored." Ignored is a claim about storage, so the
    stored rows are compared, not only the returned items; a query search
    returns through its own ranked branch, so it is read too, on each
    ranking branch. Counter-states: every read moving the stored
    ``expires_at`` of each live row it returns, and only a query search
    with ``refresh_ttl`` true doing so (the returned items unchanged).
    """
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    del batch_clock  # every batch below reads the fixed instant
    namespace = ("ttl",)
    with store_on_ranking_branch(tmp_path, branch) as store:

        async def _seed() -> None:
            for key in ("a", "b"):
                await insert_raw_record(
                    core_of(store),
                    thought_id=_mapping.thought_id(namespace, key),
                    namespace_obj=build_namespace_object(
                        namespace=namespace,
                        key=key,
                        value={"text": key},
                        created_at=FIXED_INSTANT_TEXT,
                        updated_at=FIXED_INSTANT_TEXT,
                    ),
                    content=f"refreshterm {key}",
                    essence=f"refreshterm {key}",
                    expires_at=_FAR_EXPIRY,
                )

        store._bridge.call_sync(_seed)
        before = store._bridge.call_sync(lambda: whole_database(core_of(store)))
        key_of = {_mapping.thought_id(namespace, key): key for key in ("a", "b")}
        assert {
            "expiry": {
                key_of[str(row["thought_id"])]: row["expires_at"] for row in before["thought"]
            },
            "embedded": len(before["embedding"]),
        } == {
            "expiry": {"a": _FAR_EXPIRY, "b": _FAR_EXPIRY},
            "embedded": 2 if branch == "semantic" else 0,
        }
        ranked = recall_directly(store, "refreshterm", top_k=2, prefix=namespace)
        assert sorted(key_of[thought_id] for thought_id, _score in ranked) == ["a", "b"]

        outside = ("langgraph", "x")
        results = store.batch(
            [
                GetOp(namespace, "a", refresh_ttl=True),
                GetOp(namespace, "b", refresh_ttl=False),
                GetOp(outside, "a", refresh_ttl=True),
                SearchOp(namespace, refresh_ttl=True),
                SearchOp(namespace, refresh_ttl=False),
                SearchOp(namespace, query="refreshterm", refresh_ttl=True),
                SearchOp(namespace, query="refreshterm", refresh_ttl=False),
                SearchOp(tuple(f"l{i}" for i in range(33)), query="refreshterm", refresh_ttl=True),
            ]
        )
        reads = [
            get_dicts(results[:3]),
            *(search_dicts(page) for page in results[3:]),  # type: ignore[arg-type]
            get_dicts(
                [
                    store.get(namespace, "a", refresh_ttl=True),
                    store.get(namespace, "b", refresh_ttl=False),
                    store.get(namespace, "a"),
                ]
            ),
            search_dicts(store.search(namespace, refresh_ttl=True)),
            search_dicts(store.search(namespace, refresh_ttl=False)),
            search_dicts(store.search(namespace)),
            search_dicts(store.search(namespace, query="refreshterm", refresh_ttl=True)),
            search_dicts(store.search(namespace, query="refreshterm", refresh_ttl=False)),
            search_dicts(store.search(namespace, query="refreshterm")),
        ]
        items = {key: item_dict(namespace, key, {"text": key}) for key in ("a", "b")}
        page = [{**items["a"], "score": None}, {**items["b"], "score": None}]
        ranked_page = [
            {**items[key_of[thought_id]], "score": score} for thought_id, score in ranked
        ]
        assert reads == [
            [items["a"], items["b"], None],
            page,
            page,
            ranked_page,
            ranked_page,
            [],
            [items["a"], items["b"], items["a"]],
            page,
            page,
            page,
            ranked_page,
            ranked_page,
            ranked_page,
        ]
        after = store._bridge.call_sync(lambda: whole_database(core_of(store)))
        assert after == before


def test_put_index_must_be_none_false_or_list_of_str(opened_store: EngravaStore) -> None:
    """Expected: a put with ``index=123`` (not None/False/list[str]) is refused, with the
    exact pinned message.

    Source: the put index domain -- None, False or a list of str.
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^put index must be None, False or a list of str, got 123$",
    ):
        opened_store.batch([PutOp(("ns",), "k", {"v": 1}, index=123)])  # type: ignore[arg-type]


def test_search_filter_must_be_a_mapping_or_none(opened_store: EngravaStore) -> None:
    """Expected: a search filter that is a plain string (not a mapping) is refused, with
    the exact pinned message.

    Source: "a search's filter is None or a mapping with str keys".
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^search filter must be a mapping with str keys or None, got 'not-a-mapping'$",
    ):
        opened_store.batch([SearchOp((), filter="not-a-mapping")])  # type: ignore[arg-type]


def test_search_filter_unsupported_operator_nested_inside_a_mapping_value_is_refused(
    opened_store: EngravaStore,
) -> None:
    """Expected: an unsupported operator nested TWO levels deep inside a plain (non-operator)
    mapping value is still refused -- the recursive walk must check the real nested value at
    every depth, not stop after the first nested level.

    Source: "search filter... nested operator mappings must use only the
    six recognized operator keys" -- applies at every depth the
    recursive walk reaches.
    """
    with pytest.raises(InvalidStoreOperationError):
        opened_store.batch([SearchOp((), filter={"a": {"b": {"$regex": "x"}}})])


def test_search_filter_unsupported_operator_nested_inside_a_list_value_is_refused(
    opened_store: EngravaStore,
) -> None:
    """Expected: an unsupported operator nested inside a list/tuple filter value is still
    refused.

    Source: same recursive-walk rule, the list/tuple branch.
    """
    with pytest.raises(InvalidStoreOperationError):
        opened_store.batch([SearchOp((), filter={"a": [{"$regex": "x"}]})])


def test_search_filter_with_unsupported_operator_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a filter using an operator outside the six recognized ones is refused.

    Source: the filter's operator domain is $eq/$ne/$gt/$gte/$lt/$lte only.
    """
    with pytest.raises(InvalidStoreOperationError):
        opened_store.batch([SearchOp((), filter={"n": {"$regex": "x"}})])


def test_search_filter_unsupported_operator_is_refused_through_a_non_dict_mapping(
    opened_store: EngravaStore,
) -> None:
    """Expected: an unsupported operator inside a non-dict Mapping (a UserDict, not a literal
    dict) is refused the same way a literal dict would be.

    Source: the filter's documented domain check names "a mapping", not a
    literal dict -- validated independently of which Mapping
    implementation a nested filter value happens to use.
    """
    from collections import UserDict

    with pytest.raises(InvalidStoreOperationError):
        opened_store.batch([SearchOp((), filter={"n": UserDict({"$regex": "x"})})])


def test_search_filter_top_level_dollar_field_is_a_field_name_not_an_operator(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a top-level filter key starting with "$" is accepted as a literal field
    name: a search filtering on it returns exactly the complete item whose own field of
    that name matches, not a refusal as an attempted (and unsupported) operator.

    Source: "a filter is an AND over its top-level keys" -- operators
    only ever apply one level below a field name; the top-level filter
    itself has no operator semantics at all, so a field literally named
    "$cost" is not mistaken for one.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("dollar",), "match", {"$cost": 5})
    opened_store.put(("dollar",), "other", {"$cost": 6})
    assert search_dicts(opened_store.search(("dollar",), filter={"$cost": 5})) == [
        search_item_dict(("dollar",), "match", {"$cost": 5})
    ]


@pytest.mark.parametrize(
    "mapping_type", [UserDict, MappingProxyType], ids=["userdict", "mappingproxy"]
)
def test_search_filter_accepts_a_non_dict_mapping_at_the_top_level(
    opened_store: EngravaStore,
    batch_clock: BatchClock,
    mapping_type: Callable[[dict[str, object]], Mapping[str, object]],
) -> None:
    """Expected: a search whose filter is a ``UserDict`` or a ``MappingProxyType`` (neither a
    ``dict`` subclass), holding one equality field and one operator mapping, is accepted and
    returns exactly the one complete item matching both.

    Source: "a search's filter is None or a mapping with str keys" -- a
    mapping, not only a literal dict; a filter is an AND over its
    top-level keys. Counter-state: the filter domain check requiring a
    ``dict``.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("flt",), "match", {"color": "red", "n": 2})
    opened_store.put(("flt",), "wrong_color", {"color": "blue", "n": 2})
    opened_store.put(("flt",), "too_small", {"color": "red", "n": 0})
    filter_ = mapping_type({"color": "red", "n": {"$gte": 1}})
    # LangGraph types a filter as a dict; any Mapping is what is being passed.
    assert search_dicts(
        opened_store.search(("flt",), filter=filter_)  # type: ignore[arg-type]
    ) == [search_item_dict(("flt",), "match", {"color": "red", "n": 2})]


def test_listing_match_type_must_be_prefix_or_suffix(opened_store: EngravaStore) -> None:
    """Expected: a listing match condition with an unrecognized match_type is refused, with
    the exact pinned message.

    Source: match_type is "prefix" or "suffix" only.
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^match_type must be 'prefix' or 'suffix', got 'contains'$",
    ):
        opened_store.batch(
            [
                ListNamespacesOp(
                    match_conditions=(MatchCondition(match_type="contains", path=("a",)),)  # type: ignore[arg-type]
                )
            ]
        )


def test_listing_match_condition_path_must_be_a_tuple_of_str(opened_store: EngravaStore) -> None:
    """Expected: a listing match condition whose path is not a tuple of str is refused,
    naming it as "a listing match condition path" through the shared namespace-shape
    check (not some other, dropped or wrong "what" label).

    Source: the shape rule applies through the same shared
    _require_namespace_shape helper every namespace-shaped value uses,
    naming itself "a listing match condition path".
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^a listing match condition path must be a tuple of str, got 'not-a-tuple'$",
    ):
        opened_store.batch(
            [
                ListNamespacesOp(
                    match_conditions=(
                        MatchCondition(match_type="prefix", path="not-a-tuple"),  # type: ignore[arg-type]
                    )
                )
            ]
        )


def test_listing_max_depth_must_be_non_negative(opened_store: EngravaStore) -> None:
    """Expected: a negative max_depth is refused, with the exact pinned message.

    Source: max_depth is a non-negative int or None.
    """
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^max_depth must be a non-negative int or None, got -1$",
    ):
        opened_store.batch([ListNamespacesOp(max_depth=-1)])


def test_listing_limit_and_offset_must_be_non_negative(opened_store: EngravaStore) -> None:
    """Expected: a negative limit or offset is refused, each with its own exact message.

    Source: listing limit/offset are non-negative ints.
    """
    with pytest.raises(
        InvalidStoreOperationError, match=r"^listing limit must be a non-negative int, got -1$"
    ):
        opened_store.batch([ListNamespacesOp(limit=-1)])
    with pytest.raises(
        InvalidStoreOperationError, match=r"^listing offset must be a non-negative int, got -1$"
    ):
        opened_store.batch([ListNamespacesOp(offset=-1)])


def test_namespace_shape_rejects_a_non_tuple_with_the_pinned_message(
    opened_store: EngravaStore,
) -> None:
    """Expected: a namespace (or namespace_prefix) that is a list, not a tuple of str, is
    refused with the pinned "must be a tuple of str" message -- for get, search and put
    alike, each its own call site into the same shared check.

    Source: namespaces and search prefixes are tuples of str, checked by
    _require_namespace_shape / _is_tuple_of_str directly (LangGraph's
    own Op types are plain NamedTuples with no runtime enforcement of
    their own type hints, so a caller passing a list instead of a tuple
    reaches this adapter's own check).
    """
    with pytest.raises(
        InvalidStoreOperationError, match=r"^a get namespace must be a tuple of str, got \['ns'\]$"
    ):
        opened_store.batch([GetOp(["ns"], "k")])  # type: ignore[arg-type]
    with pytest.raises(
        InvalidStoreOperationError,
        match=r"^a search namespace_prefix must be a tuple of str, got \['ns'\]$",
    ):
        opened_store.batch([SearchOp(["ns"])])  # type: ignore[arg-type]
    with pytest.raises(
        InvalidStoreOperationError, match=r"^a put namespace must be a tuple of str, got \['ns'\]$"
    ):
        opened_store.batch([PutOp(["ns"], "k", {"v": 1})])  # type: ignore[arg-type]


def test_get_key_must_be_a_str(opened_store: EngravaStore) -> None:
    """Expected: a GetOp whose key is not a str is refused, with the exact pinned message.

    Source: a get key must be a str.
    """
    with pytest.raises(InvalidStoreOperationError, match=r"^a get key must be a str, got 123$"):
        opened_store.batch([GetOp(("ns",), 123)])  # type: ignore[arg-type]


def test_unsupported_op_type_is_refused(opened_store: EngravaStore) -> None:
    """Expected: an op that is none of Get/Search/List/Put is refused, naming its real type.

    Source: validate_batch's own exhaustive dispatch.
    """

    class _NotAnOp:
        pass

    with pytest.raises(InvalidStoreOperationError, match=r"^unsupported operation type: _NotAnOp$"):
        opened_store.batch([_NotAnOp()])  # type: ignore[list-item]


def test_search_query_must_be_a_str_or_none(opened_store: EngravaStore) -> None:
    """Expected: a SearchOp whose query is neither a str nor None is refused, with the
    exact pinned message.

    Source: search query must be a str or None.
    """
    with pytest.raises(
        InvalidStoreOperationError, match=r"^search query must be a str or None, got 123$"
    ):
        opened_store.batch([SearchOp((), query=123)])  # type: ignore[arg-type]


def test_search_offset_must_be_non_negative(opened_store: EngravaStore) -> None:
    """Expected: a negative search offset is refused, with the exact pinned message.

    Source: search limit/offset are non-negative ints.
    """
    with pytest.raises(
        InvalidStoreOperationError, match=r"^search offset must be a non-negative int, got -1$"
    ):
        opened_store.batch([SearchOp((), offset=-1)])


def test_search_limit_must_be_non_negative(opened_store: EngravaStore) -> None:
    """Expected: a negative search limit is refused, with the exact pinned message.

    Source: search limit/offset are non-negative ints.
    """
    with pytest.raises(
        InvalidStoreOperationError, match=r"^search limit must be a non-negative int, got -1$"
    ):
        opened_store.batch([SearchOp((), limit=-1)])


@pytest.mark.parametrize(
    ("op", "message"),
    [
        (SearchOp((), limit=True), "search limit must be a non-negative int, got True"),
        (SearchOp((), offset=False), "search offset must be a non-negative int, got False"),
        (ListNamespacesOp(limit=True), "listing limit must be a non-negative int, got True"),
        (ListNamespacesOp(offset=False), "listing offset must be a non-negative int, got False"),
        (
            ListNamespacesOp(max_depth=True),
            "max_depth must be a non-negative int or None, got True",
        ),
    ],
    ids=["search_limit", "search_offset", "listing_limit", "listing_offset", "max_depth"],
)
def test_a_bool_is_refused_where_a_non_negative_int_is_required(
    opened_store: EngravaStore, op: SearchOp | ListNamespacesOp, message: str
) -> None:
    """Expected: a bool -- an ``int`` subclass -- given as a search or listing limit or
    offset, or as a listing ``max_depth``, is refused with that field's own exact message,
    and the batch reaches the core at no entry point.

    Source: search and listing limit/offset are non-negative ints, max_depth
    a non-negative int or None; the adapter's own non-negative-int check
    excludes bool. Counter-state: that check without its bool exclusion.
    """
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match=f"^{re.escape(message)}$"),
    ):
        opened_store.batch([op])
    assert access.as_dict() == NO_CORE_ACCESS


def test_a_set_value_is_refused_with_nothing_written(opened_store: EngravaStore) -> None:
    """Expected: a set-valued field is refused with InvalidStoreOperationError, and the batch
    reached the core at no entry point (no SQL statement, no core call, no write-lock entry).

    Source: normalize_value's domain, checked before the store is
    touched.
    """
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(InvalidStoreOperationError, match=r"^value contains an unsupported type"),
    ):
        opened_store.batch([PutOp(("ns",), "k", {"s": {1, 2}})])
    assert access.as_dict() == NO_CORE_ACCESS


def test_nan_value_is_refused(opened_store: EngravaStore) -> None:
    """Expected: a NaN leaf is refused.

    Source: normalize_value's codec (allow_nan=False).
    """
    with pytest.raises(InvalidStoreOperationError):
        opened_store.batch([PutOp(("ns",), "k", {"n": math.nan})])
