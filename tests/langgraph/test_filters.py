"""Filters: a property test against InMemoryStore, plus each named difference."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from langgraph.store.memory import InMemoryStore

from tests.langgraph.conftest import search_dicts, search_item_dict

if TYPE_CHECKING:
    from collections.abc import Iterator

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration

# -- the agreement domain: values and filters where EngravaStore and
# InMemoryStore are both specified to agree. Booleans, missing
# fields and non-numeric values are excluded from the *generated*
# property test; each is asserted as its own named difference below,
# never silently inside the generator.

_FIELD_NAMES = ("a", "b", "c")

_scalar_values = st.one_of(
    st.text(alphabet=st.characters(blacklist_categories=["Cs"]), max_size=8),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False),
)

_numeric_values = st.one_of(
    st.integers(min_value=-1000, max_value=1000),
    st.floats(min_value=-1000, max_value=1000, allow_nan=False, allow_infinity=False),
)

_item_values = st.fixed_dictionaries(
    {name: st.one_of(_scalar_values, st.none()) for name in _FIELD_NAMES}
)

_equality_or_containment_filters = st.fixed_dictionaries(
    {},
    optional={name: st.one_of(_scalar_values, st.none()) for name in _FIELD_NAMES},
)

# Ordering operators are only in the agreement domain when the targeted
# field is present and numeric on both sides: InMemoryStore itself
# raises for a missing/None/non-numeric field or an operand, rather than
# disagreeing on a match -- those are each their own named difference,
# asserted separately below, never generated here.
_ordering_values = st.fixed_dictionaries(dict.fromkeys(_FIELD_NAMES, _numeric_values))
_ordering_filters = st.fixed_dictionaries(
    {},
    optional={
        name: st.dictionaries(
            st.sampled_from(["$eq", "$ne", "$gt", "$gte", "$lt", "$lte"]),
            _numeric_values,
            min_size=1,
            max_size=1,
        )
        for name in _FIELD_NAMES
    },
)


def _match_both(value: dict[str, object], filter_: dict[str, object]) -> tuple[bool, bool]:
    """``(the adapter's own match, InMemoryStore's own match)`` for one value and filter."""
    from engrava_integrations.langgraph import _filters

    oracle = InMemoryStore()
    oracle.put(("f",), "k", value)
    oracle_matches = len(oracle.search(("f",), filter=filter_)) == 1
    return _filters.matches(value, filter_), oracle_matches


@given(value=_item_values, filter_=_equality_or_containment_filters)
@settings(max_examples=300, derandomize=True)
def test_equality_and_containment_filters_agree_with_inmemorystore(
    value: dict[str, object], filter_: dict[str, object]
) -> None:
    """Expected: for every generated value and equality/containment filter, the adapter's
    own match equals InMemoryStore's own public search() match.

    Source: a property test against InMemoryStore (one item per
    example, a fresh in-memory oracle -- no disk I/O, so 300 examples
    run fast), over values that may hold strings, numbers or None.
    """
    adapter_matches, oracle_matches = _match_both(value, filter_)
    assert adapter_matches == oracle_matches


@given(value=_ordering_values, filter_=_ordering_filters)
@settings(max_examples=300, derandomize=True)
def test_ordering_operator_filters_agree_with_inmemorystore_when_both_sides_are_numeric(
    value: dict[str, object], filter_: dict[str, object]
) -> None:
    """Expected: for every generated numeric value and $gt/$gte/$lt/$lte/$eq/$ne filter, the
    adapter's own match equals InMemoryStore's own public search() match.

    Source: same property, restricted to the domain where both stores
    are specified to agree on ordering operators -- every field present
    and numeric. A missing/None/non-numeric field, and a boolean value,
    are each their own documented difference, asserted separately below
    (InMemoryStore itself raises for a missing, None or non-numeric
    field rather than disagreeing on a match, and compares a boolean
    numerically, as 0.0 or 1.0).
    """
    adapter_matches, oracle_matches = _match_both(value, filter_)
    assert adapter_matches == oracle_matches


def test_missing_field_under_ordering_operator_does_not_match(
    opened_store: EngravaStore,
) -> None:
    """Expected: with a missing field under ``$gt``, the adapter's search returns ``[]`` (the
    item does not match), where InMemoryStore's own search of the same item raises TypeError.

    Source: documented difference -- "where InMemoryStore raises (a
    missing field, None, or a value float() cannot convert under an
    ordering operator), the adapter treats that item as not matching."
    """
    oracle = InMemoryStore()
    oracle.put(("diff",), "k", {"other": 1})
    with pytest.raises(TypeError):
        oracle.search(("diff",), filter={"n": {"$gt": 0}})
    opened_store.put(("diff",), "k", {"other": 1})
    assert opened_store.search(("diff",), filter={"n": {"$gt": 0}}) == []


def test_none_field_under_ordering_operator_does_not_match(
    opened_store: EngravaStore,
) -> None:
    """Expected: with a None field under ``$gt``, the adapter's search returns ``[]`` (the item
    does not match), where InMemoryStore's own search of the same item raises TypeError.

    Source: documented difference -- "where InMemoryStore raises (a
    missing field, None, or a value float() cannot convert under an
    ordering operator), the adapter treats that item as not matching."
    """
    oracle = InMemoryStore()
    oracle.put(("diff",), "k", {"n": None})
    with pytest.raises(TypeError):
        oracle.search(("diff",), filter={"n": {"$gt": 0}})
    opened_store.put(("diff",), "k", {"n": None})
    assert opened_store.search(("diff",), filter={"n": {"$gt": 0}}) == []


def test_non_numeric_string_under_ordering_operator_does_not_match(
    opened_store: EngravaStore,
) -> None:
    """Expected: with a non-numeric string field under ``$gt``, the adapter's search returns
    ``[]`` (the item does not match), where InMemoryStore's own search of the same item
    raises ValueError.

    Source: documented difference -- "where InMemoryStore raises (a
    missing field, None, or a value float() cannot convert under an
    ordering operator), the adapter treats that item as not matching."
    """
    oracle = InMemoryStore()
    oracle.put(("diff",), "k", {"n": "not-a-number"})
    with pytest.raises(ValueError):
        oracle.search(("diff",), filter={"n": {"$gt": 0}})
    opened_store.put(("diff",), "k", {"n": "not-a-number"})
    assert opened_store.search(("diff",), filter={"n": {"$gt": 0}}) == []


def test_boolean_never_satisfies_an_ordering_operator(opened_store: EngravaStore) -> None:
    """Expected: with True and False values under ``$gte: 0``, the adapter's search returns
    ``[]``, where InMemoryStore's own search of the same items matches both (it converts them
    to 1.0 and 0.0).

    Source: "booleans never satisfy an ordering operator (InMemoryStore
    converts them to 0.0 and 1.0)."
    """
    oracle = InMemoryStore()
    oracle.put(("diff",), "true_item", {"n": True})
    oracle.put(("diff",), "false_item", {"n": False})
    assert sorted(r.key for r in oracle.search(("diff",), filter={"n": {"$gte": 0}})) == [
        "false_item",
        "true_item",
    ]
    opened_store.put(("diff",), "true_item", {"n": True})
    opened_store.put(("diff",), "false_item", {"n": False})
    assert opened_store.search(("diff",), filter={"n": {"$gte": 0}}) == []


def test_numeric_string_converts_under_ordering_operator(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: an item whose field is the numeric string "5" satisfies ``$gt: 1``: the search
    returns exactly that complete item, as InMemoryStore converts it too.

    Source: "Numeric strings convert, as in InMemoryStore."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("diff",), "k", {"n": "5"})
    assert search_dicts(opened_store.search(("diff",), filter={"n": {"$gt": 1}})) == [
        search_item_dict(("diff",), "k", {"n": "5"}),
    ]


def test_nested_missing_key_reads_as_none(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a nested filter ``{"nested": {"x": None}}`` returns exactly the complete items
    whose nested "x" is missing or explicitly null (key order), not the one whose "x" is 1 --
    a missing NESTED key reads as None, matching InMemoryStore's own recursive
    ``item_value.get(k)``.

    Source: "a missing key reads as None" -- the filter's documented
    containment rule states this once, applying at every depth the
    recursive containment check reaches, not only at the top level.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("nestmiss",), "missing", {"nested": {}})
    opened_store.put(("nestmiss",), "explicit_null", {"nested": {"x": None}})
    opened_store.put(("nestmiss",), "non_null", {"nested": {"x": 1}})
    assert search_dicts(opened_store.search(("nestmiss",), filter={"nested": {"x": None}})) == [
        search_item_dict(("nestmiss",), "explicit_null", {"nested": {"x": None}}),
        search_item_dict(("nestmiss",), "missing", {"nested": {}}),
    ]


def test_top_level_missing_key_reads_as_none(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: an equality filter ``{"n": None}`` returns exactly the complete items whose
    top-level "n" is missing or explicitly null (key order), not the one whose "n" is 1 -- a
    missing TOP-LEVEL key reads as None.

    Source: "a missing top-level key reads as None" -- a stored value
    that OMITS the field entirely, against a plain equality (not
    ordering) filter for it.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("topmiss",), "missing", {"other": 1})
    opened_store.put(("topmiss",), "explicit_null", {"n": None, "other": 1})
    opened_store.put(("topmiss",), "non_null", {"n": 1, "other": 1})
    assert search_dicts(opened_store.search(("topmiss",), filter={"n": None})) == [
        search_item_dict(("topmiss",), "explicit_null", {"n": None, "other": 1}),
        search_item_dict(("topmiss",), "missing", {"other": 1}),
    ]


def test_nested_filter_against_a_non_dict_item_value_never_matches(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a nested filter ``{"nested": {"x": 1}}`` returns exactly the complete item whose
    "nested" is a dict holding x=1, not the one whose "nested" is a plain string -- a non-dict
    item value is not treated as if every nested key were missing.

    Source: the recursive containment check's own "if not
    isinstance(item_value, dict): return False" branch.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("nestnotdict",), "not_a_dict", {"nested": "just a string"})
    opened_store.put(("nestnotdict",), "is_a_dict", {"nested": {"x": 1}})
    assert search_dicts(opened_store.search(("nestnotdict",), filter={"nested": {"x": 1}})) == [
        search_item_dict(("nestnotdict",), "is_a_dict", {"nested": {"x": 1}}),
    ]


def test_ordering_operator_on_an_unconvertible_huge_int_does_not_match(
    opened_store: EngravaStore,
) -> None:
    """Expected: an admitted integer too large for float() to represent fails the ordering
    comparison, exactly like any other non-numeric value -- not a raised OverflowError.

    Source: the same "a value float() cannot convert under an ordering
    operator" difference the filter's documented ordering rule states for
    a non-numeric string, extended to the case float() itself raises
    instead of returning cleanly.
    """
    huge = 10**400
    opened_store.put(("hugeint",), "k", {"n": huge})
    assert opened_store.search(("hugeint",), filter={"n": {"$gt": 1}}) == []


def test_containment_nested_dict_filter(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a nested dict filter (no $ keys) returns exactly the complete item whose nested
    dict contains a=1 (its extra key b allowed), not the one whose a is 2.

    Source: "any other dict filter value requires a dict item value and
    every filter key must match recursively (containment -- extra item
    keys are allowed)."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("cont",), "match", {"nested": {"a": 1, "b": 2}})
    opened_store.put(("cont",), "nomatch", {"nested": {"a": 2}})
    assert search_dicts(opened_store.search(("cont",), filter={"nested": {"a": 1}})) == [
        search_item_dict(("cont",), "match", {"nested": {"a": 1, "b": 2}}),
    ]


def test_list_operand_elementwise_with_nested_containment(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a list filter value returns exactly the complete items holding an equal-length
    list whose elements match one by one, with recursive CONTAINMENT (not ``==``) at a nested
    dict element -- "match" and "match_extra_key" (key order), not the wrong-length or
    wrong-value ones.

    Source: "a list or tuple filter value requires a list item value of
    equal length, compared element by element with these same rules
    (nested containment inside them)." ``match_extra_key``'s nested
    element carries a key the filter element does not -- only
    containment (not ``==``) still matches it.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("list",), "match", {"items": [{"a": 1}, 2]})
    opened_store.put(("list",), "match_extra_key", {"items": [{"a": 1, "b": 99}, 2]})
    opened_store.put(("list",), "wrong_length", {"items": [{"a": 1}]})
    opened_store.put(("list",), "wrong_value", {"items": [{"a": 2}, 2]})
    assert search_dicts(opened_store.search(("list",), filter={"items": [{"a": 1}, 2]})) == [
        search_item_dict(("list",), "match", {"items": [{"a": 1}, 2]}),
        search_item_dict(("list",), "match_extra_key", {"items": [{"a": 1, "b": 99}, 2]}),
    ]


def test_tuple_operand_elementwise_with_nested_containment(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a TUPLE filter value returns exactly the same complete items a list one does --
    "match" and "match_extra_key" (key order) -- compared element by element with recursive
    containment at the nested dict element.

    Source: the same clause as the list case above names "a list OR
    tuple filter value" explicitly; a filter implementation that
    checked ``isinstance(filter_value, list)`` only would treat a tuple
    operand as plain ``==`` instead.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("tup",), "match", {"items": [{"a": 1}, 2]})
    opened_store.put(("tup",), "match_extra_key", {"items": [{"a": 1, "b": 99}, 2]})
    opened_store.put(("tup",), "wrong_length", {"items": [{"a": 1}]})
    opened_store.put(("tup",), "wrong_value", {"items": [{"a": 2}, 2]})
    assert search_dicts(opened_store.search(("tup",), filter={"items": ({"a": 1}, 2)})) == [
        search_item_dict(("tup",), "match", {"items": [{"a": 1}, 2]}),
        search_item_dict(("tup",), "match_extra_key", {"items": [{"a": 1, "b": 99}, 2]}),
    ]


class _TruncatedIterationList(list):  # type: ignore[type-arg]
    """A ``list`` whose own ``__len__`` disagrees with how many elements it really
    yields -- exactly the shape InMemoryStore's own ``_compare_values`` tolerates
    (``zip(..., strict=False)`` never raises on this, it just zips as many pairs as
    actually exist) and ``strict=True`` cannot: a real iteration-count check, run
    AFTER the length check already passed (both sides report length 2, so that
    check alone cannot tell the two zip modes apart), that ``strict=True`` performs
    and ``strict=False`` does not.
    """

    def __len__(self) -> int:
        return 2

    def __iter__(self) -> Iterator[object]:
        yield "only-one"


def test_list_comparison_tolerates_a_length_that_disagrees_with_real_iteration() -> None:
    """Expected: a list-like item value whose __len__ overstates its real iteration
    count is compared element-wise over however many elements actually zip, the same
    way InMemoryStore's own _compare_values (zip(..., strict=False)) does -- not a
    raised ValueError, which strict=True would produce here even though the length
    check just above it already sees both sides' reported lengths as equal.

    Source: "a list or tuple filter value requires a list item value of
    equal length, compared element by element" -- that equal-length
    check uses each side's own __len__, which this truncated-iteration
    subclass can satisfy while still disagreeing with its own real
    iteration count; strict=True's own, separate iteration-count check
    would raise ValueError for exactly this input, which InMemoryStore's
    own oracle never does.
    """
    from engrava_integrations.langgraph import _filters

    item_value = _TruncatedIterationList(["only-one"])
    # Both sides report length 2 to the len() check above zip; only the
    # real iteration (one element for item_value) actually differs.
    filter_value = ["only-one", "unchecked"]
    assert _filters._compare(item_value, filter_value) is True


class _PlainMapping(Mapping[str, object]):
    """A real ``collections.abc.Mapping`` that is NOT a ``dict`` subclass -- unlike
    ``OrderedDict``, which is. Inherits from ``Mapping`` (not merely duck-typed) so
    ``isinstance(_PlainMapping(...), Mapping)`` is actually ``True``, matching what
    this test's own docstring claims to exercise."""

    def __init__(self, data: dict[str, object]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> object:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _PlainMapping) and self._data == other._data

    def __hash__(self) -> int:
        return hash(tuple(sorted(self._data.items())))


def test_non_dict_mapping_operand_is_plain_equality(opened_store: EngravaStore) -> None:
    """Expected: a non-dict Mapping filter value is compared with plain ==, not containment.

    Source: "anything else -- including a non-dict mapping -- is ==,
    exactly as InMemoryStore tests isinstance(filter_value, dict)." A
    real dict item value never equals a ``_PlainMapping`` instance under
    plain ``==``, so this only passes if containment (which WOULD match)
    is never attempted.
    """
    opened_store.put(("nondict",), "k", {"nested": {"a": 1}})
    results = opened_store.search(("nondict",), filter={"nested": _PlainMapping({"a": 1})})
    assert results == []
