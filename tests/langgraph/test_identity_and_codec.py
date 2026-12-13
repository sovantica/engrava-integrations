"""Identity and codec vectors: the frozen mapping, pinned against failure."""

from __future__ import annotations

import math
import sys
from collections import OrderedDict, UserDict, UserList, namedtuple
from collections.abc import Mapping
from datetime import timedelta
from decimal import Decimal
from enum import IntEnum
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import pytest
from langgraph.store.base import GetOp

from engrava_integrations.langgraph import _mapping
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    FIXED_INSTANT_TEXT,
    get_dicts,
    item_dict,
    search_dicts,
    search_item_dict,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

# -- identity: frozen test vectors, each a (namespace, key, expected uuid5) triple.
# Expected values are computed independently here, from the frozen
# namespace UUID and the frozen JSON encoding -- not read from the module
# under test -- so a change to either the namespace constant or the
# encoding shows up as a wrong literal, not a self-confirming match.
_IDENTITY_NAMESPACE = "c50e5a30-8a8f-4d12-ac14-5388b7539933"


def _expected_id(namespace: list[str], key: str) -> str:
    import json
    from uuid import (  # noqa: F401 -- NAMESPACE_DNS unused, keeps uuid import local
        NAMESPACE_DNS,
        UUID,
        uuid5,
    )

    payload = json.dumps(["item", namespace, key], ensure_ascii=False, separators=(",", ":"))
    return str(uuid5(UUID(_IDENTITY_NAMESPACE), payload))


IDENTITY_VECTORS: list[tuple[list[str], str]] = [
    (["a"], "k"),
    ([f"l{i}" for i in range(32)], "k"),
    (["a"], ""),
    (["", "b"], "k"),
    (["a.b"], "k"),
    (['a"b'], "k"),
    (["a\\b"], "k"),
    (["a,b"], "k"),
    (["a[b"], "k"),
    (["a]b"], "k"),
    (["café", "日本語"], "k"),
    (["a", "b"], "c"),
    (["ab"], "c"),
]


@pytest.mark.parametrize(("namespace", "key"), IDENTITY_VECTORS)
def test_thought_id_matches_independently_computed_vector(namespace: list[str], key: str) -> None:
    """A pinned identity vector.

    Expected: ``_mapping.thought_id`` returns exactly the uuid5 computed
    here from the frozen namespace constant and frozen JSON encoding, for
    every vector in the frozen table (32-label namespace, empty key, an
    empty label, labels containing each of ``.\"\\,[]``, non-ASCII text,
    and two namespace/key pairs whose naive string concatenation would
    collide).
    Source: engrava_integrations.langgraph._mapping.thought_id; the
    expected value is computed independently in this test file.
    """
    assert _mapping.thought_id(tuple(namespace), key) == _expected_id(namespace, key)


def test_collision_pairs_are_distinct() -> None:
    """Two (namespace, key) pairs that actually collide under naive concatenation --
    ``"".join(namespace) + key`` -- must not collide, and must match frozen expected ids.

    ``("a", "b"), "c"`` and ``("ab",), "c"`` both concatenate to the literal string
    ``"abc"``, so a naive scheme would equate them -- executed directly below, as part
    of this test, not merely asserted about. The expected ids are pinned as literals
    (not computed through the same JSON encoding the implementation uses), so that an
    implementation using naive concatenation -- which would still make the
    two sides of ``!=`` equal to EACH OTHER, just not to these literals -- is caught too.

    Expected: ``thought_id(("a","b"), "c") != thought_id(("ab",), "c")``, and each
    equals its frozen literal.
    Source: engrava_integrations.langgraph._mapping.thought_id.
    """
    namespace_a, key_a = ("a", "b"), "c"
    namespace_b, key_b = ("ab",), "c"
    naive_first = "".join(namespace_a) + key_a
    naive_second = "".join(namespace_b) + key_b
    assert naive_first == naive_second == "abc", "the chosen pair must actually collide"

    first = _mapping.thought_id(namespace_a, key_a)
    second = _mapping.thought_id(namespace_b, key_b)
    assert first != second
    assert first == "d1252995-e78f-57c7-a9fe-0197b24b14a8"
    assert second == "b5bf4b64-2197-5a75-b161-7ac7ad8d33bb"


# -- codec: normalization and round-trip vectors.


def _container_types(node: object) -> list[str]:
    """The type name of every mapping and sequence in ``node``, depth first, in order."""
    if isinstance(node, str) or not isinstance(node, Mapping | tuple | list):
        return []
    names = [type(node).__name__]
    children = node.values() if isinstance(node, Mapping) else node
    for child in children:
        names.extend(_container_types(child))
    return names


def _normalized_with_container_types(
    value: Mapping[str, object],
) -> tuple[dict[str, object], list[str]]:
    """``normalize_value(value)`` and the type name of every container in it, depth first."""
    normalized = _mapping.normalize_value(value)
    return normalized, _container_types(normalized)


#: Values holding mappings outside ``dict``'s own hierarchy (``UserDict``,
#: ``MappingProxyType``) and a ``dict`` subclass (``OrderedDict``), each at
#: the top level, nested in a sequence and nested in a mapping, with the
#: exact plain value each must normalize to, written out by hand.
_MAPPING_SHAPES: list[tuple[str, Mapping[str, object], dict[str, object], list[str]]] = [
    (
        "ordereddict",
        OrderedDict([("a", 1), ("b", (1, 2, OrderedDict([("c", None)])))]),
        {"a": 1, "b": [1, 2, {"c": None}]},
        ["dict", "list", "dict"],
    ),
    (
        "userdict_top_level",
        UserDict(
            {"z": [MappingProxyType({"m": None})], "a": UserDict({"y": (1, "t")})},
        ),
        {"z": [{"m": None}], "a": {"y": [1, "t"]}},
        ["dict", "list", "dict", "dict", "list"],
    ),
    (
        "mappingproxy_top_level",
        MappingProxyType(
            {"b": MappingProxyType({"y": True}), "a": (UserDict({"x": "t"}),)},
        ),
        {"b": {"y": True}, "a": [{"x": "t"}]},
        ["dict", "dict", "list", "dict"],
    ),
]


@pytest.mark.parametrize(
    ("value", "expected", "expected_types"),
    [(value, expected, types) for _name, value, expected, types in _MAPPING_SHAPES],
    ids=[name for name, _value, _expected, _types in _MAPPING_SHAPES],
)
def test_normalize_value_converts_nested_mapping_and_tuple(
    value: Mapping[str, object], expected: dict[str, object], expected_types: list[str]
) -> None:
    """Expected: normalizing a value whose mappings are a ``UserDict``, a
    ``MappingProxyType`` (neither a ``dict`` subclass) or an ``OrderedDict``, at the top
    level, inside a sequence and inside a mapping, returns the hand-written plain value --
    every mapping a plain ``dict`` and every tuple a ``list``, depth first in that order.

    Source: engrava_integrations.langgraph._mapping.normalize_value ("every
    ``Mapping`` at any depth becomes a ``dict``... every ``tuple`` becomes a
    ``list``"). Counter-state: both normalizers testing ``isinstance(value,
    dict)`` where the Mapping check stands (an ``OrderedDict`` still
    passes; the other two are refused).
    """
    assert _normalized_with_container_types(value) == (expected, expected_types)


@pytest.mark.parametrize(
    "mapping_type",
    [OrderedDict, UserDict, lambda pairs: MappingProxyType(dict(pairs))],
    ids=["ordereddict", "userdict", "mappingproxy"],
)
def test_normalize_value_preserves_mapping_iteration_order(
    mapping_type: Callable[[list[tuple[str, int]]], Mapping[str, int]],
) -> None:
    """Expected: the normalized dict's key order is the source mapping's own iteration order
    (``z`` before ``a``), for an ``OrderedDict``, a ``UserDict`` and a ``MappingProxyType``.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    assert list(_mapping.normalize_value(mapping_type([("z", 1), ("a", 2)])).items()) == [
        ("z", 1),
        ("a", 2),
    ]


_Pair = namedtuple("_Pair", ["first", "second"])  # noqa: PYI024 -- a tuple subclass fixture


class _Text(str):
    """A ``str`` subclass, admitted wherever ``str`` is."""

    __slots__ = ()


class _Level(IntEnum):
    """An ``int`` subclass, admitted wherever ``int`` is."""

    HIGH = 3


class _Ratio(float):
    """A ``float`` subclass, admitted wherever ``float`` is."""

    __slots__ = ()


#: Codec vectors: a value, and the exact text ``frozen_json`` must encode its normalized
#: form to -- written out by hand (compact separators, non-ASCII kept literal, a negative
#: zero keeping its sign), never produced by an encoder.
_CODEC_VECTORS: list[tuple[str, Mapping[str, object], str]] = [
    ("unicode", {"s": "héllo wörld 日本語"}, '{"s":"héllo wörld 日本語"}'),
    ("large_int", {"big": 10**18}, '{"big":1000000000000000000}'),
    ("negative_int", {"neg": -42}, '{"neg":-42}'),
    ("negative_zero", {"negzero": -0.0}, '{"negzero":-0.0}'),
    ("float", {"f": 1.5e-7}, '{"f":1.5e-07}'),
    ("empty_string", {"empty": ""}, '{"empty":""}'),
    (
        "nested",
        {"nested": {"deep": {"deeper": [1, 2, 3]}}},
        '{"nested":{"deep":{"deeper":[1,2,3]}}}',
    ),
    (
        "mapping_and_tuple",
        OrderedDict([("z", (1, None)), ("a", True)]),
        '{"z":[1,null],"a":true}',
    ),
    (
        "userdict_top_level_mappingproxy_nested",
        UserDict({"z": [MappingProxyType({"m": None})], "a": MappingProxyType({"y": (1, "t")})}),
        '{"z":[{"m":null}],"a":{"y":[1,"t"]}}',
    ),
    (
        "mappingproxy_top_level_userdict_nested",
        MappingProxyType({"b": UserDict({"y": False}), "a": [UserDict({"x": "t"})]}),
        '{"b":{"y":false},"a":[{"x":"t"}]}',
    ),
    ("namedtuple_as_list", {"p": _Pair(1, "x")}, '{"p":[1,"x"]}'),
    ("str_subclass_key_and_leaf", {_Text("k"): _Text("v")}, '{"k":"v"}'),
    ("int_and_float_subclass_leaves", {"i": _Level.HIGH, "f": _Ratio(0.5)}, '{"i":3,"f":0.5}'),
]


@pytest.mark.parametrize(
    ("value", "expected_text"),
    [(value, text) for _name, value, text in _CODEC_VECTORS],
    ids=[name for name, _value, _text in _CODEC_VECTORS],
)
def test_frozen_json_encodes_each_normalized_vector_to_its_expected_text(
    value: Mapping[str, object], expected_text: str
) -> None:
    """Expected: ``frozen_json`` of each vector's normalized value is exactly the vector's
    own expected text -- compact separators, a nested mapping's own key order, a tuple as a
    list, non-ASCII text literal, ``-0.0`` with its sign; a ``UserDict`` or
    ``MappingProxyType`` at the top level, inside a list and inside a mapping encodes as a
    JSON object; a namedtuple as an array; a ``str``, ``int`` (``IntEnum``) or ``float``
    subclass key or leaf as its plain value.

    Source: engrava_integrations.langgraph._mapping.frozen_json
    (``json.dumps(x, ensure_ascii=False, separators=(",", ":"),
    allow_nan=False)``) over normalize_value's output. A round trip
    alone cannot see an encoding difference: ``json.loads`` decodes an
    escaped and a literal string, ``0.0`` and ``-0.0``, to equal objects.
    Counter-states: both normalizers testing ``isinstance(value, dict)``
    where the Mapping check stands; a leaf, a key or a sequence tested by
    its exact builtin type where ``isinstance`` stands.
    """
    assert _mapping.frozen_json(_mapping.normalize_value(value)) == expected_text


def test_negative_zero_is_written_as_minus_zero_and_read_back_negative(
    opened_store: EngravaStore,
) -> None:
    """Expected: a put of ``{"negzero": -0.0}`` stores ``value_json`` text exactly
    ``{"negzero":-0.0}``, and a get returns a value whose ``negzero`` has a negative sign
    (``math.copysign(1.0, x) == -1.0``).

    Source: "codec vectors for... -0.0" (the frozen codec keeps it;
    ``-0.0 == 0.0`` in Python, so an equality check alone cannot tell a
    lost sign). Counter-states: a normalizer that turns ``-0.0`` into
    ``0.0`` (the stored text loses the sign), and a decoder that does
    (the stored text keeps it, the read value does not).
    """
    import json

    from engrava import MindQLCommand, MindQLQuery

    from tests.langgraph.conftest import core_of

    namespace, key = ("codec",), "negzero"
    opened_store.put(namespace, key, {"negzero": -0.0})
    thought_id = _mapping.thought_id(namespace, key)

    async def _stored_value_json() -> str:
        result = await core_of(opened_store).execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT metadata_json FROM thought WHERE thought_id = ?",
                select_params=(thought_id,),
            )
        )
        metadata = json.loads(str(result.rows[0]["metadata_json"]))
        return str(metadata["engrava_integrations"]["value_json"])

    assert opened_store._bridge.call_sync(_stored_value_json) == '{"negzero":-0.0}'
    item = opened_store.get(namespace, key)
    assert math.copysign(1.0, item.value["negzero"]) == -1.0  # type: ignore[union-attr]


def test_frozen_json_keeps_non_ascii_characters_literal() -> None:
    """Expected: frozen_json's own ``ensure_ascii=False`` keeps non-ASCII characters literal
    in the encoded text itself -- never escaped to ``\\uXXXX`` sequences.

    Source: engrava_integrations.langgraph._mapping.frozen_json
    (``ensure_ascii=False``). A round-trip check,
    ``json.loads(encoded) == normalized``, cannot see ``ensure_ascii``
    either way: ``json.loads`` decodes an escaped and an unescaped
    encoding of the same string to the identical Python object, so the
    round trip holds with ``ensure_ascii=True`` as well. This compares
    the actual encoded text against an independently written literal
    instead.
    """
    value = {"s": "héllo wörld 日本語"}
    normalized = _mapping.normalize_value(value)
    encoded = _mapping.frozen_json(normalized)
    # Independently written out -- frozen_json's own real separators
    # (",", ":"), no escaping -- not produced by calling frozen_json
    # again or by decoding and re-comparing.
    expected = '{"s":"héllo wörld 日本語"}'
    assert encoded == expected


def test_normalize_value_refuses_a_set() -> None:
    """Expected: a ``set`` leaf is refused, never coerced, naming its real type in the message.

    Source: engrava_integrations.langgraph._mapping.normalize_value /
    ValueDomainError.
    """
    with pytest.raises(
        _mapping.ValueDomainError, match=r"^value contains an unsupported type: set$"
    ):
        _mapping.normalize_value({"s": {1, 2, 3}})


@pytest.mark.parametrize(
    ("leaf", "type_name"),
    [
        (UserList([1]), "UserList"),
        (range(2), "range"),
        (Decimal("1.5"), "Decimal"),
        (Fraction(1, 2), "Fraction"),
    ],
    ids=["userlist", "range", "decimal", "fraction"],
)
def test_normalize_value_refuses_a_sequence_or_number_outside_the_admitted_types(
    leaf: object, type_name: str
) -> None:
    """Expected: a sequence that is neither a tuple nor a list (``UserList``, ``range``)
    and a number that is neither a bool, int nor float (``Decimal``, ``Fraction``) are
    refused at the walk itself, naming the real type -- never converted to a list, never
    passed on to the encoder.

    Source: engrava_integrations.langgraph._mapping.normalize_value
    ("nothing else is converted"; leaves are None/bool/int/finite
    float/str). Counter-state: the walk admitting any non-string Sequence
    as a list and any ``numbers.Number`` as a leaf.
    """
    with pytest.raises(
        _mapping.ValueDomainError, match=rf"^value contains an unsupported type: {type_name}$"
    ):
        _mapping.normalize_value({"x": leaf})


def test_normalize_value_refuses_bytes() -> None:
    """Expected: a ``bytes`` leaf is refused.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(_mapping.ValueDomainError):
        _mapping.normalize_value({"b": b"abc"})


def test_normalize_value_refuses_a_datetime() -> None:
    """Expected: a ``datetime`` leaf is refused.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    import datetime as dt

    with pytest.raises(_mapping.ValueDomainError):
        _mapping.normalize_value({"d": dt.datetime.now(dt.UTC)})


def test_normalize_value_refuses_nan() -> None:
    """Expected: NaN is refused (frozen_json uses allow_nan=False), with the exact message.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(_mapping.ValueDomainError, match=r"^value contains a non-finite number$"):
        _mapping.normalize_value({"n": math.nan})


def test_normalize_value_refuses_infinity() -> None:
    """Expected: infinity is refused.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(_mapping.ValueDomainError):
        _mapping.normalize_value({"n": math.inf})


def test_normalize_value_refuses_non_string_key() -> None:
    """Expected: a non-string dict key is refused, never coerced to str, naming the real key.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(_mapping.ValueDomainError, match=r"^value contains a non-string key: 1$"):
        _mapping.normalize_value({1: "a"})  # type: ignore[dict-item]


def test_normalize_value_refuses_non_utf8_string() -> None:
    """Expected: a lone-surrogate string leaf is refused, with the exact message.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(
        _mapping.ValueDomainError,
        match=r"^value contains a string that is not encodable as UTF-8$",
    ):
        _mapping.normalize_value({"s": "\ud800"})


def test_normalize_value_refuses_non_utf8_key() -> None:
    """Expected: a lone-surrogate dict key is refused, with the exact message.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(
        _mapping.ValueDomainError,
        match=r"^value contains a key that is not encodable as UTF-8$",
    ):
        _mapping.normalize_value({"\ud800": "a"})


def test_normalize_value_refuses_huge_integer() -> None:
    """Expected: an integer beyond Python's own string-conversion limit is refused, the
    outer ValueDomainError naming the real encode failure (not a blanked message).

    Source: engrava_integrations.langgraph._mapping.normalize_value;
    CPython's int-to-str conversion limit (default 4300 digits). This is
    also the only reachable way to exercise frozen_json's own encode
    failure from normalize_value: _normalize/_normalize_scalar check
    every leaf's UTF-8 safety and float finiteness, but never an
    integer's magnitude, so a huge int sails through unchecked and only
    fails later, when frozen_json actually tries to encode it.
    """
    huge = 10**5000
    with pytest.raises(
        _mapping.ValueDomainError, match=r"^value could not be encoded: Exceeds the limit"
    ):
        _mapping.normalize_value({"n": huge})


def test_normalize_value_refuses_deep_nesting() -> None:
    """Expected: nesting far beyond the walker's own recursion bound is refused.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    value: dict[str, object] = {"x": 1}
    for _ in range(2000):
        value = {"x": value}
    with pytest.raises(_mapping.ValueDomainError):
        _mapping.normalize_value(value)


def _nested_dict(depth: int) -> object:
    """Build a value nested exactly ``depth`` dict levels deep around a scalar leaf."""
    value: object = 1
    for _ in range(depth):
        value = {"x": value}
    return value


def test_normalize_value_accepts_the_1000_deep_boundary_but_refuses_1001() -> None:
    """Expected: a value nested to EXACTLY 1000 levels is accepted; 1001 is refused, with
    the exact "value nests too deeply" message and no __cause__ (the explicit depth check
    fired, not the belt-and-suspenders RecursionError catch around it).

    Source: "_MAX_NORMALIZE_DEPTH... a belt-and-suspenders recursion
    bound" pins its own off-by-one boundary (> vs >=) and its own
    message text -- neither of which the "far beyond any reasonable
    depth" test (2000 levels) can discriminate, since every
    candidate boundary operator already rejects something that deep.
    The recursion limit is raised so native stack overflow cannot mask
    the distinction at this depth.
    """
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    try:
        accepted = _mapping.normalize_value(cast("Mapping[str, object]", _nested_dict(1000)))
        assert accepted is not None

        with pytest.raises(
            _mapping.ValueDomainError, match=r"^value nests too deeply$"
        ) as exc_info:
            _mapping.normalize_value(cast("Mapping[str, object]", _nested_dict(1001)))
        assert exc_info.value.__cause__ is None
    finally:
        sys.setrecursionlimit(old_limit)


def test_normalize_value_600_deep_list_nesting_is_refused_by_the_explicit_bound() -> None:
    """Expected: a LIST nested to 1001 levels is refused by the explicit depth check
    itself (no __cause__), not merely by a native stack overflow -- the list branch's own
    recursion must count depth UP, not down or by more than one per level.

    Source: same recursion bound, the list (not mapping) branch -- a
    separate increment in the source, which can be wrong independently
    of the mapping branch's own.
    """
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    try:
        value: object = 1
        for _ in range(1001):
            value = [value]
        with pytest.raises(
            _mapping.ValueDomainError, match=r"^value nests too deeply$"
        ) as exc_info:
            _mapping.normalize_value({"x": value})
        assert exc_info.value.__cause__ is None
    finally:
        sys.setrecursionlimit(old_limit)


def test_normalize_value_600_deep_list_nesting_is_accepted() -> None:
    """Expected: a LIST nested to only 600 levels (comfortably under the 1000-deep bound)
    is accepted -- pins that the list branch's own recursion increments depth by exactly
    one per level, not two (which would double-count and reject this well inside the
    real bound).

    Source: same recursion bound as above, its own increment size. The
    recursion limit is raised here too: 600 levels of LIST nesting costs
    more real Python stack frames per level than dict nesting on some
    interpreter versions (under Python 3.11's default limit this depth
    raises a native RecursionError, under 3.13's it does not --
    list-comprehension stack usage differs across versions), which would
    otherwise reach the belt-and-suspenders except
    RecursionError branch and still raise, for a reason unrelated to
    the one this test pins.
    """
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    try:
        value: object = 1
        for _ in range(600):
            value = [value]
        accepted = _mapping.normalize_value({"x": value})
        assert accepted is not None
    finally:
        sys.setrecursionlimit(old_limit)


def _nested_list_value(depth: int) -> dict[str, object]:
    value: object = "leaf"
    for _ in range(depth):
        value = [value]
    return {"x": value}


def test_a_deep_value_that_writes_successfully_stays_readable(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a value nested 600 list levels deep, accepted by the writer, is readable back
    under the default recursion limit: a get returns the complete item, a search returns
    exactly that complete item, a listing returns exactly its namespace, and the archived
    (0.1.0) reader decodes the stored row to the complete record (namespace, key, value,
    both timestamps, indexed).

    Source: the decoder schema requires "any value json.loads accepts
    and the writer admits" to decode; the decoder must not impose a
    stricter, unstated depth bound of its own -- a recursive walk over
    the parsed value exhausts Python's call stack at this depth. The
    recursion limit is raised ONLY around the write: the writer's own
    normalize_value is recursive (bounded by its explicit 1000-deep
    check), and 600 levels of list nesting cost more stack per level
    than dict nesting on some interpreter versions.
    Raising it for the reads too would let a recursive decoder walk pass
    at this depth as well. Counter-state: a recursive key walk in the
    live decoder.
    """
    del batch_clock  # every batch below reads the fixed instant
    import importlib.util
    import json
    from pathlib import Path

    from engrava import MindQLCommand, MindQLQuery

    from tests.langgraph.conftest import core_of

    store = opened_store
    namespace = ("deepvalue",)
    key = "k"
    value = _nested_list_value(600)

    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(10_000)
    try:
        store.put(namespace, key, value)
    finally:
        sys.setrecursionlimit(old_limit)

    assert get_dicts(store.batch([GetOp(namespace, key)])) == [item_dict(namespace, key, value)]
    assert search_dicts(store.search(namespace)) == [search_item_dict(namespace, key, value)]
    assert store.list_namespaces() == [namespace]

    # The archived (0.1.0) reader, loaded the same way the replay gate
    # loads it, over this adapter's own stored row.
    thought_id = _mapping.thought_id(namespace, key)
    core = core_of(store)

    async def _raw_metadata() -> dict[str, object]:
        result = await core.execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT metadata_json FROM thought WHERE thought_id = ?",
                select_params=(thought_id,),
            )
        )
        return cast("dict[str, object]", json.loads(str(result.rows[0]["metadata_json"])))

    metadata = store._bridge.call_sync(_raw_metadata)

    module_path = Path(__file__).parents[2] / "tests/replay/fixtures/0.1.0/store_predicate.py"
    spec = importlib.util.spec_from_file_location("_store_predicate_depth_check", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover -- defensive, not expected
        msg = "cannot load the archived store predicate module"
        raise RuntimeError(msg)
    predicate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predicate)

    assert predicate.decode_record(thought_id, metadata) == {
        "namespace": list(namespace),
        "key": key,
        "value": value,
        "created_at": FIXED_INSTANT_TEXT,
        "updated_at": FIXED_INSTANT_TEXT,
        "indexed": True,
    }


def test_normalize_value_wraps_a_native_recursion_error_with_the_same_message() -> None:
    """Expected: if Python's own native recursion limit is hit before the explicit depth
    bound (forced here by lowering the limit below the bound), normalize_value still
    raises ValueDomainError with the exact "value nests too deeply" text, via the
    belt-and-suspenders except RecursionError branch -- proven by its __cause__ being a
    real RecursionError, not the explicit check (which never fires in this scenario).

    Source: "a belt-and-suspenders recursion bound... raises
    predictably rather than racing the interpreter's own stack check" --
    exercising the OTHER half of that sentence, the except RecursionError
    branch itself.
    """
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(200)
    try:
        value: object = 1
        for _ in range(2000):
            value = {"x": value}
        with pytest.raises(
            _mapping.ValueDomainError, match=r"^value nests too deeply$"
        ) as exc_info:
            _mapping.normalize_value(cast("Mapping[str, object]", value))
        assert isinstance(exc_info.value.__cause__, RecursionError)
    finally:
        sys.setrecursionlimit(old_limit)


def test_normalize_value_requires_a_mapping() -> None:
    """Expected: a non-mapping top-level value (e.g. a list) is refused, naming its real type.

    Source: engrava_integrations.langgraph._mapping.normalize_value.
    """
    with pytest.raises(
        _mapping.ValueDomainError, match=r"^a put value must be a mapping or None, got list$"
    ):
        _mapping.normalize_value([1, 2, 3])  # type: ignore[arg-type]


class _NeverEqualInt(int):
    """A genuine ``int`` (passes every leaf-domain check unchanged -- normalize_value
    never coerces an ``int`` subclass to plain ``int``) whose own equality never holds,
    even against its own numeric value. ``frozen_json`` serializes it by numeric value
    alone (its own subclass identity does not survive JSON either way), so decoding it
    back always yields a plain ``int`` -- the only way the two sides of the round-trip
    comparison can ever actually disagree is a leaf whose ``__eq__`` itself refuses to
    agree, which is exactly what this class is built to do.
    """

    def __eq__(self, other: object) -> bool:
        return False

    def __hash__(self) -> int:
        return int.__hash__(self)


def test_round_trip_disagreement_is_refused_with_the_pinned_message() -> None:
    """Expected: a value whose own decode-after-encode disagrees with the value that
    produced it is refused with normalize_value's own final defensive message -- not
    dead code, reachable through a real (if adversarial) input.

    Source: normalize_value's own final "decoded != normalized" check.
    JSON's round trip of a structure it just encoded agrees with that
    structure for every *well-behaved* leaf, but a leaf whose own
    ``__eq__`` never agrees with anything (still a genuine ``int``, so it
    reaches this check at all) is real, reachable input: the check is not
    a defence against something that cannot happen.
    """
    with pytest.raises(
        _mapping.ValueDomainError, match=r"^value does not round-trip through its own codec$"
    ):
        _mapping.normalize_value({"n": _NeverEqualInt(1)})


def test_frozen_json_refuses_nan_directly() -> None:
    """Expected: frozen_json itself refuses NaN (allow_nan=False) -- its own contract, not
    only something normalize_value's earlier leaf check happens to intercept first.

    Source: "Encode value the one way every identity and value encoding
    uses, frozen forever" -- allow_nan=False is part of that one way.
    Every current caller of frozen_json already excludes NaN earlier
    (normalize_value's own leaf check runs first), so this is exercised
    directly against the function itself, which is still independently
    callable and still documents this as its own contract.
    """
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        _mapping.frozen_json({"n": math.nan})


# -- re-put updates in place; distinct records per (namespace, key) --------


def test_reput_same_namespace_and_key_updates_in_place(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: putting the same (namespace, key) twice, the second time at a later
    controlled instant, leaves one item: a get returns it complete with the second value,
    the first ``created_at`` kept and ``updated_at`` at the later instant; a search of the
    namespace returns exactly that one item.

    Source: engrava_integrations.langgraph._store.EngravaStore.put via
    EngravaStore.get -- identity is a pure function of (namespace, key).
    """
    later = FIXED_INSTANT + timedelta(seconds=1)
    opened_store.put(("ns",), "k", {"v": 1})
    batch_clock.set(later)
    opened_store.put(("ns",), "k", {"v": 2})
    assert get_dicts(opened_store.batch([GetOp(("ns",), "k")])) == [
        item_dict(("ns",), "k", {"v": 2}, updated_at=later.isoformat())
    ]
    assert search_dicts(opened_store.search(("ns",))) == [
        search_item_dict(("ns",), "k", {"v": 2}, updated_at=later.isoformat())
    ]


def test_get_result_carries_the_requested_key(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a get returns the complete item, its key the requested key, not a placeholder.

    Source: EngravaStore.get via the batch module's own _to_item, which
    must copy the decoded record's key onto the returned Item.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("itemkey",), "mykey", {"v": 1})
    assert get_dicts(opened_store.batch([GetOp(("itemkey",), "mykey")])) == [
        item_dict(("itemkey",), "mykey", {"v": 1})
    ]


def test_same_key_two_namespaces_are_distinct_records(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: the same key put in two namespaces reads back as two distinct complete items,
    each with its own value.

    Source: engrava_integrations.langgraph._store.EngravaStore.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("a",), "k", {"v": "a"})
    opened_store.put(("b",), "k", {"v": "b"})
    assert get_dicts(opened_store.batch([GetOp(("a",), "k"), GetOp(("b",), "k")])) == [
        item_dict(("a",), "k", {"v": "a"}),
        item_dict(("b",), "k", {"v": "b"}),
    ]


def test_two_keys_one_namespace_are_distinct_records(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: two keys put in one namespace read back as two distinct complete items,
    each with its own value.

    Source: engrava_integrations.langgraph._store.EngravaStore.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("a",), "k1", {"v": 1})
    opened_store.put(("a",), "k2", {"v": 2})
    assert get_dicts(opened_store.batch([GetOp(("a",), "k1"), GetOp(("a",), "k2")])) == [
        item_dict(("a",), "k1", {"v": 1}),
        item_dict(("a",), "k2", {"v": 2}),
    ]
