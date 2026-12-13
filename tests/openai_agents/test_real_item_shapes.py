"""Real item shapes: every member of the SDK's own input-item union round-trips.

The inventory is read by introspection at test time, from the ``openai``
package's own ``TResponseInputItem`` union (an alias for its
``ResponseInputItemParam`` union) -- not a hand-maintained list, so a new
member in a later ``openai`` release cannot pass unnoticed: the inventory
test fails if a member has no generator.
"""

from __future__ import annotations

import asyncio
import collections.abc
import importlib.metadata
import json
import typing
from typing import TYPE_CHECKING, Any, Literal, Union, cast

import agents
import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, given, settings

from engrava_integrations.openai_agents import EngravaSessionStore

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


pytestmark = pytest.mark.integration

_MEMBERS: tuple[type, ...] = typing.get_args(agents.TResponseInputItem)

_MAX_LIST_SIZE = 2
_MAX_DEPTH = 5


def _is_typeddict(tp: object) -> bool:
    return isinstance(tp, type) and hasattr(tp, "__annotations__") and hasattr(tp, "__total__")


def _unwrap_required(hint: object) -> object:
    origin = typing.get_origin(hint)
    if origin in (typing.Required, typing.NotRequired):
        return typing.get_args(hint)[0]
    return hint


def _requiredness(hint: object) -> Literal["required", "not_required", "unmarked"]:
    origin = typing.get_origin(hint)
    if origin is typing.Required:
        return "required"
    if origin is typing.NotRequired:
        return "not_required"
    return "unmarked"


#: Strategies for the leaf scalar types every member's fields bottom out at.
_SCALAR_STRATEGIES: dict[object, st.SearchStrategy[Any]] = {
    type(None): st.none(),
    str: st.text(max_size=20),
    int: st.integers(min_value=-1000, max_value=1000),
    float: st.floats(allow_nan=False, allow_infinity=False, width=32),
    bool: st.booleans(),
}


def _mapping_strategy(args: tuple[object, ...], *, depth: int) -> st.SearchStrategy[Any]:
    if depth >= _MAX_DEPTH:
        return st.just({})
    value_type = args[1] if len(args) == 2 else object
    return st.dictionaries(
        st.text(max_size=8), _strategy_for(value_type, depth=depth + 1), max_size=2
    )


def _iterable_strategy(args: tuple[object, ...], *, depth: int) -> st.SearchStrategy[Any]:
    if depth >= _MAX_DEPTH:
        return st.just([])
    item_type = args[0] if args else object
    return st.lists(_strategy_for(item_type, depth=depth + 1), max_size=_MAX_LIST_SIZE)


def _structural_strategy_for(hint: object, *, depth: int) -> st.SearchStrategy[Any] | None:
    """Build a strategy for a generic (``Literal``/``Union``/``Iterable``/``Mapping``) hint.

    Returns ``None`` when ``hint`` is not one of those shapes, so the caller
    can fall through to its own scalar and ``TypedDict`` handling.
    """
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is Literal:
        return st.sampled_from(args)
    if origin is Union:
        return st.one_of(*[_strategy_for(a, depth=depth + 1) for a in args])
    if origin is not None and issubclass(origin, collections.abc.Mapping):
        return _mapping_strategy(args, depth=depth)
    if origin is not None and issubclass(origin, collections.abc.Iterable):
        return _iterable_strategy(args, depth=depth)
    return None


def _strategy_for(hint: object, *, depth: int) -> st.SearchStrategy[Any]:
    """Build a JSON-representable Hypothesis strategy for one type hint."""
    hint = _unwrap_required(hint)
    if hint in _SCALAR_STRATEGIES:
        return _SCALAR_STRATEGIES[hint]
    if hint is object or hint is Any:
        return st.one_of(st.text(max_size=10), st.integers(), st.booleans(), st.none())

    structural = _structural_strategy_for(hint, depth=depth)
    if structural is not None:
        return structural
    if _is_typeddict(hint):
        return _typeddict_strategy(cast("type", hint), depth=depth + 1)

    msg = f"no strategy for type hint {hint!r}"
    raise AssertionError(msg)


@st.composite
def _typeddict_strategy(draw: st.DrawFn, typeddict_cls: type, *, depth: int) -> dict[str, Any]:
    """Build one instance of ``typeddict_cls``, honouring required/optional keys."""
    hints = typing.get_type_hints(typeddict_cls, include_extras=True)
    required_keys = set(getattr(typeddict_cls, "__required_keys__", ()))
    result: dict[str, Any] = {}
    for key, hint in hints.items():
        marker = _requiredness(hint)
        if marker == "required":
            include = True
        elif marker == "not_required":
            include = draw(st.booleans())
        else:
            include = key in required_keys or draw(st.booleans())
        if include:
            result[key] = draw(_strategy_for(hint, depth=depth))
    return result


def _member_strategy(member: type) -> st.SearchStrategy[dict[str, Any]]:
    return _typeddict_strategy(member, depth=0)


def _eagerly_validate_typeddict_fields(typeddict_cls: type, *, depth: int) -> None:
    """Walk every one of ``typeddict_cls``'s own field hints, eagerly."""
    for field_hint in typing.get_type_hints(typeddict_cls, include_extras=True).values():
        _eagerly_validate(field_hint, depth=depth + 1)


def _eagerly_validate_structural(hint: object, *, depth: int) -> bool:
    """Handle a generic (``Union``/``Iterable``/``Mapping``) hint; ``True`` if it was one."""
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin is Union:
        for arg in args:
            _eagerly_validate(arg, depth=depth + 1)
        return True
    if origin is not None and issubclass(origin, collections.abc.Mapping):
        if depth < _MAX_DEPTH:
            _eagerly_validate(args[1] if len(args) == 2 else object, depth=depth + 1)
        return True
    if origin is not None and issubclass(origin, collections.abc.Iterable):
        if depth < _MAX_DEPTH:
            _eagerly_validate(args[0] if args else object, depth=depth + 1)
        return True
    return False


def _eagerly_validate(hint: object, *, depth: int) -> None:
    """Walk ``hint`` and everything it reaches, raising for any type with no strategy.

    Mirrors ``_strategy_for``'s own dispatch, but a ``TypedDict`` hint is
    walked field by field right here instead of being handed to
    ``_typeddict_strategy`` -- that function is an ``st.composite``, built
    lazily: calling it only ever returns a strategy object, and its own
    body (the one place an unsupported field type would raise) does not
    run until something actually draws from it. Calling it alone, as the
    inventory check used to, therefore never walks a single field and
    cannot fail for one with no strategy; this function always does.
    """
    hint = _unwrap_required(hint)
    if hint in _SCALAR_STRATEGIES or hint is object or hint is Any:
        return
    if typing.get_origin(hint) is Literal:
        return
    if _eagerly_validate_structural(hint, depth=depth):
        return
    if _is_typeddict(hint):
        _eagerly_validate_typeddict_fields(cast("type", hint), depth=depth)
        return

    msg = f"no strategy for type hint {hint!r}"
    raise AssertionError(msg)


def test_every_union_member_has_a_generator(record_property: Callable[[str, object], None]) -> None:
    """Fails if a later ``openai`` release adds a member this module does not generate.

    Records the resolved ``openai`` version and the member count (as
    pytest properties, visible in the suite's own JUnit output) so a
    change in either is visible without reading this test's source.

    Expected: every member of the SDK's own union has a generator; a
    new member with none fails this test.
    Source: the adapter's documented contract: the inventory is read
    by introspection, not a hand-maintained list.
    """
    openai_version = importlib.metadata.version("openai")
    record_property("openai_version", openai_version)
    record_property("response_input_item_member_count", len(_MEMBERS))
    assert _MEMBERS, "the union resolved to no members at all"
    for member in _MEMBERS:
        assert _is_typeddict(member), (openai_version, member)
        # Walked eagerly -- every field of every member, recursively --
        # not merely built as a lazy strategy object (see _eagerly_validate).
        _eagerly_validate(member, depth=0)


async def _round_trip(config_path: Path, session_id: str, items: list[Any]) -> list[Any]:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session(session_id)
        await session.clear_session()  # a clean slate for every hypothesis example
        await session.add_items(items)
        return await session.get_items()
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.parametrize("member", _MEMBERS, ids=lambda member: member.__name__)
@settings(
    max_examples=8,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(data=st.data())
def test_single_item_round_trips_through_the_adapter(
    config_path: Path, member: type, data: st.DataObject
) -> None:
    """``add_items([item])`` then ``get_items()`` returns an equal item, for one member.

    Expected: the retrieved item equals the original, for every member
    of the SDK's own union.
    Source: the adapter's documented round-trip contract, verified
    against the item's own ``json.dumps``/``json.loads`` round-trip
    (the shape the SDK itself persists).
    """
    item = data.draw(_member_strategy(member))
    got = asyncio.run(_round_trip(config_path, "real-item-shapes-single", [item]))
    assert got == [json.loads(json.dumps(item))]


@settings(
    max_examples=5,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow],
)
@given(data=st.data())
def test_a_mixed_batch_round_trips_in_order(config_path: Path, data: st.DataObject) -> None:
    """A batch mixing several union members round-trips, in input order.

    Expected: each item still round-trips exactly, and the batch's own
    input order is preserved.
    Source: the adapter's documented round-trip contract, extended to
    a mixed batch.
    """
    chosen_members = data.draw(
        st.lists(st.sampled_from(_MEMBERS), min_size=2, max_size=5, unique=True)
    )
    items = [data.draw(_member_strategy(member)) for member in chosen_members]
    got = asyncio.run(_round_trip(config_path, "real-item-shapes-mixed", items))
    assert got == [json.loads(json.dumps(item)) for item in items]
