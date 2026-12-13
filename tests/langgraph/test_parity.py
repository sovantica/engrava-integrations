"""Differential parity with InMemoryStore, through LangGraph's convenience methods."""

from __future__ import annotations

import asyncio
import random
import string
from typing import TYPE_CHECKING

import pytest
from langgraph.store.memory import InMemoryStore

from tests.langgraph.conftest import (
    observe_core_access,
    recall_directly,
    search_dicts,
    search_item_dict,
)

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

#: One generated read's outcome as compared: a get's (namespace, key, value) or ``None``, a
#: search's duplicate-sensitive sorted rows, or a listing page.
_Outcome = object

pytestmark = pytest.mark.integration

_NAMESPACE_POOL = [("a",), ("a", "b"), ("b",), ("a", "c", "d")]
_KEY_POOL = ["k1", "k2", "k3"]


def _random_value(rng: random.Random) -> dict[str, object]:
    return {
        "n": rng.randint(-100, 100),
        "s": "".join(rng.choices(string.ascii_lowercase, k=4)),
    }


def _random_filter(rng: random.Random) -> dict[str, object] | None:
    """A filter in the domain test_filters.py's own property test already established
    EngravaStore and InMemoryStore agree on (equality on "n" or "s"), or no filter."""
    choice = rng.choice(["none", "n", "s"])
    if choice == "none":
        return None
    if choice == "n":
        return {"n": rng.randint(-100, 100)}
    return {"s": "".join(rng.choices(string.ascii_lowercase, k=4))}


def _as_sorted_rows(results: object) -> list[tuple[tuple[str, ...], str, object]]:
    """A duplicate-sensitive comparison key: a sorted LIST of (namespace, key, value),
    not a dict or set keyed by (namespace, key) -- either would silently collapse two
    results that share identity but should not both exist, hiding exactly the kind of
    defect this comparison exists to catch."""
    return sorted(
        ((r.namespace, r.key, r.value) for r in results),  # type: ignore[attr-defined]
        key=lambda row: (row[0], row[1]),
    )


def _apply_put(
    rng: random.Random, store: object, oracle: InMemoryStore, namespace: tuple[str, ...], key: str
) -> None:
    value = _random_value(rng)
    if rng.choice([True, False]):

        async def _do() -> None:
            await store.aput(namespace, key, value)  # type: ignore[attr-defined]
            await oracle.aput(namespace, key, value)

        asyncio.run(_do())
    else:
        store.put(namespace, key, value)  # type: ignore[attr-defined]
        oracle.put(namespace, key, value)


def _apply_delete(
    rng: random.Random, store: object, oracle: InMemoryStore, namespace: tuple[str, ...], key: str
) -> None:
    if rng.choice([True, False]):

        async def _do() -> None:
            await store.adelete(namespace, key)  # type: ignore[attr-defined]
            await oracle.adelete(namespace, key)

        asyncio.run(_do())
    else:
        store.delete(namespace, key)  # type: ignore[attr-defined]
        oracle.delete(namespace, key)


def _item_row(item: object) -> tuple[tuple[str, ...], str, object] | None:
    """A get result as compared: ``(namespace, key, value)``, or ``None``."""
    if item is None:
        return None
    return (item.namespace, item.key, item.value)  # type: ignore[attr-defined]


def _apply_get(
    rng: random.Random, store: object, oracle: InMemoryStore, namespace: tuple[str, ...], key: str
) -> tuple[_Outcome, _Outcome]:
    if rng.choice([True, False]):

        async def _do() -> tuple[object, object]:
            return (
                await store.aget(namespace, key),  # type: ignore[attr-defined]
                await oracle.aget(namespace, key),
            )

        engrava_item, oracle_item = asyncio.run(_do())
    else:
        engrava_item = store.get(namespace, key)  # type: ignore[attr-defined]
        oracle_item = oracle.get(namespace, key)
    return _item_row(engrava_item), _item_row(oracle_item)


def _random_query(rng: random.Random) -> str | None:
    """A query in the agreement domain this property test's comparison actually covers.

    Whatever the query, every item matching the filter stays reachable at a
    limit this large -- ranking only reorders a page, it never excludes an
    item from the full result set -- so a real engrava FTS/vector hit is no
    different, for this duplicate-sensitive but order-blind comparison, than
    no query at all. ``None``, blank and blank-after-strip (each an explicit
    no-query equivalent), and a short probe string are all generated.
    """
    return rng.choice([None, "", "   ", "".join(rng.choices(string.ascii_lowercase, k=3))])


def _apply_search(
    rng: random.Random, store: object, oracle: InMemoryStore
) -> tuple[_Outcome, _Outcome]:
    prefix = rng.choice([*_NAMESPACE_POOL, ()])
    filter_ = _random_filter(rng)
    query = _random_query(rng)
    if rng.choice([True, False]):

        async def _do() -> tuple[object, object]:
            return (
                await store.asearch(  # type: ignore[attr-defined]
                    prefix, filter=filter_, query=query, limit=10_000
                ),
                await oracle.asearch(prefix, filter=filter_, query=query, limit=10_000),
            )

        engrava_results, oracle_results = asyncio.run(_do())
    else:
        engrava_results = store.search(  # type: ignore[attr-defined]
            prefix, filter=filter_, query=query, limit=10_000
        )
        oracle_results = oracle.search(prefix, filter=filter_, query=query, limit=10_000)
    return _as_sorted_rows(engrava_results), _as_sorted_rows(oracle_results)


def _random_match_path(rng: random.Random) -> tuple[str, ...] | None:
    """A prefix/suffix condition in the agreement domain: ``None`` (no condition), a real
    namespace from the pool, or that same namespace with one label wildcarded -- the same
    ``"*"`` wildcard both the adapter's own matcher and ``InMemoryStore``'s own matcher
    recognize."""
    if rng.choice([True, False, False]):
        return None
    path = list(rng.choice(_NAMESPACE_POOL))
    if path:  # noqa: SIM102 -- kept nested: see the inner comment
        # NOT merged into "if path and rng.choice(...)" (which ruff's
        # SIM102 suggests): combined in one "and", mypy propagates
        # path's own list[str] type as a context hint into
        # Random.choice's generic resolution, wrongly expecting a
        # list[str] sequence instead of the real list[bool] argument.
        if rng.choice([True, False]):
            path[rng.randrange(len(path))] = "*"
    return tuple(path)


def _namespace_matches_path(
    namespace: tuple[str, ...], path: tuple[str, ...], *, from_end: bool
) -> bool:
    """Independent prefix/suffix matcher: shorter than path never matches; "*" matches
    any one label at that position -- written out here, not imported from the adapter's
    own ``_filters.namespace_matches_condition``, so this stays a real, separate check.
    """
    if len(namespace) < len(path):
        return False
    window = namespace[-len(path) :] if from_end else namespace[: len(path)]
    return all(label in ("*", n) for n, label in zip(window, path, strict=False))


def _apply_listing(
    rng: random.Random, store: object, oracle: InMemoryStore
) -> tuple[_Outcome, _Outcome]:
    max_depth = rng.choice([None, 1, 2])
    limit = rng.choice([10_000, 1, 2])
    offset = rng.choice([0, 1, 3])
    prefix = _random_match_path(rng)
    suffix = _random_match_path(rng)
    if rng.choice([True, False]):

        async def _do() -> object:
            return await store.alist_namespaces(  # type: ignore[attr-defined]
                prefix=prefix, suffix=suffix, max_depth=max_depth, limit=limit, offset=offset
            )

        engrava_namespaces = asyncio.run(_do())
    else:
        engrava_namespaces = store.list_namespaces(  # type: ignore[attr-defined]
            prefix=prefix, suffix=suffix, max_depth=max_depth, limit=limit, offset=offset
        )
    # Each documented difference from InMemoryStore is excluded from
    # generation and asserted separately elsewhere, including its own
    # habit of still listing a namespace that has no live item in it
    # (after a delete, or merely after a get touched it) -- which
    # InMemoryStore's own list_namespaces() does not filter out, so
    # calling it directly here would reintroduce exactly that excluded
    # difference into this generated test. Non-empty namespaces first,
    # per the documented order (empty namespaces dropped before
    # condition matching, depth truncation, de-duplication, sorting and
    # paging), then condition matching, independently -- not through
    # the adapter's own _filters.namespace_matches_condition.
    non_empty_oracle_namespaces = {ns for ns, items in oracle._data.items() if items}
    if prefix is not None:
        non_empty_oracle_namespaces = {
            ns
            for ns in non_empty_oracle_namespaces
            if _namespace_matches_path(ns, prefix, from_end=False)
        }
    if suffix is not None:
        non_empty_oracle_namespaces = {
            ns
            for ns in non_empty_oracle_namespaces
            if _namespace_matches_path(ns, suffix, from_end=True)
        }
    if max_depth is not None:
        non_empty_oracle_namespaces = {ns[:max_depth] for ns in non_empty_oracle_namespaces}
    # A list, not a set: a set would hide a duplicate the adapter's own
    # de-duplication step failed to remove, or a paging bug.
    expected_page = sorted(non_empty_oracle_namespaces)[offset : offset + limit]
    return list(engrava_namespaces), expected_page  # type: ignore[call-overload]


_OP_KINDS = ("put", "put", "delete", "get", "search", "listing")


def _apply_random_op(
    rng: random.Random, store: object, oracle: InMemoryStore
) -> tuple[_Outcome, _Outcome] | None:
    """Apply one generated op through BOTH stores, half the time through the async
    convenience methods instead of the sync ones -- each async call runs its own
    short-lived event loop (``asyncio.run``), since the sync methods this same function
    also calls are themselves refused once a loop is already running on this thread.

    Returns a read's ``(adapter outcome, oracle outcome)``, or ``None`` for a write.
    """
    namespace = rng.choice(_NAMESPACE_POOL)
    key = rng.choice(_KEY_POOL)
    op_kind = rng.choice(_OP_KINDS)
    if op_kind == "put":
        _apply_put(rng, store, oracle, namespace, key)
        return None
    if op_kind == "delete":
        _apply_delete(rng, store, oracle, namespace, key)
        return None
    if op_kind == "get":
        return _apply_get(rng, store, oracle, namespace, key)
    if op_kind == "search":
        return _apply_search(rng, store, oracle)
    return _apply_listing(rng, store, oracle)


def _final_state(store: object, oracle: InMemoryStore) -> tuple[_Outcome, _Outcome]:
    """Both stores' whole final state: every item (sorted rows) and every non-empty namespace."""
    engrava_results = store.search((), limit=10_000)  # type: ignore[attr-defined]
    oracle_results = oracle.search((), limit=10_000)
    engrava_namespaces = store.list_namespaces(limit=10_000)  # type: ignore[attr-defined]
    non_empty_oracle_namespaces = sorted({ns for ns, items in oracle._data.items() if items})
    return (
        (_as_sorted_rows(engrava_results), list(engrava_namespaces)),
        (_as_sorted_rows(oracle_results), non_empty_oracle_namespaces),
    )


@pytest.mark.parametrize("sequence_index", range(50))
def test_generated_sequence_matches_inmemorystore(tmp_path: Path, sequence_index: int) -> None:
    """Expected: over a generated sequence of up to 20 ops, every read's outcome -- each get's
    (namespace, key, value), each search's sorted duplicate-sensitive rows, each listing
    page -- and the final state (every item, every non-empty namespace) through the adapter
    equal the same through InMemoryStore, in sequence order.

    Source: differential parity through LangGraph's own convenience
    methods, sync AND async, over put, delete, get, filter-only search
    and listing -- items compare on namespace, key and
    value; searches as sorted, duplicate-sensitive lists, not a dict or
    set keyed by identity, which would hide a result this adapter wrongly
    duplicated or collapsed. The adapter's own documented ordering and
    empty-namespace differences are normalized away here, not asserted
    by this test -- each is its own dedicated test elsewhere. 50
    sequences, derandomized by sequence index, of at most 20 operations
    each.
    """
    from tests.conftest import write_config

    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    oracle = InMemoryStore()
    adapter_outcomes: list[_Outcome] = []
    oracle_outcomes: list[_Outcome] = []
    try:
        rng = random.Random(sequence_index)  # noqa: S311 -- deterministic test data, not security
        for _ in range(rng.randint(1, 20)):
            outcome = _apply_random_op(rng, store, oracle)
            if outcome is not None:
                adapter_outcomes.append(outcome[0])
                oracle_outcomes.append(outcome[1])
        adapter_final, oracle_final = _final_state(store, oracle)
        adapter_outcomes.append(adapter_final)
        oracle_outcomes.append(oracle_final)
    finally:
        store.close()
    assert adapter_outcomes == oracle_outcomes


def test_delete_outside_writable_domain_excluded_from_generation_answers_empty(
    opened_store: EngravaStore,
) -> None:
    """Expected: a convenience delete on a "langgraph"-rooted namespace (outside the writable
    domain) returns ``None`` without error, and its batch did nothing to the core beyond
    entering its own transaction scope -- no SQL statement, no other core call.

    Source: the batch's own contract for the writable namespace domain:
    a delete or get outside it is not a violation -- it answers as
    empty, with no data lookup or mutation, while its batch still enters
    the core's transaction scope. Such ops are kept out of the generated
    sequences above, so this is asserted here instead.
    """
    with observe_core_access(opened_store) as access:
        # BaseStore.delete is typed to return nothing; it sits inside the
        # assert so that a raise from it fails this test at this statement.
        assert opened_store.delete(("langgraph", "x"), "k") is None  # type: ignore[func-returns-value]
    assert access.as_dict() == {
        "statements": [],
        "calls": ["suspend_auto_commit"],
        "write_lock_entries": 1,
    }


def test_search_outside_prefix_domain_excluded_from_generation_answers_empty(
    opened_store: object,
) -> None:
    """Expected: a search whose prefix is outside the search-prefix domain answers [].

    Source: the search-prefix domain (0-32 labels), whose out-of-domain
    prefixes answer ``[]`` with no data lookup (the batch still
    enters the core's transaction scope) and are kept out of the
    generated sequences above, so this is asserted here. 2,000 labels,
    not merely a handful past the 32-label domain boundary, and the
    real connection's own variable ceiling lowered to 999 first: at a
    handful past the boundary the exclusion and a bypassed one are
    observationally identical (nothing populates that domain either
    way), so this sizes the prefix to actually crash
    (``sqlite3.OperationalError: too many SQL variables``) if the
    exclusion were ever skipped and the candidate statement really
    built one ``ns.l*`` clause per label.
    """
    from tests.langgraph.conftest import lower_sqlite_variable_limit

    lower_sqlite_variable_limit(opened_store)  # type: ignore[arg-type]
    prefix = tuple(f"l{i}" for i in range(2000))
    assert opened_store.search(prefix) == []  # type: ignore[attr-defined]


def test_empty_prefix_is_generated_with_and_without_a_query(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search under the empty prefix () returns the one stored item, complete --
    without a query unranked (score ``None``), with a query ranked with engrava's own recall
    score for it.

    Source: "the empty prefix is generated, with and without a query."
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import _mapping

    opened_store.put(("a",), "k", {"text": "hello"})
    ranked = recall_directly(opened_store, "hello", top_k=1, prefix=())
    assert [thought_id for thought_id, _score in ranked] == [_mapping.thought_id(("a",), "k")]
    assert [
        search_dicts(opened_store.search(())),
        search_dicts(opened_store.search((), query="hello")),
    ] == [
        [search_item_dict(("a",), "k", {"text": "hello"})],
        [search_item_dict(("a",), "k", {"text": "hello"}, score=ranked[0][1])],
    ]


def test_populated_namespace_sorted_after_empty_one_under_max_depth(
    opened_store: object,
) -> None:
    """Expected: a populated namespace sorting after a now-empty one is still listed correctly.

    Source: "generated cases include a populated namespace sorted
    after an empty one... under max_depth."
    """
    opened_store.put(("a",), "k", {"v": 1})  # type: ignore[attr-defined]
    opened_store.delete(("a",), "k")  # type: ignore[attr-defined]
    opened_store.put(("z",), "k", {"v": 1})  # type: ignore[attr-defined]
    assert opened_store.list_namespaces(max_depth=1) == [("z",)]  # type: ignore[attr-defined]


def test_parent_prefix_only_a_child_namespace_populates_under_max_depth(
    opened_store: object,
) -> None:
    """Expected: a parent prefix only ever populated through a child namespace is
    listed via truncation.

    Source: "a parent prefix that only a child namespace populates,
    under max_depth."
    """
    opened_store.put(("parent", "child"), "k", {"v": 1})  # type: ignore[attr-defined]
    assert opened_store.list_namespaces(max_depth=1) == [("parent",)]  # type: ignore[attr-defined]
