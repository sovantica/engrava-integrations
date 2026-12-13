"""Listing: prefix/suffix conditions, max_depth, dedup, sort, paging, empty-namespace drop."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from engrava_integrations.langgraph import EngravaStore

pytestmark = pytest.mark.integration


def test_prefix_condition(opened_store: EngravaStore) -> None:
    """Expected: a prefix match condition keeps only namespaces starting with that path.

    Source: "prefix and suffix conditions with wildcards."
    """
    opened_store.put(("users", "a"), "k", {"v": 1})
    opened_store.put(("docs", "a"), "k", {"v": 1})
    namespaces = opened_store.list_namespaces(prefix=("users",))
    assert namespaces == [("users", "a")]


def test_suffix_condition(opened_store: EngravaStore) -> None:
    """Expected: a suffix match condition keeps only namespaces ending with that path.

    Source: same rule, suffix direction.
    """
    opened_store.put(("a", "v1"), "k", {"v": 1})
    opened_store.put(("b", "v2"), "k", {"v": 1})
    namespaces = opened_store.list_namespaces(suffix=("v1",))
    assert namespaces == [("a", "v1")]


def test_namespace_shorter_than_the_match_path_never_matches() -> None:
    """Expected: a namespace shorter than the match condition's own path never matches,
    for prefix or suffix alike -- not "treated as matching since there's nothing to
    disagree on."

    Source: namespace_matches_condition's own docstring, "shorter than
    path never matches."
    """
    from engrava_integrations.langgraph._filters import namespace_matches_condition

    assert namespace_matches_condition(("a",), match_type="prefix", path=("a", "b")) is False
    assert namespace_matches_condition(("a",), match_type="suffix", path=("a", "b")) is False


def test_wildcard_in_prefix_condition(opened_store: EngravaStore) -> None:
    """Expected: a listing with prefix condition ("cache", "*") returns exactly both
    namespaces under "cache", whatever their second label, in sorted order, once each.

    Source: "prefix and suffix conditions with wildcards."
    """
    from langgraph.store.base import ListNamespacesOp, MatchCondition

    opened_store.put(("cache", "v1", "x"), "k", {"v": 1})
    opened_store.put(("cache", "v2", "y"), "k", {"v": 1})
    result = opened_store.batch(
        [
            ListNamespacesOp(
                match_conditions=(MatchCondition(match_type="prefix", path=("cache", "*")),)
            )
        ]
    )[0]
    assert result == [("cache", "v1", "x"), ("cache", "v2", "y")]


def test_several_conditions_combine_as_and(opened_store: EngravaStore) -> None:
    """Expected: with both a prefix and a suffix condition, a listing returns exactly the
    namespaces matching both (an AND, not an OR), in sorted order, once each.

    Source: "several conditions." A row matching the prefix but NOT the
    suffix is included here, and one matching the suffix but NOT the
    prefix -- without them, a listing that ignores either condition
    entirely still passes.
    """
    opened_store.put(("a", "b", "end"), "k", {"v": 1})
    opened_store.put(("a", "x", "end"), "k", {"v": 1})
    opened_store.put(("z", "b", "end"), "k", {"v": 1})  # suffix only: excluded
    opened_store.put(("a", "b", "nomatch"), "k", {"v": 1})  # prefix only: excluded
    namespaces = opened_store.list_namespaces(prefix=("a",), suffix=("end",))
    assert namespaces == [("a", "b", "end"), ("a", "x", "end")]


def test_wildcard_in_suffix_condition(opened_store: EngravaStore) -> None:
    """Expected: a listing with suffix condition ("*", "cache") returns exactly the two
    namespaces ending in "cache", whatever their middle label, in sorted order, once each --
    a suffix wildcard matches any single label the same way a prefix wildcard does.

    Source: the same "prefix and suffix conditions with wildcards"
    clause as the prefix-wildcard case above, the suffix direction.
    """
    from langgraph.store.base import ListNamespacesOp, MatchCondition

    opened_store.put(("x", "v1", "cache"), "k", {"v": 1})
    opened_store.put(("y", "v2", "cache"), "k", {"v": 1})
    opened_store.put(("z", "v1", "other"), "k", {"v": 1})  # wrong suffix tail: excluded
    result = opened_store.batch(
        [
            ListNamespacesOp(
                match_conditions=(MatchCondition(match_type="suffix", path=("*", "cache")),)
            )
        ]
    )[0]
    assert result == [("x", "v1", "cache"), ("y", "v2", "cache")]


def test_max_depth_truncates_and_deduplicates(opened_store: EngravaStore) -> None:
    """Expected: max_depth truncates each namespace and de-duplicates the truncated results.

    Source: "max_depth with de-duplication" -- InMemoryStore's own
    algorithm, run over only the namespaces that hold a live item.
    """
    opened_store.put(("a", "b", "c"), "k1", {"v": 1})
    opened_store.put(("a", "b", "d"), "k2", {"v": 1})
    namespaces = opened_store.list_namespaces(prefix=("a",), max_depth=2)
    assert namespaces == [("a", "b")]


def test_max_depth_zero_lists_the_empty_tuple_when_any_namespace_matches(
    opened_store: EngravaStore,
) -> None:
    """Expected: max_depth=0 lists () when at least one namespace matches, as the oracle does.

    Source: "max_depth=0 lists () as the oracle does."
    """
    opened_store.put(("a",), "k", {"v": 1})
    namespaces = opened_store.list_namespaces(max_depth=0)
    assert namespaces == [()]


def test_sort_order_is_lexicographic_over_namespace_tuples(opened_store: EngravaStore) -> None:
    """Expected: namespaces sort lexicographically as tuples.

    Source: InMemoryStore's own listing algorithm, "sorts, then pages."
    """
    opened_store.put(("z",), "k", {"v": 1})
    opened_store.put(("a",), "k", {"v": 1})
    opened_store.put(("m",), "k", {"v": 1})
    namespaces = opened_store.list_namespaces()
    assert namespaces == sorted(namespaces)
    assert namespaces == [("a",), ("m",), ("z",)]


def test_pagination_with_limit_and_offset(opened_store: EngravaStore) -> None:
    """Expected: listing 2 at a time through 5 namespaces returns, page by page, exactly the
    sorted namespaces -- two, two, then one -- and an offset past the end returns ``[]``.

    Source: "pagination." The expected pages are written out from the
    five namespaces put, independently of any listing call.
    """
    for i in range(5):
        opened_store.put((f"ns{i}",), "k", {"v": 1})
    pages = [opened_store.list_namespaces(limit=2, offset=offset) for offset in (0, 2, 4, 6)]
    assert pages == [
        [("ns0",), ("ns1",)],
        [("ns2",), ("ns3",)],
        [("ns4",)],
        [],
    ]


def test_empty_namespaces_are_not_listed(opened_store: EngravaStore) -> None:
    """Expected: after its only item is deleted, a namespace is not listed: the listing of
    the otherwise empty store is ``[]`` -- a documented difference.

    Source: the adapter's own documented difference: "empty namespaces
    are not listed." Here, a namespace that only ever had its item deleted.
    """
    opened_store.put(("gone",), "k", {"v": 1})
    opened_store.delete(("gone",), "k")
    assert opened_store.list_namespaces() == []


def test_a_namespace_touched_only_by_a_get_is_not_listed(opened_store: EngravaStore) -> None:
    """Expected: after a get in a namespace that never held an item, the listing of the
    otherwise empty store is ``[]``.

    Source: same documented difference -- unlike InMemoryStore, which
    would list a namespace a mere get() happened to touch (its
    defaultdict creates the key).
    """
    opened_store.get(("never-populated",), "k")
    assert opened_store.list_namespaces() == []


def test_populated_namespace_sorted_after_an_empty_one(opened_store: EngravaStore) -> None:
    """Expected: an empty namespace that would sort before a populated one is simply absent.

    Source: empty-namespace exclusion combined with sort order --
    the parity suite's generated sequences can reach this case; this is
    its smallest discriminating instance.
    """
    opened_store.put(("b",), "k", {"v": 1})
    opened_store.put(("a",), "k", {"v": 1})
    opened_store.delete(("a",), "k")
    assert opened_store.list_namespaces() == [("b",)]
