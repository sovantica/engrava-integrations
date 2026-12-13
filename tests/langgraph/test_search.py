"""Search: prefix scoping, pagination, no-query order, and the ranking window."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any

import pytest
from langgraph.store.base import PutOp

from engrava_integrations.langgraph import UnsupportedStoreConfigurationError, _mapping
from tests.conftest import write_config
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    RANKING_BRANCHES,
    all_search_pages,
    core_of,
    drop_fts_on_closed_file,
    lower_sqlite_variable_limit,
    observe_core_access,
    recall_directly,
    search_dicts,
    search_item_dict,
    spy_core,
    store_on_ranking_branch,
    whole_database,
)

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock


def _at(seconds: int) -> str:
    """The ISO text of the fixed batch instant plus ``seconds`` -- an independent expectation."""
    return (FIXED_INSTANT + timedelta(seconds=seconds)).isoformat()


def _opens(config_path: Path) -> bool:
    """Open (and close) a store at ``config_path``; ``True`` once both have succeeded."""
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    store.close()
    return True


pytestmark = pytest.mark.integration


def test_prefix_scoping_siblings_not_matched(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search under ("a",) returns exactly the complete item under ("a",), not the
    one under the sibling namespace ("b",).

    Source: "Candidates -- every live item whose namespace begins with
    namespace_prefix."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("a",), "k", {"v": 1})
    opened_store.put(("b",), "k", {"v": 2})
    assert search_dicts(opened_store.search(("a",))) == [search_item_dict(("a",), "k", {"v": 1})]


def test_prefix_scoping_parent_not_matched_by_child_prefix(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search under ("a", "child") returns exactly the complete item stored under
    ("a", "child"), not the one stored directly under ("a",).

    Source: same candidate-scoping rule, the other direction.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("a",), "parent_item", {"v": 1})
    opened_store.put(("a", "child"), "child_item", {"v": 2})
    assert search_dicts(opened_store.search(("a", "child"))) == [
        search_item_dict(("a", "child"), "child_item", {"v": 2})
    ]


def test_empty_prefix_matches_every_item(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search under the empty prefix () returns every item store-wide, complete,
    in the no-query order (one shared ``updated_at``, so namespace then key).

    Source: "the empty prefix matches every item."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("b", "c"), "k2", {"v": 2})
    opened_store.put(("a",), "k1", {"v": 1})
    assert search_dicts(opened_store.search(())) == [
        search_item_dict(("a",), "k1", {"v": 1}),
        search_item_dict(("b", "c"), "k2", {"v": 2}),
    ]


def test_no_query_order_is_updated_at_desc_then_namespace_then_key(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: with no query, a search returns the complete items ordered by ``updated_at``
    descending, then namespace, then key ascending (two items sharing the newest instant
    break their tie by namespace), every score ``None``.

    Source: "candidates ordered by updated_at descending, then
    namespace, then key ascending." The batch instants are controlled,
    so the expected order is known before the search runs.
    """
    opened_store.put(("b",), "k2", {"v": 1})
    batch_clock.set(FIXED_INSTANT + timedelta(seconds=1))
    opened_store.put(("a",), "k1", {"v": 2})
    batch_clock.set(FIXED_INSTANT + timedelta(seconds=2))
    opened_store.batch([PutOp(("b",), "k1", {"v": 3}), PutOp(("a",), "k2", {"v": 4})])
    assert search_dicts(opened_store.search(())) == [
        search_item_dict(("a",), "k2", {"v": 4}, created_at=_at(2)),
        search_item_dict(("b",), "k1", {"v": 3}, created_at=_at(2)),
        search_item_dict(("a",), "k1", {"v": 2}, created_at=_at(1)),
        search_item_dict(("b",), "k2", {"v": 1}, created_at=_at(0)),
    ]


def test_no_query_pagination_matches_the_full_order(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: paging a no-query search 4 at a time through 10 items, each written at its
    own controlled instant, returns -- page by page, in order -- exactly the complete items
    in the documented order (newest first); a page past the end is empty.

    Source: "the page is [offset : offset + limit]." The expected order
    is built from the controlled instants, independently of any read.
    """
    for i in range(10):
        batch_clock.set(FIXED_INSTANT + timedelta(seconds=i))
        opened_store.put(("p",), f"k{i}", {"n": i})

    expected = [
        search_item_dict(("p",), f"k{i}", {"n": i}, created_at=_at(i)) for i in reversed(range(10))
    ]
    pages = [opened_store.search(("p",), limit=4, offset=offset) for offset in (0, 4, 8, 12)]
    assert [search_dicts(page) for page in pages] == [
        expected[0:4],
        expected[4:8],
        expected[8:10],
        [],
    ]


def test_blank_query_after_stripping_is_treated_as_no_query(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search with a query that is empty after stripping ("   ") returns exactly
    what query=None returns: the complete item, score ``None``.

    Source: "No query -- None, or a string that is empty after
    stripping."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("blank",), "k", {"text": "hello"})
    expected = [search_item_dict(("blank",), "k", {"text": "hello"})]
    assert [
        search_dicts(opened_store.search(("blank",), query=None)),
        search_dicts(opened_store.search(("blank",), query="   ")),
    ] == [expected, expected]


def test_filter_and_pagination_combine_in_search(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a filter narrows the candidates and pagination applies to the filtered,
    ordered set: of six items (each at its own instant), the three matching ``group == 0``
    come back newest first, two on the first page and one on the second, complete.

    Source: candidates are "kept if the filter matches," then ordered
    and paged.
    """
    for i in range(6):
        batch_clock.set(FIXED_INSTANT + timedelta(seconds=i))
        opened_store.put(("f",), f"k{i}", {"group": i % 2, "n": i})
    pages = [
        opened_store.search(("f",), filter={"group": 0}, limit=2, offset=offset)
        for offset in (0, 2)
    ]
    assert [search_dicts(page) for page in pages] == [
        [
            search_item_dict(("f",), "k4", {"group": 0, "n": 4}, created_at=_at(4)),
            search_item_dict(("f",), "k2", {"group": 0, "n": 2}, created_at=_at(2)),
        ],
        [search_item_dict(("f",), "k0", {"group": 0, "n": 0}, created_at=_at(0))],
    ]


def _recall_top_ks(calls: dict[str, list[Any]]) -> list[int]:
    return [kwargs.get("top_k") for _query, kwargs in calls["recall"]]


def test_ranking_window_uses_default_factor(opened_store: EngravaStore) -> None:
    """Expected: with the default collapse_pool_factor (4), top_k passed to recall is
    capped at 50, even with MORE than 50 indexed candidates.

    Source: "at most w items are ranked (50 is one arm's default
    pool)"; w = min(indexed candidates, 50, 935 // collapse_pool_factor).
    With the default factor 4, 935 // 4 = 233 -- wider than the 50
    ceiling -- so this needs more than 50 candidates to actually
    exercise that ceiling: 150 indexed candidates give w=50, not 150;
    at only 10 candidates, w=10 either way, whether or not the 50-item
    ceiling is even applied.
    """
    for i in range(150):
        opened_store.put(("win",), f"k{i}", {"text": f"word{i}"})

    core = core_of(opened_store)
    calls = spy_core(core)
    opened_store.search(("win",), query="word")
    top_ks = _recall_top_ks(calls)
    assert top_ks == [50]


def test_ranking_window_uses_a_configured_factor_of_25(tmp_path: Path) -> None:
    """Expected: with collapse_pool_factor=25, top_k passed to recall is capped at 37 (935 // 25).

    Source: "the ranking window -- the top_k actually passed to recall
    asserted for the default factor and for a factor of 25 (window 37)."
    """
    config_path = write_config(tmp_path, extra_yaml="search:\n  collapse_pool_factor: 25\n")
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        for i in range(50):
            store.put(("win",), f"k{i}", {"text": f"word{i}"})
        core = core_of(store)
        calls = spy_core(core)
        store.search(("win",), query="word")
        top_ks = _recall_top_ks(calls)
        assert top_ks == [37]
    finally:
        store.close()


def test_ranking_window_935_numerator_is_exact_not_936(tmp_path: Path) -> None:
    """Expected: with collapse_pool_factor=24 and enough indexed candidates, top_k is
    exactly 38 (935 // 24), not 39 (936 // 24). The other two factor tests cannot tell the
    literal numerator from its neighbor: at factor 4 both quotients (233, 234) lie above the
    50-item ceiling, and at factor 25 both are 37. The two floor-divisions differ only at a
    factor 936 is a multiple of, and 24 is the smallest such factor whose window stays under
    the ceiling (the next smaller one, 18, floor-divides 935 to 51 -- already past the
    ceiling, so it could never discriminate either).

    Source: "w = min(indexed candidates, 50, 935 // collapse_pool_factor)" --
    pinning the literal 935 itself.
    """
    config_path = write_config(tmp_path, extra_yaml="search:\n  collapse_pool_factor: 24\n")
    from langgraph.store.base import PutOp

    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        store.batch([PutOp(("win12",), f"k{i}", {"text": f"word{i}"}) for i in range(90)])
        core = core_of(store)
        calls = spy_core(core)
        store.search(("win12",), query="word")
        top_ks = _recall_top_ks(calls)
        assert top_ks == [38]
    finally:
        store.close()


def test_ranking_window_binds_on_the_real_indexed_count_not_doubled_or_dropped(
    opened_store: EngravaStore,
) -> None:
    """Expected: with only 3 indexed candidates (well under both the 50-item ceiling and
    the factor-based fallback bound), top_k passed to recall is exactly 3 -- the smallest
    of the three bounds must actually be the real indexed count, not double it, and the
    indexed-count term itself must actually participate in the min().

    Source: "w = min(indexed candidates, 50, 935 // collapse_pool_factor)" --
    exercised with the indexed-candidate count as the binding (smallest)
    term, which the 50-ceiling and factor tests above never make the
    smallest of the three.
    """
    for i in range(3):
        opened_store.put(("win3",), f"k{i}", {"text": f"word{i}"})
    core = core_of(opened_store)
    calls = spy_core(core)
    opened_store.search(("win3",), query="word")
    top_ks = _recall_top_ks(calls)
    assert top_ks == [3]


def test_window_of_exactly_one_indexed_candidate_still_calls_recall(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: with exactly one indexed candidate and a real query, the search returns that
    complete item ranked, with engrava's own recall score for it (window 1 is above zero, the
    lower boundary), not the unranked ``None``.

    Source: "at most w items are ranked"; w=1 here. The boundary itself
    (window > 0, not window > 1) is what this test pins.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("win1",), "k", {"text": "onlyterm"})
    ranked = recall_directly(opened_store, "onlyterm", top_k=1, prefix=("win1",))
    assert [thought_id for thought_id, _score in ranked] == [_mapping.thought_id(("win1",), "k")]
    assert search_dicts(opened_store.search(("win1",), query="onlyterm")) == [
        search_item_dict(("win1",), "k", {"text": "onlyterm"}, score=ranked[0][1])
    ]


def test_zero_indexed_candidates_with_a_query_never_calls_recall(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: with a candidate present but NONE indexed, a query search reaches the core
    through its transaction scope and one candidate statement only -- ``recall`` is never
    called (window 0 is skipped, not passed as ``top_k=0``) -- and returns the complete item
    unranked, score ``None``.

    Source: same boundary, the other side -- window == 0 (no indexed
    candidates) must SKIP calling recall.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("win0",), "k", {"text": "neverindexed"}, index=False)
    with observe_core_access(opened_store) as access:
        results = opened_store.search(("win0",), query="neverindexed")
    assert {
        "calls": access.calls,
        "statement_count": len(access.statements),
        "results": search_dicts(results),
    } == {
        "calls": ["suspend_auto_commit", "execute_mindql"],
        "statement_count": 1,
        "results": [search_item_dict(("win0",), "k", {"text": "neverindexed"})],
    }


def test_recall_hits_outside_the_filtered_candidate_set_are_skipped_not_appended(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a search with BOTH a query and a filter, where a same-prefix indexed item
    matches the query but fails the filter, returns exactly the one item that passes the
    filter, complete, with engrava's own recall score for it -- the other recall hit, outside
    the filtered candidates, is not appended (appending it would raise, since that id has no
    filtered candidate).

    Source: "kept if the filter matches" -- recall's own MetadataFilter
    scoping (kind, indexed, namespace prefix) knows nothing about the
    op-level value filter, so a recall hit can legitimately name an id
    outside the filtered candidate set; the "and", not "or", between
    "is a candidate" and "not yet scored" is what skips it.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("filterwin",), "keep", {"group": 0, "text": "sharedterm"})
    opened_store.put(("filterwin",), "exclude", {"group": 1, "text": "sharedterm"})
    # Window: one indexed candidate passes the filter, so top_k is 1.
    scores = dict(recall_directly(opened_store, "sharedterm", top_k=1, prefix=("filterwin",)))
    keep_id = _mapping.thought_id(("filterwin",), "keep")
    assert search_dicts(
        opened_store.search(("filterwin",), query="sharedterm", filter={"group": 0})
    ) == [
        search_item_dict(
            ("filterwin",), "keep", {"group": 0, "text": "sharedterm"}, score=scores.get(keep_id)
        )
    ]


def test_fallback_path_search_over_1000_candidates_returns_all_across_pages(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: with 1,000 indexed candidates (one batch, one controlled instant),
    ``collapse_pool_factor=25``, no FTS table and no vector provider (the fallback path -- no
    usable query arm), and the real SQLite bound-variable ceiling lowered to 999, paging a
    query search 100 at a time returns, in order, exactly the complete ``SearchItem.dict()``
    of every candidate once: first the items engrava's own recall ranks (its order, its
    scores), then every other one in the no-query order (namespace then key), score
    ``None`` -- namespace, key, value (the fixture's own), both timestamps and score
    compared.

    The window this adapter computes (``min(1000, 50, 935 // 25)`` = 37) keeps the
    fallback's own backfill fetch (``top_k * collapse_pool_factor`` = 925) under the lowered
    999-variable ceiling. Counter-state: an unbounded window (``window = num_indexed`` =
    1,000) -- under which the same search raises SQLite's own "too many SQL variables"
    error, not a silent truncation.

    Source: "a fallback-path search over 1,000 indexed candidates with
    factor 25 under a 999-variable SQLite limit that succeeds and
    returns all 1,000 across pages."
    """
    del batch_clock  # every batch below reads the fixed instant
    config_path = write_config(tmp_path, extra_yaml="search:\n  collapse_pool_factor: 25\n")
    from engrava_integrations.langgraph import EngravaStore

    namespace = ("fallback1000",)
    values = {f"k{i}": {"text": f"word{i}", "n": i} for i in range(1000)}
    store = EngravaStore.open(config_path)
    try:
        store.batch([PutOp(namespace, key, value) for key, value in values.items()])
    finally:
        store.close()

    # Construct the fallback state honestly: drop thought_fts and its
    # triggers on the closed file, then reopen through EngravaStore.open
    # (no embedding provider configured either) -- see
    # drop_fts_on_closed_file's own docstring.
    drop_fts_on_closed_file(config_path)

    store = EngravaStore.open(config_path)
    try:
        assert core_of(store)._fts_available is False
        lower_sqlite_variable_limit(store, 999)

        # top_k=37, the exact window this adapter's own formula computes
        # here -- not 1000: recall() itself binds top_k * factor ids in one
        # statement for its own fallback backfill.
        ranked = recall_directly(store, "word", top_k=37, prefix=namespace)
        key_of = {_mapping.thought_id(namespace, key): key for key in values}
        ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
        assert ranked_keys, "recall() must rank something real, or this tests nothing"
        expected = [
            search_item_dict(namespace, key_of[thought_id], values[key_of[thought_id]], score=score)
            for thought_id, score in ranked
        ] + [
            search_item_dict(namespace, key, values[key])
            for key in sorted(values)
            if key not in ranked_keys
        ]

        # A LIST of complete dicts, page after page: a page returning the
        # same item twice, or any field wrong, shows here.
        assert all_search_pages(store, namespace, query="word", page_size=100) == expected
    finally:
        store.close()


@pytest.mark.parametrize("branch", RANKING_BRANCHES)
def test_unindexed_item_never_ranked_yet_still_returned(
    tmp_path: Path, batch_clock: BatchClock, branch: str
) -> None:
    """Expected: of two items with the same text ("cats"), one put with index=False, beside a
    third indexed item ("dogs"), a query search for "cats" returns first the indexed items
    engrava's own recall ranks in a window of two -- in its order, with its scores, the
    "cats" item among them with a real score, the unindexed one never -- then every other
    item with score ``None`` in the no-query order, the unindexed one among them; complete,
    on each of engrava's three ranking branches (full-text, fallback, semantic; on the
    semantic branch all three items, the unindexed one's placeholder text included, are
    embedded).

    Source: "An unindexed item never ranked yet returned... every
    matching item is therefore reachable whatever the query"; the
    README's "index=False ... keeps an item out of ranked results, but it
    does not stop Engrava embedding the item's placeholder text on write
    when a provider is configured and auto_embed is on."
    Counter-states: index=False ignored (the item is then indexed and
    ranked); recall's own filter without the indexed flag (the fallback
    and the vector arm can then rank the placeholder).
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = ("unindexed",)
    values = {
        "indexed_item": {"text": "cats"},
        "unindexed_item": {"text": "cats"},
        "contrast_item": {"text": "dogs"},
    }
    with store_on_ranking_branch(tmp_path, branch) as store:
        for key, value in values.items():
            store.put(namespace, key, value, index=False if key == "unindexed_item" else None)
        stored = store._bridge.call_sync(lambda: whole_database(core_of(store)))
        assert len(stored["embedding"]) == (3 if branch == "semantic" else 0)
        ranked = recall_directly(store, "cats", top_k=2, prefix=namespace)
        key_of = {_mapping.thought_id(namespace, key): key for key in values}
        ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
        assert "indexed_item" in ranked_keys, "recall() must rank the indexed item"
        expected = [
            search_item_dict(namespace, key_of[thought_id], values[key_of[thought_id]], score=score)
            for thought_id, score in ranked
        ] + [
            search_item_dict(namespace, key, values[key])
            for key in sorted(values)
            if key not in ranked_keys
        ]
        assert [
            "unindexed_item" in ranked_keys,
            search_dicts(store.search(namespace, query="cats")),
        ] == [False, expected]


def test_ranked_scores_and_order_pinned_against_the_recall_result(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a query search returns, complete, first the items engrava's own recall
    ranks -- in recall's order, each with recall's own score, passed through as returned --
    then every other candidate in the no-query order with score ``None``.

    Source: "the ranked part is .results in order... each with its
    combined_score... passed through as returned."
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = ("pin",)
    values = {
        "a": {"text": "alpha beta"},
        "b": {"text": "beta gamma"},
        "c": {"text": "gamma delta"},
    }
    for key, value in values.items():
        opened_store.put(namespace, key, value)

    ranked = recall_directly(opened_store, "beta", top_k=3, prefix=namespace)
    key_of = {_mapping.thought_id(namespace, key): key for key in values}
    ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
    assert ranked_keys, "recall() must rank something real, or this tests nothing"
    expected = [
        search_item_dict(namespace, key_of[thought_id], values[key_of[thought_id]], score=score)
        for thought_id, score in ranked
    ] + [
        search_item_dict(namespace, key, values[key])
        for key in sorted(values)
        if key not in ranked_keys
    ]
    assert search_dicts(opened_store.search(namespace, query="beta")) == expected


def test_pagination_pages_cross_the_ranked_unranked_boundary_and_run_past_the_end(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: paging a query search 4 at a time over 12 items (six "needle" items engrava's
    own recall ranks, six unrelated ones) returns, page by page and complete, the ranked part
    (recall's order and scores) followed by the unranked part (namespace then key, every
    item sharing one controlled instant), score ``None`` -- the second page straddling the
    boundary -- and an offset past the end returns ``[]``.

    Source: the pagination contract's own "query pages crossing from
    ranked into unranked items, offsets past the end," with recall()
    called directly for the ranked part, never a freshly-recomputed
    expectation. page_size=4 over 12 items (6 ranked) crosses that
    boundary inside the second page without being told where it falls;
    offset=16 is 4 past the 12-item end.
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = ("pagewin",)
    values = {f"needle{i}": {"text": f"needle haystack needle{i}"} for i in range(6)}
    values |= {f"other{i}": {"text": f"unrelated content other{i}"} for i in range(6)}
    for key, value in values.items():
        opened_store.put(namespace, key, value)

    ranked = recall_directly(opened_store, "needle", top_k=12, prefix=namespace)
    key_of = {_mapping.thought_id(namespace, key): key for key in values}
    ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
    # A real, non-vacuous boundary: recall ranked exactly the six needle
    # items, never the unrelated siblings.
    assert sorted(ranked_keys) == [f"needle{i}" for i in range(6)]
    expected = [
        search_item_dict(namespace, key_of[thought_id], values[key_of[thought_id]], score=score)
        for thought_id, score in ranked
    ] + [
        search_item_dict(namespace, key, values[key])
        for key in sorted(values)
        if key not in ranked_keys
    ]

    pages = [
        opened_store.search(namespace, query="needle", limit=4, offset=offset)
        for offset in (0, 4, 8, 16)
    ]
    assert [search_dicts(page) for page in pages] == [
        expected[0:4],
        expected[4:8],
        expected[8:12],
        [],
    ]


def test_fts_only_path_no_embeddings_configured(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: with no embeddings configured, a keyword query returns the one item holding
    the keyword ranked first, with engrava's own recall score, then the other item unranked
    -- both complete.

    Source: "the FTS-only path." Counter-state: a search that never
    passes its query on to recall (every item then comes back unranked).
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = ("ftsonly",)
    opened_store.put(namespace, "a", {"text": "uniqueneedle in haystack"})
    opened_store.put(namespace, "b", {"text": "nothing related"})
    ranked = recall_directly(opened_store, "uniqueneedle", top_k=2, prefix=namespace)
    assert [thought_id for thought_id, _score in ranked] == [_mapping.thought_id(namespace, "a")]
    assert search_dicts(opened_store.search(namespace, query="uniqueneedle")) == [
        search_item_dict(namespace, "a", {"text": "uniqueneedle in haystack"}, score=ranked[0][1]),
        search_item_dict(namespace, "b", {"text": "nothing related"}),
    ]


def test_graph_expansion_product_at_899_is_accepted_at_open(tmp_path: Path) -> None:
    """Expected: a store with graph_expansion_top_n * reflection_source_ceiling == 899 opens
    (and closes) without error.

    Source: "a configuration at 900 is refused at open... the defaults
    (5 x 50 = 250) are accepted" -- this is the exact boundary itself.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "search:\n"
            "  graph_expansion_top_n: 29\n"
            "  graph_expansion_reflection_source_ceiling: 31\n"
        ),
    )
    assert _opens(config_path)


def test_graph_expansion_product_at_900_is_refused_at_open(tmp_path: Path) -> None:
    """Expected: graph_expansion_top_n * reflection_source_ceiling == 900 is refused at open,
    with the adapter's own pinned message naming both settings, their product, and the 899
    bound.

    Source: same boundary, one past it -- "a configuration at 900 is
    refused at open with the pinned message." Counter-state: the
    open-time check removed, under which this opens.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "search:\n"
            "  graph_expansion_top_n: 30\n"
            "  graph_expansion_reflection_source_ceiling: 30\n"
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    with pytest.raises(UnsupportedStoreConfigurationError) as exc_info:
        EngravaStore.open(config_path)
    assert str(exc_info.value) == (
        "this store's search.graph_expansion_top_n (30) times "
        "search.graph_expansion_reflection_source_ceiling (30) = 900, "
        "which exceeds the supported bound of 899; lower one of the two "
        "settings, or disable graph_expansion_enabled"
    )


def test_graph_expansion_disabled_skips_the_check_regardless_of_product(tmp_path: Path) -> None:
    """Expected: with graph_expansion_enabled=False, a store whose product is 10,000 opens
    (and closes) without error.

    Source: "Refuses... when the host's graph expansion is enabled
    with [a product] above 899" -- the check is conditional on
    graph_expansion_enabled.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "search:\n"
            "  graph_expansion_enabled: false\n"
            "  graph_expansion_top_n: 100\n"
            "  graph_expansion_reflection_source_ceiling: 100\n"
        ),
    )
    assert _opens(config_path)


def test_fallback_ranks_every_item_with_one_flat_score_when_fts_is_unavailable(
    config_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: with the FTS table and its triggers dropped (no vector provider configured
    either), and one of three items updated after the other two were written, a query
    search returns every live item ranked -- in exactly the order engrava's own recall
    returns them, every one with the same, non-``None`` score that recall gives it --
    complete; it neither degrades to the unranked ``None`` path nor raises against the
    missing index.

    Source: "drop the FTS table and its triggers on a test store with raw
    SQL in a fixture. That constructs the state; it is not a production
    path. Then pin the fallback's scores against the recall result."
    Counter-states: a search that never passes its query on to recall
    (every item then unranked), a ranked score replaced by 0.0, and tied
    ranked items re-sorted newest first by their own update time (the
    updated item would then lead).

    **Construction, honestly:** the table and its triggers are dropped
    with raw SQL on the *closed* database file, then the store is
    reopened through the real, public :meth:`EngravaStore.open` so the
    core's own schema bootstrap discovers the missing table itself --
    bootstrap does **not** recreate ``thought_fts`` on open.
    """
    from engrava_integrations.langgraph import EngravaStore

    namespace = ("nofts",)
    values = {"a": {"text": "alpha"}, "b": {"text": "beta"}, "c": {"text": "gamma"}}
    store = EngravaStore.open(config_path)
    try:
        for i, (key, value) in enumerate(values.items()):
            batch_clock.set(FIXED_INSTANT + timedelta(seconds=i))
            store.put(namespace, key, value)
        batch_clock.set(FIXED_INSTANT + timedelta(seconds=3))
        values["a"] = {"text": "alpha, updated"}
        store.put(namespace, "a", values["a"])
    finally:
        store.close()

    drop_fts_on_closed_file(config_path)

    store = EngravaStore.open(config_path)
    try:
        assert core_of(store)._fts_available is False
        ranked = recall_directly(store, "anything", top_k=3, prefix=namespace)
        key_of = {_mapping.thought_id(namespace, key): key for key in values}
        assert sorted(key_of[thought_id] for thought_id, _score in ranked) == ["a", "b", "c"]
        flat = {score for _thought_id, score in ranked}
        assert len(flat) == 1
        assert None not in flat
        updated_at = {"a": _at(3), "b": _at(1), "c": _at(2)}
        created_at = {"a": _at(0), "b": _at(1), "c": _at(2)}
        assert search_dicts(store.search(namespace, query="anything")) == [
            search_item_dict(
                namespace,
                key_of[thought_id],
                values[key_of[thought_id]],
                created_at=created_at[key_of[thought_id]],
                updated_at=updated_at[key_of[thought_id]],
                score=score,
            )
            for thought_id, score in ranked
        ]
    finally:
        store.close()


def test_search_statement_bound_one_candidate_statement_no_per_item_statement(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: over 25 items in scope, a no-query search with limit 1 reaches the core
    through its transaction scope and exactly one candidate statement -- SQLite runs one
    statement in all -- yet calls the decoder 25 times; a query search with limit 1 also
    calls it 25 times and makes exactly one ``execute_mindql`` call and one ``recall`` call.

    Source: "one candidate statement and at most one recall per search,
    no per-item statement"; "the adapter decodes and filters every
    candidate in the prefix, whatever the page size." Counter-state: a
    per-item candidate read, under which the statement count scales
    with N.
    """
    from engrava_integrations.langgraph import _mapping as mapping_module

    for i in range(25):
        opened_store.put(("cost",), f"k{i}", {"text": f"word{i}"})

    decoded: list[str] = []
    original_decode = mapping_module.decode_record

    def _counting_decode(*, row_id: str, namespace_obj: object) -> object:
        decoded.append(row_id)
        return original_decode(row_id=row_id, namespace_obj=namespace_obj)

    monkeypatch.setattr(mapping_module, "decode_record", _counting_decode)
    with observe_core_access(opened_store) as no_query:
        opened_store.search(("cost",), limit=1)
    decoded_by_the_no_query_search = len(decoded)
    with observe_core_access(opened_store) as with_query:
        opened_store.search(("cost",), query="word", limit=1)
    assert {
        "no_query_calls": no_query.calls,
        "no_query_statement_count": len(no_query.statements),
        "no_query_decoded": decoded_by_the_no_query_search,
        "query_decoded": len(decoded) - decoded_by_the_no_query_search,
        "query_execute_mindql_calls": with_query.calls.count("execute_mindql"),
        "query_recall_calls": with_query.calls.count("recall"),
    } == {
        "no_query_calls": ["suspend_auto_commit", "execute_mindql"],
        "no_query_statement_count": 1,
        "no_query_decoded": 25,
        "query_decoded": 25,
        "query_execute_mindql_calls": 1,
        "query_recall_calls": 1,
    }
