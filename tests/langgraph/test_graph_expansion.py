"""Graph expansion under a 999-variable limit, at the 899 boundary (``top_n x ceiling``).

Builds REFLECTION seeds and ``CONSOLIDATED_FROM`` edges through the core's
own public write API (``bulk_store``, ``create_edge``, edges issued
concurrently in one batch rather than one call each), configures the host
entirely through the YAML ``load_config`` reads, and uses
``sqlite3.Connection.set_trace_callback`` on the core's real connection to
read the exact SQL the traversal issues -- with every bound id substituted
as a literal, so the id count is counted directly off the statement that
ran, not assumed from the adapter's own arithmetic.

Two cases, both at the ``29 x 31 = 899`` boundary:

* **(a)** the default per-seed cap (20), a 32-label prefix. The query
  reaches REFLECTION seeds carrying 899 distinct sources in all. The
  **source filter** (``_filter_observation_ids``'s own statement) binds
  968 parameters: 899 ids + 1 expiry + 68 filter parameters (the 32-label
  prefix's own kind/indexed/namespace predicates, two bound values each).
* **(b)** the same ``top_n``/ceiling, but a per-seed cap of 31 (so every
  one of the 31 sources per reflection is pulled, not only the default
  20). The query's two arms (FTS and vector, each capped at 50 by
  ``search_hybrid``'s own ``fts_top_k``/``vector_top_k``) return 100
  *disjoint* candidates -- 29 REFLECTIONs plus 21 plain items matching
  the query by keyword (the FTS arm's exact 50), and 50 more matching it
  only by a loopback-provider synonym with no shared word at all (the
  vector arm's exact 50, cosine 1.0, zero overlap with the FTS arm's by
  construction -- see the test's own docstring). The seeds then add 899
  distinct sources via expansion. The **reflection lookup**
  (``_apply_reflection_filter_boost``'s own ``IN`` list, run against the
  whole fused candidate set) binds 999 distinct ids: 100 + 899.

Both succeed and return every matching item -- not merely that the SQL ran
without error.

The open-time boundary itself -- a product of 900 refused with the pinned
message, 899 accepted, counter-state the open-time check removed entirely
-- is covered in ``test_search.py``
(``test_graph_expansion_product_at_900_is_refused_at_open`` and its 899
sibling), not duplicated here: this module's own two tests below are the
only ones that assert the *traced bound-parameter counts*; the open-time
accept/refuse boundary at the same ``29 x 31``/``30 x 30`` values is
covered there.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import pytest
from engrava import (
    EdgeRecord,
    EdgeType,
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations.langgraph import _mapping
from tests.conftest import write_config
from tests.langgraph.conftest import (
    FIXED_INSTANT_TEXT,
    core_of,
    lower_sqlite_variable_limit,
    recall_directly,
    search_dicts,
    search_item_dict,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from engrava import SqliteEngravaCore

pytestmark = pytest.mark.integration

_N_REFLECTIONS = 29
_N_SOURCES_PER_REFLECTION = 31
assert _N_REFLECTIONS * _N_SOURCES_PER_REFLECTION == 899

#: The statement ``_filter_observation_ids`` issues (case a): one bound id
#: per CONSOLIDATED_FROM target, plus the expiry and metadata-filter params.
_SOURCE_FILTER_MARKER = "thought_type = 'OBSERVATION' AND thought_id IN ("
#: The statement ``_apply_reflection_filter_boost`` issues (case b): one
#: bound id per candidate in the whole fused set, no filter clause of its
#: own at all.
_REFLECTION_LOOKUP_MARKER = "thought_type = 'REFLECTION' AND thought_id IN ("
_IN_LIST_RE_TEMPLATE = r"{}([^)]*)\)"
#: A bound id, as the trace callback renders it once substituted: a quoted
#: UUID string literal.
_UUID_LITERAL_RE = re.compile(r"'[0-9a-f-]{36}'")


def _store_item_record(
    *, namespace: tuple[str, ...], key: str, text: str, thought_type: ThoughtType
) -> tuple[ThoughtRecord, str]:
    """Build one valid, decodable store-item record of the given ``thought_type``.

    Mirrors ``_batch._build_thought_record`` exactly -- the only difference
    is the caller's own choice of ``thought_type``, which the adapter's own
    write path never varies (every put through the public API is a NOTE).
    REFLECTION and OBSERVATION rows reach the store only through this
    lower-level path.
    """
    row_id = _mapping.thought_id(namespace, key)
    value_json = _mapping.frozen_json({"text": text})
    metadata = _mapping.build_metadata(
        namespace=namespace,
        key=key,
        row_id=row_id,
        value_json=value_json,
        indexed=True,
        created_at=FIXED_INSTANT_TEXT,
        updated_at=FIXED_INSTANT_TEXT,
    )
    record = ThoughtRecord(
        thought_id=row_id,
        thought_type=thought_type,
        essence=_mapping.derive_essence(text),
        content=text,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=_mapping.SOURCE_LABEL,
        pinned=True,
        metadata=cast("dict[str, Any]", metadata),
    )
    return record, row_id


async def _write_reflection_fixture(
    core: SqliteEngravaCore,
    *,
    prefix: tuple[str, ...],
    query_term: str,
    reflection_text_suffix: str = "",
) -> tuple[list[str], list[str]]:
    """Write 29 REFLECTION seeds and 31 distinct OBSERVATION sources each, with their edges.

    One ``bulk_store`` call for every thought (29 + 899 = 928 rows, not one
    call per row), and every ``CONSOLIDATED_FROM`` edge issued concurrently
    through ``asyncio.gather`` -- one batch of 899 concurrent ``create_edge``
    calls, not 899 sequential ones -- since the core has no bulk edge-write
    API of its own. The reflections' own text carries ``query_term``, so a
    query for it finds them directly; the observations' own text never
    does, so they are only ever reached through expansion. ``reflection_text_suffix``
    (default empty, case (a)'s own byte-identical text) lets case (b) add
    its own extra words -- diluting the reflections' embedding just enough
    that they lose the vector arm's own top-50 to a fixture of candidates
    at cosine 1.0, without losing the FTS arm's own ranking, which this
    helper's case (a) caller never needs.
    """
    reflections: list[ThoughtRecord] = []
    reflection_ids: list[str] = []
    for i in range(_N_REFLECTIONS):
        record, row_id = _store_item_record(
            namespace=prefix,
            key=f"reflection-{i}",
            text=f"{query_term} seed {i}{reflection_text_suffix}",
            thought_type=ThoughtType.REFLECTION,
        )
        reflections.append(record)
        reflection_ids.append(row_id)

    observations: list[ThoughtRecord] = []
    observation_ids: list[str] = []
    for i in range(_N_REFLECTIONS):
        for j in range(_N_SOURCES_PER_REFLECTION):
            record, row_id = _store_item_record(
                namespace=prefix,
                key=f"observation-{i}-{j}",
                text=f"unrelated source content {i} {j}",
                thought_type=ThoughtType.OBSERVATION,
            )
            observations.append(record)
            observation_ids.append(row_id)

    await core.bulk_store([*reflections, *observations], deduplicate=False)

    edges = [
        EdgeRecord(
            edge_id=str(uuid4()),
            from_thought_id=reflection_ids[i],
            to_thought_id=observation_ids[i * _N_SOURCES_PER_REFLECTION + j],
            edge_type=EdgeType.CONSOLIDATED_FROM,
            weight=1.0 - (j / (_N_SOURCES_PER_REFLECTION * 2)),
            created_cycle=0,
        )
        for i in range(_N_REFLECTIONS)
        for j in range(_N_SOURCES_PER_REFLECTION)
    ]
    await asyncio.gather(*(core.create_edge(edge) for edge in edges))
    return reflection_ids, observation_ids


def _expected_page(
    store: object, prefix: tuple[str, ...], query: str, texts: dict[str, str]
) -> list[dict[str, object]]:
    """The complete expected search page over ``texts`` (key -> stored text) for ``query``.

    The ranked part is engrava's own recall result for the adapter's window (the smallest
    of the indexed candidates, 50 and 935 // the default factor 4 -- here always 50), its
    order and scores as returned; then every other item in the no-query order -- every row
    of this fixture shares one stamped instant, so namespace then key.
    """
    ranked = recall_directly(store, query, top_k=50, prefix=prefix)  # type: ignore[arg-type]
    key_of = {_mapping.thought_id(prefix, key): key for key in texts}
    ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
    return [
        search_item_dict(
            prefix, key_of[thought_id], {"text": texts[key_of[thought_id]]}, score=score
        )
        for thought_id, score in ranked
    ] + [
        search_item_dict(prefix, key, {"text": texts[key]})
        for key in sorted(texts)
        if key not in ranked_keys
    ]


def _traced_statements(trace: list[str], marker: str) -> list[str]:
    return [sql for sql in trace if marker in sql]


def _bound_ids_in(statement: str, marker: str) -> list[str]:
    pattern = re.compile(_IN_LIST_RE_TEMPLATE.format(re.escape(marker)))
    match = pattern.search(statement)
    assert match is not None, statement
    return _UUID_LITERAL_RE.findall(match.group(1))


def test_graph_expansion_899_boundary_source_filter_binds_968_at_the_deepest_prefix(  # noqa: PLR0915 -- one boundary scenario: the trace, the page and the 967/968 checks share one fixture
    tmp_path: Path,
) -> None:
    """Expected: case (a) -- 29 REFLECTIONs x 31 CONSOLIDATED_FROM sources (899 total), the
    default per-seed cap, a 32-label prefix. The source-filter statement
    (``_filter_observation_ids``) binds exactly 968 parameters (899 ids + 1 expiry + 68 filter
    parameters), observed through the connection's own trace callback, and the search
    returns every matching item, complete: the page equals, item for item, engrava's own
    recall ranking (order and scores) followed by every other item in key order. 968 is
    also the search's own largest statement, and an executed boundary (not an assumption)
    pins it exactly: the same search returns the same complete page with the real SQLite
    bound-variable ceiling lowered to 968, and raises "too many SQL variables" at 967.

    Source: "graph expansion under a 999-variable limit... (a) top_n 29,
    ceiling 31, the default per-seed cap of 20, a 32-label prefix whose
    query reaches REFLECTION seeds carrying 899 distinct sources in all
    -- the source filter binds 968 parameters."
    """
    query_term = "gexpand968marker"
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "search:\n"
            "  graph_expansion_top_n: 29\n"
            "  graph_expansion_reflection_source_ceiling: 31\n"
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        core = core_of(store)
        prefix = tuple(f"d{i}" for i in range(32))
        _reflection_ids, observation_ids = store._bridge.call_sync(
            lambda: _write_reflection_fixture(core, prefix=prefix, query_term=query_term)
        )

        texts = {f"reflection-{i}": f"{query_term} seed {i}" for i in range(_N_REFLECTIONS)}
        texts |= {
            f"observation-{i}-{j}": f"unrelated source content {i} {j}"
            for i in range(_N_REFLECTIONS)
            for j in range(_N_SOURCES_PER_REFLECTION)
        }
        expected = _expected_page(store, prefix, query_term, texts)
        assert len(expected) == len(texts)

        trace: list[str] = []
        store._bridge.call_sync(lambda: core._db.set_trace_callback(trace.append))
        try:
            assert search_dicts(store.search(prefix, query=query_term, limit=2000)) == expected
        finally:
            store._bridge.call_sync(lambda: core._db.set_trace_callback(None))  # type: ignore[arg-type]

        statements = _traced_statements(trace, _SOURCE_FILTER_MARKER)
        assert len(statements) == 1, trace
        bound_ids = _bound_ids_in(statements[0], _SOURCE_FILTER_MARKER)
        assert len(bound_ids) == 899
        assert set(bound_ids) == {f"'{oid}'" for oid in observation_ids}

        # No other statement traced for this same search binds more than
        # the source filter does -- checked from the trace, not assumed.
        # The id-list marker (one bound id per quoted UUID literal) is the
        # only thing that scales with this fixture's size; every other
        # traced statement's own count stays far below 899 even before
        # adding the source filter's own 68-param filter-clause overhead,
        # so none can approach 968. (The reflection-lookup statement --
        # `_apply_reflection_filter_boost`'s own IN list -- is the closest
        # rival: in case (a), with the default 20-per-reflection expansion
        # cap, it binds 29 REFLECTIONs + up to 580 capped sources, well
        # under 899 on its own, and carries no filter clause at all.)
        other_uuid_counts = {
            sql[:80]: len(_UUID_LITERAL_RE.findall(sql)) for sql in trace if sql not in statements
        }
        assert all(count <= len(bound_ids) for count in other_uuid_counts.values()), (
            other_uuid_counts
        )

        # The statement's own full bound-parameter count (968), counted
        # directly off the SAME traced statement text -- not assumed:
        # the trace callback renders the expanded statement with every
        # bound value already substituted as a literal (no "?" left at
        # all), so every remaining bound value is still right there to
        # count. The expiry gate contributes its own one timestamp
        # literal, counted directly (not assumed to be exactly one) by
        # matching the literal "expires_at > '...'" comparison the gate
        # always renders as; each ``json_extract(metadata_json, ...)``
        # filter comparison contributes exactly two (its own json path,
        # then its own comparison value) -- kind and indexed are one
        # predicate each, every namespace label is its own predicate.
        assert statements[0].count("?") == 0
        expiry_literal_count = statements[0].count("expires_at > '")
        assert expiry_literal_count == 1
        filter_comparison_count = statements[0].count("json_extract(metadata_json,")
        assert filter_comparison_count == 2 + len(prefix)  # kind, indexed, one per label
        filter_param_count = 2 * filter_comparison_count
        total_param_count = len(bound_ids) + expiry_literal_count + filter_param_count
        assert total_param_count == 968

    finally:
        store.close()

    # Executed boundary, not an assumption: the same search over the same,
    # already-written data still succeeds with the real ceiling lowered to
    # exactly 968, and raises "too many SQL variables" one below it, at
    # 967 -- pinning 968 as the largest statement this search actually
    # issues. Each check reopens the store fresh (the data file already
    # has the fixture written above): reusing the first store's own
    # connection after a search has already run on it does not
    # discriminate here, because sqlite3's own statement cache keeps the
    # already-prepared statement (same placeholder count, same SQL text)
    # from before the limit was lowered, so a lowered limit is never
    # actually re-checked against it.
    store_967 = EngravaStore.open(config_path)
    try:
        lower_sqlite_variable_limit(store_967, 967)
        with pytest.raises(sqlite3.OperationalError, match="too many SQL variables"):
            store_967.search(prefix, query=query_term, limit=2000)
    finally:
        store_967.close()

    store_968 = EngravaStore.open(config_path)
    try:
        lower_sqlite_variable_limit(store_968, 968)
        assert search_dicts(store_968.search(prefix, query=query_term, limit=2000)) == expected
    finally:
        store_968.close()


async def _write_plain_items(
    core: SqliteEngravaCore,
    *,
    prefix: tuple[str, ...],
    keys: list[str],
    text_for_key: Callable[[str], str],
) -> list[str]:
    """Write one ordinary NOTE-typed store item per key, directly through the core.

    Through ``core.bulk_store`` rather than the adapter's own ``put`` --
    this already runs inside a ``call_sync``-admitted coroutine on the
    bridge's own loop, where a second admitted call (what ``put``/``aput``
    would attempt) is refused as reentry. ``text_for_key`` lets each key
    carry its own content (case (b) uses this for two disjoint groups: a
    keyword match and a synonym match with no shared word).
    """
    records_and_ids = [
        _store_item_record(
            namespace=prefix,
            key=key,
            text=text_for_key(key),
            thought_type=ThoughtType.NOTE,
        )
        for key in keys
    ]
    await core.bulk_store([record for record, _id in records_and_ids], deduplicate=False)
    return keys


def test_graph_expansion_899_boundary_reflection_lookup_binds_999_distinct_ids(
    tmp_path: Path,
) -> None:
    """Expected: case (b) -- the same top_n (29) and ceiling (31), but a per-seed cap of 31
    (every source per reflection is pulled, not only the default 20), and a query matching
    at least 100 full-text-only and 100 vector-only candidates. The reflection lookup
    (``_apply_reflection_filter_boost``'s own ``IN`` list, run against the whole fused
    candidate set, after each arm's own 50-item cap and before the final result truncation)
    binds exactly 999 distinct ids: 100 fused candidates + 899 expanded sources.
    The search succeeds on every engrava in the declared range and returns every matching
    item, complete: the page equals, item for item, engrava's own recall ranking (order and
    scores) followed by every other item in key order -- every REFLECTION, every expanded
    OBSERVATION source, and all 200 FTS-only and vector-only candidates (an item outside
    both arms' own top 50 is still reachable through the adapter's documented unranked
    fallback).

    **Why at least 100 per arm, not 50.** A construction with *exactly* 50
    full-text-only and 50 vector-only candidates never actually exercises either arm's
    own cap -- with only 50 available, there is no 51st
    competitor for the cap to exclude, so the same count would come back even with the cap
    removed entirely. 100 of each forces real truncation: each arm must pick its own best
    50 of more than 50 available.

    **How the two arms are kept from needing the SAME 50 reflections twice.**
    ``search_hybrid`` runs ``search_fts`` and ``search_similar`` independently, each capped
    at 50 (``fts_top_k``/``vector_top_k``), over the same namespace/metadata-filtered
    candidate set:

    * The query is ``"cats"``. The 29 REFLECTIONs (``"cats seed {i} padding alpha"``) and
      100 plain FTS-only items (``"cats padding filler words extra content number {i} more
      text here"``, deliberately longer and more diluted) all contain the literal word
      "cats". FTS5's own length-normalized ranking favors the REFLECTIONs' shorter,
      more concentrated match, so the FTS arm's top 50 is the 29 REFLECTIONs plus the best
      21 of the 100 FTS-only items -- exercising the cap (79 of the 100 are excluded).
    * 100 plain items hold *only* a loopback-provider synonym ("feline"/"kitten") with no
      other word at all -- no "cats", so the FTS arm never sees them. The loopback
      provider's fixed anchor vocabulary gives "cats"/"feline"/"kitten" the *same* base
      vector, so each of these 100 has cosine similarity 1.0 to the query -- the true
      maximum, strictly above the REFLECTIONs' own diluted ("padding alpha") cosine. The
      vector arm's top 50 is therefore 50 of these 100 synonym items, with none of the
      REFLECTIONs competing for a vector-arm slot at all (they lose that arm cleanly,
      rather than tying with 100 other candidates at the exact same score, which would
      make the arm's own internal tie-break -- not this construction -- decide how many
      of them survive).
    * The union the reflection lookup actually sees: 29 REFLECTIONs (from the FTS arm) + 21
      FTS-only items (the same arm's other 21 slots) + 50 vector-only items (the vector
      arm's full 50, since the REFLECTIONs never compete there) = 100, before the 899
      expanded sources are added.

    REFLECTIONs still carry 31 ``CONSOLIDATED_FROM`` sources each (899 total, disjoint from
    the 100 -- ordinary unrelated content, no "cats"/"feline"/"kitten"), so expansion still
    finds and pulls all of them once the REFLECTIONs are seeds in the fused set -- which
    happens regardless of the final top-level ranking: the reflection lookup runs against
    the raw fused candidate set, not the already-ranked, already-capped result page.

    **Counter-state (the ranking window widened to 100, not 50):** with the window set to
    100, ``search_hybrid`` raises each arm's pool to ``max(50, top_k)`` = 100: both arms can
    then return up to 100 each, so the SAME fixture's reflection lookup would need to bind
    up to 200 fused candidates + 899 sources = 1099, over the 999-variable ceiling -- the
    search then raises SQLite's own "too many SQL variables".

    Source: the README's search-cost paragraph: the ranking window is at most 50, "one
    arm's own default pool -- a larger window would let each of the full-text and vector
    arms return that many candidates too, not only a combined 100"; and a store whose
    search settings could exceed the adapter's own binding budget is refused at open, so
    a configuration at the accepted boundary (top_n 29, ceiling 31) keeps every statement
    -- here the reflection lookup's 999 distinct ids -- inside the 999-variable limit and
    returns every matching item.
    """
    from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer

    with LoopbackEmbeddingServer() as server:
        config_path = write_config(
            tmp_path,
            extra_yaml=(
                "search:\n"
                "  graph_expansion_top_n: 29\n"
                "  graph_expansion_reflection_source_ceiling: 31\n"
                "  graph_expansion_max_sources_per_reflection: 31\n"
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{server.port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: true\n"
            ),
        )
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            core = core_of(store)
            prefix = ("gexpand999b",)
            reflection_ids, observation_ids = store._bridge.call_sync(
                lambda: _write_reflection_fixture(
                    core, prefix=prefix, query_term="cats", reflection_text_suffix=" padding alpha"
                )
            )
            # 100 plain items sharing the literal word "cats", padded well
            # beyond the REFLECTIONs' own shorter text so FTS5's
            # length-normalized ranking keeps the REFLECTIONs ahead of all
            # of them -- the FTS arm's own top 50 is 29 REFLECTIONs + the
            # best 21 of these 100, not the other way around.
            keyword_keys = [f"pad-{i}" for i in range(100)]
            store._bridge.call_sync(
                lambda: _write_plain_items(
                    core,
                    prefix=prefix,
                    keys=keyword_keys,
                    text_for_key=lambda k: (
                        f"cats padding filler words extra content number {k} more text here"
                    ),
                )
            )
            # 100 plain items sharing no word with "cats" at all -- only
            # the loopback provider's own synonym, undiluted (cosine
            # exactly 1.0, strictly above the REFLECTIONs' own diluted
            # cosine), so the vector arm's own top 50 is filled entirely
            # from these, never from the REFLECTIONs.
            synonym_keys = [f"syn-{i}" for i in range(100)]
            store._bridge.call_sync(
                lambda: _write_plain_items(
                    core,
                    prefix=prefix,
                    keys=synonym_keys,
                    text_for_key=lambda k: (
                        "feline" if int(k.rsplit("-", 1)[1]) % 2 == 0 else "kitten"
                    ),
                )
            )

            # The real ceiling lowered to exactly 999 before searching --
            # without this, binding 999 parameters is trivially fine
            # against a modern SQLite build's own much higher default
            # (commonly 250,000+), so observing 999 distinct ids alone
            # would not establish that this stays under a real limit,
            # only that the ids themselves are counted correctly.
            lower_sqlite_variable_limit(store, 999)

            # Every matching item, complete -- every REFLECTION, every
            # expanded source and every one of the 200 FTS-only and
            # vector-only candidates, ranked (if it won its arm's cap) or
            # unranked (the documented fallback).
            texts = {
                f"reflection-{i}": f"cats seed {i} padding alpha" for i in range(_N_REFLECTIONS)
            }
            texts |= {
                f"observation-{i}-{j}": f"unrelated source content {i} {j}"
                for i in range(_N_REFLECTIONS)
                for j in range(_N_SOURCES_PER_REFLECTION)
            }
            texts |= {
                key: f"cats padding filler words extra content number {key} more text here"
                for key in keyword_keys
            }
            texts |= {
                key: "feline" if int(key.rsplit("-", 1)[1]) % 2 == 0 else "kitten"
                for key in synonym_keys
            }
            expected = _expected_page(store, prefix, "cats", texts)
            assert len(expected) == len(texts)

            trace: list[str] = []
            store._bridge.call_sync(lambda: core._db.set_trace_callback(trace.append))
            try:
                assert search_dicts(store.search(prefix, query="cats", limit=2000)) == expected
            finally:
                store._bridge.call_sync(lambda: core._db.set_trace_callback(None))  # type: ignore[arg-type]

            statements = _traced_statements(trace, _REFLECTION_LOOKUP_MARKER)
            assert len(statements) == 1, trace
            bound_ids = _bound_ids_in(statements[0], _REFLECTION_LOOKUP_MARKER)
            bound_set = {b.strip("'") for b in bound_ids}
            assert len(bound_set) == 999
            # Every REFLECTION and every expanded source is in the fused
            # set unconditionally (they are what the lookup exists to
            # find); the remaining 71 come from whichever FTS-only/
            # vector-only candidates won their own arm's top-50 cut --
            # deterministic (SQLite's own tied-score order), but not
            # asserted by specific key, only by count and group
            # membership, since which 21-of-100/50-of-100 win is this
            # fixture's own ranking detail, not its contract.
            assert set(reflection_ids) <= bound_set
            assert set(observation_ids) <= bound_set
            remainder = bound_set - set(reflection_ids) - set(observation_ids)
            assert len(remainder) == 71
            keyword_ids = {_mapping.thought_id(prefix, key) for key in keyword_keys}
            synonym_ids = {_mapping.thought_id(prefix, key) for key in synonym_keys}
            assert remainder <= (keyword_ids | synonym_ids)
            remainder_keyword_count = len(remainder & keyword_ids)
            remainder_synonym_count = len(remainder & synonym_ids)
            assert remainder_keyword_count == 21
            assert remainder_synonym_count == 50

        finally:
            store.close()
