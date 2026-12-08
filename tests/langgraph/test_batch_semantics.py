"""Batch semantics: chunking, read/write ordering, rollback, vetoed deletes, timestamps."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from langgraph.store.base import GetOp, PutOp

from engrava_integrations.langgraph import StoreWriteVetoedError
from tests._rollback_support import (
    QUARANTINED_MESSAGE,
    REFUSED_ROLLBACK_CAUSE,
    durable_rows,
    refuse_rollback,
)
from tests.conftest import returned
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    FIXED_INSTANT_TEXT,
    core_of,
    fts_match_rowids,
    get_dicts,
    item_dict,
    lower_sqlite_variable_limit,
    observe_core_access,
    spy_core,
    whole_database,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from engrava import SqliteEngravaCore

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock


def test_batch_of_2000_puts_succeeds_and_chunks_the_existing_rows_lookup(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: 2,000 puts in one batch return 2,000 ``None`` results, no single lookup
    statement binds over 900 ids, and a get then returns the last item whole.

    Source: "Id lists are chunked... a batch of 2,000 puts... succeed
    under a 999-variable SQLite limit." Checked directly against the
    chunk size (this installed SQLite's own compiled bound-variable
    ceiling is far above 999 by default -- a modern build defaults to
    250,000, so an unchunked 2,000-id batch would not actually fail on
    an unmodified connection), *and* against a real crash: this
    connection's own ceiling is first lowered to the adapter's own
    assumed 999, so a counter-state that removes chunking does not only
    produce a wrong number here, it actually raises
    ``sqlite3.OperationalError`` from the batch itself. Counter-state:
    the chunk size widened past 2,000, under which a single lookup binds
    every id at once.
    """
    del batch_clock  # every batch below reads the fixed instant
    lower_sqlite_variable_limit(opened_store)
    ops = [PutOp(("scale",), f"k{i}", {"n": i}) for i in range(2000)]
    core = core_of(opened_store)
    calls = spy_core(core)
    assert opened_store.batch(ops) == [None] * 2000
    oversized = [
        len(params)
        for params in (
            getattr(query, "select_params", None) or () for query in calls["execute_mindql"]
        )
        if len(params) > 900
    ]
    assert oversized == []
    assert get_dicts(opened_store.batch([GetOp(("scale",), "k1999")])) == [
        item_dict(("scale",), "k1999", {"n": 1999})
    ]


def test_batch_of_2000_gets_succeeds_under_the_sqlite_variable_limit(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: 2,000 gets in one batch, under the lowered 999-variable ceiling, return
    the 2,000 complete items, in op order.

    Source: same chunking contract as the put case above. The real
    connection's own variable ceiling is lowered to the adapter's
    assumed 999 *before* the seeding batch, not only before the gets:
    this system's own compiled ceiling (250,000 by default) would
    otherwise never actually crash on an unchunked 2,000-id lookup, and
    lowering it only afterward would let an unchunked seeding statement
    get prepared (and cached) while the ceiling was still high, letting
    the later get reuse that cached, never-rechecked prepared statement
    instead of genuinely exercising the lowered ceiling. Counter-state:
    the chunk size widened past 2,000 (the get batch itself then raises
    "too many SQL variables").
    """
    del batch_clock  # every batch below reads the fixed instant
    lower_sqlite_variable_limit(opened_store)
    opened_store.batch([PutOp(("scale",), f"k{i}", {"n": i}) for i in range(2000)])
    assert get_dicts(opened_store.batch([GetOp(("scale",), f"k{i}") for i in range(2000)])) == [
        item_dict(("scale",), f"k{i}", {"n": i}) for i in range(2000)
    ]


def test_several_gets_in_one_batch_issue_one_lookup_statement(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: looking up five ids (well under the chunk size) in one batch returns the
    five complete items, and the batch reaches the core through exactly its transaction
    scope and ONE ``execute_mindql`` call, which SQLite runs as exactly one statement.

    Source: "Id lists are chunked" -- a handful of ids under the chunk
    size must land in a single statement; a chunking step that silently
    defaulted to 1 (dropping the chunk size argument) would still
    "succeed" at any id count, just through many more statements, which
    the 2,000-id tests above (bounded only by <= 900 params per
    statement) cannot by themselves tell apart from one statement per
    id. Counter-state: a chunk size of one.
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.batch([PutOp(("chunk",), f"k{i}", {"n": i}) for i in range(5)])
    with observe_core_access(opened_store) as access:
        results = opened_store.batch([GetOp(("chunk",), f"k{i}") for i in range(5)])
    assert {
        "calls": access.calls,
        "statement_count": len(access.statements),
        "results": get_dicts(results),
    } == {
        "calls": ["suspend_auto_commit", "execute_mindql"],
        "statement_count": 1,
        "results": [item_dict(("chunk",), f"k{i}", {"n": i}) for i in range(5)],
    }


def test_reads_see_pre_batch_state_not_a_put_in_the_same_batch(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: in one batch of get, delete, get for the same key, both gets return the
    complete pre-batch item (the delete's own result is ``None``); a later batch's get
    returns ``None``.

    Source: "Reads first, against the state before the batch: each get,
    search and listing is answered in op order without seeing any put of
    the same batch."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("ns",), "k", {"v": 1})
    results = opened_store.batch(
        [
            GetOp(("ns",), "k"),
            PutOp(("ns",), "k", None),
            GetOp(("ns",), "k"),
        ]
    )
    assert get_dicts(results) == [
        item_dict(("ns",), "k", {"v": 1}),
        None,
        item_dict(("ns",), "k", {"v": 1}),
    ]
    # Confirmed gone only in a later, separate batch.
    assert opened_store.batch([GetOp(("ns",), "k")]) == [None]


def test_last_put_wins_for_duplicate_key_in_one_batch(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: after two puts for the same (namespace, key) in one batch, a get returns
    the complete item carrying the last put's value.

    Source: "puts collapse to the last one per (namespace, key)."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.batch(
        [
            PutOp(("ns",), "k", {"v": 1}),
            PutOp(("ns",), "k", {"v": 2}),
        ]
    )
    assert get_dicts(opened_store.batch([GetOp(("ns",), "k")])) == [
        item_dict(("ns",), "k", {"v": 2})
    ]


def test_the_whole_batch_runs_as_one_call_inside_one_suspend_auto_commit_scope(
    opened_store: EngravaStore,
) -> None:
    """Expected: a mixed get/search/put/delete batch opens the core's own
    suspend_auto_commit scope exactly ONCE at the OUTERMOST level for the whole call --
    not once per op, and not left unopened for a batch that is read-only or write-only
    either.

    Source: "the whole batch runs as one call on the bridge, inside
    the core's own suspend_auto_commit scope." The scope entries are
    counted directly. A depth counter is needed because bulk_store opens its
    own NESTED suspend_auto_commit scope for a fresh insert -- only the
    outermost entry is this batch's own one call; a nested one is a
    different, already-open scope reused, not a second call.
    """
    import contextlib

    from langgraph.store.base import SearchOp

    core = core_of(opened_store)
    original = type(core).suspend_auto_commit
    outermost_entries: list[int] = []
    depth = 0

    @contextlib.asynccontextmanager
    async def _counting(self: SqliteEngravaCore) -> AsyncIterator[None]:
        nonlocal depth
        depth += 1
        if depth == 1:
            outermost_entries.append(1)
        try:
            async with original(self):
                yield
        finally:
            depth -= 1

    type(core).suspend_auto_commit = _counting  # type: ignore[method-assign]
    try:
        opened_store.put(("sac",), "seed", {"v": "seed"})
        assert len(outermost_entries) == 1
        outermost_entries.clear()

        opened_store.batch(
            [
                GetOp(("sac",), "seed"),
                SearchOp(("sac",)),
                PutOp(("sac",), "fresh", {"v": "new"}),
                PutOp(("sac",), "seed", None),
            ]
        )
        assert len(outermost_entries) == 1

        outermost_entries.clear()
        opened_store.get(("sac",), "fresh")  # read-only batch
        assert len(outermost_entries) == 1
    finally:
        type(core).suspend_auto_commit = original  # type: ignore[method-assign]


def test_mixed_puts_and_deletes_results_aligned_with_ops(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a batch of an update, a delete and two gets returns, position by position,
    ``None``, ``None`` and the two complete pre-batch items; a later batch's gets return the
    updated item (its ``created_at`` kept) and ``None``.

    Source: "Results are aligned with the ops."
    """
    opened_store.put(("ns",), "a", {"v": 0})
    opened_store.put(("ns",), "existing", {"v": 0})
    later = FIXED_INSTANT + timedelta(seconds=1)
    batch_clock.set(later)
    results = opened_store.batch(
        [
            PutOp(("ns",), "a", {"v": 1}),
            PutOp(("ns",), "existing", None),
            GetOp(("ns",), "a"),
            GetOp(("ns",), "existing"),
        ]
    )
    # Both gets see the state *before* this batch's own writes.
    assert get_dicts(results) == [
        None,
        None,
        item_dict(("ns",), "a", {"v": 0}),
        item_dict(("ns",), "existing", {"v": 0}),
    ]
    assert get_dicts(opened_store.batch([GetOp(("ns",), "a"), GetOp(("ns",), "existing")])) == [
        item_dict(("ns",), "a", {"v": 1}, updated_at=later.isoformat()),
        None,
    ]


async def _journal_entry_order(core: SqliteEngravaCore) -> list[str]:
    from engrava import MindQLCommand, MindQLQuery

    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT mutation_type, target_id FROM journal_entry ORDER BY sequence_number",
        )
    )
    return [f"{row['mutation_type']}:{row['target_id']}" for row in result.rows]


def test_execution_order_updates_and_deletes_before_one_bulk_insert(tmp_path: Path) -> None:
    """Expected: updates, replacement-deletes and deletes run first (identified by exact
    target id, not merely counted by kind), then every insert (fresh and replacement)
    in exactly one ``bulk_store`` call, all in first-occurrence order.

    Source: "every update, replacement delete and delete first, in the
    first-occurrence order of their (namespace, key); then every insert
    (fresh and replacement) in one bulk_store, in the same order."
    Verified through the journal's own entries, pinned by exact mutation
    type AND target identity (journaling enabled) -- not merely their
    kind and count, which would equally pass if, for example, the
    replacement's own delete and insert targeted the wrong row -- and
    through a spy on the core confirming exactly one ``bulk_store`` call
    carrying exactly the replacement and fresh records, in that order.
    """
    from tests.conftest import write_config
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    config_path = write_config(tmp_path, extra_yaml="journal:\n  enabled: true\n")
    from engrava_integrations.langgraph import EngravaStore, _mapping

    store = EngravaStore.open(config_path)
    try:
        store.put(("ns",), "to_update", {"v": "old"})
        store.put(("ns",), "to_delete", {"v": "gone"})
        # An existing row this put will REPLACE (its own delete, then its
        # own insert) because it does not decode -- as opposed to
        # "to_update" above, which decodes and is updated in place.
        to_replace_id = _mapping.thought_id(("ns",), "to_replace")

        async def _seed_undecodable_row() -> None:
            namespace_obj = build_namespace_object(
                namespace=("ns",), key="to_replace", value_json="not valid json"
            )
            await insert_raw_record(
                core_of(store), thought_id=to_replace_id, namespace_obj=namespace_obj
            )

        store._bridge.call_sync(_seed_undecodable_row)

        async def _check() -> list[str]:
            return await _journal_entry_order(core_of(store))

        entries_before = store._bridge.call_sync(_check)
        calls = spy_core(core_of(store))

        update_id = _mapping.thought_id(("ns",), "to_update")
        delete_id = _mapping.thought_id(("ns",), "to_delete")
        fresh_id = _mapping.thought_id(("ns",), "fresh")

        store.batch(
            [
                PutOp(("ns",), "to_update", {"v": "new"}),  # update
                PutOp(("ns",), "to_delete", None),  # delete
                PutOp(("ns",), "to_replace", {"v": "new"}),  # replacement: delete then insert
                PutOp(("ns",), "fresh", {"v": "new"}),  # fresh insert
            ]
        )

        entries_after = store._bridge.call_sync(_check)
        # Only the journal entries this one batch under test added.
        new_entries = entries_after[len(entries_before) :]
        assert new_entries == [
            f"UPDATE_THOUGHT:{update_id}",
            f"DELETE_THOUGHT:{delete_id}",
            f"DELETE_THOUGHT:{to_replace_id}",
            f"INSERT_THOUGHT:{to_replace_id}",
            f"INSERT_THOUGHT:{fresh_id}",
        ]
        assert len(calls["bulk_store"]) == 1
        assert [record.thought_id for record in calls["bulk_store"][0]] == [
            to_replace_id,
            fresh_id,
        ]
    finally:
        store.close()


def _veto_everything_store(tmp_path: object) -> EngravaStore:
    """Open a fresh store whose every NOTE-typed delete is vetoed by a real DB trigger.

    Uses the OpenAI adapter test suite's own veto manifest: this
    adapter's records are NOTE-typed too, so the
    same unconditional trigger vetoes every delete this store attempts --
    exactly what a real `RAISE(IGNORE)` veto needs, with no SQL run
    outside Engrava's own documented extension-manifest mechanism.
    """
    from tests.conftest import write_config

    config_path = write_config(
        tmp_path,  # type: ignore[arg-type]
        extra_yaml='manifests:\n  - "tests.openai_agents._veto_manifest:MANIFEST"\n',
    )
    from engrava_integrations.langgraph import EngravaStore

    return EngravaStore.open(config_path)


def test_delete_veto_also_rolls_back_an_unrelated_insert_in_the_same_batch(
    tmp_path: object,
) -> None:
    """Expected: a vetoed delete raises StoreWriteVetoedError for the whole batch; the
    full-text index's own rowid set for each of the batch's old and new terms (a raw
    ``MATCH``, no join) and the whole database (every table read raw, the index's own
    tables and the schema included) are as before it; a get of the unrelated fresh insert
    queued in the same batch returns ``None``.

    Source: the StoreWriteVetoedError contract, "when this is raised,
    nothing of the batch is stored"; here the rollback itself succeeds.
    This specific fault -- a vetoed delete of a real, pre-existing row --
    can only ever fire *before* the insert phase even starts (see
    ``test_failure_during_the_insert_phase_rolls_back_the_whole_batch``
    below for a fault that fires *during* it); what this test actually
    establishes is that the delete veto fails the batch, so an insert
    queued in the same batch is never committed. Counter-states: the veto
    check removed (the batch then returns normally, committing the
    insert); a posting for the batch's new term left behind at a rowid
    no row has (only the raw rowid set can see it, a join to ``thought``
    would drop it); a posting for a term no ``MATCH`` probes left
    behind (only the whole database can see it).
    """
    store = _veto_everything_store(tmp_path)
    try:
        store.batch(
            [
                PutOp(("rollback",), "guarded", {"text": "guardterm"}),
                PutOp(("rollback",), "kept", {"text": "keepterm"}),
            ]
        )

        async def _snapshot() -> tuple[dict[str, set[int]], dict[str, list[dict[str, object]]]]:
            core = core_of(store)
            terms = ["guardterm", "keepterm", "newterm"]
            fts = {term: await fts_match_rowids(core, term) for term in terms}
            return fts, await whole_database(core)

        before_fts, before_database = store._bridge.call_sync(_snapshot)

        with pytest.raises(StoreWriteVetoedError):
            store.batch(
                [
                    PutOp(("rollback",), "new_insert", {"text": "newterm"}),
                    PutOp(("rollback",), "guarded", None),
                ]
            )

        after_fts, after_database = store._bridge.call_sync(_snapshot)
        assert after_fts == before_fts
        assert after_database == before_database
        assert store.batch([GetOp(("rollback",), "new_insert")]) == [None]
    finally:
        store.close()


def _poison_insert_store(tmp_path: object, *, port: int) -> EngravaStore:
    """Open a store whose trigger raises once a row carrying a specific marker is
    actually inserted -- unlike the delete veto above, this fires *during* the insert
    phase, after any update/delete already in the same batch has run as its own prior
    SQL statement. A real embedding provider is configured too, so the batch's own
    inserts and the replacement's own delete-then-insert produce real vector rows for
    the rollback to be checked against.
    """
    from tests.conftest import write_config

    config_path = write_config(
        tmp_path,  # type: ignore[arg-type]
        extra_yaml=(
            'manifests:\n  - "tests.langgraph._poison_insert_manifest:MANIFEST"\n'
            "embeddings:\n"
            "  provider: openai-compatible\n"
            f'  base_url: "http://127.0.0.1:{port}"\n'
            '  api_key: "test"\n'
            "  auto_embed: true\n"
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    return EngravaStore.open(config_path)


def test_failure_during_the_insert_phase_rolls_back_the_whole_batch(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: a failure injected during the insert phase itself -- after a real update,
    a real plain delete and a real replacement delete have already run as their own
    statements in the same batch -- raises the trigger's own error, and leaves the
    full-text index's own rowid set for each old, new and deleted term (a raw ``MATCH``, no
    join) and the whole database (every table read raw with its ``rowid``: ``thought``,
    every ``embedding`` row with ``created_at``, the index's own tables, the schema)
    exactly as before the batch; a get of each item then returns its complete pre-batch
    item.

    Source: the batch's one-transaction contract -- a failure before its
    commit stores nothing of the batch (its rollback succeeds here) --
    checked with the whole thought table and the vector rows compared,
    and the full-text index checked by MATCH on old, new and deleted
    terms. This fault (an ``AFTER
    INSERT`` trigger keyed on a specific row's own content) fires only
    once that row's own insert statement actually runs -- after every
    update, replacement delete and plain delete in the batch has already
    executed as its own prior statement. Counter-states, each injected
    into this same failed batch: the batch outside one transaction (its
    earlier writes commit and survive); one embedding row's
    ``created_at`` alone left changed by the failed batch (the trigger's
    error, the thought table and every rowid set unchanged); one
    full-text entry for the batch's fresh term left behind on an
    existing row; one posting for the fresh term left behind at a rowid
    no row has (a join to ``thought`` would drop it, the raw rowid set
    does not); one posting for a term no ``MATCH`` probes left behind
    (only the whole database can see it).
    """
    from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    with LoopbackEmbeddingServer() as server:
        store = _poison_insert_store(tmp_path, port=server.port)
        try:
            store.put(("rollback2",), "to_update", {"text": "updateterm_old"})
            store.put(("rollback2",), "kept", {"text": "keepterm"})
            store.put(("rollback2",), "to_delete", {"text": "deleteterm"})

            from engrava_integrations.langgraph import _mapping

            to_replace_id = _mapping.thought_id(("rollback2",), "to_replace")

            async def _seed_undecodable_row() -> None:
                namespace_obj = build_namespace_object(
                    namespace=("rollback2",), key="to_replace", value_json="not valid json"
                )
                await insert_raw_record(
                    core_of(store),
                    thought_id=to_replace_id,
                    namespace_obj=namespace_obj,
                    content="replaceterm_old",
                    essence="replaceterm_old",
                )

            store._bridge.call_sync(_seed_undecodable_row)

            async def _snapshot() -> tuple[dict[str, set[int]], dict[str, list[dict[str, object]]]]:
                core = core_of(store)
                terms = [
                    "updateterm_old",
                    "updateterm_new",
                    "replaceterm_old",
                    "replaceterm_new",
                    "freshterm",
                    "keepterm",
                    "deleteterm",
                ]
                fts = {term: await fts_match_rowids(core, term) for term in terms}
                return fts, await whole_database(core)

            before_fts, before_database = store._bridge.call_sync(_snapshot)
            assert len(before_database["embedding"]) == 4, (
                "the seeded rows must have real vectors, or this tests nothing"
            )

            import sqlite3

            batch_clock.set(FIXED_INSTANT + timedelta(seconds=1))
            with pytest.raises(sqlite3.IntegrityError, match="poison_note_insert"):
                store.batch(
                    [
                        PutOp(("rollback2",), "to_update", {"text": "updateterm_new"}),
                        PutOp(("rollback2",), "to_delete", None),
                        PutOp(("rollback2",), "to_replace", {"text": "replaceterm_new"}),
                        PutOp(("rollback2",), "fresh", {"text": "freshterm"}),
                        PutOp(("rollback2",), "poison", {"text": "poison-insert-marker"}),
                    ]
                )

            after_fts, after_database = store._bridge.call_sync(_snapshot)
            assert after_fts == before_fts
            assert after_database == before_database
            results = store.batch(
                [
                    GetOp(("rollback2",), key)
                    for key in ("to_update", "kept", "to_delete", "to_replace", "fresh", "poison")
                ]
            )
            assert get_dicts(results) == [
                item_dict(("rollback2",), "to_update", {"text": "updateterm_old"}),
                item_dict(("rollback2",), "kept", {"text": "keepterm"}),
                item_dict(("rollback2",), "to_delete", {"text": "deleteterm"}),
                None,  # still undecodable
                None,
                None,
            ]
        finally:
            store.close()


def test_delete_veto_fails_the_batch_and_rolls_back(
    tmp_path: object, batch_clock: BatchClock
) -> None:
    """Expected: a real RAISE(IGNORE) trigger vetoing an existing row's delete raises
    StoreWriteVetoedError with the exact message naming that row's own thought_id, and a
    later get returns the complete, unchanged item.

    Source: a vetoed delete fails the batch: if delete_thought returns
    False for a row that exists, the batch raises StoreWriteVetoedError,
    and nothing of the batch is stored (its rollback succeeds here).
    Counter-state: the veto check removed, under which this silently
    no-ops instead of raising.
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import _mapping

    namespace, key = ("veto",), "k"
    thought_id = _mapping.thought_id(namespace, key)
    store = _veto_everything_store(tmp_path)
    try:
        store.put(namespace, key, {"text": "vetome"})

        with pytest.raises(
            StoreWriteVetoedError,
            match=re.escape(f"the store refused to remove thought {thought_id!r}"),
        ):
            store.batch([PutOp(namespace, key, None)])
        # Nothing of the batch is stored: the row is still there, unchanged.
        assert get_dicts(store.batch([GetOp(namespace, key)])) == [
            item_dict(namespace, key, {"text": "vetome"})
        ]
    finally:
        store.close()


def test_replacement_delete_veto_fails_the_batch_with_the_named_thought_id(
    tmp_path: object,
) -> None:
    """Expected: a put over an existing but non-live (archived) row, whose own replacement
    delete is vetoed, raises StoreWriteVetoedError naming that row's own thought_id -- the
    SEPARATE veto check in the replacement branch (existed, not live), not the plain-delete
    veto check tested above.

    Source: "A vetoed delete fails the batch" applies to BOTH places
    _apply_writes calls delete_thought: a plain delete of an existing
    live row, and the replacement delete of an existing but non-live row
    before its fresh insert.
    """
    from engrava import LifecycleStatus

    from engrava_integrations.langgraph import _mapping
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    namespace, key = ("veto-replace",), "k"
    thought_id = _mapping.thought_id(namespace, key)
    store = _veto_everything_store(tmp_path)
    try:

        async def _seed() -> None:
            await insert_raw_record(
                core_of(store),
                thought_id=thought_id,
                namespace_obj=build_namespace_object(namespace=namespace, key=key),
                lifecycle_status=LifecycleStatus.ARCHIVED,
            )

        store._bridge.call_sync(_seed)

        with pytest.raises(
            StoreWriteVetoedError,
            match=re.escape(f"the store refused to remove thought {thought_id!r}"),
        ):
            store.put(namespace, key, {"text": "new value"})
    finally:
        store.close()


def test_a_vetoed_batch_whose_rollback_fails_quarantines_the_store_and_stores_nothing(
    tmp_path: Path,
) -> None:
    """Expected: with SQLite refusing ROLLBACK on the core's connection, a batch that updates
    one item and then deletes a vetoed one raises StoreWriteVetoedError naming the vetoed
    row, its ``__cause__`` SQLite's own "not authorized" DatabaseError; a later get and a
    later put each raise engrava's ConnectionQuarantinedError for the failed rollback;
    close() returns normally; and after it, a fresh read-only sqlite3 connection reads
    exactly the two pre-batch items -- the updated item with its pre-batch value, not the
    failed update, and nothing of the later put.

    Source: the StoreWriteVetoedError contract: when it is raised, nothing of the batch is
    stored -- here the rollback itself fails, so engrava has quarantined the store, every
    later batch that reaches it raises ConnectionQuarantinedError, close still succeeds,
    and the store must be replaced. The durable state is read only after close, through a
    connection of its own. Counter-state: a failed rollback that raises its own
    DatabaseError instead of the veto error and leaves the store open.
    """
    from engrava_integrations.langgraph import _mapping

    namespace = ("rollback-fails",)
    guarded_id = _mapping.thought_id(namespace, "guarded")
    kept_id = _mapping.thought_id(namespace, "kept")
    store = _veto_everything_store(tmp_path)
    try:
        store.batch(
            [
                PutOp(namespace, "guarded", {"text": "guardterm"}),
                PutOp(namespace, "kept", {"text": "before"}),
            ]
        )
        store._bridge.call_sync(lambda: refuse_rollback(core_of(store)))

        with pytest.raises(
            StoreWriteVetoedError,
            match=re.escape(f"the store refused to remove thought {guarded_id!r}"),
        ) as raised:
            store.batch(
                [
                    PutOp(namespace, "kept", {"text": "after"}),
                    PutOp(namespace, "guarded", None),
                ]
            )
        cause = raised.value.__cause__
        assert (type(cause), str(cause)) == REFUSED_ROLLBACK_CAUSE

        from engrava import ConnectionQuarantinedError

        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            store.get(namespace, "kept")
        with pytest.raises(ConnectionQuarantinedError, match=QUARANTINED_MESSAGE):
            store.put(namespace, "later", {"text": "later"})
        assert returned(store.close) is None
    finally:
        store.close()

    durable = {
        str(thought_id): json.loads(str(value_json))
        for thought_id, value_json in durable_rows(
            tmp_path / "engrava.db",
            "SELECT thought_id, json_extract(metadata_json, "
            "'$.engrava_integrations.value_json') FROM thought",
        )
    }
    assert durable == {guarded_id: {"text": "guardterm"}, kept_id: {"text": "before"}}


def test_created_at_kept_on_update_both_set_on_insert_one_time_per_batch(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: two inserts written by a batch at a controlled instant read back with both
    timestamps at that instant; an update by a later batch at a later instant reads back
    with ``created_at`` kept and ``updated_at`` at the later instant; the other item is
    unchanged.

    Source: "created_at kept on update, both set on insert... one time
    per batch." The batch clock is controlled through the adapter's own
    batch-clock seam -- not a real sleep, which only narrows the race
    against wall-clock resolution without closing it.
    """
    opened_store.batch([PutOp(("time",), "a", {"v": 1}), PutOp(("time",), "b", {"v": 1})])
    assert get_dicts(opened_store.batch([GetOp(("time",), "a"), GetOp(("time",), "b")])) == [
        item_dict(("time",), "a", {"v": 1}),
        item_dict(("time",), "b", {"v": 1}),
    ]

    later = FIXED_INSTANT + timedelta(seconds=1)
    batch_clock.set(later)
    opened_store.put(("time",), "a", {"v": 2})
    assert get_dicts(opened_store.batch([GetOp(("time",), "a"), GetOp(("time",), "b")])) == [
        item_dict(("time",), "a", {"v": 2}, updated_at=later.isoformat()),
        item_dict(("time",), "b", {"v": 1}),
    ]


def test_updating_a_row_created_in_year_1_keeps_it_decodable(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a row genuinely created at year 0001 reads back as the complete item with
    its year-1 timestamps, and after an update (which re-stamps ``created_at`` through
    ``format_timestamp``, preserving the decoded datetime) it reads back as the complete
    updated item with ``created_at`` still at year 1 -- not silently truncated to fewer
    than four year digits, which would make the row undecodable.

    Source: format_timestamp must write a year below 1000 zero-padded to
    4 digits; strftime("%Y") is not guaranteed to on every platform
    (glibc does not here), which would corrupt an update's own
    preserved created_at.
    """
    del batch_clock  # the update below reads the fixed instant
    from engrava_integrations.langgraph import _mapping
    from tests.langgraph._row_builders import build_namespace_object, insert_raw_record

    namespace, key = ("year-one",), "k"
    thought_id = _mapping.thought_id(namespace, key)
    old_created_at = "0001-01-01T00:00:00.000000+00:00"

    async def _seed() -> None:
        namespace_obj = build_namespace_object(
            namespace=namespace, key=key, created_at=old_created_at, updated_at=old_created_at
        )
        await insert_raw_record(
            core_of(opened_store), thought_id=thought_id, namespace_obj=namespace_obj
        )

    opened_store._bridge.call_sync(_seed)

    # Item.dict() renders a zero microsecond without its fraction.
    year_one = "0001-01-01T00:00:00+00:00"
    assert get_dicts(opened_store.batch([GetOp(namespace, key)])) == [
        item_dict(namespace, key, {"text": "placeholder"}, created_at=year_one)
    ]

    opened_store.put(namespace, key, {"v": "updated"})

    assert get_dicts(opened_store.batch([GetOp(namespace, key)])) == [
        item_dict(
            namespace, key, {"v": "updated"}, created_at=year_one, updated_at=FIXED_INSTANT_TEXT
        )
    ]


def test_two_inserts_in_one_batch_share_the_same_batch_time(opened_store: EngravaStore) -> None:
    """Expected: two fresh inserts in ONE batch share the identical created_at/updated_at stamp.

    Source: "The batch's time is one datetime.now(timezone.utc) per
    batch."
    """
    opened_store.batch(
        [
            PutOp(("time",), "x", {"v": 1}),
            PutOp(("time",), "y", {"v": 1}),
        ]
    )
    item_x = opened_store.get(("time",), "x")
    item_y = opened_store.get(("time",), "y")
    assert item_x is not None
    assert item_y is not None
    assert item_x.created_at == item_y.created_at
    assert item_x.updated_at == item_y.updated_at


# -- direct unit tests for the no-query ordering and the core timestamp parser ------


def test_order_for_no_query_ties_on_updated_at_break_by_namespace_then_key_not_thought_id() -> None:
    """Expected: several candidates sharing the EXACT same updated_at order by
    (namespace, key) ascending -- not by their own thought_id (a UUID5 string
    unrelated to either). Every candidate shares one updated_at here: when every
    candidate's updated_at differs, the updated_at-descending outer sort alone already
    fully determines the order, and the tiebreak never decides anything.

    Source: "candidates ordered by updated_at descending, then
    namespace, then key ascending" -- exercised directly against
    _order_for_no_query, with thought_ids chosen so that sorting by id
    text alone would visibly disagree with the real (namespace, key)
    order, discriminating the tiebreak's own key function (and the
    outer sort's own key function, since with every updated_at equal,
    the outer sort is a provably-stable no-op in the real code, while a
    counter-state replacing its key visibly reorders even then).
    """
    from engrava_integrations.langgraph import _batch
    from engrava_integrations.langgraph._mapping import DecodedRecord

    same_time = datetime.now(UTC)

    def _record(namespace: tuple[str, ...], key: str) -> DecodedRecord:
        return DecodedRecord(
            namespace=namespace,
            key=key,
            value={},
            created_at=same_time,
            updated_at=same_time,
            indexed=False,
        )

    candidates = {
        "zzz-id": _record(("c",), "k1"),
        "aaa-id": _record(("a",), "k2"),
        "mmm-id": _record(("b",), "k1"),
        "bbb-id": _record(("a",), "k1"),
    }
    ordered = _batch._order_for_no_query(candidates)
    assert ordered == ["bbb-id", "aaa-id", "mmm-id", "zzz-id"]


def test_parse_core_timestamp_treats_a_naive_timestamp_as_utc() -> None:
    """Expected: a naive (no offset) timestamp parses as UTC-aware, not staying naive.

    Source: "A naive result is read as UTC (the core documents its own
    timestamps as UTC-normalised)."
    """
    from engrava_integrations.langgraph import _batch

    result = _batch._parse_core_timestamp("2024-01-01T10:00:00")
    assert result is not None
    assert result.tzinfo == UTC
    assert (result.hour, result.minute, result.second) == (10, 0, 0)


def test_parse_core_timestamp_keeps_an_aware_offset_unchanged() -> None:
    """Expected: an already-aware timestamp keeps its own real offset -- it is not
    overwritten with UTC (which would silently shift which real instant it names).

    Source: same parsing rule, the aware-input side: "if parsed.tzinfo is
    None: return parsed.replace(tzinfo=UTC)" implies an aware input is
    returned AS-IS, offset untouched.
    """
    from datetime import timedelta, timezone

    from engrava_integrations.langgraph import _batch

    result = _batch._parse_core_timestamp("2024-01-01T10:00:00+05:00")
    assert result is not None
    assert result.utcoffset() == timedelta(hours=5)
    assert (result.hour, result.minute, result.second) == (10, 0, 0)
    assert result.tzinfo == timezone(timedelta(hours=5))
