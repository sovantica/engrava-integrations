"""Shared fixtures and helpers for the LangGraph store adapter test suite."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import MindQLCommand, MindQLQuery

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
    from pathlib import Path

    from engrava import HybridSearchResult, MindQLResult, SqliteEngravaCore, ThoughtRecord

    from engrava_integrations.langgraph import EngravaStore

#: One fixed batch instant, and its exact ISO text written out by hand --
#: not produced by the adapter's own formatter, so an expectation built
#: from it cannot agree with a wrong timestamp merely because both sides
#: share one formatting bug.
FIXED_INSTANT = datetime(2024, 5, 6, 7, 8, 9, 101112, tzinfo=UTC)
FIXED_INSTANT_TEXT = "2024-05-06T07:08:09.101112+00:00"


class BatchClock:
    """The adapter's batch clock, held by the test: every batch reads ``now`` until it is moved."""

    def __init__(self, now: datetime) -> None:
        """Start at ``now``."""
        self.now = now

    def set(self, now: datetime) -> None:
        """Make every later batch read ``now``."""
        self.now = now


@pytest.fixture
def batch_clock(monkeypatch: pytest.MonkeyPatch) -> BatchClock:
    """Control the batch clock: every batch reads :data:`FIXED_INSTANT` until the test moves it.

    Through the adapter's own one-call-per-batch clock seam
    (``_batch._now``), so a test knows every item's ``created_at`` and
    ``updated_at`` in advance, independently of what the store returns.
    """
    from engrava_integrations.langgraph import _batch

    clock = BatchClock(FIXED_INSTANT)
    monkeypatch.setattr(_batch, "_now", lambda: clock.now)
    return clock


def item_dict(
    namespace: Sequence[str],
    key: str,
    value: Mapping[str, object],
    *,
    created_at: str = FIXED_INSTANT_TEXT,
    updated_at: str | None = None,
) -> dict[str, object]:
    """The exact ``Item.dict()`` of an item with these fields, built literally, field by field.

    ``updated_at`` defaults to ``created_at`` (an item written once).
    """
    return {
        "namespace": list(namespace),
        "key": key,
        "value": value,
        "created_at": created_at,
        "updated_at": created_at if updated_at is None else updated_at,
    }


def search_item_dict(
    namespace: Sequence[str],
    key: str,
    value: Mapping[str, object],
    *,
    created_at: str = FIXED_INSTANT_TEXT,
    updated_at: str | None = None,
    score: float | None = None,
) -> dict[str, object]:
    """The exact ``SearchItem.dict()`` of a result with these fields (``score`` included)."""
    return {
        **item_dict(namespace, key, value, created_at=created_at, updated_at=updated_at),
        "score": score,
    }


def search_dicts(results: Sequence[Any]) -> list[dict[str, object]]:
    """Every result's own complete ``SearchItem.dict()``, in order, duplicates kept."""
    return [result.dict() for result in results]


def all_search_pages(
    store: EngravaStore, prefix: tuple[str, ...], *, query: str | None, page_size: int
) -> list[dict[str, object]]:
    """Every result of a search, page after page until an empty page, as complete dicts.

    A list, in the order returned: an item returned twice, on one page or
    two, shows as two entries.
    """
    pages: list[dict[str, object]] = []
    offset = 0
    while page := store.search(prefix, query=query, limit=page_size, offset=offset):
        pages.extend(search_dicts(page))
        offset += page_size
    return pages


def get_dicts(results: Sequence[Any]) -> list[dict[str, object] | None]:
    """Each get result's own complete ``Item.dict()`` (``None`` kept as ``None``), in order."""
    return [None if result is None else result.dict() for result in results]


def recall_directly(
    store: EngravaStore, query: str, *, top_k: int, prefix: Sequence[str]
) -> list[tuple[str, float]]:
    """Engrava's own ``recall`` result for ``query`` over ``prefix``, called on the core directly.

    The expected ranked part of a search page -- its order and scores --
    is engrava's, passed through as returned; this reads it from the core
    itself, never recomputing it. The eligibility filter is written out
    here from its literal JSON paths (kind, indexed, one label per prefix
    position), not built by the adapter's own predicate builder.
    """
    from engrava import FieldOp, FieldPredicate, MetadataFilter

    predicates = [
        FieldPredicate("$.engrava_integrations.kind", FieldOp.EQ, "langgraph_store_item"),
        FieldPredicate("$.engrava_integrations.indexed", FieldOp.EQ, True),
        *(
            FieldPredicate(f"$.engrava_integrations.ns.l{i}", FieldOp.EQ, label)
            for i, label in enumerate(prefix)
        ),
    ]

    async def _recall() -> list[tuple[str, float]]:
        result = await core_of(store).recall(query, top_k=top_k, filters=MetadataFilter(predicates))
        return list(result.results)

    return store._bridge.call_sync(_recall)


def _call_on_bridge(store: EngravaStore, fn: Callable[[], Coroutine[Any, Any, object]]) -> object:
    """Run ``fn`` on the store's bridge loop, from this thread or, under a running loop, another.

    ``call_sync`` refuses a thread with a running event loop, which an
    async test's own thread is; a short-lived helper thread has none.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return store._bridge.call_sync(fn)
    outcome: list[object] = []
    helper = threading.Thread(target=lambda: outcome.append(store._bridge.call_sync(fn)))
    helper.start()
    helper.join(timeout=10)
    assert not helper.is_alive(), "the bridge call never finished"
    assert len(outcome) == 1, "the bridge call raised"
    return outcome[0]


@dataclass
class CoreAccess:
    """Everything one block did to a store's core, observed at every entry point.

    ``statements``: every SQL statement SQLite itself executed on the
    core's connection (its own trace callback, so a statement reached
    by any route is seen). ``calls``: every public method of the core
    called, by name, in order (including the transaction scope,
    ``suspend_auto_commit``, and the core's own internal calls to its
    public methods). ``write_lock_entries``: every acquisition of the
    core's write lock, the gate every transaction scope and every
    guarded write passes through.
    """

    statements: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    write_lock_entries: int = 0

    def as_dict(self) -> dict[str, object]:
        """The whole record, for one comparison."""
        return {
            "statements": list(self.statements),
            "calls": list(self.calls),
            "write_lock_entries": self.write_lock_entries,
        }


#: The record of a block that never reached the core at all.
NO_CORE_ACCESS: dict[str, object] = {"statements": [], "calls": [], "write_lock_entries": 0}


@contextlib.contextmanager
def observe_core_access(store: EngravaStore) -> Iterator[CoreAccess]:
    """Record every SQL statement, public core call and write-lock entry made inside the block.

    Every public method of the core instance is shadowed by a recording
    wrapper for the block's duration (an instance attribute over the
    class's own function, removed again on exit, restoring any wrapper
    an earlier spy had installed), the write lock's ``acquire`` likewise,
    and SQLite's own trace callback is set on the real connection.
    """
    core = core_of(store)
    access = CoreAccess()
    previous: dict[str, object] = {}
    missing = object()

    def _recording(name: str, bound: Callable[..., object]) -> Callable[..., object]:
        def _call(*args: object, **kwargs: object) -> object:
            access.calls.append(name)
            return bound(*args, **kwargs)

        return _call

    for name in dir(type(core)):
        if name.startswith("_") or not inspect.isfunction(inspect.getattr_static(type(core), name)):
            continue
        previous[name] = core.__dict__.get(name, missing)
        setattr(core, name, _recording(name, getattr(core, name)))

    lock = core._write_lock
    previous_acquire = lock.__dict__.get("acquire", missing)
    original_acquire = lock.acquire

    async def _recording_acquire() -> None:
        access.write_lock_entries += 1
        await original_acquire()

    lock.acquire = _recording_acquire  # type: ignore[method-assign]
    _call_on_bridge(store, lambda: core._db.set_trace_callback(access.statements.append))
    try:
        yield access
    finally:
        # aiosqlite's own stub types the handler as a Callable (no None),
        # but the sqlite3 method it wraps documents None as the way to
        # remove a callback.
        _call_on_bridge(store, lambda: core._db.set_trace_callback(None))  # type: ignore[arg-type]
        if previous_acquire is missing:
            del lock.acquire
        else:
            lock.acquire = previous_acquire  # type: ignore[method-assign]
        for name, value in previous.items():
            if value is missing:
                delattr(core, name)
            else:
                setattr(core, name, value)


def core_of(store: EngravaStore) -> SqliteEngravaCore:
    """The store's open core, narrowed from ``SqliteEngravaCore | None``.

    Every test fixture here opens the store through :meth:`EngravaStore.open`
    before handing it to a test, so ``_core`` is always set by the time a
    test reaches for it.
    """
    core = store._core
    assert core is not None
    return core


def drop_fts_on_closed_file(config_path: Path) -> None:
    """Drop the FTS table and its triggers directly on a *closed* store file.

    Raw SQL on a test store's own on-disk file -- not a production path:
    there is no public way to reach this state, so it is constructed
    directly, but honestly: the file is closed first (no live connection
    fighting this one), and nothing pokes the core's own private state.
    Reopening afterward through :meth:`EngravaStore.open` lets the core
    detect the missing table itself, the same way a real corruption or a
    manual ``DROP`` between runs would be detected. Schema bootstrap does
    not recreate ``thought_fts`` on open, so the dropped state survives
    the reopen and ``_fts_available`` ends up ``False`` by the core's own
    probe, not by a test poking it.
    """
    import sqlite3

    # ``write_config`` (tests/conftest.py) always names the database file
    # this way, alongside the config file it writes -- read back here
    # rather than parsed from the YAML, so this needs no new parsing
    # dependency.
    db_path = config_path.parent / "engrava.db"
    con = sqlite3.connect(db_path)
    try:
        for trigger in ("thought_fts_insert", "thought_fts_delete", "thought_fts_update"):
            con.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        con.execute("DROP TABLE IF EXISTS thought_fts")
        con.commit()
    finally:
        con.close()


#: The three ways engrava's own recall ranks a query search's candidates, each
#: a branch every ranked read takes: its full-text index; its fallback when there
#: is neither an FTS table nor any embedding; and its vector arm beside the index.
RANKING_BRANCHES = ("full_text", "fallback", "semantic")


@contextlib.contextmanager
def store_on_ranking_branch(tmp_path: Path, branch: str) -> Iterator[EngravaStore]:
    """Open a store whose query searches rank through ``branch`` of :data:`RANKING_BRANCHES`.

    ``"full_text"``: a default store (its FTS index, no embedding
    provider). ``"fallback"``: the store created once, then its FTS table
    and triggers dropped on the closed file (:func:`drop_fts_on_closed_file`)
    and reopened, no embedding provider -- engrava's own fallback ranks.
    ``"semantic"``: a deterministic loopback embedding provider with
    ``auto_embed`` on, so every record written is embedded and the vector
    arm ranks beside the index. The store is closed on exit (and, for
    ``"semantic"``, the provider stopped).
    """
    from engrava_integrations.langgraph import EngravaStore
    from tests.conftest import write_config
    from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer

    with contextlib.ExitStack() as stack:
        extra_yaml = ""
        if branch == "semantic":
            server = stack.enter_context(LoopbackEmbeddingServer())
            extra_yaml = (
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{server.port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: true\n"
            )
        config_path = write_config(tmp_path, extra_yaml=extra_yaml)
        if branch == "fallback":
            EngravaStore.open(config_path).close()
            drop_fts_on_closed_file(config_path)
        store = EngravaStore.open(config_path)
        stack.callback(store.close)
        assert core_of(store)._fts_available is (branch != "fallback")
        yield store


@pytest.fixture
def opened_store(config_path: Path, request: pytest.FixtureRequest) -> Iterator[EngravaStore]:
    """A synchronously-opened :class:`EngravaStore`, closed on teardown.

    Opens a real on-disk database (``config_path``'s own ``engrava.db``),
    so every test that uses this fixture is marked ``integration``.
    """
    request.node.add_marker(pytest.mark.integration)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        yield store
    finally:
        store.close()


async def whole_thought_table(core: SqliteEngravaCore) -> list[dict[str, object]]:
    """The store's own ``thought`` table as ``SELECT *`` returns it, ordered by thought id.

    Every column of every row, so two reads compare equal only when nothing
    in the table changed between them. Read on the caller's own task: inside
    a ``suspend_auto_commit`` scope it sees that scope's uncommitted writes.
    """
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT, raw_sql="SELECT * FROM thought ORDER BY thought_id"
        )
    )
    return [dict(row) for row in result.rows]


async def whole_database(core: SqliteEngravaCore) -> dict[str, list[dict[str, object]]]:
    """Every row of every stored table, read raw, plus the schema itself, by table name.

    Each table ``sqlite_master`` lists, read with its own ``SELECT *`` and
    no join: ``thought``, ``embedding``, ``journal_entry`` and the rest,
    and the full-text index's own shadow tables (``thought_fts_data``,
    ``thought_fts_idx``, ``thought_fts_docsize``, ``thought_fts_config``),
    where its postings live. A table with a ``rowid`` keeps it as a
    column; a ``WITHOUT ROWID`` table has none, so every table's rows are
    sorted by their own ``repr`` instead of a key. Virtual tables are
    skipped: a scan of ``thought_fts`` reads its rows back out of
    ``thought`` through the content link, which is exactly the join a
    posting with no row behind it would hide; its shadow tables hold the
    index itself. ``sqlite_master`` itself is the first entry (every
    table, index and trigger's name and SQL). Read on the caller's own
    task, like :func:`whole_thought_table`.
    """
    schema = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT type, name, tbl_name, sql FROM sqlite_master",
        )
    )
    schema_rows = [dict(row) for row in schema.rows]
    database: dict[str, list[dict[str, object]]] = {"sqlite_master": sorted(schema_rows, key=repr)}
    for entry in sorted(schema_rows, key=lambda row: str(row["name"])):
        sql = str(entry["sql"] or "").upper()
        if entry["type"] != "table" or sql.startswith("CREATE VIRTUAL TABLE"):
            continue
        name = str(entry["name"])
        columns = "*" if "WITHOUT ROWID" in sql else 'rowid AS "rowid", *'
        rows = await core.execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql=f'SELECT {columns} FROM "{name}"',  # noqa: S608 -- a table name read from sqlite_master
            )
        )
        database[name] = sorted((dict(row) for row in rows.rows), key=repr)
    return database


async def fts_match_rowids(core: SqliteEngravaCore, term: str) -> set[int]:
    """Every ``rowid`` the full-text index itself holds a posting for ``term`` under.

    A raw ``MATCH`` on ``thought_fts`` selecting only its own ``rowid``,
    with no join back to ``thought``: a posting left behind for a row
    that no longer exists (or never did) is still counted, where a join
    to ``thought`` would drop it.
    """
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT rowid FROM thought_fts WHERE thought_fts MATCH ?",
            select_params=(term,),
        )
    )
    return {cast("int", row["rowid"]) for row in result.rows}


def lower_sqlite_variable_limit(store: EngravaStore, limit: int = 999) -> None:
    """Lower the store's own core connection's real bound-variable ceiling, for this process only.

    Test-only access to the aiosqlite connection's own underlying
    ``sqlite3.Connection`` (through its private ``_conn`` and its own
    worker-thread dispatcher, ``_execute``, so this touches the
    connection on the one thread allowed to) -- this system's own
    compiled ceiling is far above the 999 the adapter's own chunking and
    windowing are sized for (a modern SQLite build defaults to 250,000),
    so without this, a counter-state that removes chunking or widens the
    ranking window never actually crashes here; with it, it does.
    """
    core = core_of(store)

    def _lower() -> None:
        import sqlite3

        core._db._conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, limit)

    store._bridge.call_sync(lambda: core._db._execute(_lower))  # type: ignore[no-untyped-call]


def spy_core(core: SqliteEngravaCore) -> dict[str, list[Any]]:
    """Wrap ``execute_mindql``, ``bulk_store``, ``update_thought``, ``delete_thought``
    and ``recall``."""
    calls: dict[str, list[Any]] = {
        "execute_mindql": [],
        "bulk_store": [],
        "update_thought": [],
        "delete_thought": [],
        "recall": [],
    }
    original_execute = core.execute_mindql
    original_bulk = core.bulk_store
    original_update = core.update_thought
    original_delete = core.delete_thought
    original_recall = core.recall

    async def _execute(
        query: MindQLQuery, *, extensions: dict[str, Any] | None = None
    ) -> MindQLResult:
        calls["execute_mindql"].append(query)
        return await original_execute(query, extensions=extensions)

    async def _bulk(
        thoughts: list[ThoughtRecord], *, deduplicate: bool = False
    ) -> list[ThoughtRecord]:
        calls["bulk_store"].append(thoughts)
        return await original_bulk(thoughts, deduplicate=deduplicate)

    async def _update(thought_id: str, **changes: object) -> ThoughtRecord:
        calls["update_thought"].append((thought_id, changes))
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_update(thought_id, **changes)  # type: ignore[arg-type, unused-ignore]

    async def _delete(thought_id: str, **kwargs: object) -> bool:
        calls["delete_thought"].append(thought_id)
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]

    async def _recall(query: str, **kwargs: object) -> HybridSearchResult:
        calls["recall"].append((query, kwargs))
        return await original_recall(query, **kwargs)  # type: ignore[arg-type]

    core.execute_mindql = _execute  # type: ignore[method-assign]
    core.bulk_store = _bulk  # type: ignore[method-assign]
    core.update_thought = _update  # type: ignore[method-assign]
    core.delete_thought = _delete  # type: ignore[method-assign]
    core.recall = _recall  # type: ignore[method-assign]
    return calls
