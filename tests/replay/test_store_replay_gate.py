"""The bidirectional replay gate for the LangGraph store adapter's own mapping.

Discovers one store fixture set per released version under
``fixtures/<version>/store_records.json`` + ``store_predicate.py`` and runs
every discovered version's frozen contract over every discovered version's
fixtures, asserting each pair matches exactly what the *writing* version's
own contract matched. It also asserts that the live adapter's candidate and
listing statements, and its decoder, produce -- over the whole replay
corpus -- exactly what the declared version's own frozen contract produces,
and that the live public ``get``/``search``/``list_namespaces`` agree with
it too, so a change to either the live code or the frozen contract fails
here until a new version freezes its own copy.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import json
import tomllib
from pathlib import Path
from typing import Any, Protocol, cast

import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    MindQLResult,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

from tests.conftest import write_config

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


class _StorePredicateModule(Protocol):
    def candidate_statement(self, prefix: list[str]) -> tuple[str, tuple[object, ...]]: ...
    def listing_statement(self) -> tuple[str, tuple[object, ...]]: ...
    def is_live(
        self, *, lifecycle_status: object, expires_at: object, now: dt.datetime
    ) -> bool: ...
    def decode_record(
        self, thought_id_value: str, metadata: dict[str, Any]
    ) -> dict[str, Any] | None: ...
    def get_lookup_id(self, namespace: list[str], key: str) -> str: ...
    def recall_filter_predicates(
        self, prefix: list[str]
    ) -> tuple[tuple[str, str, object], ...]: ...
    def matches_recall_filter(self, metadata: dict[str, Any], prefix: list[str]) -> bool: ...


def _discover_versions() -> list[str]:
    return sorted(
        p.name for p in FIXTURES_DIR.iterdir() if p.is_dir() and (p / "store_records.json").exists()
    )


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_store_fixture(
    version: str,
) -> tuple[list[ThoughtRecord], dict[str, list[str]], list[list[str]], str, dict[str, list[str]]]:
    raw = json.loads((FIXTURES_DIR / version / "store_records.json").read_text(encoding="utf-8"))
    records = [
        ThoughtRecord(
            thought_id=r["thought_id"],
            thought_type=ThoughtType(r["thought_type"]),
            essence=r["essence"],
            content=r["content"],
            priority=Priority(r["priority"]),
            lifecycle_status=LifecycleStatus(r["lifecycle_status"]),
            source=r["source"],
            pinned=r["pinned"],
            metadata=r["metadata"],
            expires_at=r.get("expires_at"),
        )
        for r in raw["records"]
    ]
    return (
        records,
        raw["expected_matches"],
        raw["expected_namespaces"],
        raw["corruption_target"],
        raw["expected_recall_matches"],
    )


def _load_store_predicate_module(version: str) -> _StorePredicateModule:
    module_path = FIXTURES_DIR / version / "store_predicate.py"
    spec = importlib.util.spec_from_file_location(f"_store_replay_predicate_{version}", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover -- defensive, not expected
        msg = f"cannot load store predicate module for version {version!r}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast("_StorePredicateModule", module)


def test_declared_version_has_a_store_fixture_set() -> None:
    """Expected: declared version has a store replay fixture set.

    Source: this file's own documented contract.

    A release cannot ship this adapter without its own store replay
    fixtures.
    """
    assert _declared_version() in _discover_versions()


def test_every_frozen_store_predicate_is_self_contained() -> None:
    """Expected: every frozen store predicate module is self-contained.

    Source: this file's own documented contract.

    A version's store predicate module must not import
    ``engrava_integrations``. An AST walk, not a substring search, so a
    docstring that merely mentions the package is not mistaken for an
    import of it.
    """
    for version in _discover_versions():
        path = FIXTURES_DIR / version / "store_predicate.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            assert "engrava_integrations" not in names, (version, ast.dump(node))


async def _all_rows(core: SqliteEngravaCore) -> list[dict[str, object]]:
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT thought_id, metadata_json, lifecycle_status, expires_at FROM thought",
        )
    )
    return [dict(row) for row in result.rows]


async def _execute_frozen_statement(
    core: SqliteEngravaCore, statement: tuple[str, tuple[object, ...]]
) -> list[dict[str, object]]:
    """Execute one of the frozen contract's own ``(sql, params)`` pairs for real.

    The gate's own point: ``candidate_statement``/``listing_statement``
    are SQL *generators*, not Python predicates -- a wrong json path, a
    wrong depth comparison or an off-by-one in the label clauses is a
    property of the SQL text itself, which only running it against a
    real row set can catch. Decoding every row and filtering by Python
    prefix slicing instead would never execute this text at all.
    """
    sql, params = statement
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql=sql, select_params=params)
    )
    return [dict(row) for row in result.rows]


def _decoded_live_set(
    rows: list[dict[str, object]],
    predicate_module: _StorePredicateModule,
    *,
    now: dt.datetime,
) -> dict[str, dict[str, Any]]:
    """Every row this frozen contract both considers live and can decode, keyed by id."""
    decoded: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not predicate_module.is_live(
            lifecycle_status=row["lifecycle_status"], expires_at=row["expires_at"], now=now
        ):
            continue
        try:
            metadata = json.loads(str(row["metadata_json"]))
        except (ValueError, RecursionError):
            continue
        if not isinstance(metadata, dict):
            continue
        record = predicate_module.decode_record(str(row["thought_id"]), metadata)
        if record is not None:
            decoded[str(row["thought_id"])] = record
    return decoded


@pytest.mark.integration
async def test_bidirectional_store_replay(tmp_path: Path) -> None:
    """Expected: bidirectional store replay.

    Source: this file's own documented contract.

    Every discovered version's frozen contract, replayed over every
    discovered version's own fixture corpus, matches that corpus's own
    pinned ``expected_matches`` (by namespace prefix) and
    ``expected_namespaces`` (the listing) exactly.
    """
    from engrava import FieldOp, FieldPredicate, MetadataFilter

    versions = _discover_versions()
    fixtures = {version: _load_store_fixture(version) for version in versions}
    predicate_modules = {version: _load_store_predicate_module(version) for version in versions}
    config_path = write_config(tmp_path)
    now = dt.datetime.now(tz=dt.UTC)

    for writer_version, (
        records,
        expected_matches,
        expected_namespaces,
        _corruption_target,
        expected_recall_matches,
    ) in fixtures.items():
        core = await SqliteEngravaCore.from_config(config_path)
        try:
            await core.bulk_store(records, deduplicate=False)

            for reader_version, predicate_module in predicate_modules.items():
                for prefix_json, expected_ids in expected_matches.items():
                    prefix = json.loads(prefix_json)
                    candidate_rows = await _execute_frozen_statement(
                        core, predicate_module.candidate_statement(prefix)
                    )
                    decoded = _decoded_live_set(candidate_rows, predicate_module, now=now)
                    matched_ids = sorted(decoded)
                    assert matched_ids == sorted(expected_ids), (
                        f"reader {reader_version} over writer {writer_version}'s fixtures, "
                        f"prefix {prefix!r}: expected {sorted(expected_ids)}, got {matched_ids}"
                    )

                    # -- this READER's own recall_filter_predicates, executed
                    # as real SQL (the exact technique the ADK gate uses:
                    # MetadataFilter.compile() -> execute_mindql), compared
                    # against the WRITER's own independently frozen
                    # eligibility list -- not against another function from
                    # this same reader module. Every reader's own generator
                    # is exercised against every writer's own corpus, inside
                    # this same writer x reader x prefix loop, not only the
                    # live implementation against its own frozen shape.
                    # The frozen module returns plain (path, op, value)
                    # triples, not FieldPredicate instances -- it must not
                    # depend on today's engrava SDK shape any more than on
                    # this adapter's own -- so this test (which may) converts
                    # them before compiling, the same conversion a real
                    # caller of a frozen contract would have to write.
                    recall_predicates = [
                        FieldPredicate(
                            path, FieldOp[op], cast("str | int | float | bool | None", value)
                        )
                        for path, op, value in predicate_module.recall_filter_predicates(prefix)
                    ]
                    where_sql, params = MetadataFilter(recall_predicates).compile(
                        column="metadata_json"
                    )
                    recall_result = await core.execute_mindql(
                        MindQLQuery(
                            command=MindQLCommand.SELECT,
                            raw_sql=(
                                "SELECT thought_id FROM thought "  # noqa: S608
                                f"WHERE json_valid(metadata_json) AND {where_sql}"
                            ),
                            select_params=tuple(params),
                        )
                    )
                    recall_eligible_ids = sorted(
                        str(row["thought_id"]) for row in recall_result.rows
                    )
                    assert recall_eligible_ids == sorted(expected_recall_matches[prefix_json]), (
                        f"reader {reader_version}'s own recall_filter_predicates over writer "
                        f"{writer_version}'s fixtures, prefix {prefix!r}: expected "
                        f"{sorted(expected_recall_matches[prefix_json])}, got {recall_eligible_ids}"
                    )

                listing_rows = await _execute_frozen_statement(
                    core, predicate_module.listing_statement()
                )
                listing_decoded = _decoded_live_set(listing_rows, predicate_module, now=now)
                listed_namespaces = sorted(
                    {tuple(r["namespace"]) for r in listing_decoded.values()}
                )
                assert listed_namespaces == sorted(tuple(ns) for ns in expected_namespaces), (
                    f"reader {reader_version} over writer {writer_version}'s fixtures: "
                    f"expected namespaces {expected_namespaces}, got {listed_namespaces}"
                )

                # -- the get lookup, replayed bidirectionally too -----------
                # Every decoded record's own (namespace, key), fed back
                # through THIS reader's own get_lookup_id: it must name
                # exactly the row it was decoded from, for every reader
                # over every writer's corpus -- not only within one
                # version reading its own fixtures, which a lookup-id
                # implementation change between versions could otherwise
                # pass unnoticed.
                for thought_id, record in listing_decoded.items():
                    looked_up = predicate_module.get_lookup_id(record["namespace"], record["key"])
                    assert looked_up == thought_id, (
                        f"reader {reader_version} over writer {writer_version}'s fixtures: "
                        f"get_lookup_id{(record['namespace'], record['key'])} = {looked_up}, "
                        f"expected {thought_id}"
                    )
        finally:
            await core.close()
        (tmp_path / "engrava.db").unlink(missing_ok=True)


def _record_issued_queries(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[object, ...]]]:
    """Spy on the core's query entrypoint: every SELECT the adapter sends, as issued."""
    issued: list[tuple[str, tuple[object, ...]]] = []
    original = SqliteEngravaCore.execute_mindql

    async def _spy(self: SqliteEngravaCore, query: MindQLQuery) -> MindQLResult:
        issued.append((str(query.raw_sql), tuple(query.select_params or ())))
        return await original(self, query)

    monkeypatch.setattr(SqliteEngravaCore, "execute_mindql", _spy)
    return issued


async def _corrupt_metadata_json(core: SqliteEngravaCore, thought_id: str) -> None:
    """Overwrite one row's own ``metadata_json`` column with text that is not JSON at all.

    Raw SQL on a test store -- not a production path: there is no public
    way to reach this state, so it is constructed directly, on top of a
    row the fixture otherwise wrote validly. ``execute_mindql`` only
    runs ``SELECT``-shaped reads (there is no MindQL ``UPDATE``), so
    this reaches past it to the aiosqlite connection underneath, test-
    only, the same way the graph-expansion and chunking tests do.
    """
    await core._db.execute(
        "UPDATE thought SET metadata_json = ? WHERE thought_id = ?",
        ("{not valid json", thought_id),
    )
    await core._db.commit()


@pytest.mark.integration
@pytest.mark.parametrize("version", _discover_versions())
async def test_live_implementation_matches_the_declared_versions_frozen_contract(  # noqa: PLR0915 -- one gate test, deliberately not split: every section shares the same corrupted-row corpus and must run against it together.
    tmp_path: Path,
    version: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expected: the live candidate/listing statements and recall predicates equal every
    discovered version's frozen ones; the live decoder gives every corpus row exactly the
    whole record the frozen decoder gives it (or ``None`` where it gives ``None``); and the
    live public search (complete pages, in order), list_namespaces and get return exactly
    what the frozen fixture and decoder describe -- including after one row's own
    metadata_json column is corrupted to text that is not JSON at all, which must then be
    absent everywhere, live and frozen alike.

    Source: "The gate test replays the contract over the corpus, compares
    the live builders and decoder with the frozen ones, and runs the
    live public get, search and list_namespaces over the corpus."
    Counter-state: a live reader whose scope path changes (for example
    ``ns.l0``), which fails this test.
    """
    records, expected_matches, _expected_namespaces, corruption_target, _expected_recall_matches = (
        _load_store_fixture(version)
    )
    frozen = _load_store_predicate_module(version)
    config_path = write_config(tmp_path)
    core = await SqliteEngravaCore.from_config(config_path)
    try:
        await core.bulk_store(records, deduplicate=False)
        await _corrupt_metadata_json(core, corruption_target)

        # -- live builders vs. the frozen statements, byte for byte ---------
        from engrava_integrations.langgraph import _batch

        for prefix_json in expected_matches:
            prefix = json.loads(prefix_json)
            issued = _record_issued_queries(monkeypatch)
            await _batch._select_candidates(core, tuple(prefix))
            monkeypatch.undo()
            assert len(issued) == 1, issued
            live_sql, live_params = issued[0]
            frozen_sql, frozen_params = frozen.candidate_statement(prefix)
            assert live_sql == frozen_sql, (prefix, live_sql, frozen_sql)
            assert live_params == frozen_params, (prefix, live_params, frozen_params)

        issued = _record_issued_queries(monkeypatch)
        await _batch._select_all_own_kind(core)
        monkeypatch.undo()
        assert len(issued) == 1, issued
        live_listing_sql, live_listing_params = issued[0]
        frozen_listing_sql, frozen_listing_params = frozen.listing_statement()
        assert live_listing_sql == frozen_listing_sql
        assert live_listing_params == frozen_listing_params

        # -- live recall-filter predicates, executed as real SQL -----------
        # The replay gate's own documented contract requires running
        # every released predicate as SQL, not merely comparing its
        # shape: the lack of embeddings to RANK against is irrelevant
        # to whether a row is
        # ELIGIBLE, which is a plain metadata_json condition `recall()`'s
        # own MetadataFilter compiles to SQL before any ranking happens.
        # Compiled and executed through the exact MetadataFilter a real
        # search builds (engrava's own compile(), not a hand-written
        # WHERE clause), and compared against matches_recall_filter's own
        # independent walk of the frozen (json path, op, value) triples
        # over every row's raw metadata -- not only the declared row set
        # (eligibility does not require full decodability; a row recall
        # would consider eligible but the decoder rejects is a real,
        # separately reachable case).
        from engrava import MetadataFilter

        all_raw_rows = await _all_rows(core)
        all_metadata: dict[str, dict[str, Any]] = {}
        for raw_row in all_raw_rows:
            try:
                parsed = json.loads(str(raw_row["metadata_json"]))
            except (ValueError, RecursionError):
                continue
            if isinstance(parsed, dict):
                all_metadata[str(raw_row["thought_id"])] = parsed

        for prefix_json in expected_matches:
            prefix = json.loads(prefix_json)
            live_predicates = _batch.recall_filter_predicates(prefix)
            where_sql, params = MetadataFilter(live_predicates).compile(column="metadata_json")
            # json_valid-guarded, exactly like _select_candidates's own
            # production SQL and recall()'s own internal
            # compile_effective_predicate: MetadataFilter.compile() alone
            # does not self-guard (it is a plain conjunction), and this
            # corpus's own corrupted row (metadata_json that is not JSON
            # at all) would otherwise abort json_extract mid-query.
            live_result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT,
                    raw_sql=(
                        "SELECT thought_id FROM thought "  # noqa: S608
                        f"WHERE json_valid(metadata_json) AND {where_sql}"
                    ),
                    select_params=tuple(params),
                )
            )
            live_eligible_ids = {str(row["thought_id"]) for row in live_result.rows}
            frozen_eligible_ids = {
                thought_id
                for thought_id, metadata in all_metadata.items()
                if frozen.matches_recall_filter(metadata, prefix)
            }
            assert live_eligible_ids == frozen_eligible_ids, (
                prefix,
                live_eligible_ids,
                frozen_eligible_ids,
            )

            # Additional check: the live predicate builder's own output,
            # compared by shape against the frozen generator's.
            live_predicate_shape = [(p.path, p.op.name, p.value) for p in live_predicates]
            frozen_predicate_shape = list(frozen.recall_filter_predicates(prefix))
            assert live_predicate_shape == frozen_predicate_shape, (
                prefix,
                live_predicate_shape,
                frozen_predicate_shape,
            )

        # -- live decoder vs. the frozen decoder, over every row -------------
        rows = await _all_rows(core)
        now = dt.datetime.now(tz=dt.UTC)
        frozen_decoded = _decoded_live_set(rows, frozen, now=now)
        # Corruption took effect: the corrupted row decodes nowhere, live or frozen.
        assert corruption_target not in frozen_decoded

        live_records: dict[str, dict[str, Any] | None] = {}
        for row in rows:
            live_record = _batch._decode_live_row(row, now=now, undecodable=set())
            live_records[str(row["thought_id"])] = (
                None
                if live_record is None
                else {
                    "namespace": list(live_record.namespace),
                    "key": live_record.key,
                    "value": live_record.value,
                    "created_at": live_record.created_at.isoformat(timespec="microseconds"),
                    "updated_at": live_record.updated_at.isoformat(timespec="microseconds"),
                    "indexed": live_record.indexed,
                }
            )
        # Every row's WHOLE decoded record -- namespace, key, value, both
        # timestamps (as the writer's own text) and indexed -- or None,
        # exactly as the frozen decoder gives it.
        assert live_records == {
            str(row["thought_id"]): frozen_decoded.get(str(row["thought_id"])) for row in rows
        }

        # -- the live public surface, over the same corpus -------------------
        # A plain sync helper, run on its own thread: EngravaStore's sync
        # lifecycle and convenience methods all refuse a thread with a
        # running event loop, which this (async) test's own thread is.
        import asyncio

        observed = await asyncio.to_thread(
            _read_live_public_surface, config_path, list(expected_matches), frozen_decoded
        )
        assert observed == _expected_public_surface(expected_matches, frozen_decoded)
    finally:
        await core.close()


def _read_live_public_surface(
    config_path: Path, prefixes: list[str], frozen_decoded: dict[str, dict[str, Any]]
) -> dict[str, object]:
    """Read the live public surface over the corpus -- run on a plain thread (see the caller).

    Every prefix's complete no-query search page, the whole listing, and a
    get of every record the frozen contract decodes, each as complete
    ``dict()`` values.
    """
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        return {
            "search": {
                prefix_json: [
                    item.dict() for item in store.search(tuple(json.loads(prefix_json)), limit=1000)
                ]
                for prefix_json in prefixes
            },
            "listing": store.list_namespaces(max_depth=None, limit=1000),
            "get": {
                thought_id: _dict_or_none(store.get(tuple(record["namespace"]), record["key"]))
                for thought_id, record in frozen_decoded.items()
            },
        }
    finally:
        store.close()


def _dict_or_none(item: object) -> dict[str, object] | None:
    return None if item is None else item.dict()  # type: ignore[attr-defined]


def _item_view(record: dict[str, Any]) -> dict[str, object]:
    """The ``Item.dict()`` a frozen decoded record describes -- built from frozen data alone."""
    return {
        "namespace": list(record["namespace"]),
        "key": record["key"],
        "value": record["value"],
        "created_at": dt.datetime.fromisoformat(record["created_at"]).isoformat(),
        "updated_at": dt.datetime.fromisoformat(record["updated_at"]).isoformat(),
    }


def _expected_public_surface(
    expected_matches: dict[str, list[str]], frozen_decoded: dict[str, dict[str, Any]]
) -> dict[str, object]:
    """What the live public surface must return, from the frozen fixture and decoder alone.

    Each prefix's page holds its frozen expected matches still decodable after the
    corruption, in the documented no-query order (``updated_at`` descending, then
    namespace, then key), score ``None``; the listing is every decoded record's namespace,
    sorted, once; a get returns each decoded record's own item.
    """
    search: dict[str, list[dict[str, object]]] = {}
    for prefix_json, expected_ids in expected_matches.items():
        records = [frozen_decoded[tid] for tid in expected_ids if tid in frozen_decoded]
        by_key = sorted(records, key=lambda r: (tuple(r["namespace"]), r["key"]))
        ordered = sorted(
            by_key,
            key=lambda r: dt.datetime.fromisoformat(r["updated_at"]),
            reverse=True,
        )
        search[prefix_json] = [{**_item_view(r), "score": None} for r in ordered]
    return {
        "search": search,
        "listing": sorted({tuple(r["namespace"]) for r in frozen_decoded.values()}),
        "get": {thought_id: _item_view(r) for thought_id, r in frozen_decoded.items()},
    }
