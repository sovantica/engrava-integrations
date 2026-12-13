"""The bidirectional replay gate.

Discovers one fixture set per released version under ``fixtures/<version>/``
and runs every discovered version's predicate over every discovered
version's record fixtures, asserting each pair matches exactly what the
*writing* version's own predicate matched for that logical request ("items
of session S"). With one released version the matrix is 1x1 -- the point is
that the machinery exists before a second version does.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import re
import time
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

from engrava_integrations._mapping import ORDER_JSON_EXPR, SOURCE_LABEL, session_item_metadata
from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


class _PredicateModule(Protocol):
    """The shape every ``fixtures/<version>/predicate.py`` module must have."""

    def where_sql_and_params(self, session_id: str) -> tuple[str, tuple[object, ...]]: ...


def _discover_versions() -> list[str]:
    return sorted(p.name for p in FIXTURES_DIR.iterdir() if p.is_dir())


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_records(version: str) -> tuple[list[ThoughtRecord], dict[str, list[str]]]:
    raw = json.loads((FIXTURES_DIR / version / "records.json").read_text(encoding="utf-8"))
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
        )
        for r in raw["records"]
    ]
    expected_matches: dict[str, list[str]] = raw["expected_matches"]
    return records, expected_matches


def _content_of(item: object) -> str:
    """Return a message item's own ``content`` field, narrowed to a plain string.

    Every item this module's own scenarios write back is a role/content
    message, one case out of the SDK's full union of input-item shapes;
    narrowing by hand like this (rather than indexing the union type
    itself, which most of its members do not carry a ``content`` key at
    all) keeps the assertion exact without re-declaring that whole union.
    """
    assert isinstance(item, dict)
    content = item.get("content")
    assert isinstance(content, str)
    return content


def _load_predicate_module(version: str) -> _PredicateModule:
    module_path = FIXTURES_DIR / version / "predicate.py"
    spec = importlib.util.spec_from_file_location(f"_replay_gate_predicate_{version}", module_path)
    if spec is None or spec.loader is None:  # pragma: no cover -- defensive, not expected
        msg = f"cannot load predicate module for version {version!r}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast("_PredicateModule", module)


def test_declared_version_has_a_fixture_set() -> None:
    """A release cannot ship without its own replay fixtures."""
    assert _declared_version() in _discover_versions()


def test_every_frozen_predicate_is_self_contained() -> None:
    """A version's predicate must not import ``engrava_integrations``.

    An archived reader that imports today's mapping silently becomes
    today's reader -- it would no longer prove that the released version it
    claims to speak for can still read records a newer release wrote. An AST
    walk, not a substring search, so a docstring that merely *mentions* the
    package (as this module's own does, explaining the rule) is not mistaken
    for an import of it.
    """
    for version in _discover_versions():
        path = FIXTURES_DIR / version / "predicate.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            assert "engrava_integrations" not in names, (version, ast.dump(node))


#: An issued read: ``SELECT <columns> FROM thought WHERE <predicate>``, then
#: optionally an ORDER BY and a LIMIT -- nothing else may follow the predicate.
_ISSUED_SELECT = re.compile(
    r"^SELECT (?P<columns>.+?) FROM thought WHERE (?P<where>.+?)"
    r"(?: ORDER BY (?P<order>.+?))?(?P<limit> LIMIT (?:\?|\d+))?$"
)
#: The one clause that narrows "items of session S" to a session; the
#: store-wide ordering seed reads with the same predicate, without it.
_SESSION_CLAUSE = "AND json_extract(metadata_json, '$.engrava_integrations.session_id') = ? "


def _record_issued_queries(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[object, ...]]]:
    """Spy on the core's query entrypoint: every SELECT the adapter sends, as issued."""
    issued: list[tuple[str, tuple[object, ...]]] = []
    original = SqliteEngravaCore.execute_mindql

    async def _spy(self: SqliteEngravaCore, query: MindQLQuery) -> MindQLResult:
        issued.append((str(query.raw_sql), tuple(query.select_params or ())))
        return await original(self, query)

    monkeypatch.setattr(SqliteEngravaCore, "execute_mindql", _spy)
    return issued


@pytest.mark.integration
async def test_every_read_the_adapter_issues_uses_the_declared_version_s_frozen_predicate(
    config_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frozen predicate is compared with what the live code actually sends.

    Every per-session read -- get, windowed get, pop, clear -- must read
    with exactly the declared version's frozen predicate and parameters, no
    other filter; the store-wide ordering seed with the same predicate minus
    its session clause. It fails the instant a live read changes, until a
    new version directory freezes its own copy.
    """
    frozen = _load_predicate_module(_declared_version())
    issued = _record_issued_queries(monkeypatch)

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        seed_queries = list(issued)
        session = store.session("issued-predicate")
        await session.add_items([{"role": "user", "content": str(n)} for n in range(3)])
        issued.clear()
        await session.get_items()
        await session.get_items(limit=2)
        await session.pop_item()
        await session.clear_session()
        session_queries = list(issued)
    finally:
        await asyncio.to_thread(store.close)

    frozen_sql, frozen_params = frozen.where_sql_and_params("issued-predicate")
    assert len(session_queries) == 4, session_queries
    for sql, params in session_queries:
        match = _ISSUED_SELECT.match(sql)
        assert match is not None, sql
        assert match["where"] == frozen_sql, sql
        expected_params = (*frozen_params, 2) if match["limit"] == " LIMIT ?" else frozen_params
        assert params == expected_params, (sql, params)

    assert _SESSION_CLAUSE in frozen_sql
    assert len(seed_queries) == 1, seed_queries
    seed_sql, seed_params = seed_queries[0]
    seed_match = _ISSUED_SELECT.match(seed_sql)
    assert seed_match is not None, seed_sql
    assert seed_match["where"] == frozen_sql.replace(_SESSION_CLAUSE, ""), seed_sql
    assert seed_params == frozen_params[:1]


def _session_record(
    session_id: str, label: str, state: LifecycleStatus, order: int
) -> ThoughtRecord:
    thought_id = f"{session_id}-{label}"
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence=label,
        content=json.dumps({"role": "user", "content": label}),
        priority=Priority.P3,
        lifecycle_status=state,
        source=SOURCE_LABEL,
        pinned=True,
        metadata=cast(
            "dict[str, Any]",
            session_item_metadata(session_id=session_id, thought_id=thought_id, order=order),
        ),
    )


async def _frozen_ids(store: EngravaSessionStore, session_id: str) -> set[str]:
    """What the declared version's frozen predicate selects, read straight from the core."""
    where_sql, params = _load_predicate_module(_declared_version()).where_sql_and_params(session_id)
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        # Bound via select_params below -- not interpolated caller input.
        raw_sql=f"SELECT thought_id FROM thought WHERE {where_sql}",  # noqa: S608
        select_params=params,
    )
    core = store._core
    assert core is not None
    result = await store._bridge.call(lambda: core.execute_mindql(query))
    return {str(row["thought_id"]) for row in result.rows}


@pytest.mark.integration
async def test_reads_and_the_seed_cover_session_records_in_every_lifecycle_state(
    config_path: Path,
) -> None:
    """A record is in the session for as long as it exists, whatever its lifecycle state.

    The live get, pop and clear select exactly the frozen predicate's set,
    and the store-wide ordering seed counts every such record: a new item
    after reopening is ordered after an archived record holding the largest
    order in the file.
    """
    far_future_order = time.time_ns() + 10**15
    states = list(LifecycleStatus)
    assert {state for state in states if state is not LifecycleStatus.ACTIVE}
    records = [
        _session_record(session_id, state.value.lower(), state, order)
        for session_id in ("read-and-pop", "clear", "bystander")
        for order, state in enumerate(states, start=1)
    ]
    archived_at_the_far_end = _session_record(
        "read-and-pop", "archived-last", LifecycleStatus.ARCHIVED, far_future_order
    )

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        core = store._core
        assert core is not None
        bulk_store = core.bulk_store
        await store._bridge.call(
            lambda: bulk_store([*records, archived_at_the_far_end], deduplicate=False)
        )
    finally:
        await asyncio.to_thread(store.close)

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        read_and_pop_ids = await _frozen_ids(store, "read-and-pop")
        assert len(read_and_pop_ids) == len(states) + 1

        # Seed: a new item is ordered after the archived record's far order.
        await store.session("seed-probe").add_items([{"role": "user", "content": "new"}])
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=f"SELECT {ORDER_JSON_EXPR} AS order_value FROM thought "  # noqa: S608
            "WHERE json_extract(metadata_json, '$.engrava_integrations.session_id') = ?",
            select_params=("seed-probe",),
        )
        core = store._core
        assert core is not None
        result = await store._bridge.call(lambda: core.execute_mindql(query))
        assert len(result.rows) == 1
        new_order = result.rows[0]["order_value"]
        assert isinstance(new_order, int)
        assert new_order > far_future_order

        # Get: every record the frozen predicate selects, in order.
        items = await store.session("read-and-pop").get_items()
        expected_labels = [state.value.lower() for state in states] + ["archived-last"]
        assert [_content_of(item) for item in items] == expected_labels

        # Pop: every one of them, newest first, until the session is empty.
        popped = []
        while (item := await store.session("read-and-pop").pop_item()) is not None:
            popped.append(_content_of(item))
        assert popped == list(reversed(expected_labels))
        assert await _frozen_ids(store, "read-and-pop") == set()

        # Clear: every one of them, and nothing of any other session.
        assert len(await _frozen_ids(store, "clear")) == len(states)
        await store.session("clear").clear_session()
        assert await _frozen_ids(store, "clear") == set()
        assert len(await _frozen_ids(store, "bystander")) == len(states)
    finally:
        await asyncio.to_thread(store.close)


@pytest.mark.integration
async def test_bidirectional_replay(tmp_path: Path) -> None:
    versions = _discover_versions()
    fixtures = {version: _load_records(version) for version in versions}
    predicate_modules = {version: _load_predicate_module(version) for version in versions}

    config_path = write_config(tmp_path)

    for writer_version, (records, expected_matches) in fixtures.items():
        store = await SqliteEngravaCore.from_config(config_path)
        try:
            await store.bulk_store(records, deduplicate=False)

            for reader_version, predicate_module in predicate_modules.items():
                for session_id, expected_ids in expected_matches.items():
                    where_sql, params = predicate_module.where_sql_and_params(session_id)
                    query = MindQLQuery(
                        command=MindQLCommand.SELECT,
                        # Bound via select_params below -- not interpolated caller input.
                        raw_sql=f"SELECT thought_id FROM thought WHERE {where_sql}",  # noqa: S608
                        select_params=params,
                    )
                    result = await store.execute_mindql(query)
                    matched_ids = {str(row["thought_id"]) for row in result.rows}
                    assert matched_ids == set(expected_ids), (
                        f"reader {reader_version} over writer {writer_version}'s fixtures, "
                        f"session {session_id!r}: expected {sorted(expected_ids)}, "
                        f"got {sorted(matched_ids)}"
                    )
        finally:
            await store.close()
        # A fresh store (and fresh database file) per writer version, so one
        # writer's records never leak into another's expectations.
        (tmp_path / "engrava.db").unlink(missing_ok=True)
