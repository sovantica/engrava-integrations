"""The upgrade path of a stored LangGraph store database: a release's own fixture, read by
the current code.

Discovers one store fixture set per released version under
``fixtures/<release>/store.db`` and, on a temporary copy, runs the
journey this module's own docstring promises: every item reads back
through ``get``, ``list_namespaces`` and ``search`` agree with what the
fixture's own release wrote, updating one item (keyed by its own frozen
``thought_id``, never recomputed from today's mapping) changes only that
row, and a delete followed by an add leaves the store with exactly the
items that implies.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import shutil
import sqlite3
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
from langgraph.store.base import GetOp, PutOp

from engrava_integrations.langgraph import EngravaStore
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    FIXED_INSTANT_TEXT,
    core_of,
    get_dicts,
    item_dict,
    recall_directly,
    search_dicts,
    whole_thought_table,
)

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


def _discover_store_releases() -> list[str]:
    return sorted(p.name for p in FIXTURES_DIR.iterdir() if (p / "store.db").exists())


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_store_expected(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "store-expected.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def _load_store_provenance(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "store-provenance.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def test_declared_version_has_a_store_fixture_set() -> None:
    """Expected: declared version has a store upgrade fixture set.

    Source: this file's own documented contract.

    A release cannot ship this adapter without its own store upgrade fixture.
    """
    assert _declared_version() in _discover_store_releases()


@pytest.mark.parametrize("release", _discover_store_releases())
def test_store_fixture_database_hash_matches_its_provenance(release: str) -> None:
    """Expected: store fixture database hash matches its provenance.

    Source: this file's own documented contract.
    """
    db_path = FIXTURES_DIR / release / "store.db"
    provenance = _load_store_provenance(release)
    actual_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert actual_hash == provenance["database_sha256"]


def _frozen_timestamps(db_path: Path) -> dict[str, tuple[str, str]]:
    """Every row's own stored ``created_at``/``updated_at`` text, read straight from the file.

    Plain ``sqlite3`` and ``json_extract`` over the frozen database --
    neither the adapter nor engrava reads it -- as the ``Item.dict()``
    text each timestamp is.
    """
    connection = sqlite3.connect(db_path)
    try:
        rows = connection.execute(
            "SELECT thought_id, "
            "json_extract(metadata_json, '$.engrava_integrations.created_at'), "
            "json_extract(metadata_json, '$.engrava_integrations.updated_at') FROM thought"
        ).fetchall()
    finally:
        connection.close()
    return {
        str(thought_id): (
            dt.datetime.fromisoformat(created).isoformat(),
            dt.datetime.fromisoformat(updated).isoformat(),
        )
        for thought_id, created, updated in rows
    }


def _frozen_item(item: dict[str, Any], timestamps: dict[str, tuple[str, str]]) -> dict[str, object]:
    """The complete ``Item.dict()`` the fixture's own release wrote for one recorded item."""
    created_at, updated_at = timestamps[item["thought_id"]]
    return item_dict(
        item["namespace"], item["key"], item["value"], created_at=created_at, updated_at=updated_at
    )


@pytest.mark.parametrize("release", _discover_store_releases())
async def test_the_store_upgrade_journey(
    release: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a copy of a released store database, every item reads back, then later writes upsert.

    Expected: a get of every item the fixture's own release wrote returns its complete
    item -- namespace, key, value as recorded, and the very timestamps stored in the frozen
    file; ``list_namespaces`` returns exactly the recorded namespaces, sorted; a query
    search over each recorded prefix returns exactly the recorded items, complete, ranked
    by engrava's own recall (order and scores) and then in the no-query order. Updating one
    item (by the namespace/key the fixture itself recorded, its row id the fixture's own
    frozen ``thought_id``) changes only that row -- every other row, read with ``SELECT *``,
    is unchanged -- and a get then returns it complete: new value, its original
    ``created_at``, ``updated_at`` at the batch instant; its sibling is unchanged. A delete
    removes one item (its get returns ``None``, one row fewer) and an add creates exactly
    one row whose get returns the complete new item.

    Source: this module's own documented upgrade-path contract.
    """
    from engrava_integrations.langgraph import _batch

    # Every batch of this journey reads one controlled instant.
    monkeypatch.setattr(_batch, "_now", lambda: FIXED_INSTANT)
    expected = _load_store_expected(release)
    items: list[dict[str, Any]] = expected["items"]
    fixture_db = FIXTURES_DIR / release / "store.db"
    timestamps = _frozen_timestamps(fixture_db)
    working_db = tmp_path / "store.db"
    shutil.copyfile(fixture_db, working_db)  # the journey runs on a copy, never the fixture itself
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f'database:\n  path: "{working_db.as_posix()}"\n  wal_mode: true\n', encoding="utf-8"
    )
    by_key = {item["key"]: item for item in items}

    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        # -- every item, every namespace, every recorded search ----------
        results = await store.abatch(
            [GetOp(tuple(item["namespace"]), item["key"]) for item in items]
        )
        assert get_dicts(results) == [_frozen_item(item, timestamps) for item in items]
        assert await store.alist_namespaces(max_depth=None, limit=1000) == [
            tuple(ns) for ns in expected["namespaces"]
        ]
        for prefix_key, expected_keys in expected["search_prefixes"].items():
            prefix = tuple(prefix_key.split("|"))
            query = prefix[-1]
            ranked = await asyncio.to_thread(
                recall_directly, store, query, top_k=len(expected_keys), prefix=prefix
            )
            key_of = {by_key[key]["thought_id"]: key for key in expected_keys}
            ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
            unranked = sorted(
                (by_key[key] for key in expected_keys if key not in ranked_keys),
                key=lambda item: (tuple(item["namespace"]), item["key"]),
            )
            unranked.sort(key=lambda item: timestamps[item["thought_id"]][1], reverse=True)
            page = search_dicts(await store.asearch(prefix, query=query, limit=1000))
            assert page == [
                {**_frozen_item(by_key[key_of[thought_id]], timestamps), "score": score}
                for thought_id, score in ranked
            ] + [{**_frozen_item(item, timestamps), "score": None} for item in unranked], prefix_key

        core = core_of(store)
        rows_before = {str(row["thought_id"]): row for row in await whole_thought_table(core)}
        assert len(rows_before) == len(items)

        # -- updating one item touches only its own row --------------------
        # The record under ("alpha", "child"), "k2" -- picked because it
        # shares its namespace with a sibling ("k3") that must stay
        # untouched. Its real row id is the fixture's own recorded
        # thought_id, never recomputed from today's _mapping.
        updated_item = by_key["k2"]
        updated_thought_id = updated_item["thought_id"]
        assert updated_thought_id in rows_before  # the fixture's own record for that item
        new_value = {"text": "alpha child two CHANGED"}
        await store.aput(tuple(updated_item["namespace"]), updated_item["key"], new_value)

        rows_after_update = {str(row["thought_id"]): row for row in await whole_thought_table(core)}
        assert {
            key: row for key, row in rows_after_update.items() if key != updated_thought_id
        } == {key: row for key, row in rows_before.items() if key != updated_thought_id}
        assert rows_after_update.keys() == rows_before.keys()
        sibling_item = by_key["k3"]
        results = await store.abatch(
            [
                GetOp(tuple(updated_item["namespace"]), updated_item["key"]),
                GetOp(tuple(sibling_item["namespace"]), sibling_item["key"]),
            ]
        )
        assert get_dicts(results) == [
            item_dict(
                updated_item["namespace"],
                updated_item["key"],
                new_value,
                created_at=timestamps[updated_thought_id][0],
                updated_at=FIXED_INSTANT_TEXT,
            ),
            _frozen_item(sibling_item, timestamps),
        ]

        # -- one delete, one add ------------------------------------------
        deleted_item = by_key["k4"]
        await store.abatch([PutOp(tuple(deleted_item["namespace"]), deleted_item["key"], None)])
        assert await store.abatch(
            [GetOp(tuple(deleted_item["namespace"]), deleted_item["key"])]
        ) == [None]
        assert len(await whole_thought_table(core)) == len(items) - 1

        await store.aput(("alpha",), "brand_new", {"text": "a brand new item"})
        assert get_dicts(await store.abatch([GetOp(("alpha",), "brand_new")])) == [
            item_dict(("alpha",), "brand_new", {"text": "a brand new item"})
        ]
        assert len(await whole_thought_table(core)) == len(items)
    finally:
        await asyncio.to_thread(store.close)
