"""Generates one release's store-upgrade fixture, beside the existing session/memory ones.

Not collected by pytest -- a script, run once per release, at that
release's own versions (adapter, engrava, langgraph, Python), from the
repo's own virtual environment::

    python tests/upgrade/make_store_fixture.py 0.1.0

Run it on the lowest engrava the release supports, because the floor jobs open the file.

An existing release's fixture is never regenerated: this refuses to run
if ``store.db`` already exists for that release. Writes three files
beside the other two fixtures' own: ``store.db`` (the checkpointed,
single-file database this release actually wrote), ``store-expected.json``
(every item this release wrote, each with its own real ``thought_id`` --
captured here, from the database this release itself produced, so a
later upgrade-path test can key off that frozen identity rather than
recomputing it from whatever mapping code is live when the test runs)
and ``store-provenance.json`` (the exact versions and inputs this run
used, and the database file's own hash).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import sys
from pathlib import Path

from engrava import MindQLCommand, MindQLQuery

from engrava_integrations.langgraph import EngravaStore

FIXTURES_DIR = Path(__file__).parent / "fixtures"

#: Two namespaces; "alpha" holds a root item and two children (several
#: items, one namespace with more than one item, a child namespace
#: nested under it), "beta" holds one item on its own.
_ITEMS: list[tuple[tuple[str, ...], str, dict[str, object]]] = [
    (("alpha",), "k1", {"text": "alpha root one"}),
    (("alpha", "child"), "k2", {"text": "alpha child two"}),
    (("alpha", "child"), "k3", {"text": "alpha child three"}),
    (("beta",), "k4", {"text": "beta only four"}),
]


async def _item_thought_ids(core: object, namespace: tuple[str, ...], key: str) -> str:
    """The real row id behind one written item, read back from the store -- never recomputed.

    Queried by namespace/key through the stamped metadata fields
    (``ns.l*``/``key``), not through ``_mapping.thought_id`` -- the
    fixture's own identity comes from what this release actually
    wrote to disk, independent of the generator script's own import of
    today's adapter.
    """
    label_clauses = "".join(
        f" AND json_extract(metadata_json, '$.engrava_integrations.ns.l{i}') = ?"
        for i in range(len(namespace))
    )
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=(
            "SELECT thought_id FROM thought "  # noqa: S608
            "WHERE json_extract(metadata_json, '$.engrava_integrations.key') = ?"
            f"{label_clauses}"
            " AND json_extract(metadata_json, '$.engrava_integrations.ns_depth') = ?"
        ),
        select_params=(key, *namespace, len(namespace)),
    )
    result = await core.execute_mindql(query)  # type: ignore[attr-defined]
    assert len(result.rows) == 1, (namespace, key, result.rows)
    return str(result.rows[0]["thought_id"])


async def _generate(out_dir: Path) -> dict[str, object]:
    config_path = out_dir / "store-engrava.yaml"
    db_path = out_dir / "store.db"
    config_path.write_text(
        f'database:\n  path: "{db_path.as_posix()}"\n  wal_mode: true\n', encoding="utf-8"
    )

    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        for namespace, key, value in _ITEMS:
            await store.aput(namespace, key, value)

        core = store._core
        assert core is not None
        items = []
        for namespace, key, value in _ITEMS:
            thought_id = await _item_thought_ids(core, namespace, key)
            items.append(
                {
                    "namespace": list(namespace),
                    "key": key,
                    "value": value,
                    "thought_id": thought_id,
                }
            )

        namespaces = sorted({tuple(item["namespace"]) for item in items})

        search_cases = (
            (("alpha",), "alpha"),
            (("alpha", "child"), "child"),
            (("beta",), "beta"),
        )
        search_prefixes = {}
        for namespace, query in search_cases:
            results = await store.asearch(namespace, query=query, limit=100)
            search_prefixes["|".join(namespace)] = sorted(item.key for item in results)
    finally:
        await asyncio.to_thread(store.close)

    checkpoint_connection = sqlite3.connect(str(db_path))
    try:
        checkpoint_connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        checkpoint_connection.commit()
    finally:
        checkpoint_connection.close()
    for suffix in ("-wal", "-shm"):
        sibling = db_path.with_name(db_path.name + suffix)
        sibling.unlink(missing_ok=True)

    return {
        "items": items,
        "namespaces": [list(ns) for ns in namespaces],
        "search_prefixes": search_prefixes,
    }


def _provenance(out_dir: Path, generator_path: Path, db_path: Path) -> dict[str, object]:
    return {
        "adapter_version": importlib.metadata.version("engrava-integrations"),
        "engrava_version": importlib.metadata.version("engrava"),
        "langgraph_version": importlib.metadata.version("langgraph"),
        "python_version": platform.python_version(),
        "generator_path": str(generator_path.relative_to(out_dir.parents[3])),
        "generator_sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest(),
        "created_at": dt.datetime.now(tz=dt.UTC).isoformat(),
        "database_sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
    }


def main(release: str) -> None:
    out_dir = FIXTURES_DIR / release
    db_path = out_dir / "store.db"
    if db_path.exists():
        msg = (
            f"store fixture for {release!r} already exists at {db_path} -- "
            "an existing release's fixture is never regenerated"
        )
        raise SystemExit(msg)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected = asyncio.run(_generate(out_dir))
    (out_dir / "store-expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    generator_path = Path(__file__).resolve()
    provenance = _provenance(out_dir, generator_path, db_path)
    (out_dir / "store-provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "store-engrava.yaml").unlink()  # not part of the fixture; rebuilt by the test


if __name__ == "__main__":
    if len(sys.argv) != 2:
        msg = "usage: python tests/upgrade/make_store_fixture.py <release>"
        raise SystemExit(msg)
    main(sys.argv[1])
