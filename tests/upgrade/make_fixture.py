"""Generates one release's upgrade-path fixture under ``tests/upgrade/fixtures/<release>/``.

Not collected by pytest -- a script, run once per release, at that
release's own versions (adapter, engrava, openai-agents, Python), from the
repo's own virtual environment:

    python tests/upgrade/make_fixture.py 0.1.0

Run it on the lowest engrava the release supports, because the floor jobs open the file.

An existing release's fixture is never regenerated: this refuses to run if
the target directory already exists. Writes three files: ``engrava.db``
(the checkpointed, single-file database the release actually wrote),
``expected.json`` (the items every session held, and the highest stored
order key per session and store-wide), and ``PROVENANCE.json`` (the exact
versions and inputs this run used, and the database file's own hash, so a
later test can confirm the shipped file still matches what was generated).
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
from typing import TYPE_CHECKING

from engrava import MindQLCommand, MindQLQuery

from engrava_integrations._mapping import (
    ALL_SESSION_ITEMS_WHERE_SQL,
    ORDER_JSON_EXPR,
    all_session_items_where_params,
)
from engrava_integrations.openai_agents import EngravaSessionStore

if TYPE_CHECKING:
    from agents import TResponseInputItem
    from engrava import MindQLResult

FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Two sessions; the store-wide maximum order key belongs to "session-b", not
# "session-a" -- the session the upgrade-path test's journey later appends
# to -- so the journey's seed recovery is forced to look store-wide, not
# merely at its own session (the distinction test_ordering.py already draws
# for the adapter's own open-time seed).
_SESSION_A_ITEMS: list[TResponseInputItem] = [
    {"role": "user", "content": "session-a turn one"},
    {"role": "assistant", "content": "session-a reply one"},
]
_SESSION_B_ITEMS: list[TResponseInputItem] = [
    {"role": "user", "content": "session-b turn one"},
    {"role": "assistant", "content": "session-b reply one"},
    {"role": "user", "content": "session-b turn two"},
]


async def _generate(out_dir: Path) -> dict[str, object]:
    config_path = out_dir / "engrava.yaml"
    db_path = out_dir / "engrava.db"
    config_path.write_text(
        f'database:\n  path: "{db_path.as_posix()}"\n  wal_mode: true\n',
        encoding="utf-8",
    )

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session_a = store.session("session-a")
        session_b = store.session("session-b")
        await session_a.add_items(list(_SESSION_A_ITEMS))
        await session_b.add_items(list(_SESSION_B_ITEMS))
        items_by_session = {
            "session-a": await session_a.get_items(),
            "session-b": await session_b.get_items(),
        }
        core = store._core
        assert core is not None

        async def _run(query: MindQLQuery) -> MindQLResult:
            assert core is not None
            return await store._bridge.call(lambda: core.execute_mindql(query))

        max_order_by_session: dict[str, int] = {}
        for session_id in ("session-a", "session-b"):
            query = MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql=(
                    f"SELECT MAX({ORDER_JSON_EXPR}) AS max_order FROM thought "  # noqa: S608
                    "WHERE json_extract(metadata_json, '$.engrava_integrations.session_id') = ?"
                ),
                select_params=(session_id,),
            )
            result = await _run(query)
            max_order_by_session[session_id] = int(str(result.rows[0]["max_order"]))

        store_wide_query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=(
                f"SELECT MAX({ORDER_JSON_EXPR}) AS max_order "  # noqa: S608
                f"FROM thought WHERE {ALL_SESSION_ITEMS_WHERE_SQL}"
            ),
            select_params=all_session_items_where_params(),
        )
        store_wide_result = await _run(store_wide_query)
        store_wide_max_order = int(str(store_wide_result.rows[0]["max_order"]))
    finally:
        await asyncio.to_thread(store.close)

    # Checkpoint the WAL into the main file so the fixture is one self-
    # contained file, not a file plus -wal/-shm siblings.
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
        "items": items_by_session,
        "max_order_by_session": max_order_by_session,
        "store_wide_max_order": store_wide_max_order,
    }


def _provenance(out_dir: Path, generator_path: Path, db_path: Path) -> dict[str, object]:
    return {
        "adapter_version": importlib.metadata.version("engrava-integrations"),
        "engrava_version": importlib.metadata.version("engrava"),
        "openai_agents_version": importlib.metadata.version("openai-agents"),
        "python_version": platform.python_version(),
        "generator_path": str(generator_path.relative_to(out_dir.parents[3])),
        "generator_sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest(),
        "created_at": dt.datetime.now(tz=dt.UTC).isoformat(),
        "database_sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
    }


def main(release: str) -> None:
    out_dir = FIXTURES_DIR / release
    if out_dir.exists():
        msg = (
            f"fixture {release!r} already exists at {out_dir} -- "
            "an existing release's fixture is never regenerated"
        )
        raise SystemExit(msg)
    out_dir.mkdir(parents=True)

    expected = asyncio.run(_generate(out_dir))
    (out_dir / "expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    generator_path = Path(__file__).resolve()
    db_path = out_dir / "engrava.db"
    provenance = _provenance(out_dir, generator_path, db_path)
    (out_dir / "PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "engrava.yaml").unlink()  # not part of the fixture; config is rebuilt by the test


if __name__ == "__main__":
    if len(sys.argv) != 2:
        msg = "usage: python tests/upgrade/make_fixture.py <release>"
        raise SystemExit(msg)
    main(sys.argv[1])
