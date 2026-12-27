"""Generates one release's memory-upgrade fixture, beside the existing session one.

Not collected by pytest -- a script, run once per release, at that
release's own versions (adapter, engrava, google-adk, Python), from the
repo's own virtual environment::

    python tests/upgrade/make_memory_fixture.py 0.1.0

Run it on the lowest engrava the release supports, because the floor jobs open the file.

An existing release's fixture is never regenerated: this refuses to run
if ``memory.db`` already exists for that release. Writes three files
beside the session fixture's own: ``memory.db`` (the checkpointed,
single-file database this release actually wrote), ``memory-expected.json``
(the memories every scope held after the generating journey) and
``memory-provenance.json`` (the exact versions and inputs this run used,
and the database file's own hash).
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
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations.google_adk import EngravaMemoryService
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from google.adk.events.event import Event

FIXTURES_DIR = Path(__file__).parent / "fixtures"

#: Two scopes; one of them (app-a/user-a) holds two sessions, an
#: id-less event, and a direct ``add_memory`` entry -- both kinds in one
#: scope, several sessions, several apps/users.
_APP_A_USER_A_SESSION_1: list[Event] = [
    make_event("alphascope session one turn", event_id="a1-ev1", author="alice"),
]
_APP_A_USER_A_SESSION_2: list[Event] = [
    make_event("alphascope session two turn", force_empty_id=True, author="alice"),
]
_APP_B_USER_B_SESSION_1: list[Event] = [
    make_event("betascope only turn", event_id="b1-ev1", author="bob"),
]


def _entry() -> MemoryEntry:
    return MemoryEntry(
        content=types.Content(role="user", parts=[types.Part(text="alphascope direct entry")]),
        id="a1-entry1",
        author="carol",
        timestamp="2026-01-01T00:00:00",
    )


async def _raw_event_timestamps_by_thought_id(service: EngravaMemoryService) -> dict[str, float]:
    """Map every stored event record's own thought id to its raw, un-formatted epoch timestamp.

    The live decoder formats an event's timestamp with
    ``datetime.fromtimestamp`` (naive local time) before returning it on
    ``MemoryEntry.timestamp`` -- a string that depends on the generating
    machine's own timezone. The fixture must freeze the *numeric* value
    instead, so the upgrade test can recompute the expected formatting
    under whatever timezone it runs in, rather than frozen to one.
    """
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT metadata_json FROM thought")
    )
    raw_by_thought_id: dict[str, float] = {}
    for row in result.rows:
        metadata = json.loads(str(row["metadata_json"]))
        namespace = metadata.get("engrava_integrations", {})
        if namespace.get("kind") != "google_adk_memory_event":
            continue
        raw_by_thought_id[str(namespace["thought_id"])] = float(namespace["timestamp"])
    return raw_by_thought_id


async def _scope_texts(
    service: EngravaMemoryService, *, app_name: str, user_id: str, query: str
) -> list[dict[str, object]]:
    response = await service.search_memory(app_name=app_name, user_id=user_id, query=query)
    raw_event_timestamps = await _raw_event_timestamps_by_thought_id(service)
    rows: list[dict[str, object]] = []
    for memory in response.memories:
        is_event = "event_id" in memory.custom_metadata or "session_id" in memory.custom_metadata
        # An event's own public id is the record's thought id -- see
        # `_decode_event_row`; only events need the raw-timestamp swap.
        timestamp: object
        if is_event:
            assert memory.id is not None
            timestamp = raw_event_timestamps[memory.id]
        else:
            timestamp = memory.timestamp
        rows.append(
            {
                "id": memory.id,
                "text_parts": [p.text for p in memory.content.parts or [] if p.text],
                "role": memory.content.role,
                "author": memory.author,
                "timestamp": timestamp,
                "custom_metadata": memory.custom_metadata,
            }
        )
    return rows


async def _generate(out_dir: Path) -> dict[str, object]:
    config_path = out_dir / "memory-engrava.yaml"
    db_path = out_dir / "memory.db"
    config_path.write_text(
        f'database:\n  path: "{db_path.as_posix()}"\n  wal_mode: true\n', encoding="utf-8"
    )

    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        await service.add_events_to_memory(
            app_name="app-a", user_id="user-a", events=_APP_A_USER_A_SESSION_1, session_id="sess-1"
        )
        await service.add_events_to_memory(
            app_name="app-a", user_id="user-a", events=_APP_A_USER_A_SESSION_2, session_id="sess-2"
        )
        await service.add_events_to_memory(
            app_name="app-b", user_id="user-b", events=_APP_B_USER_B_SESSION_1, session_id="sess-1"
        )
        await service.add_memory(app_name="app-a", user_id="user-a", memories=[_entry()])

        expected = {
            "app-a|user-a": await _scope_texts(
                service, app_name="app-a", user_id="user-a", query="alphascope"
            ),
            "app-b|user-b": await _scope_texts(
                service, app_name="app-b", user_id="user-b", query="betascope"
            ),
        }
    finally:
        await asyncio.to_thread(service.close)

    checkpoint_connection = sqlite3.connect(str(db_path))
    try:
        checkpoint_connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        checkpoint_connection.commit()
    finally:
        checkpoint_connection.close()
    for suffix in ("-wal", "-shm"):
        sibling = db_path.with_name(db_path.name + suffix)
        sibling.unlink(missing_ok=True)

    return {"scopes": expected}


def _provenance(out_dir: Path, generator_path: Path, db_path: Path) -> dict[str, object]:
    return {
        "adapter_version": importlib.metadata.version("engrava-integrations"),
        "engrava_version": importlib.metadata.version("engrava"),
        "google_adk_version": importlib.metadata.version("google-adk"),
        "python_version": platform.python_version(),
        "generator_path": str(generator_path.relative_to(out_dir.parents[3])),
        "generator_sha256": hashlib.sha256(generator_path.read_bytes()).hexdigest(),
        "created_at": dt.datetime.now(tz=dt.UTC).isoformat(),
        "database_sha256": hashlib.sha256(db_path.read_bytes()).hexdigest(),
    }


def main(release: str) -> None:
    out_dir = FIXTURES_DIR / release
    db_path = out_dir / "memory.db"
    if db_path.exists():
        msg = (
            f"memory fixture for {release!r} already exists at {db_path} -- "
            "an existing release's fixture is never regenerated"
        )
        raise SystemExit(msg)
    out_dir.mkdir(parents=True, exist_ok=True)

    expected = asyncio.run(_generate(out_dir))
    (out_dir / "memory-expected.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    generator_path = Path(__file__).resolve()
    provenance = _provenance(out_dir, generator_path, db_path)
    (out_dir / "memory-provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (out_dir / "memory-engrava.yaml").unlink()  # not part of the fixture; rebuilt by the test


if __name__ == "__main__":
    if len(sys.argv) != 2:
        msg = "usage: python tests/upgrade/make_memory_fixture.py <release>"
        raise SystemExit(msg)
    main(sys.argv[1])
