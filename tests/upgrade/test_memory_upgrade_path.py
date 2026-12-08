"""The upgrade path of a stored memory database: a release's own fixture, read by the current code.

Discovers one memory fixture set per released version under
``fixtures/<release>/memory.db`` and, on a temporary copy, runs the
journey this module's own docstring promises: every scope's stored
memories are intact, re-adding the same sessions and the same entry
stores nothing new, changing one event's text is one update -- that
event's own record carries the new text and payload, and every other
record's row is unchanged -- and a new event is added as a new record.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import shutil
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest
from engrava import MindQLCommand, MindQLQuery

from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


def _discover_memory_releases() -> list[str]:
    return sorted(p.name for p in FIXTURES_DIR.iterdir() if (p / "memory.db").exists())


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_memory_expected(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "memory-expected.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def _load_memory_provenance(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "memory-provenance.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def test_declared_version_has_a_memory_fixture_set() -> None:
    """Expected: Declared version has a memory fixture set.

    Source: this file's own documented contract.

    A release cannot ship this adapter without its own memory upgrade fixture.
    """
    assert _declared_version() in _discover_memory_releases()


@pytest.mark.parametrize("release", _discover_memory_releases())
def test_memory_fixture_database_hash_matches_its_provenance(release: str) -> None:
    """Expected: Memory fixture database hash matches its provenance.

    Source: this file's own documented contract.
    """
    db_path = FIXTURES_DIR / release / "memory.db"
    provenance = _load_memory_provenance(release)
    actual_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert actual_hash == provenance["database_sha256"]


def _expected_timestamp(row: dict[str, object]) -> object:
    """The expected formatted timestamp for one fixture row, under this run's own timezone.

    An event row's fixture ``timestamp`` is the raw numeric epoch value
    the writer stamped, frozen that way precisely so it can be
    reformatted here with ``datetime.fromtimestamp`` -- the same call
    production uses -- rather than compared against one literal string
    frozen under whatever timezone generated the fixture. An entry's own
    ``timestamp`` is an opaque caller-supplied string and stays literal.
    """
    custom_metadata = cast("dict[str, object]", row["custom_metadata"])
    is_event = "event_id" in custom_metadata or "session_id" in custom_metadata
    if not is_event:
        return row["timestamp"]
    raw = cast("float", row["timestamp"])
    return dt.datetime.fromtimestamp(raw).isoformat()  # noqa: DTZ006


def _row_to_comparable(row: dict[str, object]) -> dict[str, object]:
    return {
        "id": row["id"],
        # Every returned part, in full: each fixture part reads back as one
        # plain text part and nothing else.
        "parts": [{"text": text} for text in cast("list[str]", row["text_parts"])],
        "role": row["role"],
        "author": row["author"],
        "timestamp": _expected_timestamp(row),
        "custom_metadata": row["custom_metadata"],
    }


@pytest.mark.parametrize("release", _discover_memory_releases())
async def test_the_memory_upgrade_journey(release: str, tmp_path: Path) -> None:
    """On a copy of a released memory database, every scope reads back, then later writes upsert.

    Expected: every stored memory reads back unchanged; re-adding the
    same sessions and the same entry stores nothing new; changing one
    event's text is one update -- the record with that event's own identity
    carries the new text and payload, and every other record's row (read
    with ``SELECT *``) is unchanged; a new event is added as a new record.
    "Every" and "unchanged" are both observed directly: the database
    holds exactly as many records as the expected scopes list, and each
    returned entry is compared in full -- every part, not only its text.
    Source: this module's own documented upgrade-path contract.
    """
    expected = _load_memory_expected(release)["scopes"]
    fixture_db = FIXTURES_DIR / release / "memory.db"
    working_db = tmp_path / "memory.db"
    shutil.copyfile(fixture_db, working_db)  # the journey runs on a copy, never the fixture itself
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f'database:\n  path: "{working_db.as_posix()}"\n  wal_mode: true\n', encoding="utf-8"
    )

    service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
    try:
        for scope_key, expected_rows in expected.items():
            app_name, user_id = scope_key.split("|")
            response = await service.search_memory(
                app_name=app_name, user_id=user_id, query="alphascope betascope"
            )
            actual = sorted(
                (
                    {
                        "id": memory.id,
                        "parts": [
                            part.model_dump(exclude_none=True)
                            for part in memory.content.parts or []
                        ],
                        "role": memory.content.role,
                        "author": memory.author,
                        "timestamp": memory.timestamp,
                        "custom_metadata": memory.custom_metadata,
                    }
                    for memory in response.memories
                ),
                key=lambda row: cast("str", row["id"]),
            )
            expected_sorted = sorted(
                (_row_to_comparable(row) for row in expected_rows),
                key=lambda row: cast("str", row["id"]),
            )
            assert actual == expected_sorted, scope_key

        core = service._core
        assert core is not None
        total_before = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        count_before = len(total_before.rows)
        # Every stored record was among the ones read back above -- none
        # sits outside the expected scopes, unread.
        assert count_before == sum(len(rows) for rows in expected.values())

        # Re-adding the same sessions and the same entry stores nothing new.
        from tests.upgrade.make_memory_fixture import (
            _APP_A_USER_A_SESSION_1,
            _APP_A_USER_A_SESSION_2,
            _APP_B_USER_B_SESSION_1,
            _entry,
        )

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

        total_after_reads = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        assert len(total_after_reads.rows) == count_before

        # Changing one event's text (the same explicit id) is one update: the
        # record with that event's own identity -- app-a / user-a / sess-1 /
        # a1-ev1 -- carries the new text and payload, and every other
        # record's row, read with SELECT *, is unchanged.
        from tests.google_adk.conftest import make_event, whole_thought_table

        changed_text = "alphascope session one turn CHANGED"
        # That record's identity comes from the release's own frozen
        # expectations, not from the live identity code that writes it:
        # a moved identity must not move the expectation along with it.
        (changed_id,) = [
            str(row["id"])
            for row in expected["app-a|user-a"]
            if row["custom_metadata"] == {"session_id": "sess-1", "event_id": "a1-ev1"}
        ]
        rows_before = {str(row["thought_id"]): row for row in await whole_thought_table(core)}
        assert changed_id in rows_before  # the fixture's own record for that event

        changed = make_event(changed_text, event_id="a1-ev1", author="alice")
        await service.add_events_to_memory(
            app_name="app-a", user_id="user-a", events=[changed], session_id="sess-1"
        )
        rows_after = {str(row["thought_id"]): row for row in await whole_thought_table(core)}

        assert rows_after.keys() == rows_before.keys()
        changed_row = rows_after[changed_id]
        assert changed_row["content"] == changed_text
        assert changed_row["essence"] == changed_text
        assert json.loads(str(changed_row["metadata_json"])) == {
            "engrava_integrations": {
                "mapping": 1,
                "kind": "google_adk_memory_event",
                "app_name": "app-a",
                "user_id": "user-a",
                "session_id": "sess-1",
                "event_id": "a1-ev1",
                "role": "user",
                "author": "alice",
                "timestamp": 1_700_000_000.0,
                "text_part_lengths": f"[{len(changed_text)}]",
                "thought_id": changed_id,
            }
        }
        assert {key: row for key, row in rows_after.items() if key != changed_id} == {
            key: row for key, row in rows_before.items() if key != changed_id
        }

        # The read path finds the changed record by that same identity.
        changed_search = await service.search_memory(
            app_name="app-a", user_id="user-a", query="CHANGED"
        )
        assert [memory.id for memory in changed_search.memories] == [changed_id]

        # A genuinely new event is added as a new record.
        new_event = make_event("alphascope brand new turn", event_id="a1-ev-new", author="alice")
        await service.add_events_to_memory(
            app_name="app-a", user_id="user-a", events=[new_event], session_id="sess-1"
        )
        total_after_new = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        assert len(total_after_new.rows) == count_before + 1
    finally:
        await asyncio.to_thread(service.close)
