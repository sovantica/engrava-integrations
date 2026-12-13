"""The upgrade path of a stored session: a release's own fixture, read by the current code.

Discovers one fixture set per released version under ``fixtures/<release>/``
and, on a temporary copy of each, runs the journey this module's own
docstring promises: every session's stored items are intact, seed recovery
is forced and proven store-wide (not merely within the one session being
written to), and ``pop_item``/``clear_session`` behave exactly as they do
against a freshly-written store.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import MindQLCommand, MindQLQuery

import engrava_integrations.openai_agents._store as store_module
from engrava_integrations._mapping import ORDER_JSON_EXPR
from engrava_integrations.openai_agents import EngravaSessionStore

if TYPE_CHECKING:
    from agents import TResponseInputItem

pytestmark = pytest.mark.integration

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


def _discover_releases() -> list[str]:
    return sorted(p.name for p in FIXTURES_DIR.iterdir() if p.is_dir())


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_expected(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "expected.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def _load_provenance(release: str) -> dict[str, Any]:
    text = (FIXTURES_DIR / release / "PROVENANCE.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def test_declared_version_has_a_fixture_set() -> None:
    """A release cannot ship without its own upgrade fixture.

    Expected: every declared package version has a fixture set under
    it, discovered the same way the journey test below discovers
    every released one.
    Source: this module's own documented fixture contract (see the
    module docstring).
    """
    assert _declared_version() in _discover_releases()


@pytest.mark.parametrize("release", _discover_releases())
def test_fixture_database_hash_matches_its_provenance(release: str) -> None:
    """Each fixture's own database file hash matches the hash recorded in its provenance.

    Expected: the fixture's database file hash still matches what was
    recorded when it was made.
    Source: this module's own documented fixture contract: an existing
    release's fixture is never regenerated.
    """
    db_path = FIXTURES_DIR / release / "engrava.db"
    provenance = _load_provenance(release)
    actual_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()
    assert actual_hash == provenance["database_sha256"]


class _ClockBelowTheStoredMaximum:
    """Stands in for the store module's ``time``: always reports a value below the fixture max."""

    def __init__(self, below: int) -> None:
        self._value = below

    def time_ns(self) -> int:
        return self._value


@pytest.mark.parametrize("release", _discover_releases())
async def test_the_upgrade_journey(
    release: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a copy of a released fixture, every stored item reads back and a forced seed read wins.

    Expected: every stored item reads back unchanged, and a new item's
    order key stays above every previously stored one even on a
    backward clock.
    Source: this module's own documented upgrade-path contract: the
    current code reads a released database unchanged, and seed
    recovery (not a forward-moving clock) is what keeps a new item's
    order key above every previously stored one, even on a backward clock.
    """
    expected = _load_expected(release)
    fixture_db = FIXTURES_DIR / release / "engrava.db"
    working_db = tmp_path / "engrava.db"
    shutil.copyfile(fixture_db, working_db)  # the journey runs on a copy, never the fixture itself
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f'database:\n  path: "{working_db.as_posix()}"\n  wal_mode: true\n', encoding="utf-8"
    )

    store_wide_max = expected["store_wide_max_order"]

    # Seed recovery is forced: the clock reports a value below the fixture's
    # store-wide maximum during the journey's first add_items. If the
    # open-time seed read did its job, the new item's order still exceeds
    # that maximum anyway -- the result depends on the seed, not the clock.
    monkeypatch.setattr(store_module, "time", _ClockBelowTheStoredMaximum(store_wide_max - 10**15))

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session_a = store.session("session-a")
        session_b = store.session("session-b")

        for session_id, session in (("session-a", session_a), ("session-b", session_b)):
            assert await session.get_items() == expected["items"][session_id]

        new_item: TResponseInputItem = {"role": "user", "content": "upgraded turn"}
        await session_a.add_items([new_item])

        core = store._core
        assert core is not None
        order_query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=(
                f"SELECT {ORDER_JSON_EXPR} AS order_value FROM thought "  # noqa: S608
                "WHERE json_extract(metadata_json, '$.engrava_integrations.session_id') = ? "
                "AND json_extract(metadata_json, '$.engrava_integrations.kind') = ?"
            ),
            select_params=("session-a", "openai_agents_session_item"),
        )
        result = await store._bridge.call(lambda: core.execute_mindql(order_query))
        new_order = max(int(str(row["order_value"])) for row in result.rows)
        assert new_order > store_wide_max, (
            "the new item's order must exceed the store-wide maximum, from the seed -- "
            "not from the (deliberately lying) clock"
        )

        stored_and_new = [*expected["items"]["session-a"], new_item]
        assert await session_a.get_items() == stored_and_new

        popped = await session_a.pop_item()
        assert popped == new_item  # the newest item, by the seeded order

        await session_a.clear_session()
        assert await session_a.get_items() == []
        assert await session_b.get_items() == expected["items"]["session-b"]
    finally:
        await asyncio.to_thread(store.close)
