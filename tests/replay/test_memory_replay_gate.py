"""The bidirectional replay gate for the Google ADK memory service adapter's own mapping.

Discovers one memory fixture set per released version under
``fixtures/<version>/memory_records.json`` + ``memory_predicate.py`` and
runs every discovered version's frozen contract over every discovered
version's fixtures, asserting each pair matches exactly what the
*writing* version's own contract matched. It also asserts that the live
adapter's scope filter and decoder produce, over the whole replay
corpus, exactly what the declared version's own frozen contract
produces -- so a change to either fails here until a new version freezes
its own copy.
"""

from __future__ import annotations

import ast
import datetime as dt
import importlib.util
import json
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations.google_adk import _mapping
from engrava_integrations.google_adk._store import _decode_row
from tests.conftest import write_config

if TYPE_CHECKING:
    from google.adk.memory.memory_entry import MemoryEntry

FIXTURES_DIR = Path(__file__).parent / "fixtures"
PYPROJECT_PATH = Path(__file__).parents[2] / "pyproject.toml"


class _MemoryPredicateModule(Protocol):
    def matches_scope(self, metadata: dict[str, Any], *, app_name: str, user_id: str) -> bool: ...
    def decode_row(
        self, thought_id: str, content: str, metadata: dict[str, Any]
    ) -> dict[str, Any] | None: ...


def _discover_versions() -> list[str]:
    return sorted(
        p.name
        for p in FIXTURES_DIR.iterdir()
        if p.is_dir() and (p / "memory_records.json").exists()
    )


def _declared_version() -> str:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def _load_memory_fixture(version: str) -> tuple[list[ThoughtRecord], dict[str, list[str]]]:
    raw = json.loads((FIXTURES_DIR / version / "memory_records.json").read_text(encoding="utf-8"))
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
    return records, raw["expected_matches"]


def _load_memory_predicate_module(version: str) -> _MemoryPredicateModule:
    module_path = FIXTURES_DIR / version / "memory_predicate.py"
    spec = importlib.util.spec_from_file_location(
        f"_memory_replay_predicate_{version}", module_path
    )
    if spec is None or spec.loader is None:  # pragma: no cover -- defensive, not expected
        msg = f"cannot load memory predicate module for version {version!r}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return cast("_MemoryPredicateModule", module)


def test_declared_version_has_a_memory_fixture_set() -> None:
    """Expected: Declared version has a memory fixture set.

    Source: this file's own documented contract.

    A release cannot ship this adapter without its own memory replay fixtures.
    """
    assert _declared_version() in _discover_versions()


def test_every_frozen_memory_predicate_is_self_contained() -> None:
    """Expected: Every frozen memory predicate is self contained.

    Source: this file's own documented contract.

    A version's memory predicate module must not import ``engrava_integrations``.

    An AST walk, not a substring search, so a docstring that merely
    mentions the package is not mistaken for an import of it.
    """
    for version in _discover_versions():
        path = FIXTURES_DIR / version / "memory_predicate.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                names = {(node.module or "").split(".")[0]}
            else:
                continue
            assert "engrava_integrations" not in names, (version, ast.dump(node))


@pytest.mark.integration
async def test_bidirectional_memory_replay(tmp_path: Path) -> None:
    """Expected: Bidirectional memory replay.

    Source: this file's own documented contract.
    """
    versions = _discover_versions()
    fixtures = {version: _load_memory_fixture(version) for version in versions}
    predicate_modules = {version: _load_memory_predicate_module(version) for version in versions}
    config_path = write_config(tmp_path)

    for writer_version, (records, expected_matches) in fixtures.items():
        core = await SqliteEngravaCore.from_config(config_path)
        try:
            await core.bulk_store(records, deduplicate=False)
            result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT,
                    raw_sql="SELECT thought_id, content, metadata_json FROM thought",
                )
            )
            rows = [
                (str(row["thought_id"]), str(row["content"]), json.loads(str(row["metadata_json"])))
                for row in result.rows
            ]

            writer_module = predicate_modules[writer_version]
            for reader_version, predicate_module in predicate_modules.items():
                for scope_key, expected_ids in expected_matches.items():
                    app_name, user_id = scope_key.split("|")
                    matched_ids: list[str] = []
                    for thought_id, content, metadata in rows:
                        if not predicate_module.matches_scope(
                            metadata, app_name=app_name, user_id=user_id
                        ):
                            continue
                        decoded = predicate_module.decode_row(thought_id, content, metadata)
                        if decoded is None:
                            continue
                        matched_ids.append(thought_id)
                        # The reader's complete decoded memory must match exactly
                        # what the *writing* version's own contract decoded for
                        # this same row -- an ID-only comparison would let a
                        # reader that decodes to the right id set but wrong
                        # field content (swapped author/role, a stale
                        # timestamp, ...) pass undetected.
                        expected_decoded = writer_module.decode_row(thought_id, content, metadata)
                        assert decoded == expected_decoded, (
                            f"reader {reader_version} over writer {writer_version}'s fixtures, "
                            f"thought_id {thought_id!r}: decoded {decoded}, "
                            f"expected {expected_decoded}"
                        )
                    assert sorted(matched_ids) == sorted(expected_ids), (
                        f"reader {reader_version} over writer {writer_version}'s fixtures, "
                        f"scope {scope_key!r}: expected {sorted(expected_ids)}, got "
                        f"{sorted(matched_ids)}"
                    )
        finally:
            await core.close()
        (tmp_path / "engrava.db").unlink(missing_ok=True)


def _live_decoded_fields(memory: MemoryEntry) -> dict[str, Any]:
    """Flatten a live-decoded ``MemoryEntry`` into the same shape the frozen reader uses.

    Nothing is projected away: ``parts`` keeps every returned part in
    full, and an event's ``custom_metadata`` is kept whole, so an extra
    part or an extra key fails the comparison instead of vanishing here.
    """
    parts = [part.model_dump(exclude_none=True) for part in memory.content.parts or []]
    custom_metadata = memory.custom_metadata
    if "session_id" in custom_metadata:
        return {
            "kind": _mapping.EVENT_KIND,
            "id": memory.id,
            "parts": parts,
            "role": memory.content.role,
            "author": memory.author,
            "timestamp": memory.timestamp,
            "custom_metadata": custom_metadata,
        }
    return {
        "kind": _mapping.ENTRY_KIND,
        "id": memory.id,
        "parts": parts,
        "role": memory.content.role,
        "author": memory.author,
        "timestamp": memory.timestamp,
        "entry_key": memory.id,
        "custom_metadata": custom_metadata,
    }


def _expected_event_timestamp(raw_timestamp: object) -> str | None:
    """The live decoder's own formatting of a frozen fixture's raw numeric timestamp.

    Computed the same way production does -- ``datetime.fromtimestamp``,
    naive local time -- rather than frozen to one literal string, so the
    comparison holds under any ``TZ`` the test happens to run in.
    """
    if not isinstance(raw_timestamp, int | float) or isinstance(raw_timestamp, bool):
        return None
    try:
        return dt.datetime.fromtimestamp(raw_timestamp).isoformat()  # noqa: DTZ006
    except (OverflowError, OSError, ValueError):
        return None


def _expected_entry_custom_metadata(custom_metadata_json: object) -> dict[str, Any]:
    """The decoded dict a frozen fixture's raw ``custom_metadata_json`` string represents.

    ``None``/absent and ``"{}"`` both decode to the empty dict -- the
    same fold the live codec applies, so this stays comparable to
    ``MemoryEntry.custom_metadata``, which is never ``None``.
    """
    if not isinstance(custom_metadata_json, str):
        return {}
    decoded = json.loads(custom_metadata_json)
    return cast("dict[str, Any]", decoded)


@pytest.mark.integration
@pytest.mark.parametrize("version", _discover_versions())
async def test_live_filter_and_decoder_match_the_declared_versions_frozen_contract(
    tmp_path: Path,
    version: str,
) -> None:
    """Expected: Live filter and decoder match every discovered versions frozen contract.

    Source: this file's own documented contract.

    The live ``scope_filter``/decoder reproduce exactly what every
    discovered version's own frozen contract gives, not only the
    declared version's -- the live code must keep agreeing with every
    released version's fixtures for as long as the mapping has not
    changed since that version shipped.

    A live reader mutated to drop a text part or change a scope path
    must fail this test -- and so must one that returns an extra part of
    any kind, or an extra key in an event's own custom metadata: each
    returned entry is compared in full, with nothing projected away.
    """
    records, expected_matches = _load_memory_fixture(version)
    frozen = _load_memory_predicate_module(version)
    config_path = write_config(tmp_path)
    core = await SqliteEngravaCore.from_config(config_path)
    try:
        await core.bulk_store(records, deduplicate=False)
        result = await core.execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT thought_id, content, metadata_json FROM thought",
            )
        )
        rows = {
            str(row["thought_id"]): (
                str(row["content"]),
                json.loads(str(row["metadata_json"])),
            )
            for row in result.rows
        }

        for scope_key in expected_matches:
            app_name, user_id = scope_key.split("|")
            live_filter = _mapping.scope_filter(app_name=app_name, user_id=user_id)
            where_sql, params = live_filter.compile(column="metadata_json")
            live_result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT,
                    raw_sql=f"SELECT thought_id FROM thought WHERE {where_sql}",  # noqa: S608
                    select_params=tuple(params),
                )
            )
            live_ids = {str(row["thought_id"]) for row in live_result.rows}
            frozen_ids = {
                thought_id
                for thought_id, (content, metadata) in rows.items()
                if frozen.matches_scope(metadata, app_name=app_name, user_id=user_id)
            }
            assert live_ids == frozen_ids, (scope_key, live_ids, frozen_ids)

        for thought_id, (content, metadata) in rows.items():
            frozen_decoded = frozen.decode_row(thought_id, content, metadata)
            live_memory = _decode_row(
                {
                    "thought_id": thought_id,
                    "content": content,
                    "metadata_json": json.dumps(metadata),
                },
                thought_id,
            )
            if frozen_decoded is None:
                assert live_memory is None, thought_id
                continue
            assert live_memory is not None, thought_id
            live_fields = _live_decoded_fields(live_memory)
            assert live_fields["kind"] == frozen_decoded["kind"], thought_id
            assert live_fields["parts"] == [
                {"text": text} for text in frozen_decoded["text_parts"]
            ], thought_id
            assert live_fields["role"] == frozen_decoded["role"], thought_id
            assert live_fields["author"] == frozen_decoded["author"], thought_id
            if frozen_decoded["kind"] == _mapping.EVENT_KIND:
                assert live_fields["id"] == thought_id, thought_id
                assert live_fields["custom_metadata"] == {
                    "session_id": frozen_decoded["session_id"],
                    "event_id": frozen_decoded["event_id"],
                }, thought_id
                expected_timestamp = _expected_event_timestamp(frozen_decoded["timestamp"])
                assert live_fields["timestamp"] == expected_timestamp, thought_id
            else:
                assert live_fields["entry_key"] == frozen_decoded["entry_key"], thought_id
                assert live_fields["id"] == frozen_decoded["entry_key"], thought_id
                assert live_fields["timestamp"] == frozen_decoded["timestamp"], thought_id
                expected_custom_metadata = _expected_entry_custom_metadata(
                    frozen_decoded["custom_metadata_json"]
                )
                assert live_fields["custom_metadata"] == expected_custom_metadata, thought_id
    finally:
        await core.close()
