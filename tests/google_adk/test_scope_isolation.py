"""Scope isolation: two apps x two users x two sessions sharing query words, plus a bystander kind.

Expected: each search returns exactly its own expected records; removing
any one scope predicate (``kind`` included) is a red -- shown directly
against the live ``scope_filter`` with one predicate dropped.
Source: the adapter's documented scope contract.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import pytest
from engrava import (
    LifecycleStatus,
    Priority,
    ThoughtRecord,
    ThoughtType,
)
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations.google_adk import _mapping as mapping
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_SHARED_WORD = "zephyr"


async def _write_bystander_of_another_kind(service: EngravaMemoryService) -> None:
    """A record carrying the same app/user/word, but a different ``kind`` -- must never match."""
    core = service._core
    assert core is not None
    namespace = {
        "mapping": 1,
        "kind": "not_a_memory_kind",
        "app_name": "app-a",
        "user_id": "user-a",
        "thought_id": "bystander-1",
    }
    record = ThoughtRecord(
        thought_id="bystander-1",
        thought_type=ThoughtType.NOTE,
        essence="bystander",
        content=f"bystander contains {_SHARED_WORD}",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="scope-isolation-bystander",
        pinned=True,
        metadata={"engrava_integrations": namespace},  # type: ignore[dict-item]
    )
    await core.bulk_store([record], deduplicate=False)


async def test_each_scope_returns_exactly_its_own_records(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: each (app_name, user_id) pair's search returns exactly its own records.

    Record by record: every returned entry must equal one expected record
    in full -- id, complete content, author, timestamp and custom metadata
    -- and the two sides are compared as multisets, so a missing, an
    extra, a repeated, a merged or a split record each fails.

    Source: this file's own documented contract. The full two-app x
    two-user x two-session population: every (app, user) pair gets two
    sessions sharing the same query word, on purpose -- search is scoped
    by (app_name, user_id) only, session_id partitions identity, not
    search -- so that pair's expected set is the union of both its
    sessions.
    """
    scopes = [
        (app_name, user_id, session_id)
        for app_name in ("app-a", "app-b")
        for user_id in ("user-a", "user-b")
        for session_id in ("session-1", "session-2")
    ]
    for index, (app_name, user_id, session_id) in enumerate(scopes):
        event = make_event(f"{_SHARED_WORD} text {index}", event_id=f"ev-{index}")
        await opened_memory_service.add_events_to_memory(
            app_name=app_name, user_id=user_id, events=[event], session_id=session_id
        )
    await _write_bystander_of_another_kind(opened_memory_service)

    # Each written event's own expected entry, built independently of the
    # decoder: make_event's own author, role and timestamp, the event's
    # session and id as its custom metadata, and its documented identity.
    # The timestamp uses the adapter's documented formatting -- naive local
    # time, as ADK's own services format it -- hence no tz argument.
    expected_iso = dt.datetime.fromtimestamp(1_700_000_000.0).isoformat()  # noqa: DTZ006
    expected_by_pair: dict[tuple[str, str], list[MemoryEntry]] = {}
    for index, (app_name, user_id, session_id) in enumerate(scopes):
        event_id = f"ev-{index}"
        expected_by_pair.setdefault((app_name, user_id), []).append(
            MemoryEntry(
                id=mapping.event_thought_id(
                    app_name=app_name, user_id=user_id, session_id=session_id, event_id=event_id
                ),
                content=types.Content(
                    role="user", parts=[types.Part(text=f"{_SHARED_WORD} text {index}")]
                ),
                author="user",
                timestamp=expected_iso,
                custom_metadata={"session_id": session_id, "event_id": event_id},
            )
        )

    for (app_name, user_id), expected_entries in expected_by_pair.items():
        response = await opened_memory_service.search_memory(
            app_name=app_name, user_id=user_id, query=_SHARED_WORD
        )
        # Whole entries, sorted by id and compared as lists: a multiset
        # comparison that keeps record boundaries, unlike a flattened
        # list of every returned text part.
        actual = sorted(response.memories, key=lambda memory: str(memory.id))
        expected = sorted(expected_entries, key=lambda memory: str(memory.id))
        assert [memory.model_dump() for memory in actual] == [
            memory.model_dump() for memory in expected
        ], (app_name, user_id)


class TestEachPredicateIsRequired:
    """Each scope predicate (kind, app_name, user_id) is required: dropping one over-matches."""

    @staticmethod
    async def _seed(service: EngravaMemoryService) -> None:
        await service.add_events_to_memory(
            app_name="app-a",
            user_id="user-a",
            events=[make_event(f"{_SHARED_WORD} mine", event_id="mine")],
            session_id="s1",
        )
        await service.add_events_to_memory(
            app_name="app-a",
            user_id="user-other",
            events=[make_event(f"{_SHARED_WORD} other-user", event_id="other-user")],
            session_id="s1",
        )
        await service.add_events_to_memory(
            app_name="app-other",
            user_id="user-a",
            events=[make_event(f"{_SHARED_WORD} other-app", event_id="other-app")],
            session_id="s1",
        )
        await TestEachPredicateIsRequired._write_entry_of_the_other_kind(service)

    @staticmethod
    async def _write_entry_of_the_other_kind(service: EngravaMemoryService) -> None:
        from google.adk.memory.memory_entry import MemoryEntry
        from google.genai import types

        entry = MemoryEntry(
            content=types.Content(
                role="user", parts=[types.Part(text=f"{_SHARED_WORD} entry-kind")]
            ),
            id="entry-kind",
        )
        await service.add_memory(app_name="app-a", user_id="user-a", memories=[entry])

    async def test_dropping_the_app_name_predicate_over_matches(
        self, opened_memory_service: EngravaMemoryService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expected: Dropping the app name predicate over matches.

        Source: the class's own documented contract.
        """
        await self._seed(opened_memory_service)

        def _without_app_name(*, app_name: str, user_id: str) -> object:
            from engrava import FieldOp, FieldPredicate, MetadataFilter

            del app_name
            return MetadataFilter(
                [
                    FieldPredicate(
                        "$.engrava_integrations.kind",
                        FieldOp.IN,
                        (mapping.EVENT_KIND, mapping.ENTRY_KIND),
                    ),
                    FieldPredicate("$.engrava_integrations.user_id", FieldOp.EQ, user_id),
                ]
            )

        monkeypatch.setattr(mapping, "scope_filter", _without_app_name)
        response = await opened_memory_service.search_memory(
            app_name="app-a", user_id="user-a", query=_SHARED_WORD
        )
        texts = {part.text for memory in response.memories for part in memory.content.parts or []}
        # The broken filter also returns the other app's record for this user.
        assert f"{_SHARED_WORD} other-app" in texts

    async def test_dropping_the_user_id_predicate_over_matches(
        self, opened_memory_service: EngravaMemoryService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expected: Dropping the user id predicate over matches.

        Source: the class's own documented contract.
        """
        await self._seed(opened_memory_service)

        def _without_user_id(*, app_name: str, user_id: str) -> object:
            from engrava import FieldOp, FieldPredicate, MetadataFilter

            del user_id
            return MetadataFilter(
                [
                    FieldPredicate(
                        "$.engrava_integrations.kind",
                        FieldOp.IN,
                        (mapping.EVENT_KIND, mapping.ENTRY_KIND),
                    ),
                    FieldPredicate("$.engrava_integrations.app_name", FieldOp.EQ, app_name),
                ]
            )

        monkeypatch.setattr(mapping, "scope_filter", _without_user_id)
        response = await opened_memory_service.search_memory(
            app_name="app-a", user_id="user-a", query=_SHARED_WORD
        )
        texts = {part.text for memory in response.memories for part in memory.content.parts or []}
        assert f"{_SHARED_WORD} other-user" in texts

    async def test_dropping_the_kind_predicate_over_matches(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Dropping the kind predicate over matches.

        Source: the class's own documented contract.

        Checked at the ``recall`` level: the real decoder would drop an unknown kind anyway.

        A broken filter missing the ``kind`` predicate would admit the
        bystander row into the *candidate set* ``recall`` itself returns --
        the live decoder's separate, correct rejection of an unrecognised
        kind is not what this predicate's absence is being blamed for.
        """
        from engrava import FieldOp, FieldPredicate, MetadataFilter

        await self._seed(opened_memory_service)
        await _write_bystander_of_another_kind(opened_memory_service)
        core = opened_memory_service._core
        assert core is not None

        broken_filter = MetadataFilter(
            [
                FieldPredicate("$.engrava_integrations.app_name", FieldOp.EQ, "app-a"),
                FieldPredicate("$.engrava_integrations.user_id", FieldOp.EQ, "user-a"),
            ]
        )
        result = await core.recall(_SHARED_WORD, top_k=50, filters=broken_filter)
        matched_ids = {thought_id for thought_id, _score in result.results}
        assert "bystander-1" in matched_ids

        correct_filter = mapping.scope_filter(app_name="app-a", user_id="user-a")
        correct_result = await core.recall(_SHARED_WORD, top_k=50, filters=correct_filter)
        correct_ids = {thought_id for thought_id, _score in correct_result.results}
        assert "bystander-1" not in correct_ids
