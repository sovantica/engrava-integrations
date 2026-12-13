"""``add_events_to_memory`` / ``add_session_to_memory``: projection, upsert and idempotence.

Covers eligibility and skip-silently, duplicate-id collapse, insert vs
update vs untouched, concurrent writes of the same event, and a session
delegating with its own scope.
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import MindQLCommand, MindQLQuery
from google.adk.sessions.session import Session

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.google_adk import _mapping as mapping
from tests.google_adk.conftest import make_event, spy_core

if TYPE_CHECKING:
    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration


async def _search_texts(
    service: EngravaMemoryService, *, app_name: str, user_id: str, query: str
) -> list[str]:
    response = await service.search_memory(app_name=app_name, user_id=user_id, query=query)
    texts: list[str] = []
    for memory in response.memories:
        texts.extend(part.text for part in memory.content.parts or [] if part.text)
    return texts


async def _all_metadata(service: EngravaMemoryService) -> list[dict[str, object]]:
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT metadata_json FROM thought")
    )
    return [cast("dict[str, object]", json.loads(str(row["metadata_json"]))) for row in result.rows]


class TestLongTextReconstructionThroughTheAdapter:
    """A multi-part, over-64-KiB event round-trips through the real adapter, not only the helper.

    Expected: the exact original text parts come back from
    ``search_memory``, and the stored thought's own ``essence`` -- an
    independently computed expectation, not a call to the same
    ``derive_essence`` helper under test -- matches exactly.
    Source: the adapter's documented reconstruction contract
    (:func:`split_content`/:func:`join_text_parts`) and essence contract,
    both exercised end to end through ``add_events_to_memory`` and
    ``search_memory``, not only the pure mapping-helper round trip
    ``test_mapping.py``'s own ``TestContentCodec`` already covers.
    """

    async def test_a_long_multi_part_event_reconstructs_exactly_and_the_essence_is_independent(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A long multi part event reconstructs exactly and the essence is independent.

        "Exactly" means the complete returned ``Content``: its role and its
        full parts list, each a plain text part equal to the original.

        Source: the adapter's documented reconstruction contract
        (:func:`split_content`/:func:`join_text_parts`) and essence contract, both exercised end
        to end through ``add_events_to_memory`` and ``search_memory``, not only the pure
        mapping-helper round trip ``test_mapping.py``'s own ``TestContentCodec`` already covers.
        """
        import re

        from google.genai import types

        big_middle = "y" * (70 * 1024)
        parts = ["longtextmarker before", big_middle, "longtextmarker after"]
        event = make_event(
            parts[0],
            event_id="long-text-1",
            extra_parts=[types.Part(text=part) for part in parts[1:]],
        )

        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="longtextmarker"
        )
        # The complete returned Content -- role and every part, not only
        # the text a projection would keep -- so an extra, missing or
        # altered part of any kind shows up.
        assert [memory.content for memory in response.memories] == [
            types.Content(role="user", parts=[types.Part(text=part) for part in parts])
        ]

        thought_id = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="s1", event_id="long-text-1"
        )
        core = opened_memory_service._core
        assert core is not None
        stored = await core.get_thought(thought_id)
        assert stored is not None

        # Independent of `derive_essence`: collapse whitespace over the
        # joined text by hand, then truncate to 200 characters.
        joined = "\n".join(parts)
        expected_essence = re.sub(r"\s+", " ", joined).strip()[:200]
        assert stored.essence == expected_essence


class TestFreshInsertsArePinned:
    """Expected: a record this adapter writes itself, through its own path, is pinned.

    Source: the adapter's documented contract -- every record it
    creates is pinned, so a store-wide retention policy never reaps one
    out from under it. The existing direct-write pinned test builds its
    own already-pinned ``ThoughtRecord`` by hand and never calls this
    adapter's own insert path at all, so it cannot tell a dropped
    ``pinned=True`` apart from one that was always there.
    """

    async def test_a_fresh_insert_through_add_events_to_memory_is_pinned(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A fresh insert through add events to memory is pinned.

        Source: the adapter's documented contract -- every record it creates is pinned, so a
        store-wide retention policy never reaps one out from under it. The existing direct-write
        pinned test builds its own already-pinned ``ThoughtRecord`` by hand and never calls this
        adapter's own insert path at all, so it cannot tell a dropped ``pinned=True`` apart from
        one that was always there.
        """
        event = make_event("pinned insert probe", event_id="pinned-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        result = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        thought_id = str(result.rows[0]["thought_id"])
        stored = await core.get_thought(thought_id)
        assert stored is not None
        assert stored.pinned is True


class TestEligibility:
    """Expected: an event with no eligible text is skipped silently, never raising.

    Source: the adapter's documented eligibility rule (matching ADK's own
    ``SqliteMemoryService``).
    """

    async def test_a_whitespace_only_event_is_skipped(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A whitespace only event is skipped.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``).
        """
        event = make_event("   ")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert await _all_metadata(opened_memory_service) == []

    async def test_a_thought_only_event_is_skipped(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A thought only event is skipped.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``).
        """
        event = make_event("secret reasoning", thought=True)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert await _all_metadata(opened_memory_service) == []

    async def test_an_event_with_no_content_at_all_is_skipped(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An event with no content at all is skipped.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``).
        """
        event = make_event(None)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert await _all_metadata(opened_memory_service) == []

    async def test_a_mix_of_eligible_and_ineligible_events_keeps_only_the_eligible_ones(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A mix of eligible and ineligible events keeps only the eligible ones.

        The store's complete record set, read from its own table rather
        than through a search, is exactly the one eligible event -- which
        is also the positive control that the read sees what was stored --
        so a stored whitespace-only record would show up as an extra row.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``).
        """
        events = [make_event("   ", event_id="e1"), make_event("real text", event_id="e2")]
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=events, session_id="s1"
        )
        stored = [
            cast("dict[str, object]", metadata[NAMESPACE_KEY])
            for metadata in await _all_metadata(opened_memory_service)
        ]
        assert [
            (
                namespace["app_name"],
                namespace["user_id"],
                namespace["session_id"],
                namespace["event_id"],
            )
            for namespace in stored
        ] == [("app1", "user1", "s1", "e2")]
        texts = await _search_texts(
            opened_memory_service, app_name="app1", user_id="user1", query="real"
        )
        assert texts == ["real text"]

    async def test_an_inline_data_only_event_is_skipped(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a part carrying raw inline bytes, with no text, is projected away too.

        Source: the adapter's documented projection rule -- eligibility
        looks at each part's own ``text``, never its ``inline_data``.
        """
        from google.genai import types

        event = make_event(
            None,
            extra_parts=[
                types.Part(inline_data=types.Blob(data=b"raw bytes", mime_type="text/plain"))
            ],
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert await _all_metadata(opened_memory_service) == []

    async def test_a_file_data_only_event_is_skipped(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A file data only event is skipped.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``).

        Expected: a part carrying a file reference, with no text, is projected away too.
        """
        from google.genai import types

        event = make_event(
            None,
            extra_parts=[
                types.Part(
                    file_data=types.FileData(
                        file_uri="gs://bucket/file.txt", mime_type="text/plain"
                    )
                )
            ],
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert await _all_metadata(opened_memory_service) == []

    async def test_inline_data_and_file_data_parts_are_dropped_beside_eligible_text(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: an event mixing real text with inline/file-data parts keeps only the text.

        The returned entry's complete ``Content`` is exactly one plain text
        part, with the event's own role -- no inline-data or file-data part
        survives beside it.

        Source: the same projection rule, exercised with a real text
        part present too, so this is a positive "kept" assertion, not
        only an eligibility (all-dropped) one.
        """
        from google.genai import types

        event = make_event(
            "inlinefilemarker visible text",
            extra_parts=[
                types.Part(inline_data=types.Blob(data=b"raw bytes", mime_type="text/plain")),
                types.Part(
                    file_data=types.FileData(
                        file_uri="gs://bucket/file.txt", mime_type="text/plain"
                    )
                ),
            ],
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="inlinefilemarker"
        )
        # The complete returned Content, not a text-only projection of it:
        # a kept inline-data or file-data part would otherwise vanish
        # before the comparison ever saw it.
        assert [memory.content for memory in response.memories] == [
            types.Content(role="user", parts=[types.Part(text="inlinefilemarker visible text")])
        ]


class TestDuplicateIdCollapse:
    """Expected: duplicate ids in one call collapse to the last eligible occurrence.

    Source: the adapter's documented batch-collapse rule.
    """

    async def test_two_events_with_the_same_explicit_id_keep_only_the_last(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Two events with the same explicit id keep only the last.

        Source: the adapter's documented batch-collapse rule.
        """
        events = [
            make_event("first version", event_id="dup"),
            make_event("second version", event_id="dup"),
        ]
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=events, session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        texts = await _search_texts(
            opened_memory_service, app_name="app1", user_id="user1", query="version"
        )
        assert texts == ["second version"]


class TestUpsertAndIdempotence:
    """Expected: N re-adds of an unchanged session store exactly one record and write nothing again.

    A same-id change of only the author, only the timestamp, only the
    role, or only the part boundaries (the same joined text) each
    replaces the record.
    Source: the adapter's documented upsert contract.
    """

    async def test_adding_the_same_session_three_times_leaves_one_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Adding the same session three times leaves one record.

        Source: the adapter's documented upsert contract.
        """
        event = make_event("stable content", event_id="stable-1")
        for _ in range(3):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert len(await _all_metadata(opened_memory_service)) == 1

    async def test_an_unchanged_re_add_issues_no_write(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An unchanged re add issues no write.

        Source: the adapter's documented upsert contract.
        """
        event = make_event("stable content", event_id="stable-2")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        calls = spy_core(core)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert calls["bulk_store"] == []
        assert calls["update_thought"] == []

    async def test_a_change_of_only_the_author_replaces_the_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A change of only the author replaces the record.

        Source: the adapter's documented upsert contract.
        """
        first = make_event("same text", event_id="only-author", author="alice")
        second = make_event("same text", event_id="only-author", author="bob")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[first], session_id="s1"
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[second], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        assert rows[0][NAMESPACE_KEY]["author"] == "bob"  # type: ignore[index]

    async def test_a_change_of_only_the_timestamp_replaces_the_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A change of only the timestamp replaces the record.

        Source: the adapter's documented upsert contract.
        """
        first = make_event("same text", event_id="only-ts", timestamp=1_700_000_000.0)
        second = make_event("same text", event_id="only-ts", timestamp=1_800_000_000.0)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[first], session_id="s1"
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[second], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        assert rows[0][NAMESPACE_KEY]["timestamp"] == 1_800_000_000.0  # type: ignore[index]

    async def test_a_change_of_only_the_role_replaces_the_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A change of only the role replaces the record.

        Source: the adapter's documented upsert contract.
        """
        first = make_event("same text", event_id="only-role", role="user")
        second = make_event("same text", event_id="only-role", role="model")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[first], session_id="s1"
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[second], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        assert rows[0][NAMESPACE_KEY]["role"] == "model"  # type: ignore[index]

    async def test_a_change_of_only_the_part_boundaries_with_the_same_joined_text_replaces(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A change of only the part boundaries with the same joined text replaces.

        Source: the adapter's documented upsert contract.

        Two parts vs one part whose own text contains the same literal newline.
        """
        from google.genai import types

        event_id = "only-boundaries"
        first = make_event(None, event_id=event_id)
        first.content = types.Content(
            role="user", parts=[types.Part(text="ab"), types.Part(text="cd")]
        )
        second = make_event(None, event_id=event_id)
        second.content = types.Content(role="user", parts=[types.Part(text="ab\ncd")])

        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[first], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert rows[0][NAMESPACE_KEY]["text_part_lengths"] == "[2,2]"  # type: ignore[index]

        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[second], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        assert rows[0][NAMESPACE_KEY]["text_part_lengths"] == "[5]"  # type: ignore[index]

    async def test_an_extra_stored_custom_metadata_json_key_on_an_event_does_not_update(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: an event's own equality never considers a stray custom_metadata_json key.

        Source: the adapter's documented upsert contract: an event's
        upsert equality compares only text_part_lengths, role, author and
        timestamp, never custom_metadata_json -- that key decides equality
        for an entry only. A stored event record carrying one anyway
        (never written by this adapter's own event path, but admissible
        through the public core writer) must not be mistaken for a
        change on re-add.
        """
        event = make_event("event custom metadata probe", event_id="event-custom-md-probe")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="s1", event_id="event-custom-md-probe"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        mutated_metadata = cast("dict[str, Any]", dict(stored.metadata))
        namespace = dict(cast("dict[str, object]", mutated_metadata[NAMESPACE_KEY]))
        namespace["custom_metadata_json"] = '{"stray":"value"}'
        mutated_metadata[NAMESPACE_KEY] = namespace
        await core.update_thought(thought_id, metadata=mutated_metadata)

        calls = spy_core(core)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert calls["update_thought"] == []
        assert calls["bulk_store"] == []

    async def test_a_stored_event_whose_own_kind_was_changed_to_entry_does_not_update(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: comparing against a stored record uses the INCOMING candidate's own kind.

        Source: the adapter's documented upsert contract -- deciding the
        comparable-field list from each side independently let a stored
        record whose own ``kind`` was changed to the other kind be
        compared under a different-length field tuple (an entry's five
        fields, including a ``None`` for the custom metadata it never
        had, against an event's four) than the incoming candidate's own,
        which can never compare equal regardless of whether anything the
        contract actually cares about changed. ``kind`` is not itself an
        equality field: only the incoming candidate's kind may decide
        which field list applies, applied to both sides alike.
        """
        event = make_event("stored kind swap probe", event_id="stored-kind-swap-probe")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="s1", event_id="stored-kind-swap-probe"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        mutated_metadata = cast("dict[str, Any]", dict(stored.metadata))
        namespace = dict(cast("dict[str, object]", mutated_metadata[NAMESPACE_KEY]))
        namespace["kind"] = mapping.ENTRY_KIND
        mutated_metadata[NAMESPACE_KEY] = namespace
        await core.update_thought(thought_id, metadata=mutated_metadata)

        calls = spy_core(core)
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        assert calls["update_thought"] == []
        assert calls["bulk_store"] == []

    async def test_a_repeated_id_less_event_is_idempotent_at_its_own_fixed_fallback_id(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: repeating the same id-less event three times leaves one record, at a fixed id.

        Source: the adapter's documented upsert contract and its own
        fallback-id formula, checked directly against this adapter's own
        store -- not against ``SqliteMemoryService``, which only exists
        from google-adk 2.11.0 onward and so cannot run at this package's
        own declared floor. This test is not gated: it must hold at
        every supported google-adk version, including the floor.
        """
        event = make_event(
            "idless repeat at the floor",
            force_empty_id=True,
            author="erin",
            timestamp=1_770_000_000.0,
        )
        for _ in range(3):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        expected_event_id = mapping.fallback_event_id(
            author="erin",
            timestamp=1_770_000_000.0,
            role="user",
            text_parts=["idless repeat at the floor"],
        )
        expected_thought_id = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="s1", event_id=expected_event_id
        )
        namespace = cast("dict[str, object]", rows[0][NAMESPACE_KEY])
        assert namespace["thought_id"] == expected_thought_id
        assert namespace["event_id"] == expected_event_id

    async def test_concurrent_adds_of_one_event_produce_one_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Concurrent adds of one event produce one record.

        Source: the adapter's documented upsert contract.
        """
        event = make_event("concurrent content", event_id="concurrent-1")
        await asyncio.gather(
            opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            ),
            opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            ),
        )
        assert len(await _all_metadata(opened_memory_service)) == 1


class TestSessionIdentityDistinctness:
    """Expected: no-session and the literal "no session" placeholder session id stay distinct.

    Source: the adapter's documented identity scheme.
    """

    async def test_no_session_and_an_explicit_unknown_placeholder_are_different_records(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: No session and an explicit unknown placeholder are different records.

        Source: the adapter's documented identity scheme.
        """
        no_session_event = make_event("no session text", event_id="shared")
        placeholder_event = make_event("placeholder text", event_id="shared")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[no_session_event], session_id=None
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1",
            user_id="user1",
            events=[placeholder_event],
            session_id="__unknown_session_id__",
        )
        assert len(await _all_metadata(opened_memory_service)) == 2

    async def test_none_and_empty_string_session_id_are_the_same_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: None and empty string session id are the same record.

        Source: the adapter's documented identity scheme.
        """
        event = make_event("text", event_id="same-session")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id=None
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id=""
        )
        assert len(await _all_metadata(opened_memory_service)) == 1


class TestDecodeAdmitsAbsentOptionalFields:
    """Expected: a record with no role, or no real author, still decodes -- never skipped.

    Source: the decoder's own documented contract: an absent optional
    field (role or author) means "not given", not malformed -- only a
    *present* field of the wrong type is undecodable.
    """

    async def test_an_event_with_no_role_is_still_found(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An event with no role is still found.

        Source: the decoder's own documented contract: an absent optional field (role or author)
        means "not given", not malformed -- only a *present* field of the wrong type is
        undecodable.
        """
        event = make_event("roleless event text", role=None, event_id="roleless-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="roleless"
        )
        assert len(response.memories) == 1
        assert response.memories[0].content.role is None

    async def test_an_event_with_an_empty_string_author_is_still_found(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An event with an empty string author is still found.

        Source: the decoder's own documented contract: an absent optional field (role or author)
        means "not given", not malformed -- only a *present* field of the wrong type is
        undecodable.
        """
        event = make_event("authorless event text", author="", event_id="authorless-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="authorless"
        )
        assert len(response.memories) == 1
        assert response.memories[0].author is None


class TestFallbackIdAuthorNormalization:
    """Expected: an empty-string author feeds the fallback id exactly as given, not as ``None``.

    Source: the adapter's documented identity scheme hashes the formula's
    own inputs literally -- ADK declares ``author: str = ''``, so an
    empty string is a real, distinct input value. An id-less event with
    an empty-string author must therefore derive a *different* fallback
    id than one with ``author=None`` would; collapsing the two before
    hashing would deviate from the normative formula. The metadata
    omission rule for an empty author (never stored, decoded back as
    ``None``) is unrelated and unchanged.
    """

    async def test_an_empty_string_author_fallback_id_matches_the_literal_formula(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty string author fallback id matches the literal formula.

        Source: the adapter's documented identity scheme hashes the formula's own inputs
        literally -- ADK declares ``author: str = ''``, so an empty string is a real, distinct
        input value. An id-less event with an empty-string author must therefore derive a
        *different* fallback id than one with ``author=None`` would; collapsing the two before
        hashing would deviate from the normative formula. The metadata omission rule for an
        empty author (never stored, decoded back as ``None``) is unrelated and unchanged.
        """
        event = make_event(
            "fallback author probe",
            author="",
            force_empty_id=True,
            timestamp=1_760_000_000.0,
        )
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        rows = await _all_metadata(opened_memory_service)
        assert len(rows) == 1
        expected_id = mapping.fallback_event_id(
            author="",
            timestamp=1_760_000_000.0,
            role="user",
            text_parts=["fallback author probe"],
        )
        no_author_id = mapping.fallback_event_id(
            author=None,
            timestamp=1_760_000_000.0,
            role="user",
            text_parts=["fallback author probe"],
        )
        assert expected_id != no_author_id
        assert rows[0][NAMESPACE_KEY]["event_id"] == expected_id  # type: ignore[index]


class TestAddSessionToMemory:
    """Expected: ``add_session_to_memory`` delegates with the session's own scope.

    Source: the base class's documented contract (identical to
    ``SqliteMemoryService``'s own delegation).
    """

    async def test_delegates_app_name_user_id_events_and_session_id(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Delegates app name user id events and session id.

        Each of the four is observed directly: the one stored record carries
        the session's app name, user id and session id and the event's own
        id, and the returned entry carries the event's text and that same
        session id.

        Source: the base class's documented contract (identical to ``SqliteMemoryService``'s own
        delegation).
        """
        session = Session(
            id="sess-123",
            app_name="my-app",
            user_id="my-user",
            events=[make_event("from a session", event_id="session-event-1")],
        )
        await opened_memory_service.add_session_to_memory(session)

        # The store's complete record set, read from its own table: one
        # record, stamped with all four delegated values. A search alone
        # cannot see the session id -- search spans every session of the
        # user -- so the stored scope is read directly.
        stored = [
            cast("dict[str, object]", metadata[NAMESPACE_KEY])
            for metadata in await _all_metadata(opened_memory_service)
        ]
        assert [
            (
                namespace["app_name"],
                namespace["user_id"],
                namespace.get("session_id"),
                namespace["event_id"],
            )
            for namespace in stored
        ] == [("my-app", "my-user", "sess-123", "session-event-1")]

        response = await opened_memory_service.search_memory(
            app_name="my-app", user_id="my-user", query="session"
        )
        assert [
            (
                [part.text for part in memory.content.parts or []],
                memory.custom_metadata,
            )
            for memory in response.memories
        ] == [(["from a session"], {"session_id": "sess-123", "event_id": "session-event-1"})]

    async def test_a_session_may_be_added_many_times(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A session may be added many times.

        Source: the base class's documented contract (identical to ``SqliteMemoryService``'s own
        delegation).
        """
        session = Session(
            id="sess-repeat",
            app_name="my-app",
            user_id="my-user",
            events=[make_event("repeat content", event_id="repeat-1")],
        )
        await opened_memory_service.add_session_to_memory(session)
        await opened_memory_service.add_session_to_memory(session)
        assert len(await _all_metadata(opened_memory_service)) == 1
