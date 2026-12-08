"""``add_memory``: round-trip and validation.

Text parts, role, author/timestamp (including empty strings), custom
metadata with nested lists; non-text-only, non-JSON-domain and
over-64 KiB entries raise ``InvalidMemoryEntryError`` and write nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import MindQLCommand, MindQLQuery
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.google_adk import _mapping as mapping
from engrava_integrations.google_adk._errors import InvalidMemoryEntryError
from tests.google_adk.conftest import spy_core, whole_thought_table

if TYPE_CHECKING:
    from engrava import ThoughtRecord

    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration


def _entry(
    text: str = "hello",
    *,
    entry_id: str | None = None,
    author: str | None = "alice",
    timestamp: str | None = "2026-01-01T00:00:00",
    custom_metadata: dict[str, object] | None = None,
) -> MemoryEntry:
    content = types.Content(role="user", parts=[types.Part(text=text)])
    return MemoryEntry(
        content=content,
        id=entry_id,
        author=author,
        timestamp=timestamp,
        custom_metadata=custom_metadata or {},
    )


async def _row_count(service: EngravaMemoryService) -> int:
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
    )
    return len(result.rows)


class TestRoundTrip:
    """Expected: an added entry comes back from search with the fields it was given.

    Source: the adapter's documented ``add_memory``/``search_memory``
    round-trip contract.
    """

    async def test_text_role_author_and_timestamp_round_trip(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Text role author and timestamp round trip.

        The returned entry is compared whole with an independently built
        expected one: its content (the role, and the text as one plain text
        part), author, timestamp, empty custom metadata, and the id the
        documented fallback key gives an entry added without one.

        Source: the adapter's documented ``add_memory``/``search_memory`` round-trip contract.
        """
        entry = _entry("round trip text", author="alice", timestamp="2026-02-02T00:00:00")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="round trip"
        )
        expected = MemoryEntry(
            id=mapping.fallback_entry_key(
                author="alice",
                timestamp="2026-02-02T00:00:00",
                role="user",
                text_parts=["round trip text"],
                custom_metadata_json=None,
            ),
            content=types.Content(role="user", parts=[types.Part(text="round trip text")]),
            author="alice",
            timestamp="2026-02-02T00:00:00",
            custom_metadata={},
        )
        assert [memory.model_dump() for memory in response.memories] == [expected.model_dump()]

    async def test_an_empty_string_author_and_timestamp_round_trip_as_empty_strings(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty string author and timestamp round trip as empty strings.

        Source: the adapter's documented ``add_memory``/``search_memory`` round-trip contract.
        """
        entry = _entry("empty fields text", author="", timestamp="")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="empty fields"
        )
        assert response.memories[0].author == ""
        assert response.memories[0].timestamp == ""

    async def test_none_author_and_timestamp_round_trip_as_none(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: None author and timestamp round trip as none.

        Source: the adapter's documented ``add_memory``/``search_memory`` round-trip contract.
        """
        entry = _entry("none fields text", author=None, timestamp=None)
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="none fields"
        )
        assert response.memories[0].author is None
        assert response.memories[0].timestamp is None

    async def test_custom_metadata_with_nested_lists_round_trips(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Custom metadata with nested lists round trips.

        Source: the adapter's documented ``add_memory``/``search_memory`` round-trip contract.
        """
        custom_metadata: dict[str, object] = {"tags": ["a", "b", "c"], "nested": {"x": [1, 2]}}
        entry = _entry("metadata text", custom_metadata=custom_metadata)
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="metadata text"
        )
        assert response.memories[0].custom_metadata == custom_metadata

    async def test_an_explicit_id_is_returned_as_the_entry_id(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An explicit id is returned as the entry id.

        Source: the adapter's documented ``add_memory``/``search_memory`` round-trip contract.
        """
        entry = _entry("explicit id text", entry_id="my-id")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="explicit id"
        )
        assert response.memories[0].id == "my-id"

    async def test_search_result_fed_back_to_add_memory_updates_the_same_record(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: ``add_memory(search_result)`` is idempotent -- the entry's own key is its id.

        Source: the adapter's documented contract: a returned entry
        carries its own identity key as ``id``, so passing it back
        updates rather than duplicates.
        """
        entry = _entry("idempotent text")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="idempotent"
        )
        returned = response.memories[0]
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[returned]
        )
        assert await _row_count(opened_memory_service) == 1


class TestEmptyBatch:
    async def test_an_empty_memories_list_writes_nothing_and_does_not_raise(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty memories list writes nothing and does not raise.

        Source: this file's own documented contract.
        """
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[])
        assert await _row_count(opened_memory_service) == 0


class TestValidation:
    """Expected: an invalid entry raises ``InvalidMemoryEntryError`` and writes nothing.

    Source: the adapter's documented validation contract.
    """

    async def test_an_entry_with_no_eligible_text_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An entry with no eligible text raises.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("   ")
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_custom_metadata_outside_the_json_domain_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Custom metadata outside the json domain raises.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("valid text", custom_metadata={"bad": (1, 2)})
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_over_64_kib_entry_raises_and_writes_nothing(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An over 64 kib entry raises and writes nothing.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("valid text", custom_metadata={"blob": "x" * (70 * 1024)})
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_a_lone_surrogate_in_text_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A lone surrogate in text raises.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("before\ud800after")
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_empty_app_name_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty app name raises.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("valid text")
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(app_name="", user_id="user1", memories=[entry])
        assert await _row_count(opened_memory_service) == 0

    async def test_an_empty_user_id_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty user id raises.

        Source: the adapter's documented validation contract.
        """
        entry = _entry("valid text")
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(app_name="app1", user_id="", memories=[entry])
        assert await _row_count(opened_memory_service) == 0

    async def test_an_invalid_entry_anywhere_in_the_batch_writes_nothing_of_the_batch(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An invalid entry anywhere in the batch writes nothing of the batch.

        Source: the adapter's documented validation contract.
        """
        good = _entry("a perfectly fine entry", entry_id="good-1")
        bad = _entry("   ", entry_id="bad-1")
        with pytest.raises(InvalidMemoryEntryError):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[good, bad]
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_a_deep_but_valid_custom_metadata_entry_is_accepted_after_an_earlier_valid_one(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: 600 nested dicts, finite and acyclic, write successfully in a real batch.

        Source: the domain check is iterative, so a deep but valid
        structure is judged by the storage codec's own limits, not the
        interpreter's recursion limit -- end to end, through the public
        write path, not only the pure validator.
        """
        deep: dict[str, object] = {}
        cursor = deep
        for _ in range(599):
            cursor["n"] = {}
            cursor = cast("dict[str, object]", cursor["n"])
        cursor["leaf"] = "bottom"
        good = _entry("an earlier valid entry", entry_id="deep-batch-good")
        deep_entry = _entry(
            "a deep metadata entry", entry_id="deep-batch-deep", custom_metadata=deep
        )
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[good, deep_entry]
        )
        assert await _row_count(opened_memory_service) == 2

    async def test_a_cyclic_custom_metadata_entry_after_an_earlier_valid_one_writes_nothing(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a cyclic custom_metadata value raises and leaves the whole batch unwritten.

        Source: the domain check's cycle detection must reach the public
        write path too, and the batch-rollback contract applies to this
        failure the same as any other validation failure.
        """
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        good = _entry("an earlier valid entry", entry_id="cyclic-batch-good")
        bad = _entry("a cyclic metadata entry", entry_id="cyclic-batch-bad", custom_metadata=cyclic)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[good, bad]
            )
        # "$.self.self", not "$.self": the real call validates
        # ``dict(custom_metadata)`` -- a shallow copy, a different
        # container than ``cyclic`` itself -- so the cycle only closes
        # one level deeper than a direct call on ``cyclic`` would show.
        assert str(exc_info.value) == "custom_metadata value at $.self.self contains a cycle"
        assert await _row_count(opened_memory_service) == 0

    async def test_a_five_thousand_digit_integer_entry_after_an_earlier_valid_one_writes_nothing(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a storage-codec failure after an earlier valid entry raises and writes nothing.

        Source: the same batch-rollback contract as the cyclic case
        above, for the *other* codec failure the domain check alone
        cannot catch -- a value that passes domain validation but still
        fails the exact storage codec (an integer beyond Python's
        integer-to-string conversion limit).
        """
        huge_int = 10**5000
        good = _entry("an earlier valid entry", entry_id="codec-batch-good")
        bad = _entry(
            "a codec-failing metadata entry",
            entry_id="codec-batch-bad",
            custom_metadata={"n": huge_int},
        )
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[good, bad]
            )
        assert str(exc_info.value) == (
            "custom_metadata could not be encoded: Exceeds the limit (4300 digits) "
            "for integer string conversion; use sys.set_int_max_str_digits() to "
            "increase the limit"
        )
        assert await _row_count(opened_memory_service) == 0

    async def test_mixed_type_custom_metadata_keys_after_an_earlier_valid_one_writes_nothing(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a batch entry with both str and non-str custom-metadata keys writes nothing.

        Source: the same batch-rollback contract as the cyclic and
        codec-failure cases above -- a dict with a mix of string and
        non-string keys must still be rejected by the non-string key, not
        quietly accepted because *some* of its keys are valid. The
        mixed-type dict is nested one level in: ADK's own ``MemoryEntry``
        types ``custom_metadata`` as ``dict[str, object]``, so pydantic
        itself -- not this adapter -- would reject a non-string key at
        the top level before the call is even made.
        """
        good = _entry("an earlier valid entry", entry_id="mixed-keys-batch-good")
        bad = _entry(
            "a mixed-key metadata entry",
            entry_id="mixed-keys-batch-bad",
            custom_metadata={"fine": "value", "nested": {"ok": "x", 7: "not fine"}},
        )
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[good, bad]
            )
        assert str(exc_info.value) == "custom_metadata key at $.nested must be str, got int"
        assert await _row_count(opened_memory_service) == 0

    async def test_an_invalid_scope_string_after_an_earlier_valid_entry_writes_nothing(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: an undecodable app_name rejects the whole call, even with a fine entry in it.

        Source: ``_require_scope`` validates the call-level app_name/
        user_id before any entry in the batch is even looked at -- an
        otherwise-perfectly-valid entry must not let that check be
        skipped or bypassed.
        """
        good = _entry("an earlier valid entry", entry_id="scope-batch-good")
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="before\ud800after", user_id="user1", memories=[good]
            )
        assert str(exc_info.value) == "app_name must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0


class TestUpsertAndCustomMetadataChanges:
    """Expected: a custom-metadata change or removal replaces the record.

    Source: the adapter's documented upsert-equality contract (compares
    custom metadata too, not only text).
    """

    async def test_a_custom_metadata_change_on_the_same_id_replaces(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A custom metadata change on the same id replaces.

        Source: the adapter's documented upsert-equality contract (compares custom metadata too,
        not only text).
        """
        entry_v1 = _entry("same text", entry_id="meta-change", custom_metadata={"v": 1})
        entry_v2 = _entry("same text", entry_id="meta-change", custom_metadata={"v": 2})
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[entry_v1]
        )
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[entry_v2]
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="same text"
        )
        assert len(response.memories) == 1
        assert response.memories[0].custom_metadata == {"v": 2}

    async def test_removing_custom_metadata_on_the_same_id_replaces(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Removing custom metadata on the same id replaces.

        Source: the adapter's documented upsert-equality contract (compares custom metadata too,
        not only text).
        """
        entry_v1 = _entry("removal text", entry_id="meta-removal", custom_metadata={"v": 1})
        entry_v2 = _entry("removal text", entry_id="meta-removal", custom_metadata={})
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[entry_v1]
        )
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[entry_v2]
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="removal text"
        )
        assert len(response.memories) == 1
        assert response.memories[0].custom_metadata == {}

    async def test_duplicate_entry_ids_in_one_call_keep_the_last(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Duplicate entry ids in one call keep the last.

        Source: the adapter's documented upsert-equality contract (compares custom metadata too,
        not only text).
        """
        first = _entry("first version", entry_id="dup-entry")
        second = _entry("second version", entry_id="dup-entry")
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[first, second]
        )
        assert await _row_count(opened_memory_service) == 1
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="version"
        )
        assert [p.text for p in response.memories[0].content.parts or []] == ["second version"]


class TestUpsertEqualityIgnoresUnspecifiedFields:
    """Expected: a stored record differing only outside the specified payload is left alone.

    Source: the adapter's documented contract: a record is updated only
    when its text, part boundaries, role, author or timestamp change
    (plus custom metadata for entries), not when any other stored field
    differs. The mapping stamp carries no behaviour of its own. A record
    whose stored copy differs only in the stamp or carries an extra key
    the writer itself would never add must not be replaced.
    """

    async def test_a_mapping_stamp_only_difference_does_not_update(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A mapping stamp only difference does not update.

        Source: the adapter's documented contract: a record is updated only when its text, part
        boundaries, role, author or timestamp change (plus custom metadata for entries), not when
        any other stored field differs. The mapping stamp carries no behaviour of its own. A
        record whose stored copy differs only in the stamp or carries an extra key the writer
        itself would never add must not be replaced.
        """
        entry = _entry("stamp probe text", entry_id="stamp-probe")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        core = opened_memory_service._core
        assert core is not None
        thought_id = mapping.entry_thought_id(
            app_name="app1", user_id="user1", entry_key="stamp-probe"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        mutated_metadata = cast("dict[str, Any]", dict(stored.metadata))
        namespace = dict(cast("dict[str, object]", mutated_metadata[NAMESPACE_KEY]))
        namespace["mapping"] = 999
        mutated_metadata[NAMESPACE_KEY] = namespace
        await core.update_thought(thought_id, metadata=mutated_metadata)

        calls = spy_core(core)
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        assert calls["update_thought"] == []
        assert calls["bulk_store"] == []

    async def test_an_extra_stored_key_does_not_update(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An extra stored key does not update.

        Source: the adapter's documented contract: a record is updated only when its text, part
        boundaries, role, author or timestamp change (plus custom metadata for entries), not when
        any other stored field differs. The mapping stamp carries no behaviour of its own. A
        record whose stored copy differs only in the stamp or carries an extra key the writer
        itself would never add must not be replaced.
        """
        entry = _entry("extra key probe text", entry_id="extra-key-probe")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        core = opened_memory_service._core
        assert core is not None
        thought_id = mapping.entry_thought_id(
            app_name="app1", user_id="user1", entry_key="extra-key-probe"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        mutated_metadata = cast("dict[str, Any]", dict(stored.metadata))
        namespace = dict(cast("dict[str, object]", mutated_metadata[NAMESPACE_KEY]))
        namespace["an_extra_key_the_writer_never_adds"] = "surprise"
        mutated_metadata[NAMESPACE_KEY] = namespace
        await core.update_thought(thought_id, metadata=mutated_metadata)

        calls = spy_core(core)
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        assert calls["update_thought"] == []
        assert calls["bulk_store"] == []

    async def test_a_stored_entry_whose_own_kind_was_changed_to_event_does_not_update(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: comparing against a stored record uses the INCOMING candidate's own kind.

        Source: the adapter's documented upsert contract -- the symmetric
        entry-side case of the same defect as the event-side one in
        test_write_semantics.py: deciding the comparable-field list from
        each side independently let a stored entry record whose own
        ``kind`` was changed to the event kind be compared under a
        different field list (an event's four fields) than the incoming
        candidate's own (an entry's five, including custom metadata),
        which can disagree even though nothing the contract cares about
        changed. ``kind`` is not itself an equality field: only the
        incoming candidate's kind may decide which field list applies,
        applied to both sides alike.
        """
        entry = _entry("stored kind swap entry text", entry_id="entry-kind-swap-probe")
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        core = opened_memory_service._core
        assert core is not None
        thought_id = mapping.entry_thought_id(
            app_name="app1", user_id="user1", entry_key="entry-kind-swap-probe"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        mutated_metadata = cast("dict[str, Any]", dict(stored.metadata))
        namespace = dict(cast("dict[str, object]", mutated_metadata[NAMESPACE_KEY]))
        namespace["kind"] = mapping.EVENT_KIND
        mutated_metadata[NAMESPACE_KEY] = namespace
        await core.update_thought(thought_id, metadata=mutated_metadata)

        calls = spy_core(core)
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        assert calls["update_thought"] == []
        assert calls["bulk_store"] == []


class TestFallbackEntryKeyUsesEveryRealField:
    """Expected: the fallback key hash really uses this entry's own author/timestamp/role/metadata.

    Source: the adapter's documented fallback-key formula hashes all
    five inputs together; an id-less entry's returned ``id`` is that
    key, so computing the same formula independently and comparing is
    the only way to prove each field actually reached the hash, not
    just that *some* key got returned.
    """

    async def test_the_stored_key_matches_the_formula_over_every_real_field(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: The stored key matches the formula over every real field.

        Source: the adapter's documented fallback-key formula hashes all five inputs together;
        an id-less entry's returned ``id`` is that key, so computing the same formula
        independently and comparing is the only way to prove each field actually reached the
        hash, not just that *some* key got returned.
        """
        custom_metadata: dict[str, object] = {"k": "v"}
        entry = _entry(
            "fallback entry probe",
            entry_id=None,
            author="alice",
            timestamp="2026-01-01T00:00:00",
            custom_metadata=custom_metadata,
        )
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="fallback entry probe"
        )
        assert len(response.memories) == 1
        expected_key = mapping.fallback_entry_key(
            author="alice",
            timestamp="2026-01-01T00:00:00",
            role="user",
            text_parts=["fallback entry probe"],
            custom_metadata_json=mapping.encode_custom_metadata(custom_metadata),
        )
        assert response.memories[0].id == expected_key


class TestEntryWithNoRole:
    """Expected: an entry whose content carries no role at all is accepted, not rejected.

    Source: the adapter's documented validation contract -- role
    validation is conditional on a role actually being present
    (``entry.content.role``, ``None`` when there is none); an entry
    with no role has nothing there to check, and must write
    successfully, the same as one that does carry a valid role.
    """

    async def test_an_entry_with_no_role_does_not_raise(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An entry with no role does not raise.

        Source: the adapter's documented validation contract -- role validation is conditional
        on a role actually being present (``entry.content.role``, ``None`` when there is none);
        an entry with no role has nothing there to check, and must write successfully, the same
        as one that does carry a valid role.
        """
        entry = MemoryEntry(
            content=types.Content(role=None, parts=[types.Part(text="roleless entry probe")]),
            custom_metadata={},
        )
        await opened_memory_service.add_memory(app_name="app1", user_id="user1", memories=[entry])
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="roleless entry probe"
        )
        assert len(response.memories) == 1


class TestOrdinaryErrorMidBatchRollsBackBothInsertsAndUpdates:
    """An ordinary (non-validation) failure after a mid-batch insert rolls back insert and update.

    Expected: in a batch that updates an already-stored entry and inserts a
    brand new one, both writes really run inside the call's one transaction
    -- the update first, then the core's own batched insert -- and an
    ordinary error raised right after that insert leaves the store's
    ``thought`` table, compared with ``SELECT *``, as it was before the call.
    This is the failure the other batch-rollback tests cannot show: there,
    validation rejects the whole call before any write starts.
    Source: the adapter's documented one-transaction-per-call contract --
    ``_apply_candidates`` runs every update and the one batched insert
    inside the caller's own ``suspend_auto_commit`` scope.
    """

    async def test_a_core_error_during_the_insert_phase_also_rolls_back_the_update(
        self, opened_memory_service: EngravaMemoryService, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expected: A core error during the insert phase also rolls back the update.

        The error is raised right after the core's real batched insert has
        run: a read inside the transaction at that moment shows the existing
        entry already carrying its changed text and the new entry's row
        present. After the call fails, the store's ``thought`` table read with
        ``SELECT *`` equals the one read just before the call -- the update
        and the insert are both gone, and nothing else changed either.

        Source: the adapter's documented one-transaction-per-call contract --
        ``_apply_candidates`` runs every update and the one batched insert inside the caller's
        own ``suspend_auto_commit`` scope.
        """
        existing = _entry("existing entry original text", entry_id="mixed-existing")
        await opened_memory_service.add_memory(
            app_name="app1", user_id="user1", memories=[existing]
        )

        core = opened_memory_service._core
        assert core is not None
        original_bulk_store = core.bulk_store
        seen_inside_the_transaction: list[dict[str, object]] = []

        async def _bulk_store_then_fail(
            thoughts: list[ThoughtRecord], *, deduplicate: bool = False
        ) -> list[ThoughtRecord]:
            await original_bulk_store(thoughts, deduplicate=deduplicate)
            # Both writes are applied now, uncommitted, inside the call's own
            # transaction -- read them from there before failing.
            seen_inside_the_transaction.extend(await whole_thought_table(core))
            msg = "deliberate core failure after the insert"
            raise RuntimeError(msg)

        table_before = await whole_thought_table(core)
        monkeypatch.setattr(core, "bulk_store", _bulk_store_then_fail)

        changed_existing = _entry("existing entry CHANGED text", entry_id="mixed-existing")
        new_entry = _entry("freshbrandnewmarker text", entry_id="mixed-new")
        with pytest.raises(RuntimeError, match="deliberate core failure after the insert"):
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[changed_existing, new_entry]
            )

        monkeypatch.setattr(core, "bulk_store", original_bulk_store)

        # The fault came after both writes: inside the transaction, the
        # existing entry already had its changed text and the new entry's
        # row existed.
        existing_id = mapping.entry_thought_id(
            app_name="app1", user_id="user1", entry_key="mixed-existing"
        )
        new_id = mapping.entry_thought_id(app_name="app1", user_id="user1", entry_key="mixed-new")
        assert {str(row["thought_id"]): row["content"] for row in seen_inside_the_transaction} == {
            existing_id: "existing entry CHANGED text",
            new_id: "freshbrandnewmarker text",
        }
        # ... and none of the batch survived it: the whole table, every column
        # of every row, equals the one read before the call.
        assert await whole_thought_table(core) == table_before
