"""Every typed-error message, pinned exactly.

Each validation error's message is plain English built from a ``what=``
label; a substring match would still pass if that label, or the
template around it, silently changed. Every one here is asserted by
exact string equality instead.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
from engrava import MindQLCommand, MindQLQuery
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations.google_adk import _mapping as mapping
from engrava_integrations.google_adk._errors import InvalidMemoryEntryError, InvalidMemoryEventError
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_LONE_SURROGATE = "before\ud800after"


def _exact(exc_info: pytest.ExceptionInfo[Exception]) -> str:
    return str(exc_info.value)


async def _row_count(service: EngravaMemoryService) -> int:
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
    )
    return len(result.rows)


class TestEventValidationMessagesAreExact:
    async def test_event_id_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Event id message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", event_id=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "event.id must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_event_author_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Event author message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", author=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "event.author must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_event_content_role_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Event content role message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", role=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "event.content.role must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_an_event_text_part_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An event text part message.

        Source: this file's own documented contract.
        """
        event = make_event(_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "an event text part must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_event_timestamp_non_finite_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Event timestamp non finite message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", timestamp=math.nan)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "event.timestamp must be a finite number"
        assert await _row_count(opened_memory_service) == 0

    async def test_event_timestamp_out_of_range_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Event timestamp out of range message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", timestamp=1e20)
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "event.timestamp is out of range for datetime.fromtimestamp"
        assert await _row_count(opened_memory_service) == 0

    async def test_session_id_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Session id message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id=_LONE_SURROGATE
            )
        assert _exact(exc_info) == "session_id must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_empty_app_name_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Empty app name message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="", user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "app_name must not be empty"
        assert await _row_count(opened_memory_service) == 0

    async def test_empty_user_id_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Empty user id message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "user_id must not be empty"
        assert await _row_count(opened_memory_service) == 0

    async def test_non_empty_bad_utf8_app_name_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a non-empty but undecodable app_name delegates to the UTF-8 message.

        Source: ``require_non_empty_utf8`` only raises its own "must not
        be empty" message for an empty string; a non-empty one that
        still fails to encode must reach ``require_utf8``'s own message
        instead -- the empty-string test above never exercises that
        delegation at all.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name=_LONE_SURROGATE, user_id="user1", events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "app_name must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_non_empty_bad_utf8_user_id_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Non empty bad utf8 user id message.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id=_LONE_SURROGATE, events=[event], session_id="s1"
            )
        assert _exact(exc_info) == "user_id must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0


def _entry_with(
    *,
    entry_id: str | None = None,
    author: str | None = None,
    timestamp: str | None = None,
    role: str | None = "user",
    text: str = "fine text",
    custom_metadata: dict[str, object] | None = None,
) -> MemoryEntry:
    return MemoryEntry(
        id=entry_id,
        content=types.Content(role=role, parts=[types.Part(text=text)]),
        author=author,
        timestamp=timestamp,
        custom_metadata=custom_metadata or {},
    )


class TestEntryValidationMessagesAreExact:
    async def test_entry_id_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Entry id message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(entry_id=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "entry.id must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_entry_author_message(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: Entry author message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(author=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "entry.author must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_entry_timestamp_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Entry timestamp message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(timestamp=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "entry.timestamp must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_entry_content_role_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Entry content role message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(role=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "entry.content.role must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_an_entry_text_part_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An entry text part message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(text=_LONE_SURROGATE)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "an entry text part must be encodable as UTF-8"
        assert await _row_count(opened_memory_service) == 0

    async def test_no_eligible_text_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: No eligible text message.

        Source: this file's own documented contract.
        """
        entry = _entry_with(text="   ")
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "a MemoryEntry must have at least one non-empty text part"
        assert await _row_count(opened_memory_service) == 0


class TestCustomMetadataMessagesAreExact:
    """Expected: every custom-metadata validation message, including the default root path.

    Source: ``validate_custom_metadata_domain``'s own ``path="$"``
    default applies whenever a caller validates the whole value, not a
    nested piece of it -- the root-level rejection tests below are the
    only ones that exercise it.
    """

    async def test_a_non_finite_root_value_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A non finite root value message.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        entry = _entry_with(custom_metadata={"n": math.nan})
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "custom_metadata value at $.n must be a finite number, got nan"
        assert await _row_count(opened_memory_service) == 0

    async def test_a_non_string_key_message(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A non string key message.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        entry = _entry_with(custom_metadata={"a": {1: "b"}})
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            await opened_memory_service.add_memory(
                app_name="app1", user_id="user1", memories=[entry]
            )
        assert _exact(exc_info) == "custom_metadata key at $.a must be str, got int"
        assert await _row_count(opened_memory_service) == 0

    def test_a_lone_surrogate_value_message_names_its_own_path(self) -> None:
        """Expected: A lone surrogate value message names its own path.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({"a": _LONE_SURROGATE})
        assert _exact(exc_info) == "custom_metadata value at $.a must be encodable as UTF-8"

    def test_a_lone_surrogate_key_message_names_its_own_path(self) -> None:
        """Expected: A lone surrogate key message names its own path.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({_LONE_SURROGATE: 1})
        assert _exact(exc_info) == "custom_metadata key at $ must be encodable as UTF-8"

    def test_a_cyclic_list_names_its_own_path_not_the_containing_dicts(self) -> None:
        """Expected: a cycle through a list names the list's own indexed path.

        Source: a list and a dict are two separate container branches in
        ``validate_custom_metadata_domain``'s own iterative walk, each
        with its own call entering the container at a given path -- a
        bug dropping just the list branch's own path argument (passing
        ``None`` instead of forwarding it) would still raise the same
        error *type*, so only the exact path in the message tells the
        two branches apart. ``cyclic_list[0] is cyclic_list`` closes the
        cycle one level deeper than the list itself, the same shallow-
        copy-of-containers reasoning as the dict case elsewhere in this
        class.
        """
        cyclic_list: list[object] = []
        cyclic_list.append(cyclic_list)
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({"tags": cyclic_list})
        assert _exact(exc_info) == "custom_metadata value at $.tags[0] contains a cycle"

    def test_a_bad_item_nested_in_a_list_names_its_own_indexed_path(self) -> None:
        """Expected: the third list item's own path, not the list's or the default root's.

        Source: the recursive list-item call must forward both the real
        item and its own indexed path -- either dropped falls back to a
        value (``None``) or a path (the parent's, or the default ``$``)
        that would still raise, just not for the reason or at the path
        this message claims.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({"tags": ["a", "b", (1, 2)]})
        assert _exact(exc_info) == (
            "custom_metadata value at $.tags[2] has type tuple, not allowed; "
            "allowed: str, bool, None, int, float, list, dict"
        )

    def test_a_bad_value_nested_two_dicts_deep_names_its_own_path(self) -> None:
        """Expected: A bad value nested two dicts deep names its own path.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({"a": {"b": (1, 2)}})
        assert _exact(exc_info) == (
            "custom_metadata value at $.a.b has type tuple, not allowed; "
            "allowed: str, bool, None, int, float, list, dict"
        )

    def test_a_root_level_tuple_message(self) -> None:
        """Expected: A root level tuple message.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain((1, 2))
        assert _exact(exc_info) == (
            "custom_metadata value at $ has type tuple, not allowed; "
            "allowed: str, bool, None, int, float, list, dict"
        )

    def test_a_root_level_set_message(self) -> None:
        """Expected: A root level set message.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.validate_custom_metadata_domain({1, 2})
        assert _exact(exc_info) == (
            "custom_metadata value at $ has type set, not allowed; "
            "allowed: str, bool, None, int, float, list, dict"
        )

    def test_a_five_thousand_digit_integer_message(self) -> None:
        """Expected: A five thousand digit integer message.

        Source: ``validate_custom_metadata_domain``'s own ``path="$"`` default applies whenever
        a caller validates the whole value, not a nested piece of it -- the root-level rejection
        tests below are the only ones that exercise it.
        """
        huge_int = 10**5000
        with pytest.raises(InvalidMemoryEntryError) as exc_info:
            mapping.encode_custom_metadata({"n": huge_int})
        assert _exact(exc_info) == (
            "custom_metadata could not be encoded: Exceeds the limit (4300 digits) "
            "for integer string conversion; use sys.set_int_max_str_digits() to "
            "increase the limit"
        )

    def test_ensure_metadata_fits_sizes_non_ascii_as_real_utf8_not_escaped(self) -> None:
        """Expected: a record near the cap in real UTF-8 bytes, but far over it if escaped, fits.

        Source: ``ensure_metadata_fits`` must size the same way the
        record is actually stored (``ensure_ascii=False``) -- escaping
        non-ASCII characters to ``\\uXXXX`` first would roughly double
        this one's size and wrongly reject it.
        """
        author = "日" * 21742
        metadata = mapping.event_metadata(
            app_name="app1",
            user_id="user1",
            session_id="s1",
            event_id="boundary-event",
            role="user",
            author=author,
            timestamp=1_700_000_000.0,
            text_parts=["fine text"],
            thought_id="boundary-event-thought-id",
        )
        import json

        real_size = len(json.dumps(metadata, ensure_ascii=False).encode("utf-8"))
        escaped_size = len(json.dumps(metadata, ensure_ascii=True).encode("utf-8"))
        assert real_size < mapping.METADATA_MAX_BYTES < escaped_size
        mapping.ensure_metadata_fits(metadata, error=InvalidMemoryEntryError)  # must not raise

    def test_exactly_64_kib_is_admitted_one_byte_over_is_not(self) -> None:
        """Expected: ``size > METADATA_MAX_BYTES`` -- landing exactly on the limit is fine.

        Source: the boundary is a strict ``>``, not ``>=``; a record
        whose serialized size is exactly 65,536 bytes must be admitted,
        and the very next byte must tip it over. Only testing an
        over-the-limit size (as the existing 70 KiB test does) cannot
        tell ``>`` apart from ``>=`` -- both reject that one the same
        way.
        """
        import json

        def _metadata_for(author: str) -> dict[str, object]:
            return mapping.event_metadata(
                app_name="app1",
                user_id="user1",
                session_id="s1",
                event_id="boundary-event",
                role="user",
                author=author,
                timestamp=1_700_000_000.0,
                text_parts=["fine text"],
                thought_id="boundary-event-thought-id",
            )

        def _size_for(author: str) -> int:
            return len(json.dumps(_metadata_for(author), ensure_ascii=False).encode("utf-8"))

        # The author string is the simplest field to size exactly: each
        # extra ASCII character it gains adds exactly one serialized
        # byte, so the gap at any starting length closes linearly.
        probe_size = _size_for("x")
        author_at_limit = "x" * (1 + (mapping.METADATA_MAX_BYTES - probe_size))
        metadata_at_limit = _metadata_for(author_at_limit)
        assert _size_for(author_at_limit) == mapping.METADATA_MAX_BYTES

        mapping.ensure_metadata_fits(
            metadata_at_limit, error=InvalidMemoryEventError
        )  # must not raise

        metadata_one_over = _metadata_for(author_at_limit + "x")
        assert _size_for(author_at_limit + "x") == mapping.METADATA_MAX_BYTES + 1
        with pytest.raises(InvalidMemoryEventError) as exc_info:
            mapping.ensure_metadata_fits(metadata_one_over, error=InvalidMemoryEventError)
        assert _exact(exc_info) == (
            f"serialized metadata size {mapping.METADATA_MAX_BYTES + 1} bytes exceeds "
            f"the maximum {mapping.METADATA_MAX_BYTES}"
        )


class TestLifecycleMessagesAreExact:
    async def test_closed_store_message(self, config_path: object) -> None:
        """Expected: Closed store message.

        Source: this file's own documented contract.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService, MemoryServiceClosedError

        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)  # type: ignore[arg-type]
        await asyncio.to_thread(service.close)
        with pytest.raises(MemoryServiceClosedError) as exc_info:
            await service.search_memory(app_name="app1", user_id="user1", query="x")
        assert _exact(exc_info) == "the store is closed"

    async def test_never_opened_store_message(self) -> None:
        """Expected: Never opened store message.

        Source: this file's own documented contract.
        """
        from engrava_integrations.google_adk import EngravaMemoryService, MemoryServiceClosedError

        service = EngravaMemoryService()
        with pytest.raises(MemoryServiceClosedError) as exc_info:
            await service.search_memory(app_name="app1", user_id="user1", query="x")
        assert _exact(exc_info) == "the store is closed"
