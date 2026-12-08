"""Trust boundary and logging hygiene.

A thought written directly through the core, carrying this adapter's own
namespace metadata, is read back as an ordinary memory (the namespace is
a query convenience, not access control -- the README says so in the
OpenAI adapter's own words). No captured log record, across every typed
error path and the undecodable-row path, contains a query or content.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING

import pytest
from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations.google_adk._errors import InvalidMemoryEntryError, InvalidMemoryEventError
from engrava_integrations.google_adk._mapping import event_metadata, event_thought_id
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_LOGGER_NAME = "engrava_integrations.google_adk"
_MARKER = "do-not-log-this-marker-5f3a"


async def test_a_direct_matching_write_is_returned_as_an_ordinary_pinned_memory(
    opened_memory_service: EngravaMemoryService,
) -> None:
    """Expected: A direct matching write is returned as an ordinary pinned memory.

    "Ordinary" is checked whole: the returned entry equals the one the
    adapter's own write of the same event decodes to -- its id, content
    (role and one plain text part), author, timestamp and custom metadata
    -- built independently here; and the stored record stays pinned.

    Source: this file's own documented contract.
    """
    core = opened_memory_service._core
    assert core is not None
    thought_id = event_thought_id(
        app_name="app1", user_id="user1", session_id="s1", event_id="direct-1"
    )
    record = ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="direct write",
        content="directly written memory",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="google-adk-memory",
        pinned=True,
        metadata=event_metadata(  # type: ignore[arg-type]
            app_name="app1",
            user_id="user1",
            session_id="s1",
            event_id="direct-1",
            role="user",
            author="someone",
            timestamp=1_700_000_000.0,
            text_parts=["directly written memory"],
            thought_id=thought_id,
        ),
    )
    await core.bulk_store([record], deduplicate=False)

    response = await opened_memory_service.search_memory(
        app_name="app1", user_id="user1", query="directly written"
    )
    expected = MemoryEntry(
        id=thought_id,
        content=types.Content(role="user", parts=[types.Part(text="directly written memory")]),
        author="someone",
        # The adapter's documented formatting: naive local time, no tz.
        timestamp=dt.datetime.fromtimestamp(1_700_000_000.0).isoformat(),  # noqa: DTZ006
        custom_metadata={"session_id": "s1", "event_id": "direct-1"},
    )
    assert [memory.model_dump() for memory in response.memories] == [expected.model_dump()]

    stored = await core.get_thought(thought_id)
    assert stored is not None
    assert stored.pinned is True


class TestContentNeverLogged:
    """Expected: no formatted log record contains the marker, across every exercised path.

    Source: the adapter's documented logging hygiene (captured logs are
    the ``engrava_integrations`` namespace only).
    """

    async def test_write_search_and_error_paths_never_log_the_marker(
        self,
        opened_memory_service: EngravaMemoryService,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Expected: Write search and error paths never log the marker.

        Source: the adapter's documented logging hygiene (captured logs are the
        ``engrava_integrations`` namespace only).
        """
        with caplog.at_level(logging.DEBUG, logger=_LOGGER_NAME):
            good_event = make_event(f"{_MARKER} good", event_id="good-event")
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[good_event], session_id="s1"
            )
            await opened_memory_service.search_memory(
                app_name="app1", user_id="user1", query=_MARKER
            )

            bad_event = make_event(f"{_MARKER}\ud800bad", event_id="bad-event")
            with pytest.raises(InvalidMemoryEventError):
                await opened_memory_service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[bad_event], session_id="s1"
                )

            bad_entry: MemoryEntry = MemoryEntry(
                content=types.Content(role="user", parts=[types.Part(text=f"{_MARKER} entry")]),
                custom_metadata={"bad": (1, 2)},
            )
            with pytest.raises(InvalidMemoryEntryError):
                await opened_memory_service.add_memory(
                    app_name="app1", user_id="user1", memories=[bad_entry]
                )

            core = opened_memory_service._core
            assert core is not None
            undecodable = ThoughtRecord(
                thought_id="undecodable-trust-row",
                thought_type=ThoughtType.NOTE,
                essence="undecodable",
                content=f"{_MARKER} undecodable",
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source="google-adk-memory",
                pinned=True,
                metadata={
                    "engrava_integrations": {
                        "mapping": 1,
                        "kind": "google_adk_memory_event",
                        "app_name": "app1",
                        "user_id": "user1",
                        "event_id": "undecodable-event",
                        "timestamp": 1.0,
                        "text_part_lengths": "not json",
                        "thought_id": "undecodable-trust-row",
                    }
                },
            )
            await core.bulk_store([undecodable], deduplicate=False)
            await opened_memory_service.search_memory(
                app_name="app1", user_id="user1", query=_MARKER
            )

        for logged_record in caplog.records:
            assert _MARKER not in logged_record.getMessage()
            if logged_record.exc_text:
                assert _MARKER not in logged_record.exc_text
