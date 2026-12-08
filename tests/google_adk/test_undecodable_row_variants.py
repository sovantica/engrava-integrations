"""Every malformed-field variant of an undecodable row, skipped with an id-only warning.

Each case mutates exactly one field of an otherwise-valid, directly
written record to a type the live decoder does not accept (but that
Engrava's own metadata-shape validator still admits as a leaf -- an
``int``/``bool`` where the decoder expects ``str``), confirming the row
is excluded from search rather than raised or returned malformed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType

from engrava_integrations.google_adk._mapping import entry_metadata, event_metadata

if TYPE_CHECKING:
    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_LOGGER_NAME = "engrava_integrations.google_adk"


def _entry_record(mutation: dict[str, object]) -> ThoughtRecord:
    metadata = entry_metadata(
        app_name="app1",
        user_id="user1",
        entry_key="variant-entry",
        role="user",
        author="alice",
        timestamp="2026-01-01T00:00:00",
        text_parts=["variant entry text"],
        custom_metadata_json='{"k":"v"}',
        thought_id="variant-entry-row",
    )
    metadata["engrava_integrations"].update(mutation)  # type: ignore[attr-defined]
    return ThoughtRecord(
        thought_id="variant-entry-row",
        thought_type=ThoughtType.NOTE,
        essence="variant entry",
        content="variant entry text",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="google-adk-memory",
        pinned=True,
        metadata=metadata,  # type: ignore[arg-type]
    )


def _event_record(mutation: dict[str, object]) -> ThoughtRecord:
    metadata = event_metadata(
        app_name="app1",
        user_id="user1",
        session_id="s1",
        event_id="variant-event",
        role="user",
        author="alice",
        timestamp=1_700_000_000.0,
        text_parts=["variant text"],
        thought_id="variant-row",
    )
    metadata["engrava_integrations"].update(mutation)  # type: ignore[attr-defined]
    return ThoughtRecord(
        thought_id="variant-row",
        thought_type=ThoughtType.NOTE,
        essence="variant",
        content="variant text",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source="google-adk-memory",
        pinned=True,
        metadata=metadata,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    "mutation",
    [
        {"role": 123},
        {"timestamp": "not-a-number"},
        {"timestamp": True},
        {"timestamp": 10**20},
        {"author": 123},
        {"event_id": 123},
        {"session_id": 123},
        {"text_part_lengths": "[" + "9" * 5000 + "]"},
        {"text_part_lengths": "[" * 20_000 + "]" * 20_000},
    ],
    ids=[
        "role-not-str",
        "timestamp-not-number",
        "timestamp-is-bool",
        "timestamp-out-of-range",
        "author-not-str",
        "event_id-not-str",
        "session_id-not-str",
        "text_part_lengths-huge-digit-value",
        "text_part_lengths-deeply-nested-array",
    ],
)
async def test_a_malformed_event_field_is_skipped_with_a_warning(
    opened_memory_service: EngravaMemoryService,
    caplog: pytest.LogCaptureFixture,
    mutation: dict[str, object],
) -> None:
    """Expected: A malformed event field is skipped with a warning, logged at WARNING level.

    Source: this file's own documented contract.
    """
    core = opened_memory_service._core
    assert core is not None
    await core.bulk_store([_event_record(mutation)], deduplicate=False)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="variant"
        )
    assert response.memories == []
    assert any(
        r.levelno == logging.WARNING
        and r.getMessage()
        == "Skipped a memory record with undecodable stored data (thought_id=variant-row)"
        for r in caplog.records
    ), [(r.levelno, r.getMessage()) for r in caplog.records]


@pytest.mark.parametrize(
    "mutation",
    [
        {"entry_key": 123},
        {"author": 123},
        {"timestamp": 123},
        {"custom_metadata_json": "not valid json"},
        {"custom_metadata_json": '{"n":' + "9" * 5000 + "}"},
        {"text_part_lengths": "[" + "9" * 5000 + "]"},
        {"custom_metadata_json": "[" * 20_000 + "]" * 20_000},
        {"text_part_lengths": "[" * 20_000 + "]" * 20_000},
    ],
    ids=[
        "entry_key-not-str",
        "author-not-str",
        "timestamp-not-str",
        "custom_metadata_json-malformed",
        "custom_metadata_json-huge-digit-value",
        "text_part_lengths-huge-digit-value",
        "custom_metadata_json-deeply-nested-array",
        "text_part_lengths-deeply-nested-array",
    ],
)
async def test_a_malformed_entry_field_is_skipped_with_a_warning(
    opened_memory_service: EngravaMemoryService,
    caplog: pytest.LogCaptureFixture,
    mutation: dict[str, object],
) -> None:
    """Expected: A malformed entry field is skipped with a warning, logged at WARNING level.

    Source: this file's own documented contract.
    """
    core = opened_memory_service._core
    assert core is not None
    await core.bulk_store([_entry_record(mutation)], deduplicate=False)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="variant entry"
        )
    assert response.memories == []
    assert any(
        r.levelno == logging.WARNING
        and r.getMessage()
        == "Skipped a memory record with undecodable stored data (thought_id=variant-entry-row)"
        for r in caplog.records
    ), [(r.levelno, r.getMessage()) for r in caplog.records]
