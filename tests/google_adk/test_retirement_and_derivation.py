"""Retirement (archived / expired records) and the derivation seam.

A record the store has archived or expired, and that is still physically
present, keeps its lifecycle state and expiry when re-added -- unchanged
or changed. TTL cleanup never removes a memory record, so an expired memory
stays out of search for good (see ``test_default_ttl.py``). With a producer
and an on-store hook both configured, a memory write runs the hook and not
the producer.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from engrava import LifecycleStatus

from engrava_integrations.google_adk import EngravaMemoryService
from tests.conftest import write_config
from tests.google_adk._tracking_hooks import TrackingHooks
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration

_PAST_TIMESTAMP = "2000-01-01T00:00:00+00:00"


async def _thought_id_for(service: EngravaMemoryService, marker: str) -> str:
    response = await service.search_memory(app_name="app1", user_id="user1", query=marker)
    assert len(response.memories) == 1
    assert response.memories[0].id is not None
    return str(response.memories[0].id)


class TestArchivedRecordsKeepTheirLifecycleOnReAdd:
    async def test_an_unchanged_re_add_of_an_archived_record_stays_archived(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An unchanged re add of an archived record stays archived.

        Source: this file's own documented contract.
        """
        event = make_event("archivedmarker stable", event_id="archived-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = await _thought_id_for(opened_memory_service, "archivedmarker")
        await core.update_thought(thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        assert stored.lifecycle_status is LifecycleStatus.ARCHIVED

    async def test_a_changed_re_add_of_an_archived_record_stays_archived(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A changed re add of an archived record stays archived.

        Source: this file's own documented contract.
        """
        event = make_event("archivedmarker before", event_id="archived-2")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = await _thought_id_for(opened_memory_service, "before")
        await core.update_thought(thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        changed = make_event("archivedmarker after", event_id="archived-2")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[changed], session_id="s1"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        assert stored.lifecycle_status is LifecycleStatus.ARCHIVED
        assert "after" in stored.content


class TestExpiredNotCleanedRecordsKeepTheirExpiryOnReAdd:
    async def test_an_unchanged_re_add_of_an_expired_record_keeps_its_expiry(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An unchanged re add of an expired record keeps its expiry.

        Source: this file's own documented contract.
        """
        event = make_event("expiredmarker stable", event_id="expired-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = await _thought_id_for(opened_memory_service, "expiredmarker")
        await core.update_thought(thought_id, expires_at=_PAST_TIMESTAMP)

        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        assert stored.expires_at == _PAST_TIMESTAMP
        assert stored.lifecycle_status is LifecycleStatus.ACTIVE
        after_re_add = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="expiredmarker"
        )
        assert after_re_add.memories == []

    async def test_a_changed_re_add_of_an_expired_record_keeps_its_expiry(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A changed re add of an expired record keeps its expiry.

        Source: this file's own documented contract.
        """
        event = make_event("expiredmarker before", event_id="expired-2")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        thought_id = await _thought_id_for(opened_memory_service, "before")
        await core.update_thought(thought_id, expires_at=_PAST_TIMESTAMP)

        changed = make_event("expiredmarker after", event_id="expired-2")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[changed], session_id="s1"
        )
        stored = await core.get_thought(thought_id)
        assert stored is not None
        assert stored.expires_at == _PAST_TIMESTAMP
        assert "after" in stored.content
        after_re_add = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="expiredmarker"
        )
        assert after_re_add.memories == []


class TestOnStoreHookRunsNotTheProducer:
    """With a producer and an on-store hook both configured, a write runs only the hook."""

    async def test_add_events_to_memory_runs_on_store_and_not_derive_records(
        self, tmp_path: Path
    ) -> None:
        """Expected: Add events to memory runs on store and not derive records.

        Source: the class's own documented contract.
        """
        config_path = write_config(
            tmp_path,
            extra_yaml=(
                "derive:\n"
                "  enabled: true\n"
                "hooks:\n"
                '  class: "tests.google_adk._tracking_hooks.TrackingHooks"\n'
            ),
        )
        TrackingHooks.on_store_calls = 0
        TrackingHooks.derive_records_calls = 0
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
        try:
            events = [
                make_event("derivation probe one", event_id="derive-1"),
                make_event("derivation probe two", event_id="derive-2"),
            ]
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=events, session_id="s1"
            )
            assert TrackingHooks.on_store_calls == 2
            assert TrackingHooks.derive_records_calls == 0
        finally:
            await asyncio.to_thread(service.close)
