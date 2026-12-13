"""Typed error paths: event validation, lifecycle and re-entry errors, with pinned messages.

Expected: every error below is the typed subclass named, nothing is
written when a validation error is raised, and the lifecycle/re-entry
errors match the shared bridge's own documented contract (reused
unchanged from the OpenAI Agents SDK session adapter).
Source: the adapter's documented error contract.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
from engrava import MindQLCommand, MindQLQuery

from engrava_integrations.google_adk._errors import (
    InvalidMemoryEventError,
    LifecycleOnEventLoopError,
    MemoryServiceClosedError,
    MemoryServiceDiedError,
    MemoryServiceReentryError,
)
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration


async def _row_count(service: EngravaMemoryService) -> int:
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
    )
    return len(result.rows)


class TestEventValidationErrors:
    async def test_a_lone_surrogate_in_the_text_part_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A lone surrogate in the text part raises.

        Source: this file's own documented contract.
        """
        event = make_event("before\ud800after")
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_a_lone_surrogate_author_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A lone surrogate author raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", author="before\ud800after")
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_a_non_finite_timestamp_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A non finite timestamp raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", timestamp=math.nan)
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_out_of_range_timestamp_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An out of range timestamp raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text", timestamp=1e20)
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_empty_app_name_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty app name raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError, match="app_name"):
            await opened_memory_service.add_events_to_memory(
                app_name="", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_empty_user_id_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An empty user id raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError, match="user_id"):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_over_64_kib_record_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: an event whose stamped metadata exceeds 64 KiB raises, writing nothing.

        Source: this file's own documented contract. The text itself
        lives in ``content``, which has no size cap here; a
        64 KiB-exceeding *metadata* object needs an oversized stamped
        field -- ``author`` is the simplest one to inflate.
        """
        event = make_event("fine text", author="x" * (70 * 1024))
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_an_invalid_session_id_raises(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An invalid session id raises.

        Source: this file's own documented contract.
        """
        event = make_event("fine text")
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="before\ud800after"
            )
        assert await _row_count(opened_memory_service) == 0

    async def test_one_bad_event_leaves_the_whole_batch_unwritten(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: One bad event leaves the whole batch unwritten.

        Source: this file's own documented contract.
        """
        good = make_event("a perfectly fine event", event_id="good-1")
        bad = make_event("before\ud800after", event_id="bad-1")
        with pytest.raises(InvalidMemoryEventError):
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[good, bad], session_id="s1"
            )
        assert await _row_count(opened_memory_service) == 0


class TestLifecycleErrors:
    async def test_a_call_after_close_raises_the_closed_store_error(
        self, config_path: Path
    ) -> None:
        """Expected: A call after close raises the closed store error.

        Source: this file's own documented contract.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService

        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
        await asyncio.to_thread(service.close)
        with pytest.raises(MemoryServiceClosedError):
            await service.search_memory(app_name="app1", user_id="user1", query="x")

    async def test_a_call_on_a_never_opened_instance_raises_the_closed_store_error(self) -> None:
        """Expected: a service constructed directly, never through ``open``, raises the same error.

        Source: every public method checks ``_core_or_raise`` first,
        before touching the bridge at all -- an instance that never
        called ``open`` has ``self._core`` still ``None`` from
        ``__init__``, the same observable state a closed instance would
        reach, so this is a second, real path to the same typed error,
        not a duplicate of the after-close case above.
        """
        from engrava_integrations.google_adk import EngravaMemoryService

        service = EngravaMemoryService()
        with pytest.raises(MemoryServiceClosedError):
            await service.search_memory(app_name="app1", user_id="user1", query="x")

    async def test_open_on_this_services_own_bridge_thread_raises_the_reentry_error(
        self, opened_memory_service: EngravaMemoryService, tmp_path: Path
    ) -> None:
        """Expected: Open on this services own bridge thread raises the reentry error.

        Source: this file's own documented contract.
        """
        from engrava_integrations.google_adk import EngravaMemoryService
        from tests.conftest import write_config

        other_dir = tmp_path / "other"
        other_dir.mkdir()
        other_config = write_config(other_dir)

        async def _try_open_on_the_bridge_loop() -> BaseException | None:
            try:
                EngravaMemoryService.open(other_config)
            except Exception as exc:  # noqa: BLE001 -- returned to the caller, not re-raised
                return exc
            return None

        result = await opened_memory_service._bridge.call(_try_open_on_the_bridge_loop)
        assert isinstance(result, MemoryServiceReentryError)

    def test_open_from_a_thread_with_a_running_event_loop_raises(self, tmp_path: Path) -> None:
        """Expected: Open from a thread with a running event loop raises.

        Source: this file's own documented contract.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService
        from tests.conftest import write_config

        config = write_config(tmp_path)

        async def _try_open() -> None:
            EngravaMemoryService.open(config)

        with pytest.raises(LifecycleOnEventLoopError):
            asyncio.run(_try_open())

    async def test_the_bridge_dying_during_open_raises_the_adapter_s_own_died_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Expected: a bridge that dies during open raises ``MemoryServiceDiedError``, not the
        shared bridge's own generic default.

        Source: the adapter configures its own ``died_error`` on the
        bridge it builds -- an unconfigured bridge would raise the
        shared ``BridgeDiedError`` base class instead, or crash
        outright if the configured class were ``None``.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService
        from tests.conftest import write_config

        def _interrupting_disclose(
            self: EngravaMemoryService, config: object, config_path: object
        ) -> None:
            raise KeyboardInterrupt

        monkeypatch.setattr(EngravaMemoryService, "_disclose", _interrupting_disclose)
        config_path = write_config(tmp_path)
        with pytest.raises(MemoryServiceDiedError):
            await asyncio.to_thread(EngravaMemoryService.open, config_path)
