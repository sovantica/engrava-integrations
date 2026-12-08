"""A hook that awaits a Session method is refused, not deadlocked."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from tests.conftest import write_config
from tests.openai_agents import _reentry_producer

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


async def test_collaborator_calling_back_into_the_session_gets_the_typed_error(
    tmp_path: Path,
) -> None:
    from engrava_integrations.openai_agents import EngravaSessionStore, SessionReentryError

    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n"
            "  enabled: true\n"
            "  on_error: log\n"
            "hooks:\n"
            '  class: "tests.openai_agents._reentry_producer.ReentryProducer"\n'
        ),
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("reentry")
        _reentry_producer.ReentryProducer.target = session.get_items

        await session.add_items([{"role": "user", "content": "x"}])

        assert isinstance(_reentry_producer.ReentryProducer.caught, SessionReentryError)
    finally:
        _reentry_producer.ReentryProducer.target = None
        _reentry_producer.ReentryProducer.caught = None
        await asyncio.to_thread(store.close)
