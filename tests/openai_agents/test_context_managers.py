"""``with`` usage of ``EngravaSessionStore``, and the offload pattern for an async caller.

Lifecycle is synchronous only -- there is no ``async with``. The
README documents two patterns for an async program; the second is exercised
here via ``asyncio.to_thread``, matching the README's own recipe exactly.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore, SessionStoreClosedError

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


def test_sync_with_block_opens_and_closes(config_path: Path) -> None:
    """The README's first (recommended) pattern: the store owns the loop's whole lifetime.

    Plain ``def``, not ``async def``: ``open``/``close`` refuse a thread
    with a running event loop, so this calling thread must have none when
    it reaches them -- ``asyncio.run`` only starts (and stops)
    one around the async work in between, exactly as the README shows.
    """

    async def _use(store: EngravaSessionStore) -> None:
        session = store.session("context-sync")
        await session.add_items([{"role": "user", "content": "x"}])
        assert await session.get_items() == [{"role": "user", "content": "x"}]

    with EngravaSessionStore.open(config_path) as store:
        asyncio.run(_use(store))

    async def _use_after_close() -> None:
        with pytest.raises(SessionStoreClosedError):
            await store.session("context-sync").get_items()

    asyncio.run(_use_after_close())


async def test_offloaded_open_and_close_from_an_async_caller(config_path: Path) -> None:
    """The README's second pattern: offload ``open``/``close`` through a worker thread."""
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("context-offload")
        await session.add_items([{"role": "user", "content": "y"}])
        assert await session.get_items() == [{"role": "user", "content": "y"}]
    finally:
        await asyncio.to_thread(store.close)

    with pytest.raises(SessionStoreClosedError):
        await store.session("context-offload").get_items()
