"""Concurrency of pop, plus the delete-veto case."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path

    import agents

    from engrava_integrations.openai_agents import EngravaSessionStore


pytestmark = pytest.mark.integration


async def test_n_concurrent_pops_return_each_item_exactly_once(
    opened_store: EngravaSessionStore,
) -> None:
    session = opened_store.session("pop-concurrency")
    items: list[agents.TResponseInputItem] = [
        {"role": "user", "content": f"item-{i}"} for i in range(5)
    ]
    await session.add_items(items)

    concurrency = 12
    results = await asyncio.gather(*(session.pop_item() for _ in range(concurrency)))

    non_none = [r for r in results if r is not None]
    assert len(non_none) == len(items)
    assert sorted(non_none, key=str) == sorted(items, key=str)
    assert results.count(None) == concurrency - len(items)
    assert await session.get_items() == []


async def test_raise_ignore_trigger_makes_pop_item_return_none_and_terminate(
    tmp_path: Path,
) -> None:
    from engrava_integrations.openai_agents import EngravaSessionStore

    config_path = write_config(
        tmp_path,
        extra_yaml=('manifests:\n  - "tests.openai_agents._veto_manifest:MANIFEST"\n'),
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("pop-veto")
        await session.add_items([{"role": "user", "content": "cannot be popped"}])

        result = await session.pop_item()

        # The row is still there -- the veto held, nothing was removed.
        # Checked before the return value: a state assertion placed first
        # aborts here when the behaviour breaks, rather than hiding what
        # actually happened behind a return-value check that passed anyway.
        assert await session.get_items() == [{"role": "user", "content": "cannot be popped"}]
        assert result is None
    finally:
        await asyncio.to_thread(store.close)
