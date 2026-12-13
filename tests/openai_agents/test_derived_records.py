"""Derived records are not session items.

The "copies, not forgeries" boundary: a producer that copies its source's
metadata verbatim (the ordinary way to keep a derived record in its
source's scope) produces a row carrying this package's ``kind`` and
``session_id`` under the *child's* own, core-computed ``thought_id`` -- which
never equals the copied ``thought_id`` the metadata still names (the
parent's). The read predicate requires them to match, so the child is
excluded.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest

from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration


def _write_derive_config(tmp_path: Path) -> Path:
    return write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n"
            "  enabled: true\n"
            "  on_error: raise\n"
            "hooks:\n"
            '  class: "tests.openai_agents._copying_producer.MetadataCopyingProducer"\n'
        ),
    )


async def test_get_items_and_pop_item_never_see_a_metadata_copying_child(
    tmp_path: Path,
) -> None:
    from engrava_integrations.openai_agents import EngravaSessionStore

    config_path = _write_derive_config(tmp_path)
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("derived-records")
        await session.add_items([{"role": "user", "content": "source item"}])

        # The producer ran inline (bulk_store dispatches derivation before
        # returning), so the child already exists at this point.
        core = store._core
        from engrava import MindQLCommand, MindQLQuery

        # _core is Optional; always set once the fixture has opened it.
        all_rows = await core.execute_mindql(  # type: ignore[union-attr]
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        assert len(all_rows.rows) == 2  # the source and its copying child both exist

        items = await session.get_items()
        assert items == [{"role": "user", "content": "source item"}]

        popped = await session.pop_item()
        assert popped == {"role": "user", "content": "source item"}
        assert await session.pop_item() is None  # the child was never visible to pop either
    finally:
        await asyncio.to_thread(store.close)
