"""Retrieve hooks are never run by reads: MindQL SELECT, not get_thought."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from langgraph.store.base import GetOp

from tests.conftest import write_config
from tests.langgraph._counting_retrieve_hooks import CountingRetrieveHooks
from tests.langgraph.conftest import (
    core_of,
    get_dicts,
    item_dict,
    recall_directly,
    search_dicts,
    search_item_dict,
)

if TYPE_CHECKING:
    from pathlib import Path

    from engrava import SqliteEngravaCore

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration


def test_direct_get_thought_invokes_the_retrieve_hook(tmp_path: Path) -> None:
    """Expected: a direct core.get_thought(id) call DOES invoke on_retrieve (the positive control).

    Source: "a direct core get_thought invokes it (the positive
    control)."
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.langgraph._counting_retrieve_hooks.CountingRetrieveHooks"\n'
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    CountingRetrieveHooks.on_retrieve_calls = 0
    store = EngravaStore.open(config_path)
    try:
        store.put(("hooks",), "k", {"v": 1})
        thought_id = store._bridge.call_sync(lambda: _direct_get(store, ("hooks",), "k"))
        assert thought_id is not None
        assert CountingRetrieveHooks.on_retrieve_calls > 0
    finally:
        CountingRetrieveHooks.on_retrieve_calls = 0
        store.close()


async def _direct_get(store: EngravaStore, namespace: tuple[str, ...], key: str) -> str:
    from engrava_integrations.langgraph import _mapping

    core = core_of(store)
    thought_id = _mapping.thought_id(namespace, key)
    await core.get_thought(thought_id)
    return thought_id


def test_get_search_and_listing_never_invoke_the_retrieve_hook(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: with a retrieve hook counting its calls, the adapter's own get, query search
    and list_namespaces return their expected results -- the complete item, exactly that
    item ranked with engrava's own recall score, exactly its namespace -- and the hook's
    count is unchanged.

    Source: "reads use MindQL SELECT, not get_thought (which runs
    retrieve hooks)"; "the adapter's get, search and listing return
    their expected results with the count unchanged."
    """
    del batch_clock  # every batch below reads the fixed instant
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.langgraph._counting_retrieve_hooks.CountingRetrieveHooks"\n'
        ),
    )
    from engrava_integrations.langgraph import EngravaStore, _mapping

    CountingRetrieveHooks.on_retrieve_calls = 0
    store = EngravaStore.open(config_path)
    try:
        store.put(("hooks",), "k", {"text": "searchable"})
        ranked = recall_directly(store, "searchable", top_k=1, prefix=("hooks",))
        assert [thought_id for thought_id, _score in ranked] == [
            _mapping.thought_id(("hooks",), "k")
        ]
        before = CountingRetrieveHooks.on_retrieve_calls

        results = [
            get_dicts(store.batch([GetOp(("hooks",), "k")])),
            search_dicts(store.search(("hooks",), query="searchable")),
            store.list_namespaces(prefix=("hooks",)),
        ]
        assert CountingRetrieveHooks.on_retrieve_calls == before
        assert results == [
            [item_dict(("hooks",), "k", {"text": "searchable"})],
            [search_item_dict(("hooks",), "k", {"text": "searchable"}, score=ranked[0][1])],
            [("hooks",)],
        ]
    finally:
        CountingRetrieveHooks.on_retrieve_calls = 0
        store.close()


def test_counter_state_a_get_routed_through_get_thought_is_caught_by_the_hook_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a get deliberately routed through get_thought DOES move the counter.

    Source: the positive control for the test above's own method -- a
    get implemented via ``core.get_thought`` instead of MindQL SELECT
    raises the hook's call count, exactly what the real adapter's own
    test asserts stays unchanged.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.langgraph._counting_retrieve_hooks.CountingRetrieveHooks"\n'
        ),
    )
    from engrava_integrations.langgraph import EngravaStore, _batch

    CountingRetrieveHooks.on_retrieve_calls = 0
    store = EngravaStore.open(config_path)
    try:
        store.put(("hooks",), "k", {"text": "searchable"})
        before = CountingRetrieveHooks.on_retrieve_calls

        original_select_by_ids = _batch._select_by_ids

        async def _counter_state_select_by_ids(
            core: SqliteEngravaCore, ids: list[str]
        ) -> dict[str, dict[str, object]]:
            for thought_id in ids:
                await core.get_thought(thought_id)
            return await original_select_by_ids(core, ids)

        monkeypatch.setattr(_batch, "_select_by_ids", _counter_state_select_by_ids)

        item = store.get(("hooks",), "k")
        assert item is not None
        assert CountingRetrieveHooks.on_retrieve_calls > before
    finally:
        CountingRetrieveHooks.on_retrieve_calls = 0
        store.close()
