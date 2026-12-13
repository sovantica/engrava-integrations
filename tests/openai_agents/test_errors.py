"""Error paths assert type and state."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, cast

import pydantic
import pytest
from engrava import MindQLCommand, MindQLQuery

from engrava_integrations.openai_agents import (
    EngravaSessionStore,
    InvalidSessionIdError,
    SessionStoreClosedError,
)

if TYPE_CHECKING:
    from pathlib import Path

    import agents


pytestmark = pytest.mark.integration


def _batch_with_a_non_serializable_item() -> list[agents.TResponseInputItem]:
    """One well-formed item, then one whose ``content`` is a set -- not real JSON.

    Neither is a real ``TResponseInputItem``; the cast only tells the type
    checker to let through what every caller of this helper deliberately
    sends, to prove ``add_items`` rejects the batch (and writes neither
    item) at runtime.
    """
    good = {"role": "user", "content": "fine"}
    bad = {"role": "user", "content": {1, 2, 3}}
    return cast("list[agents.TResponseInputItem]", [good, bad])


async def test_non_serializable_item_raises_type_error_and_writes_nothing(
    opened_store: EngravaSessionStore,
) -> None:
    session = opened_store.session("errors-serialize")
    # A set as "content" is not a real TResponseInputItem; the cast only
    # tells the type checker to let through what this test deliberately
    # sends to prove add_items rejects it at runtime.
    not_json: list[agents.TResponseInputItem] = cast(
        "list[agents.TResponseInputItem]", [{"role": "user", "content": {1, 2, 3}}]
    )
    with pytest.raises(TypeError):
        await session.add_items(not_json)  # a set: not JSON
    assert await session.get_items() == []


async def test_non_serializable_item_in_a_batch_writes_nothing_of_the_batch(
    opened_store: EngravaSessionStore,
) -> None:
    session = opened_store.session("errors-serialize-batch")
    with pytest.raises(TypeError):
        await session.add_items(_batch_with_a_non_serializable_item())
    assert await session.get_items() == []


async def test_a_batch_that_fails_validation_does_not_move_the_ordering_counter(
    opened_store: EngravaSessionStore,
) -> None:
    """Every item is validated before any key is allocated for the batch."""
    session = opened_store.session("errors-ordering-untouched")
    before = opened_store._last_assigned
    with pytest.raises(TypeError):
        await session.add_items(_batch_with_a_non_serializable_item())
    after = opened_store._last_assigned
    assert after == before


async def test_a_batch_whose_last_record_fails_validation_allocates_no_key_and_writes_nothing(
    opened_store: EngravaSessionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every ``ThoughtRecord`` is built and validated before any ordering key is allocated.

    Both items encode and derive an essence; it is the *second* item's own
    ``ThoughtRecord`` construction that pydantic rejects (an empty essence
    violates its 1-200 character bound), after the first item's record was
    already built. The order is observed directly, not inferred from the
    counter: the clock key allocation reads is never read at all, the
    counter is where it started, and nothing was written.
    """
    import engrava_integrations.openai_agents._store as store_module

    # derive_essence is re-exported into _store's namespace only by its own
    # `from ... import`, not through __all__ -- mypy's strict re-export
    # check does not see it, but this test must patch that exact binding
    # (the one the module's own code calls), not the defining module's.
    original_derive_essence = store_module.derive_essence  # type: ignore[attr-defined]
    derive_calls = 0

    def _derive_essence_breaking_the_second_call(item: object) -> str:
        nonlocal derive_calls
        derive_calls += 1
        if derive_calls == 2:
            return ""  # fails ThoughtRecord's own essence length validator
        return original_derive_essence(item)

    monkeypatch.setattr(store_module, "derive_essence", _derive_essence_breaking_the_second_call)

    clock_reads: list[int] = []

    class _RecordingClock:
        """Stands in for the store module's ``time``: records every key-allocation read."""

        @staticmethod
        def time_ns() -> int:
            reading = time.time_ns()
            clock_reads.append(reading)
            return reading

    monkeypatch.setattr(store_module, "time", _RecordingClock)

    session = opened_store.session("errors-record-validation-untouched")
    before = opened_store._last_assigned
    with pytest.raises(pydantic.ValidationError):
        await session.add_items(
            [{"role": "user", "content": "fine"}, {"role": "user", "content": "also fine"}]
        )
    assert clock_reads == [], "a key was allocated before every record had validated"
    assert opened_store._last_assigned == before
    assert await session.get_items() == []


async def test_use_after_close_raises_closed_store_error_and_writes_nothing(
    config_path: Path,
) -> None:
    # Lifecycle calls refuse a thread with a running event loop, so
    # open/close are offloaded -- the README's own recipe for an async
    # caller -- rather than called directly from this test's own body.
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    session = store.session("errors-closed")
    await asyncio.to_thread(store.close)

    with pytest.raises(SessionStoreClosedError):
        await session.add_items([{"role": "user", "content": "too late"}])

    # Re-open the same database to confirm nothing was written.
    store2 = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        assert await store2.session("errors-closed").get_items() == []
    finally:
        await asyncio.to_thread(store2.close)


async def _row_count(store: EngravaSessionStore) -> int:
    """Every row in the store's ``thought`` table, read straight from the core."""
    core = store._core
    assert core is not None
    query = MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT COUNT(*) AS n FROM thought")
    result = await store._bridge.call(lambda: core.execute_mindql(query))
    return int(str(result.rows[0]["n"]))


async def test_invalid_session_id_raises_value_error_and_writes_nothing(
    opened_store: EngravaSessionStore,
) -> None:
    # State checked before the error: `session()` never touches the store
    # when the id itself is rejected -- no row written, and no ordering key
    # allocated (the one piece of in-memory state a validation-only path
    # could otherwise move by accident).
    await opened_store.session("errors-invalid-id-baseline").add_items(
        [{"role": "user", "content": "already here"}]
    )
    rows_before = await _row_count(opened_store)
    counter_before = opened_store._last_assigned

    expected_messages = {
        "": "session_id must not be empty",
        "bad\ud800id": "session_id must be encodable as UTF-8",
    }
    for invalid, expected_message in expected_messages.items():
        with pytest.raises(InvalidSessionIdError, match=f"^{expected_message}$"):
            opened_store.session(invalid)
        assert await _row_count(opened_store) == rows_before
        assert opened_store._last_assigned == counter_before

    assert isinstance(InvalidSessionIdError("x"), ValueError)
