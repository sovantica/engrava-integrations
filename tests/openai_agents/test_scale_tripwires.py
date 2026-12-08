"""Scale tripwires: per-operation statement counts, and a narrow time tripwire.

The statement-count checks are deterministic and machine-independent: they
catch a per-item query (an N+1 read) that a timing ratio cannot, because
both sides of a ratio grow linearly under N+1 and the ratio itself stays
roughly flat. The time tripwire below is narrowed to catching only gross,
Python-level superlinear work in the read path -- not a general performance
guarantee.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import TYPE_CHECKING, Any

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from agents import TResponseInputItem
    from engrava import MindQLQuery, MindQLResult, SqliteEngravaCore

    from engrava_integrations.openai_agents import EngravaSession


pytestmark = pytest.mark.integration

_PAYLOAD = "x" * 200
_BATCH_SIZE = 100
_TIME_RATIO_CEILING = 60
_TIMED_READS = 7


def _items(start: int, count: int) -> list[TResponseInputItem]:
    # One fixed, identically-sized payload for every item: distinguishing
    # items by content is not what any check here needs, and a per-item
    # suffix would make the timed fixtures' own items vary in size.
    # ``start`` is kept so every caller's own batch-offset bookkeeping
    # stays unchanged.
    return [{"role": "user", "content": _PAYLOAD} for _ in range(start, start + count)]


async def _fill(session: EngravaSession, count: int) -> None:
    for batch_start in range(0, count, _BATCH_SIZE):
        batch_count = min(_BATCH_SIZE, count - batch_start)
        await session.add_items(_items(batch_start, batch_count))


def _spy_core(core: SqliteEngravaCore) -> dict[str, list[Any]]:
    """Wrap ``execute_mindql`` and ``delete_thought`` to count their calls."""
    calls: dict[str, list[Any]] = {"execute_mindql": [], "delete_thought": []}
    original_execute = core.execute_mindql
    original_delete = core.delete_thought

    async def _execute(query: MindQLQuery) -> MindQLResult:
        calls["execute_mindql"].append(query)
        return await original_execute(query)

    async def _delete(thought_id: str, **kwargs: object) -> bool:
        calls["delete_thought"].append(thought_id)
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]

    core.execute_mindql = _execute  # type: ignore[assignment]
    core.delete_thought = _delete  # type: ignore[method-assign]
    return calls


# --- Statement-count invariants ----------------------------------------------------------


@pytest.mark.parametrize("count", [10, 2000])
async def test_get_items_issues_exactly_one_read_statement_whatever_the_size(
    opened_store: EngravaSessionStore, count: int
) -> None:
    """``get_items()``, with or without a limit, issues exactly one read statement, any size.

    Expected: exactly one ``execute_mindql`` call, with or without a
    limit, whatever the session's size.
    Source: the adapter's documented statement-count invariant --
    catches a per-item query an N+1 read a timing ratio cannot.
    """
    session = opened_store.session(f"tripwire-get-{count}")
    await _fill(session, count)

    core = opened_store._core
    assert core is not None
    calls = _spy_core(core)

    items = await session.get_items()
    assert len(items) == count
    assert len(calls["execute_mindql"]) == 1

    calls["execute_mindql"].clear()
    limited = await session.get_items(limit=10)
    assert len(limited) == 10
    assert len(calls["execute_mindql"]) == 1


@pytest.mark.parametrize("count", [10, 2000])
async def test_pop_item_issues_one_read_and_at_most_one_delete_whatever_the_size(
    opened_store: EngravaSessionStore, count: int
) -> None:
    """``pop_item()`` issues one read and at most one delete, whatever the session's size.

    Expected: exactly one read and at most one delete, whatever the
    session's size.
    Source: the adapter's documented statement-count invariant.
    """
    session = opened_store.session(f"tripwire-pop-{count}")
    await _fill(session, count)

    core = opened_store._core
    assert core is not None
    calls = _spy_core(core)

    popped = await session.pop_item()
    assert popped is not None
    assert len(calls["execute_mindql"]) == 1
    assert len(calls["delete_thought"]) <= 1


@pytest.mark.parametrize("count", [10, 2000])
async def test_clear_session_issues_one_read_and_one_delete_per_item(
    opened_store: EngravaSessionStore, count: int
) -> None:
    """``clear_session()`` issues one read and exactly one delete per item of the session.

    Expected: exactly one read and exactly one delete per item.
    Source: the adapter's documented statement-count invariant.
    """
    session = opened_store.session(f"tripwire-clear-{count}")
    await _fill(session, count)

    core = opened_store._core
    assert core is not None
    calls = _spy_core(core)

    await session.clear_session()
    assert len(calls["execute_mindql"]) == 1
    assert len(calls["delete_thought"]) == count


# --- Time tripwire, narrowed to gross superlinear work ------------------------------------


def _median_timed(fn_calls: list[float]) -> float:
    return statistics.median(fn_calls)


async def _build_store(
    tmp_path: Path, name: str, count: int
) -> tuple[EngravaSessionStore, EngravaSession]:
    store_dir = tmp_path / name
    store_dir.mkdir(exist_ok=True)
    config_path = write_config(store_dir)
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    session = store.session("timed")
    await _fill(session, count)
    return store, session


async def test_get_items_time_ratio_stays_within_the_ceiling(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """``get_items()`` at 2000 items over the same at 100 stays within the time ceiling.

    Expected: the measured time ratio stays at or below the ceiling.
    Source: the adapter's documented time tripwire, narrowed to
    catching gross, Python-level superlinear work in the read path --
    not a general performance guarantee.
    """
    store_small, session_small = await _build_store(tmp_path, "small", 100)
    store_large, session_large = await _build_store(tmp_path, "large", 2000)
    try:
        # One untimed warm-up read each, then the median of several timed ones.
        await session_small.get_items()
        await session_large.get_items()

        small_times: list[float] = []
        large_times: list[float] = []
        for _ in range(_TIMED_READS):
            start = time.perf_counter()
            await session_small.get_items()
            small_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            await session_large.get_items()
            large_times.append(time.perf_counter() - start)

        small_median = _median_timed(small_times)
        large_median = _median_timed(large_times)
        ratio = large_median / small_median if small_median > 0 else float("inf")
        # Measured values, per the module's own requirement -- not a new
        # assertion, the ceiling check right after is unchanged.
        record_property("get_items_ratio", ratio)
        record_property("get_items_small_median_seconds", small_median)
        record_property("get_items_large_median_seconds", large_median)
        assert ratio <= _TIME_RATIO_CEILING, (small_median, large_median, ratio)
    finally:
        await asyncio.to_thread(store_small.close)
        await asyncio.to_thread(store_large.close)


async def test_pop_item_time_ratio_stays_within_the_ceiling(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """``pop_item()`` at 2000 items over at 100, each on its own fresh store, within the ceiling.

    Expected: the measured time ratio stays at or below the ceiling.
    Source: the adapter's documented time tripwire, narrowed to
    catching gross, Python-level superlinear work -- not a general
    performance guarantee.
    """

    async def _timed_pop_on_a_fresh_store(name: str, count: int) -> float:
        store, session = await _build_store(tmp_path, name, count)
        try:
            start = time.perf_counter()
            popped = await session.pop_item()
            elapsed = time.perf_counter() - start
            assert popped is not None
            return elapsed
        finally:
            await asyncio.to_thread(store.close)

    # One untimed warm-up pop, each on its own fresh store, then the median
    # of several timed ones -- each also on its own fresh store, since a
    # pop mutates (and a second pop on the same store would not be
    # measuring the same thing twice).
    await _timed_pop_on_a_fresh_store("pop-warmup-small", 100)
    await _timed_pop_on_a_fresh_store("pop-warmup-large", 2000)

    small_times = [
        await _timed_pop_on_a_fresh_store(f"pop-small-{i}", 100) for i in range(_TIMED_READS)
    ]
    large_times = [
        await _timed_pop_on_a_fresh_store(f"pop-large-{i}", 2000) for i in range(_TIMED_READS)
    ]

    small_median = _median_timed(small_times)
    large_median = _median_timed(large_times)
    ratio = large_median / small_median if small_median > 0 else float("inf")
    # Measured values, per the module's own requirement -- not a new
    # assertion, the ceiling check right after is unchanged.
    record_property("pop_item_ratio", ratio)
    record_property("pop_item_small_median_seconds", small_median)
    record_property("pop_item_large_median_seconds", large_median)
    assert ratio <= _TIME_RATIO_CEILING, (small_median, large_median, ratio)


# --- Interleaved sessions, and one large item -----------------------------------------


async def test_many_interleaved_sessions_each_read_back_exactly_their_own_items(
    opened_store: EngravaSessionStore,
) -> None:
    """20 sessions x 50 items interleaved in one store: each reads back exactly its own, in order.

    Expected: each session reads back exactly its own 50 complete
    items, in order -- not only their content.
    Source: the adapter's documented isolation check: one session's
    own writes never leak into another's read.
    """
    session_count = 20
    items_per_session = 50
    sessions = [opened_store.session(f"tripwire-interleave-{i}") for i in range(session_count)]

    # Interleaved: one batch per session, round-robin, not all of one
    # session's items before the next session starts.
    for batch_index in range(items_per_session):
        for session_index, session in enumerate(sessions):
            await session.add_items(
                [{"role": "user", "content": f"s{session_index}-item{batch_index}"}]
            )

    for session_index, session in enumerate(sessions):
        items = await session.get_items()
        assert items == [
            {"role": "user", "content": f"s{session_index}-item{i}"}
            for i in range(items_per_session)
        ]


async def test_a_one_megabyte_item_round_trips_with_a_bounded_essence(
    opened_store: EngravaSessionStore,
) -> None:
    """A 1 MB item round-trips equal, and its own derived essence stays at most 200 characters.

    Expected: the item round-trips equal, and its own derived essence
    stays at most 200 characters regardless of content size.
    Source: the adapter's documented essence contract (the mapping
    stamp never grows with content size).
    """
    session = opened_store.session("tripwire-large-item")
    large_content = "y" * (1024 * 1024)
    item: TResponseInputItem = {"role": "user", "content": large_content}
    await session.add_items([item])

    items = await session.get_items()
    assert items == [item]

    core = opened_store._core
    assert core is not None
    from engrava import MindQLCommand, MindQLQuery

    from engrava_integrations._mapping import SESSION_ITEMS_WHERE_SQL, session_items_where_params

    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=f"SELECT essence FROM thought WHERE {SESSION_ITEMS_WHERE_SQL}",  # noqa: S608
        select_params=session_items_where_params("tripwire-large-item"),
    )
    result = await opened_store._bridge.call(lambda: core.execute_mindql(query))
    assert len(result.rows) == 1
    essence = result.rows[0]["essence"]
    assert isinstance(essence, str)
    assert 1 <= len(essence) <= 200
