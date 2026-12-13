"""Scale tripwires and a short resource regression.

Writes: a fixed number of adapter-level core calls per added record,
independent of how many records the store already holds. Search: a time
ratio, narrowed to catching gross superlinear work in the read path.
30 open/use/close cycles leave no thread or descriptor behind.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.google_adk import EngravaMemoryService
from tests.conftest import write_config
from tests.google_adk.conftest import make_event, spy_core

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.integration

_TIME_RATIO_CEILING = 60
_TIMED_READS = 5


async def _fill(
    service: EngravaMemoryService,
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    count: int,
    label: str,
) -> None:
    batch_size = 100
    for start in range(0, count, batch_size):
        batch = [
            make_event(f"{label} payload", event_id=f"{label}-{i}")
            for i in range(start, min(start + batch_size, count))
        ]
        await service.add_events_to_memory(
            app_name=app_name, user_id=user_id, events=batch, session_id=session_id
        )


class TestFixedCoreCallsPerAddedRecord:
    """Expected: the number of core calls an add issues scales with the batch, not the store size.

    Source: the adapter's documented statement-count invariant.
    """

    @pytest.mark.parametrize("existing_count", [0, 500])
    async def test_adding_ten_new_records_issues_the_same_number_of_core_calls(
        self, opened_memory_service: EngravaMemoryService, existing_count: int
    ) -> None:
        """Expected: Adding ten new records issues the same number of core calls.

        Source: the adapter's documented statement-count invariant.
        """
        await _fill(
            opened_memory_service,
            app_name="app1",
            user_id="user1",
            session_id="s1",
            count=existing_count,
            label="existing",
        )
        core = opened_memory_service._core
        assert core is not None
        calls = spy_core(core)
        new_events = [make_event(f"fresh payload {i}", event_id=f"fresh-{i}") for i in range(10)]
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=new_events, session_id="s1"
        )
        # One batched existing-row read, then one bulk_store for all ten
        # inserts -- regardless of how many records the store already held.
        assert len(calls["execute_mindql"]) == 1
        assert len(calls["bulk_store"]) == 1
        assert len(calls["update_thought"]) == 0


class TestSearchTimeRatio:
    """Expected: the measured time ratio stays at or below the ceiling.

    Source: the adapter's documented time tripwire, narrowed to
    catching gross, Python-level superlinear work in the read path --
    not a general performance guarantee. The named counter-state this
    ceiling is sized to catch is a quadratic scan over the full
    in-scope candidate set (for example, a stray extra read that lists
    every scoped id and then does pairwise work over them) -- it scales
    with the real in-scope population, not with the final, truncated
    result count. A reorder confined to the already-decoded,
    ``max_results``-bounded page is a *different* counter-state this
    particular test does not reach: engrava's own FTS arm cannot be
    asked, through this adapter's public ``recall()``, for more
    candidates than its own fixed default budget (50) before the final
    truncation, so the decoded page itself never grows past that no
    matter how large the in-scope population or ``max_results`` is --
    confirmed by measurement, not assumed.
    """

    @staticmethod
    async def _build_service(
        tmp_path: Path, name: str, in_scope: int, out_of_scope: int
    ) -> EngravaMemoryService:
        store_dir = tmp_path / name
        store_dir.mkdir()
        config_path = write_config(store_dir)
        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
        await _fill(
            service,
            app_name="target-app",
            user_id="target-user",
            session_id="s1",
            count=in_scope,
            label="ratioprobe",
        )
        await _fill(
            service,
            app_name="other-app",
            user_id="other-user",
            session_id="s1",
            count=out_of_scope,
            label="ratioprobe",
        )
        return service

    async def test_search_time_ratio_stays_within_the_ceiling(
        self, tmp_path: Path, record_property: Callable[[str, object], None]
    ) -> None:
        """Expected: Search time ratio stays within the ceiling.

        Source: the adapter's documented time tripwire, narrowed to catching gross,
        superlinear work in the read path -- not a general performance guarantee. The named
        counter-state this ceiling is sized to catch is a quadratic scan over the full in-scope
        candidate set, not a reorder confined to the already-decoded page (see this class's own
        docstring for why the latter is unreachable through this adapter's public ``recall()``).
        """
        small = await self._build_service(tmp_path, "small", 100, 200)
        large = await self._build_service(tmp_path, "large", 2000, 200)
        try:
            await small.search_memory(
                app_name="target-app", user_id="target-user", query="ratioprobe"
            )
            await large.search_memory(
                app_name="target-app", user_id="target-user", query="ratioprobe"
            )

            small_times: list[float] = []
            large_times: list[float] = []
            for _ in range(_TIMED_READS):
                start = time.perf_counter()
                await small.search_memory(
                    app_name="target-app", user_id="target-user", query="ratioprobe"
                )
                small_times.append(time.perf_counter() - start)
                start = time.perf_counter()
                await large.search_memory(
                    app_name="target-app", user_id="target-user", query="ratioprobe"
                )
                large_times.append(time.perf_counter() - start)

            small_median = statistics.median(small_times)
            large_median = statistics.median(large_times)
            ratio = large_median / small_median if small_median > 0 else float("inf")
            record_property("search_ratio", ratio)
            record_property("search_small_median_seconds", small_median)
            record_property("search_large_median_seconds", large_median)
            assert ratio <= _TIME_RATIO_CEILING, (small_median, large_median, ratio)
        finally:
            await asyncio.to_thread(small.close)
            await asyncio.to_thread(large.close)


def _one_resource_cycle(tmp_path: Path, index: int) -> None:
    """Run one full cycle on the main thread, with no event loop live across it.

    Each cycle gets its own ``asyncio.run``, which shuts its own default
    executor down before returning -- unlike one event loop shared across
    every cycle, where ``asyncio.to_thread``'s lazily-created worker
    threads never exit while that loop lives, and so inflate the count
    this test measures.
    """
    cycle_dir = tmp_path / f"cycle-{index}"
    cycle_dir.mkdir()
    config_path = write_config(cycle_dir)
    service = EngravaMemoryService.open(config_path)
    try:

        async def _operations() -> None:
            event = make_event("resource cycle text", event_id="cycle-event")
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
            await service.search_memory(app_name="app1", user_id="user1", query="resource")

        asyncio.run(_operations())
    finally:
        service.close()


def _open_fd_count() -> int | None:
    """Count this process's own open file descriptors, or ``None`` where that is not available.

    ``/proc/self/fd`` (Linux) and ``/dev/fd`` (macOS/BSD) both list one
    entry per open descriptor as a directory listing; Windows has
    neither, so this is a named platform gate, not a silent skip.
    """
    import sys

    if sys.platform not in ("linux", "darwin"):
        return None
    from pathlib import Path as _Path

    fd_dir = _Path("/proc/self/fd") if sys.platform == "linux" else _Path("/dev/fd")
    return sum(1 for _ in fd_dir.iterdir())


def test_thirty_cycles_leave_no_thread_behind(tmp_path: Path) -> None:
    """30 open/use/close cycles, after one warm-up cycle, leave no thread or descriptor behind.

    Expected: the live thread count, and (on Linux/macOS) the open file
    descriptor count, after 30 cycles equal the baseline measured before
    them.
    Source: the adapter's documented lifecycle contract: every bridge
    thread it starts exits on close, and every resource (the database
    connection included) it opens is closed with it.
    """
    import gc
    import threading

    _one_resource_cycle(tmp_path, -1)  # warm-up
    gc.collect()
    baseline_threads = threading.active_count()
    baseline_fds = _open_fd_count()

    for index in range(30):
        _one_resource_cycle(tmp_path, index)

    gc.collect()
    deadline = time.monotonic() + 5
    count = threading.active_count()
    fd_count = _open_fd_count()
    while count != baseline_threads or fd_count != baseline_fds:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
        count = threading.active_count()
        fd_count = _open_fd_count()
    assert count == baseline_threads
    assert fd_count == baseline_fds
