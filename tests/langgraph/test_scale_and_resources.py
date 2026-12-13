"""Scale and resources: the candidate statement stays bound; no-query search time is near-linear."""

from __future__ import annotations

import statistics
import time
from typing import TYPE_CHECKING

import pytest

from tests.langgraph.conftest import observe_core_access, search_dicts, search_item_dict

if TYPE_CHECKING:
    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration


def test_search_over_200_in_scope_among_2000_out_of_scope_keeps_one_statement(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: searching 200 in-scope items among 2,000 out-of-scope ones reaches the core
    through its transaction scope and exactly one candidate statement -- SQLite runs one
    statement in all -- and returns exactly the 200 in-scope items, complete, in the
    no-query order (one shared instant, so key order).

    Source: "search over 200 items in scope among 2,000 out of scope
    keeps the candidate statement bound." The candidate SELECT carries
    the namespace-prefix scope in its own SQL, so the out-of-scope items
    need no statement of their own. One batch per population, per this
    scale test's own construction convention.
    """
    del batch_clock  # every batch below reads the fixed instant
    from langgraph.store.base import PutOp

    opened_store.batch([PutOp(("out",), f"k{i}", {"n": i}) for i in range(2000)])
    opened_store.batch([PutOp(("in",), f"k{i}", {"n": i}) for i in range(200)])

    with observe_core_access(opened_store) as access:
        results = opened_store.search(("in",), limit=1000)
    assert {
        "calls": access.calls,
        "statement_count": len(access.statements),
        "results": search_dicts(results),
    } == {
        "calls": ["suspend_auto_commit", "execute_mindql"],
        "statement_count": 1,
        "results": [
            search_item_dict(("in",), f"k{i}", {"n": i})
            for i in sorted(range(200), key=lambda i: f"k{i}")
        ],
    }


def _median_search_seconds(store: EngravaStore, namespace: tuple[str, ...], runs: int = 5) -> float:
    timings: list[float] = []
    for _ in range(runs):
        start = time.perf_counter()
        store.search(namespace, limit=10_000)
        timings.append(time.perf_counter() - start)
    return statistics.median(timings)


def test_no_query_search_time_ratio_tripwire_for_1000_vs_100_items(
    opened_store: EngravaStore,
) -> None:
    """Expected: a no-query search over 1,000 items takes at most 20x one over 100 (linear is ~10x).

    Source: "a time-ratio tripwire -- a no-query search over 1,000
    versus 100 in-scope items, the median of 5 timed runs after one
    warm-up each, ratio ceiling 20 (linear work gives about 10)." Each
    population is built in one batch, not thousands of individual puts,
    per this scale test's own documented convention.
    """
    from langgraph.store.base import PutOp

    opened_store.batch([PutOp(("small",), f"k{i}", {"n": i}) for i in range(100)])
    opened_store.batch([PutOp(("large",), f"k{i}", {"n": i}) for i in range(1000)])

    # One warm-up each (cold caches, first statement compile) before timing.
    opened_store.search(("small",), limit=10_000)
    opened_store.search(("large",), limit=10_000)

    small_seconds = _median_search_seconds(opened_store, ("small",))
    large_seconds = _median_search_seconds(opened_store, ("large",))

    ratio = large_seconds / small_seconds if small_seconds > 0 else float("inf")
    assert ratio <= 20, (
        f"no-query search time ratio (1000 vs 100 items) was {ratio:.2f}, "
        f"exceeding the ceiling of 20 (small={small_seconds:.4f}s, large={large_seconds:.4f}s)"
    )


def _open_fd_count() -> int | None:
    """Count this process's own open file descriptors, or ``None`` where that is not available.

    ``/proc/self/fd`` (Linux) and ``/dev/fd`` (macOS/BSD) both list one
    entry per open descriptor as a directory listing; Windows has
    neither, so this is a named platform gate, not a silent skip.
    """
    import sys
    from pathlib import Path as _Path

    if sys.platform not in ("linux", "darwin"):
        return None
    fd_dir = _Path("/proc/self/fd") if sys.platform == "linux" else _Path("/dev/fd")
    return sum(1 for _ in fd_dir.iterdir())


def test_thread_count_returns_to_baseline_after_30_cycles(tmp_path: object) -> None:
    """Expected: after 30 open/close cycles, thread count returns to its pre-cycle baseline.

    Source: "thread and descriptor counts return to baseline after 30
    open/close cycles" -- the thread-count half, kept separate from the
    descriptor-count half below so the two do not share one pass/fail
    outcome: a platform with no descriptor count available cannot hide a
    real thread-count leak behind a vacuous comparison on the other, nor
    the reverse.
    """
    import gc
    import threading
    import time

    from tests.conftest import write_config

    config_path = write_config(tmp_path)  # type: ignore[arg-type]
    from engrava_integrations.langgraph import EngravaStore

    def _one_cycle() -> None:
        store = EngravaStore.open(config_path)
        store.put(("x",), "k", {"v": 1})
        store.close()

    _one_cycle()  # warm-up: one-time allocations should not count against the baseline
    gc.collect()
    baseline_threads = threading.active_count()

    for _ in range(30):
        _one_cycle()

    gc.collect()
    deadline = time.monotonic() + 5
    thread_count = threading.active_count()
    while thread_count != baseline_threads:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
        thread_count = threading.active_count()
    assert thread_count == baseline_threads


def test_descriptor_count_returns_to_baseline_after_30_cycles(tmp_path: object) -> None:
    """Expected: after 30 open/close cycles, open file descriptor count returns to its
    pre-cycle baseline -- on a platform where it can be counted at all.

    Source: same "descriptor counts return to baseline" clause, kept
    separate from the thread-count test above. ``_open_fd_count``
    returns ``None`` on a platform with no descriptor count (named in
    its own docstring); comparing ``None != None`` there would pass
    vacuously with zero real descriptor-count coverage and no visible
    sign that nothing was actually checked -- a named ``pytest.skip``
    makes that platform gap visible in the test report instead of
    silent.
    """
    import gc
    import time

    from tests.conftest import write_config

    baseline_fds = _open_fd_count()
    if baseline_fds is None:
        pytest.skip("no open-file-descriptor count available on this platform (not linux/darwin)")

    config_path = write_config(tmp_path)  # type: ignore[arg-type]
    from engrava_integrations.langgraph import EngravaStore

    def _one_cycle() -> None:
        store = EngravaStore.open(config_path)
        store.put(("x",), "k", {"v": 1})
        store.close()

    _one_cycle()  # warm-up: one-time allocations should not count against the baseline
    gc.collect()
    baseline_fds = _open_fd_count()

    for _ in range(30):
        _one_cycle()

    gc.collect()
    deadline = time.monotonic() + 5
    fd_count = _open_fd_count()
    while fd_count != baseline_fds:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
        fd_count = _open_fd_count()
    assert fd_count == baseline_fds
