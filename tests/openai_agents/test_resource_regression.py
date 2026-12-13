"""A short resource regression: thread and file-descriptor counts, across 30 cycles.

After the one warm-up cycle and the thirty measured ones (open, add, get,
pop, clear, close), the live thread count must be exactly what it was
before any of it started -- no leaked thread. Where the platform exposes
an open file-descriptor count, that must hold too; it is skipped, by name,
on Windows, which exposes no equivalent.
"""

from __future__ import annotations

import asyncio
import gc
import platform
import threading
import time
from pathlib import Path as _Path
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.integration

_CYCLES = 30
_THREAD_SETTLE_TIMEOUT_SECONDS = 5.0


def _open_fd_count() -> int | None:
    """Return the open file-descriptor count, or ``None`` where the platform exposes none."""
    system = platform.system()
    if system == "Linux":
        return len(list(_Path("/proc/self/fd").iterdir()))
    if system == "Darwin":
        return len(list(_Path("/dev/fd").iterdir()))
    return None  # Windows: no equivalent exposed.


def _one_cycle(tmp_path: Path, index: int) -> None:
    """Run one full cycle on the main thread, with no event loop live across it.

    ``open``/``close`` are the adapter's own synchronous lifecycle calls --
    refused only on a thread with a *running* loop, which this one never
    has. Each cycle's own session operations get a fresh ``asyncio.run``,
    which shuts its own default executor down before returning: unlike one
    event loop shared across every cycle (where ``asyncio.to_thread``'s
    lazily-created worker threads never exit while that loop lives), no
    executor worker thread survives past the cycle that created it.
    """
    cycle_dir = tmp_path / f"cycle-{index}"
    cycle_dir.mkdir()
    config_path = write_config(cycle_dir)
    store = EngravaSessionStore.open(config_path)
    try:
        session = store.session("resource-regression")

        async def _session_operations() -> None:
            await session.add_items([{"role": "user", "content": "x"}])
            await session.get_items()
            await session.pop_item()
            await session.add_items([{"role": "user", "content": "y"}])
            await session.clear_session()

        asyncio.run(_session_operations())
    finally:
        store.close()


def _wait_for_thread_count_to_settle(baseline: int, *, timeout: float) -> int:
    """Poll the live thread count until it matches ``baseline`` or ``timeout`` elapses.

    ``store.close()`` already joins the bridge thread (and the closer
    thread, if one was spawned) before it returns, so this is a safety
    margin for anything the interpreter itself is still tearing down after
    that -- never a substitute for those joins, and never a fixed sleep.
    """
    deadline = time.monotonic() + timeout
    count = threading.active_count()
    while count != baseline and time.monotonic() < deadline:
        time.sleep(0.01)
        count = threading.active_count()
    return count


def test_thirty_cycles_leave_no_thread_or_file_descriptor_behind(tmp_path: Path) -> None:
    """30 cycles of open -> add/get/pop/clear -> close leave no thread or file descriptor behind.

    A plain ``def`` with no event loop live across the whole test, each
    cycle's own operations run under their own ``asyncio.run``: unlike
    one loop shared across every cycle, no executor worker thread it
    lazily created can survive into the next cycle and inflate the
    baseline.

    Expected: the live thread count and open file-descriptor count
    after 30 cycles equal the baseline measured before them.
    Source: the adapter's documented lifecycle contract: every bridge
    thread it starts exits on close, and the underlying store's own
    connection is closed with it.
    """
    # One untimed warm-up cycle first, so any one-time setup cost (import
    # machinery, the first connection's own lazy initialization) is not
    # mistaken for a per-cycle leak.
    _one_cycle(tmp_path, -1)
    gc.collect()

    baseline_threads = threading.active_count()
    baseline_fds = _open_fd_count()

    for index in range(_CYCLES):
        _one_cycle(tmp_path, index)

    gc.collect()
    settled_threads = _wait_for_thread_count_to_settle(
        baseline_threads, timeout=_THREAD_SETTLE_TIMEOUT_SECONDS
    )
    assert settled_threads == baseline_threads

    if baseline_fds is None:
        pytest.skip("no open file-descriptor count is exposed on this platform (Windows)")
    assert _open_fd_count() == baseline_fds
