"""``open``'s own argument validation, ``with`` support, and all-or-nothing open failure."""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING
from unittest import mock

import pytest

from engrava_integrations.google_adk import EngravaMemoryService
from tests.conftest import write_config

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


def _bridge_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "engrava-integrations-bridge"}


@pytest.mark.parametrize("bad_value", [0, -1, 1.5, True, "ten"])
def test_open_rejects_a_non_positive_or_non_integer_max_results(
    tmp_path: Path, bad_value: object
) -> None:
    """Expected: Open rejects a non positive or non integer max results.

    Source: this file's own documented contract.
    """
    config_path = write_config(tmp_path)
    before = _bridge_threads()
    with pytest.raises(ValueError, match="max_results"):
        EngravaMemoryService.open(config_path, max_results=bad_value)  # type: ignore[arg-type]
    # Diffed against a baseline, not asserted empty: an earlier test's own
    # bridge thread may still be alive (for example, an abandoned-open test
    # that documents its leak until process exit), which a global-emptiness
    # assertion would wrongly blame on this test depending on run order.
    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()


async def test_the_store_supports_the_with_statement(config_path: Path) -> None:
    """Expected: The store supports the with statement.

    Source: this file's own documented contract.
    """

    def _open_and_use_as_context_manager() -> threading.Thread:
        before = _bridge_threads()
        with EngravaMemoryService.open(config_path) as service:
            assert service is not None
            (bridge_thread,) = _bridge_threads() - before
        return bridge_thread

    bridge_thread = await asyncio.to_thread(_open_and_use_as_context_manager)
    # Identified by a baseline diff while the store was still open (so it
    # is unambiguously *this* store's own thread, not one some earlier
    # test left running), then joined with a bound after `with` exits.
    await asyncio.to_thread(bridge_thread.join, 5)
    assert not bridge_thread.is_alive()


async def test_a_failure_during_disclosure_leaves_no_bridge_thread_behind(
    config_path: Path,
) -> None:
    """All-or-nothing: a failure after the core opens but before the gate opens cleans up fully.

    Expected: ``open`` raises the disclosure failure, and no bridge
    thread it started is left running.
    Source: the shared bridge's own documented all-or-nothing open
    contract (unchanged, reused from the OpenAI Agents SDK adapter).
    """
    boom = RuntimeError("disclosure failed")
    before = _bridge_threads()
    with (
        mock.patch.object(EngravaMemoryService, "_disclose", side_effect=boom),
        pytest.raises(RuntimeError, match="disclosure failed"),
    ):
        await asyncio.to_thread(EngravaMemoryService.open, config_path)
    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
