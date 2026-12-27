"""A first run with no embedding provider prints nothing to standard error."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests._quiet_open_support import assert_quiet, run_quiet_open

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


def test_open_without_an_embedding_provider_leaves_standard_error_empty(tmp_path: Path) -> None:
    """Expected: a separate process with default logging opens a store whose configuration has
    no embedding provider, closes it, and has written nothing to standard error.

    Source: a missing embedding provider is an ordinary setup, so the adapter logs it at INFO,
    below the level at which Python's last-resort handler prints to the terminal.
    Counter-state: logging that message at WARNING prints it to standard error.
    """
    result = run_quiet_open(
        tmp_path,
        """
from engrava_integrations.google_adk import EngravaMemoryService
service = EngravaMemoryService.open('engrava.yaml')
service.close()
        """,
    )
    assert_quiet(result)
