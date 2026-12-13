"""Fault-injecting hooks for the real-run failed-write tests.

Both classes fire exactly once: on the first thought whose content contains
``INJECTED_FAILURE_MARKER``, then disarm themselves for the rest of the
store's life. Engrava builds a fresh instance of the configured class per
store open (``hooks.class``), and each instance's own ``_armed`` flag is
shared across every per-thought invocation it receives, so a multi-thought
batch that contains the marker more than once still fails only on the first
one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engrava import DefaultEngravaHooks

if TYPE_CHECKING:
    from collections.abc import Sequence

    from engrava import DeriveContext, DerivedRecord, ThoughtRecord

#: Shared with the test module that installs these classes through
#: ``hooks.class``, so both sides of a differential case arm on the same
#: content marker.
INJECTED_FAILURE_MARKER = "injected-failure-marker-7f3a"


class FailBeforeCommitHooks(DefaultEngravaHooks):
    """Raises once, from ``on_store``, before the batch holding the marker commits."""

    def __init__(self) -> None:
        """Start armed; disarmed on first use, per the class docstring."""
        self._armed = True

    async def on_store(self, thought: ThoughtRecord) -> ThoughtRecord:
        """Raise once, on the first marked thought; pass everything else through."""
        if self._armed and INJECTED_FAILURE_MARKER in thought.content:
            self._armed = False
            msg = "injected"
            raise RuntimeError(msg)
        return thought


class FailAfterCommitProducer(DefaultEngravaHooks):
    """Raises once, from ``derive_records``, after the marked source's own commit."""

    def __init__(self) -> None:
        """Start armed; disarmed on first use, per the class docstring."""
        self._armed = True

    async def derive_records(
        self,
        thought: ThoughtRecord,
        ctx: DeriveContext,
    ) -> Sequence[DerivedRecord]:
        """Raise once, on the first marked source thought; derive nothing otherwise."""
        if self._armed and INJECTED_FAILURE_MARKER in thought.content:
            self._armed = False
            msg = "injected"
            raise RuntimeError(msg)
        return []
