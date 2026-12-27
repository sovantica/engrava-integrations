"""``EngravaMemoryService``: one Engrava store, opened once, on the bridge loop."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Self

from engrava import SqliteEngravaCore, load_config
from google.adk.memory.base_memory_service import BaseMemoryService
from typing_extensions import override

from engrava_integrations._bridge import Bridge
from engrava_integrations.google_adk._errors import (
    LifecycleOnEventLoopError,
    MemoryServiceClosedError,
    MemoryServiceDiedError,
    MemoryServiceReentryError,
)
from engrava_integrations.google_adk._store import (
    add_events_to_memory,
    add_memory,
    add_session_to_memory,
    search_memory,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from engrava import EngravaConfig
    from google.adk.events.event import Event
    from google.adk.memory.base_memory_service import SearchMemoryResponse
    from google.adk.memory.memory_entry import MemoryEntry
    from google.adk.sessions.session import Session

logger = logging.getLogger(__name__)


async def _close_core_resource(core: SqliteEngravaCore) -> None:
    """Close a core the open step produced but the service will not keep."""
    await core.close()


class EngravaMemoryService(BaseMemoryService):
    """An Engrava-backed ``BaseMemoryService``, opened once, for its whole life.

    Lifecycle is synchronous only: :meth:`open` / :meth:`close` and plain
    ``with`` -- there is no ``aopen``, no ``aclose``, no ``async with``.
    Every one of the four ``BaseMemoryService`` methods marshals onto the
    service's own bridge loop, so any loop or thread may call them,
    including ADK's own synchronous ``Runner.run`` worker thread. See the
    README for the full lifecycle, disclosure and trust-boundary contract
    (shared, by reference, with the OpenAI Agents SDK session adapter).
    """

    def __init__(self) -> None:
        """Construct an unopened service. Use :meth:`open` instead."""
        self._bridge: Bridge[SqliteEngravaCore] = Bridge(
            closed_error=MemoryServiceClosedError,
            reentry_error=MemoryServiceReentryError,
            event_loop_error=LifecycleOnEventLoopError,
            died_error=MemoryServiceDiedError,
        )
        self._core: SqliteEngravaCore | None = None
        self._max_results = 10

    # -- lifecycle -----------------------------------------------------

    @classmethod
    def open(cls, config_path: str | Path, *, max_results: int = 10) -> EngravaMemoryService:
        """Open a service synchronously, through the factory path.

        On the service's own bridge loop, as one step: open the core
        through ``SqliteEngravaCore.from_config``, then log the
        disclosures. Only once both succeed are calls admitted and the
        service returned. All-or-nothing and interrupt-handling follow
        :class:`~engrava_integrations._bridge.Bridge`'s own contract,
        exactly as the OpenAI Agents SDK session adapter's
        ``EngravaSessionStore.open`` documents it.

        Refuses outright, before doing anything else, when called from any
        service's bridge thread, and otherwise when called from a thread
        that currently has a running event loop.

        Args:
            config_path: Path to the Engrava YAML config this service opens
                through, forwarded verbatim to ``load_config`` and
                ``SqliteEngravaCore.from_config``.
            max_results: The maximum number of memories ``search_memory``
                returns. Must be a positive integer.

        Returns:
            The opened service, ready for use.

        Raises:
            ValueError: If ``max_results`` is not a positive integer.
            MemoryServiceReentryError: If called from a service's own
                bridge thread.
            LifecycleOnEventLoopError: If called from any other thread
                that currently has a running event loop.
            MemoryServiceDiedError: If the bridge's own loop ended
                abnormally during the open step.
            Exception: Whatever ``load_config``, building the bridge's
                loop, ``from_config`` or disclosure raises -- nothing is
                left behind, per the bridge's own all-or-nothing guarantee.

        """
        if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results <= 0:
            msg = f"max_results must be a positive integer, got {max_results!r}"
            raise ValueError(msg)
        service = cls()
        service._max_results = max_results
        service._bridge.check_open_allowed_here()
        config = load_config(config_path)
        service._core = service._bridge.open(
            lambda: SqliteEngravaCore.from_config(config_path),
            lambda core: service._prepare(core, config, config_path),
            _close_core_resource,
        )
        return service

    async def _prepare(
        self, core: SqliteEngravaCore, config: EngravaConfig, config_path: str | Path
    ) -> None:
        """Disclose, before any call is admitted. No ordering seed is needed here."""
        del core
        self._disclose(config, config_path)

    def close(self) -> None:
        """Close synchronously. See ``EngravaSessionStore.close`` for the full contract."""
        self._bridge.close(self._close_core)

    async def _close_core(self) -> None:
        if self._core is not None:
            await self._core.close()

    def __enter__(self) -> Self:
        """Return self; the service is already open by the time ``with`` can use it."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the service on leaving the ``with`` block."""
        self.close()

    def _disclose(self, config: EngravaConfig, config_path: str | Path) -> None:
        """Log the first-use disclosure of the store (startup-profile declaration)."""
        logger.info(
            "Engrava-backed Google ADK memory service opened (config=%s, database=%s)",
            config_path,
            config.database_path,
        )
        self._disclose_embedding_posture(config)
        if config.ttl.default_ttl_seconds is not None:
            logger.warning(
                "This store has a default TTL configured: memory records get an expiry "
                "from it when they are written, and Engrava's TTL cleanup keeps every "
                "record this adapter writes, because all of them are pinned; an expired "
                "memory stays out of search, and adding its session again does not "
                "restore it."
            )

    @staticmethod
    def _disclose_embedding_posture(config: EngravaConfig) -> None:
        """Say when nothing will be embedded on write, saying what that leaves.

        With no provider configured at all (an ordinary setup, logged at
        ``INFO``), nothing embeds a write or a search query (this adapter
        passes no query vector of its own), so no search uses vectors, not
        even ones an earlier provider wrote. With a provider configured but
        ``auto_embed`` off (logged at ``WARNING``: the configuration says one
        thing and the store does another), a write never calls the provider:
        a *new* memory is written without a vector, and an update leaves any
        vector a memory already has untouched -- ``update_thought`` neither
        deletes it nor refreshes it when ``auto_embed`` is off, regardless of
        whether the text itself changed -- so a memory whose text changes can
        be left with a stale one. The messages point to Engrava's embeddings
        guide rather than listing steps: how a record comes to have a vector
        depends on more than these two settings.
        """
        embeddings = config.embeddings
        if embeddings is None or embeddings.provider is None:
            logger.info(
                "Memories are not embedded on write for this store, and no search "
                "query is embedded either: no embedding provider is configured, so "
                "no search uses vectors. See Engrava's embeddings guide."
            )
        elif not embeddings.auto_embed:
            logger.warning(
                "New and changed memories are not re-embedded for this store: "
                "auto_embed is off, so a write never calls the provider. A new "
                "memory is written without a vector, and an update leaves any "
                "vector a memory already has untouched, so a memory whose text "
                "changes can be left with a stale one. See Engrava's embeddings "
                "guide."
            )

    def _core_or_raise(self) -> SqliteEngravaCore:
        """Return the open core, or raise before any bridge call if there is none.

        Reachable two ways: an instance constructed directly (bypassing
        :meth:`open`, which is the only path that ever sets ``self._core``)
        has it ``None`` from the start, and every public method checks
        here first, before touching the bridge at all; a closed instance
        is instead caught by the shared bridge's own call-after-close
        path, which this check never races with since nothing runs
        between ``close()`` returning and the next call.
        """
        if self._core is None:
            msg = "the store is closed"
            raise MemoryServiceClosedError(msg)
        return self._core

    # -- BaseMemoryService ------------------------------------------------

    @override
    async def add_session_to_memory(self, session: Session) -> None:
        """Add a whole session's events to memory. See ``BaseMemoryService`` for the contract.

        As google-adk 2.14's own memory services do, the events a rewind
        took back are not stored, and the records an earlier call stored
        for them are deleted.

        Raises:
            MemoryWriteVetoedError: If the store refuses one of those
                deletes; nothing of the call is stored.

        """
        core = self._core_or_raise()
        await self._bridge.call(
            lambda: add_session_to_memory(
                core,
                app_name=session.app_name,
                user_id=session.user_id,
                events=session.events,
                session_id=session.id,
            )
        )

    @override
    async def add_events_to_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        events: Sequence[Event],
        session_id: str | None = None,
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Add an explicit delta of events to memory. See the base class for the full contract.

        ``custom_metadata`` is accepted and ignored in this version, as
        ``SqliteMemoryService`` does.
        """
        del custom_metadata
        core = self._core_or_raise()
        await self._bridge.call(
            lambda: add_events_to_memory(
                core,
                app_name=app_name,
                user_id=user_id,
                events=events,
                session_id=session_id,
            )
        )

    @override
    async def add_memory(
        self,
        *,
        app_name: str,
        user_id: str,
        memories: Sequence[MemoryEntry],
        custom_metadata: Mapping[str, object] | None = None,
    ) -> None:
        """Add explicit memory entries directly. See the base class for the full contract.

        The call-level ``custom_metadata`` is accepted and ignored, as
        ``SqliteMemoryService`` does -- each entry's own ``custom_metadata``
        field is stored.
        """
        del custom_metadata
        core = self._core_or_raise()
        await self._bridge.call(
            lambda: add_memory(core, app_name=app_name, user_id=user_id, memories=memories)
        )

    @override
    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
        """Search memories scoped to ``app_name`` and ``user_id``. See the base class."""
        core = self._core_or_raise()
        max_results = self._max_results
        return await self._bridge.call(
            lambda: search_memory(
                core, app_name=app_name, user_id=user_id, query=query, max_results=max_results
            )
        )
