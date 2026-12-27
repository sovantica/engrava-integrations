"""``EngravaStore``: one Engrava store, opened once, behind LangGraph's ``BaseStore``."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Self

from engrava import SqliteEngravaCore, load_config
from langgraph.store.base import BaseStore
from typing_extensions import override

from engrava_integrations._bridge import Bridge
from engrava_integrations.langgraph import _batch
from engrava_integrations.langgraph._errors import (
    StoreClosedError,
    StoreDiedError,
    StoreOnEventLoopError,
    StoreReentryError,
    UnsupportedStoreConfigurationError,
)

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from engrava import EngravaConfig
    from langgraph.store.base import Op, Result

logger = logging.getLogger(__name__)

#: Under the 999 variables Engrava assumes per statement, the bound this
#: adapter's own search configuration check enforces at open: the source
#: filter (graph-expansion ids + one expiry + up to 68 filter parameters
#: for the deepest prefix = 968) and the reflection lookup that follows
#: (the ranking arms' at most 100 candidates -- two arms of 50, which the
#: ranking window's own ceiling keeps on every engrava in range -- + the
#: same ids = 999) both stay inside the limit exactly when the expansion
#: product stays at or below this bound.
_MAX_GRAPH_EXPANSION_PRODUCT = 899


async def _close_core_resource(core: SqliteEngravaCore) -> None:
    """Close a core the open step produced but the store will not keep."""
    await core.close()


def _has_running_loop() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


class EngravaStore(BaseStore):
    """An Engrava-backed ``BaseStore``, opened once, for its whole life.

    Lifecycle is synchronous only: :meth:`open` / :meth:`close` and plain
    ``with`` -- there is no ``aopen``, no ``aclose``, no ``async with``.
    Both ``batch`` (sync) and ``abatch`` (async) marshal onto the store's
    own bridge loop, so either may be called from any thread or loop,
    including a graph's own synchronous worker-thread execution. See the
    project README for the full lifecycle, disclosure and trust-boundary
    contract (shared, by reference, with the other two adapters in this
    package).

    ``supports_ttl`` is ``False``: this store has no LangGraph-level TTL
    of its own (see the README for what that means and what still
    applies).
    """

    def __init__(self) -> None:
        """Construct an unopened store. Use :meth:`open` instead."""
        self._bridge: Bridge[SqliteEngravaCore] = Bridge(
            closed_error=StoreClosedError,
            reentry_error=StoreReentryError,
            event_loop_error=StoreOnEventLoopError,
            died_error=StoreDiedError,
        )
        self._core: SqliteEngravaCore | None = None
        self._index_fields: list[str] = ["$"]
        self._collapse_pool_factor: int = 4

    # -- lifecycle -----------------------------------------------------

    @classmethod
    def open(
        cls, config_path: str | Path, *, index_fields: list[str] | None = None
    ) -> EngravaStore:
        """Open a store synchronously, through the factory path.

        On the store's own bridge loop, as one step: open the core
        through ``SqliteEngravaCore.from_config``, check the host's
        search configuration is one this adapter supports, then log the
        startup disclosure. Only once every step succeeds are calls
        admitted and the store returned. All-or-nothing and
        interrupt-handling follow
        :class:`~engrava_integrations._bridge.Bridge`'s own contract,
        exactly as the other two adapters in this package document it.

        Refuses outright, before doing anything else, when called from
        any store's bridge thread, and otherwise when called from a
        thread that currently has a running event loop.

        Args:
            config_path: Path to the Engrava YAML config this store opens
                through, forwarded verbatim to ``load_config`` and
                ``SqliteEngravaCore.from_config``.
            index_fields: The store's own default index paths for a put
                whose own ``index`` is ``None``. ``None`` (the default)
                means ``["$"]`` -- the whole value -- matching
                LangGraph's own stores.

        Returns:
            The opened store, ready for use.

        Raises:
            StoreReentryError: If called from a store's own bridge thread.
            StoreOnEventLoopError: If called from any other thread that
                currently has a running event loop.
            StoreDiedError: If the bridge's own loop ended abnormally
                during the open step.
            UnsupportedStoreConfigurationError: If the host's search
                configuration could cause the adapter's own statements to
                exceed Engrava's bound on bound ids per statement.
            Exception: Whatever ``load_config``, building the bridge's
                loop or ``from_config`` raises -- nothing is left behind,
                per the bridge's own all-or-nothing guarantee.

        """
        store = cls()
        store._index_fields = list(index_fields) if index_fields is not None else ["$"]
        store._bridge.check_open_allowed_here()
        config = load_config(config_path)
        _check_supported_configuration(config)
        store._collapse_pool_factor = config.search.collapse_pool_factor
        store._core = store._bridge.open(
            lambda: SqliteEngravaCore.from_config(config_path),
            lambda core: store._prepare(core, config, config_path),
            _close_core_resource,
        )
        return store

    async def _prepare(
        self, core: SqliteEngravaCore, config: EngravaConfig, config_path: str | Path
    ) -> None:
        """Disclose, before any call is admitted. No ordering seed is needed here."""
        del core
        self._disclose(config, config_path)

    def close(self) -> None:
        """Close synchronously: drain admitted calls, then close the core.

        See the other adapters' own ``close()`` for the full contract
        (shared, by reference): refuses on the store's own bridge thread
        or any thread with a running event loop; a later call drains to
        the same outcome.
        """
        self._bridge.close(self._close_core)

    async def _close_core(self) -> None:
        if self._core is not None:
            await self._core.close()

    def __enter__(self) -> Self:
        """Return self; the store is already open by the time ``with`` can use it."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the store on leaving the ``with`` block."""
        self.close()

    def _disclose(self, config: EngravaConfig, config_path: str | Path) -> None:
        """Log the first-use startup disclosure (config, database, TTL and embedding posture)."""
        logger.info(
            "Engrava-backed LangGraph store opened (config=%s, database=%s, index_fields=%s)",
            config_path,
            config.database_path,
            self._index_fields,
        )
        self._disclose_embedding_posture(config)
        if config.ttl.default_ttl_seconds is not None:
            logger.warning(
                "This store has a default TTL configured: items get an expiry from it "
                "when they are written, and Engrava's TTL cleanup keeps every record "
                "this adapter writes, because all of them are pinned; an expired item "
                "stays absent, and its row stays until it is overwritten or deleted."
            )

    @staticmethod
    def _disclose_embedding_posture(config: EngravaConfig) -> None:
        """Say when nothing will be embedded on write, saying what that leaves.

        No provider configured is an ordinary setup and is logged at ``INFO``;
        a provider with ``auto_embed`` off is a ``WARNING``.
        """
        embeddings = config.embeddings
        if embeddings is None or embeddings.provider is None:
            logger.info(
                "Items are not embedded on write for this store, and no search "
                "query is embedded either: no embedding provider is configured, so "
                "no search uses vectors. See Engrava's embeddings guide."
            )
        elif not embeddings.auto_embed:
            logger.warning(
                "New and changed items are not re-embedded for this store: "
                "auto_embed is off, so a write never calls the provider. A new "
                "item is written without a vector, and a put over a live item "
                "leaves any vector it already has untouched, so an item whose "
                "text changes can be left with a stale one. See Engrava's "
                "embeddings guide."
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
            raise StoreClosedError(msg)
        return self._core

    # -- BaseStore --------------------------------------------------------

    @override
    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Run a whole batch synchronously. See the module/class docstrings for the contract.

        Raises:
            StoreOnEventLoopError: If called from a thread -- other than
                the store's own bridge thread -- that currently has a
                running event loop; blocking that loop here would stall
                it, so this is refused before admission, naming
                :meth:`abatch` as the alternative.
            StoreReentryError: If called from the store's own bridge
                thread.
            StoreClosedError: If the store is closed.
            StoreDiedError: If the bridge's own loop has ended.
            InvalidStoreOperationError: If any op fails validation; no
                statement reaches the store.
            StoreWriteVetoedError: If the store itself refuses to remove
                a row a delete or a replace targets; nothing of the batch
                is stored (see that error's own docstring for a rollback
                that itself fails).
            ConnectionQuarantinedError: engrava's own error, once a batch
                whose rollback failed has quarantined the store; the store
                must be replaced.

        """
        core = self._core_or_raise()
        if not self._bridge.on_bridge_thread() and _has_running_loop():
            msg = (
                "sync batch() was called from a thread with a running event loop; "
                "use abatch() instead"
            )
            raise StoreOnEventLoopError(msg)
        ops_list = list(ops)
        return self._bridge.call_sync(lambda: self._run(core, ops_list))

    @override
    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Run a whole batch from any loop. See the module/class docstrings for the contract.

        Raises:
            StoreReentryError: If called from the store's own bridge
                thread.
            StoreClosedError: If the store is closed.
            StoreDiedError: If the bridge's own loop has ended.
            InvalidStoreOperationError: If any op fails validation; no
                statement reaches the store.
            StoreWriteVetoedError: If the store itself refuses to remove
                a row a delete or a replace targets; nothing of the batch
                is stored (see that error's own docstring for a rollback
                that itself fails).
            ConnectionQuarantinedError: engrava's own error, once a batch
                whose rollback failed has quarantined the store; the store
                must be replaced.

        """
        core = self._core_or_raise()
        ops_list = list(ops)
        return await self._bridge.call(lambda: self._run(core, ops_list))

    async def _run(self, core: SqliteEngravaCore, ops: list[Op]) -> list[Result]:
        return await _batch.run_batch(
            core,
            ops,
            store_index_fields=self._index_fields,
            metadata_max_bytes=_METADATA_MAX_BYTES,
            collapse_pool_factor=self._collapse_pool_factor,
        )


#: Engrava's own hard rejection threshold for serialized metadata (64 KiB),
#: duplicated here so a put that would be rejected is refused up front,
#: with a typed error, rather than lazily inside the write transaction.
_METADATA_MAX_BYTES = 64 * 1024


def _check_supported_configuration(config: EngravaConfig) -> None:
    """Refuse, at open, a host search configuration this adapter's own statements cannot bound.

    Raises:
        UnsupportedStoreConfigurationError: If graph expansion is enabled
            and its own seed count times its per-seed source ceiling
            exceeds the bound this adapter's search statements are sized
            for.

    """
    search = config.search
    if not search.graph_expansion_enabled:
        return
    product = search.graph_expansion_top_n * search.graph_expansion_reflection_source_ceiling
    if product > _MAX_GRAPH_EXPANSION_PRODUCT:
        msg = (
            "this store's search.graph_expansion_top_n "
            f"({search.graph_expansion_top_n}) times "
            "search.graph_expansion_reflection_source_ceiling "
            f"({search.graph_expansion_reflection_source_ceiling}) = {product}, "
            f"which exceeds the supported bound of {_MAX_GRAPH_EXPANSION_PRODUCT}; "
            "lower one of the two settings, or disable graph_expansion_enabled"
        )
        raise UnsupportedStoreConfigurationError(msg)
