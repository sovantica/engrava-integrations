"""``EngravaSessionStore``: one engrava store, opened once, on the bridge loop."""

from __future__ import annotations

import json
import logging
import time
from typing import TYPE_CHECKING, Any, Final, Self, TypeVar, cast
from uuid import uuid4

from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
    load_config,
)

from engrava_integrations._bridge import Bridge
from engrava_integrations._mapping import (
    ALL_SESSION_ITEMS_WHERE_SQL,
    NAMESPACE_KEY,
    ORDER_JSON_EXPR,
    SESSION_ITEMS_WHERE_SQL,
    SOURCE_LABEL,
    all_session_items_where_params,
    derive_essence,
    encode_content,
    session_item_metadata,
    session_items_where_params,
)
from engrava_integrations.openai_agents._errors import (
    InvalidSessionIdError,
    LifecycleOnEventLoopError,
    SessionReentryError,
    SessionStoreClosedError,
    SessionStoreDiedError,
    SessionWriteVetoedError,
)
from engrava_integrations.openai_agents._session import EngravaSession

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    from agents import TResponseInputItem
    from agents.memory import SessionSettings
    from engrava import EngravaConfig

#: One MindQL SELECT-passthrough result row: an ordered ``{column: value}``
#: mapping, exactly as ``engrava.MindQLResult.rows`` defines it.
MindQLRow = dict[str, object]

T = TypeVar("T")

logger = logging.getLogger(__name__)

#: Allocated to every ``ThoughtRecord`` before it has a real ordering key:
#: construction and validation happen with this in place, and only
#: afterward -- once the whole batch has validated without raising -- does
#: a separate, synchronous step replace it with the real key. Never itself
#: a real key (every real key is either a positive wall-clock nanosecond
#: reading or one past the running counter, both always >= 1).
_PLACEHOLDER_ORDER: Final[int] = 0

# Every fragment below is built from fixed module constants (never caller
# input), and every actual value a caller supplies (session id, window size)
# travels as a bound `?` parameter via `_select()` / `execute_mindql`, never
# interpolated -- so this is not the string-built, caller-shaped query S608
# warns about. noqa'd at each site rather than module-wide so a future
# genuinely-interpolated query is not silently exempted too.
_SELECT_ASCENDING_SQL = (
    f"SELECT thought_id, content FROM thought WHERE {SESSION_ITEMS_WHERE_SQL} "  # noqa: S608
    f"ORDER BY {ORDER_JSON_EXPR} ASC, thought_id ASC"
)
_SELECT_DESCENDING_WINDOW_SQL = (
    f"SELECT thought_id, content FROM thought WHERE {SESSION_ITEMS_WHERE_SQL} "  # noqa: S608
    f"ORDER BY {ORDER_JSON_EXPR} DESC, thought_id DESC LIMIT ?"
)
_SELECT_NEWEST_SQL = (
    f"SELECT thought_id, content FROM thought WHERE {SESSION_ITEMS_WHERE_SQL} "  # noqa: S608
    f"ORDER BY {ORDER_JSON_EXPR} DESC, thought_id DESC LIMIT 1"
)
_SELECT_IDS_SQL = f"SELECT thought_id FROM thought WHERE {SESSION_ITEMS_WHERE_SQL}"  # noqa: S608
_SELECT_STORE_MAX_ORDER_SQL = (
    f"SELECT MAX({ORDER_JSON_EXPR}) AS max_order "  # noqa: S608
    f"FROM thought WHERE {ALL_SESSION_ITEMS_WHERE_SQL}"
)


def _validate_session_id(session_id: str) -> None:
    """Raise :class:`InvalidSessionIdError` for an empty or non-UTF-8 session id.

    It would otherwise fail as a bound SQL parameter on first use -- the same
    point the SDK's own ``SQLiteSession`` fails at.
    """
    if not session_id:
        msg = "session_id must not be empty"
        raise InvalidSessionIdError(msg)
    try:
        session_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        msg = "session_id must be encodable as UTF-8"
        raise InvalidSessionIdError(msg) from exc


async def _close_core_resource(core: SqliteEngravaCore) -> None:
    """Close a core the open step produced but the store will not keep."""
    await core.close()


class EngravaSessionStore:
    """Owns exactly one Engrava store, opened once, for its whole life.

    Sessions are cheap views: call :meth:`session` as many times as needed,
    for the same session id or a different one each time; they all share
    this store and its bridge. Lifecycle is synchronous only: :meth:`open` /
    :meth:`close` and plain ``with``. There is no ``aopen``, no ``aclose``,
    and no ``async with`` -- see the README for how an async program uses a
    synchronous lifecycle without blocking its own loop.
    """

    def __init__(self) -> None:
        """Construct an unopened store. Use :meth:`open` instead."""
        self._bridge: Bridge[SqliteEngravaCore] = Bridge(
            closed_error=SessionStoreClosedError,
            reentry_error=SessionReentryError,
            event_loop_error=LifecycleOnEventLoopError,
            died_error=SessionStoreDiedError,
        )
        self._core: SqliteEngravaCore | None = None
        self._last_assigned = 0

    # -- lifecycle -----------------------------------------------------

    @classmethod
    def open(cls, config_path: str | Path) -> EngravaSessionStore:
        """Open a store synchronously, through the factory path.

        On the store's own bridge loop, as one step: open the core through
        ``SqliteEngravaCore.from_config``, seed the ordering counter, and log
        the disclosures. Only once all three succeed are calls admitted and
        the store returned.

        All-or-nothing, for every ordinary failure: if any of those steps
        fails -- or the bridge's loop refuses the open step, or the step ends
        cancelled -- the core is closed if one was opened, the bridge is shut
        down and its thread joined, and the original failure is raised -- a
        failed open leaves no bridge thread behind. **The one exception:** if
        closing the just-opened core itself raises, or ends in cancellation
        (for instance ``ConnectionQuarantinedError``, with the core's own
        physical close still running on the bridge loop), the failed attempt
        is retained exactly like a raising :meth:`close` -- its loop keeps
        running, so that pending close is never cut short -- and the
        *original* failure is still the one raised, with the cleanup's own
        outcome attached to it as a note (:meth:`BaseException.add_note`).

        **Interrupts carry no recovery guarantee.** A ``KeyboardInterrupt`` or
        ``SystemExit`` in the caller's wait, or while the open step is being
        handed to the bridge's loop, is re-raised at once as itself; the bridge
        then tries, best effort, to finish the attempt on its own -- it waits
        for the open step, closes the core if one was produced, and shuts
        itself down (or retains itself under the rule above). An interrupt
        can land on any bytecode, so this can fail, and whatever is not
        reclaimed stays until the process exits.

        Refuses outright, before doing anything else -- no config read, no
        bridge thread started -- when called from any store's bridge thread
        (a collaborator opening a store), and otherwise when called from a
        thread that currently has a running event loop.

        Args:
            config_path: Path to the Engrava YAML config this store opens
                through, forwarded verbatim to ``load_config`` and
                ``SqliteEngravaCore.from_config``.

        Returns:
            The opened store, ready for :meth:`session`.

        Raises:
            SessionReentryError: If called from a store's own bridge thread.
            LifecycleOnEventLoopError: If called from any other thread that
                currently has a running event loop.
            SessionStoreDiedError: If the bridge's own loop ended
                abnormally during the open step.
            Exception: Whatever ``load_config``, building the bridge's loop,
                ``from_config``, the seed read or disclosure raises --
                nothing is left behind, except as the one exception above
                describes.
            KeyboardInterrupt: SystemExit: If this call's own wait for the
                open step was interrupted -- re-raised as is; see above.

        """
        store = cls()
        store._bridge.check_open_allowed_here()
        config = load_config(config_path)
        store._core = store._bridge.open(
            lambda: SqliteEngravaCore.from_config(config_path),
            lambda core: store._prepare(core, config, config_path),
            _close_core_resource,
        )
        return store

    async def _prepare(
        self, core: SqliteEngravaCore, config: EngravaConfig, config_path: str | Path
    ) -> None:
        """Seed ordering, then disclose -- both before any call is admitted."""
        await self._seed_last_assigned(core)
        self._disclose(config, config_path)

    async def _seed_last_assigned(self, core: SqliteEngravaCore) -> None:
        """Raise ``_last_assigned`` to the maximum ``order`` stored anywhere in this file.

        Once, at open, over every session-item record regardless of session
        -- not a per-session read before each session's own first write, which
        would need an unbounded set of seen sessions and an ``await`` before
        every batch's key allocation. The store-wide read is strictly
        stronger: whichever session a wall clock stepping backwards would
        threaten, this has already raised the floor past it.
        """
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=_SELECT_STORE_MAX_ORDER_SQL,
            select_params=all_session_items_where_params(),
        )
        async with core.suspend_auto_commit():
            result = await core.execute_mindql(query)
        value = result.rows[0].get("max_order") if result.rows else None
        if isinstance(value, int) and value > self._last_assigned:
            self._last_assigned = value

    def close(self) -> None:
        """Close the store synchronously.

        The first call starts a dedicated closer thread that drains every
        admitted call -- already running, or still queued -- to completion
        (nothing admitted is cancelled), closes the underlying store on the
        bridge loop, then tears the bridge's loop down and joins its thread;
        every call, first or later, waits until that sequence has finished,
        cleanup included. If the operating system cannot provide the closer
        thread, the first call runs the same sequence on its own thread. An
        interrupt (``KeyboardInterrupt``, ``SystemExit``) in a caller's wait
        is re-raised to that caller at once; the closer thread carries on,
        best effort -- interrupts carry no recovery guarantee. One raised on
        the closer thread itself is delivered to the first caller, never
        re-raised on that thread.

        If the underlying store's own close raises, that error reaches the
        first caller as soon as it happens, and the bridge's loop is
        deliberately **left running**, on its daemon thread, for the rest of
        the process -- this never stops it, so it never cuts short whatever
        the store's own close chose to leave running in the background. An
        exception from the loop's own teardown reaches the first caller the
        same way. A concurrent or repeated close waits for the closer thread
        and returns ``None`` without raising its exception again -- with one
        exception, below.

        If the store's own close never ran at all -- the bridge's loop
        refused to run it -- every caller waiting on that close, not only the
        first, gets a ``RuntimeError`` saying the store is still open, and
        that close does not count: calling :meth:`close` again tries again.

        If the bridge's own loop already ended abnormally -- a collaborator
        raised ``KeyboardInterrupt`` or ``SystemExit`` on it, say -- the
        close ends at once without touching the store at all (its connection
        belonged to the dead loop) and raises ``SessionStoreDiedError``,
        chained to whatever ended the loop, to the first caller only.

        Refuses outright, before doing anything else, when called from this
        store's own bridge thread, or from any other thread that currently
        has a running event loop.

        Raises:
            SessionReentryError: If called from this store's own bridge
                thread or loop (a collaborator calling back in).
            LifecycleOnEventLoopError: If called from any other thread that
                currently has a running event loop.
            SessionStoreDiedError: If the bridge's own loop ended for a
                reason other than an ordinary close.
            RuntimeError: If the store's own close never ran; the store is
                still open, and a later call tries again.
            Exception: Whatever the underlying Engrava store's own ``close``
                or the loop's teardown raises -- to the first caller only.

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
        """Log the first-use disclosure of the store."""
        logger.info(
            "Engrava-backed OpenAI Agents SDK session store opened (config=%s, database=%s)",
            config_path,
            config.database_path,
        )
        self._disclose_embedding_posture(config)
        if config.ttl.default_ttl_seconds is not None:
            logger.warning(
                "This store has a default TTL configured: session records get an expiry "
                "from it when they are written, and Engrava's TTL cleanup keeps every "
                "record this adapter writes, because all of them are pinned, so session "
                "history never expires from the session."
            )

    @staticmethod
    def _disclose_embedding_posture(config: EngravaConfig) -> None:
        """Say when nothing will be embedded on write, naming which setting stops it.

        Two configurations reach this, with the same consequence -- session
        records are stored and replayed normally but are written without a
        vector. No provider configured at all is an ordinary setup and is
        logged at ``INFO``; a provider configured with ``auto_embed`` off (so
        it never runs on an ordinary write) is a ``WARNING``, because the
        configuration says one thing and the store does another. The message
        names which one holds and points to Engrava's embeddings guide rather
        than listing steps: how a record comes to have a vector depends on
        more than these two settings.
        """
        embeddings = config.embeddings
        if embeddings is None or embeddings.provider is None:
            logger.info(
                "Session records are not embedded on write for this store (%s): they "
                "are stored and replayed normally but are written without a vector. "
                "See Engrava's embeddings guide.",
                "no embedding provider is configured",
            )
        elif not embeddings.auto_embed:
            logger.warning(
                "Session records are not embedded on write for this store (%s): they "
                "are stored and replayed normally but are written without a vector. "
                "See Engrava's embeddings guide.",
                "auto_embed is off",
            )

    async def _run_session_call(
        self,
        coro_factory: Callable[[], Coroutine[object, object, T]],
    ) -> T:
        """Run one coroutine on this store's bridge loop.

        Called by :class:`~engrava_integrations.openai_agents._session.EngravaSession`
        for each of its four methods. Not public surface: call
        ``store.session(...)`` and use the returned
        :class:`~engrava_integrations.openai_agents._session.EngravaSession`
        instead of calling this directly.
        """
        return await self._bridge.call(coro_factory)

    # -- sessions --------------------------------------------------------

    def session(
        self,
        session_id: str,
        *,
        session_settings: SessionSettings | None = None,
    ) -> EngravaSession:
        """Return a cheap view onto one session's items in this store.

        Args:
            session_id: The ``Session.session_id`` this view reads and
                writes under. Carried verbatim into every record's stamped
                metadata and every read predicate -- never interpreted.
            session_settings: Optional default window applied when a
                caller's own ``get_items`` call does not pass ``limit``.

        Returns:
            A new :class:`~engrava_integrations.openai_agents._session.EngravaSession`
            bound to this store and session id. Calling this again, for the
            same id or a different one, is always cheap -- it shares this
            store's bridge rather than opening anything new.

        Raises:
            InvalidSessionIdError: If ``session_id`` is empty or not
                encodable as UTF-8.

        """
        _validate_session_id(session_id)
        return EngravaSession(session_id, session_settings, self)

    # -- operations, run on the bridge loop via EngravaSession ------------

    def _core_or_raise(self) -> SqliteEngravaCore:
        if self._core is None:  # pragma: no cover -- unreachable once open_gate() has run
            msg = "the store is closed"
            raise SessionStoreClosedError(msg)
        return self._core

    async def _get_items(
        self,
        session_id: str,
        session_settings: SessionSettings | None,
        limit: int | None,
    ) -> list[TResponseInputItem]:
        """Resolve the effective limit, then read inside the read-barrier scope."""
        effective = (
            limit
            if limit is not None
            else (session_settings.limit if session_settings is not None else None)
        )
        core = self._core_or_raise()
        async with core.suspend_auto_commit():
            if effective is None or effective < 0:
                rows = await self._select(core, _SELECT_ASCENDING_SQL, session_id)
                return self._decode_rows(rows)
            if effective == 0:
                return []
            window = effective
            while True:
                rows = await self._select(core, _SELECT_DESCENDING_WINDOW_SQL, session_id, window)
                items = self._decode_rows(list(reversed(rows)))
                if len(items) >= effective:
                    return items[-effective:]
                if len(rows) < window:
                    return items
                window *= 2

    async def _add_items(self, session_id: str, items: list[TResponseInputItem]) -> None:
        """Build and validate every record with a placeholder order, then allocate real keys.

        The ordering is exact, in three synchronous passes, with no
        ``await`` before the last of them has allocated every key -- the
        method's only ``await`` is the one ``bulk_store`` after that: first
        every item is encoded and its essence derived
        (so a non-serializable item raises before any record is even
        considered); second, every ``ThoughtRecord`` is constructed --
        and so validated, since its constructor validates every field --
        with the placeholder order :data:`_PLACEHOLDER_ORDER`, so
        construction and validation are complete before any real key
        exists; third, and only once every record in the batch has
        validated without raising, one synchronous loop allocates the real
        ordering keys and replaces each record's placeholder in place --
        the record itself, frozen, is never reconstructed, only its
        already-validated ``metadata`` dict is mutated. A batch that fails
        to validate, on its first item or its last, never moves
        ``_last_assigned``: no other call on this instance can observe a key
        this batch is not going to keep either.
        """
        core = self._core_or_raise()
        if not items:
            return
        # Pass 1: encode content and derive essence for the whole batch.
        prepared = [(str(uuid4()), derive_essence(item), encode_content(item)) for item in items]
        # Pass 2: construct -- and so validate -- every ThoughtRecord with
        # the placeholder order. No real key is allocated yet.
        records = [
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.NOTE,
                essence=essence,
                content=content,
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source=SOURCE_LABEL,
                pinned=True,
                # engrava's own `MetadataValue` recursive type alias is not
                # exported from its public top-level surface, so it cannot be
                # imported here without reaching into a private module path
                # (forbidden). The dict this builds is a plain `str`/`int`
                # leaf-valued namespace, which is exactly what that alias
                # allows; cast documents the shape rather than widening it.
                metadata=cast(
                    "dict[str, Any]",
                    session_item_metadata(
                        session_id=session_id, thought_id=thought_id, order=_PLACEHOLDER_ORDER
                    ),
                ),
            )
            for thought_id, essence, content in prepared
        ]
        # Pass 3: every record already validated; only now are the real
        # keys allocated, one per record, replacing just the placeholder.
        counter = self._last_assigned
        for record in records:
            order = max(time.time_ns(), counter + 1)
            counter = order
            # `metadata` is a plain dict carrying this module's own
            # namespace (see session_item_metadata) -- always a nested
            # dict at this key, never any other MetadataValue variant --
            # mutated in place rather than reconstructing the (frozen)
            # record.
            record.metadata[NAMESPACE_KEY]["order"] = order  # type: ignore[index]
        self._last_assigned = counter
        await core.bulk_store(records, deduplicate=False)

    async def _pop_item(self, session_id: str) -> TResponseInputItem | None:
        """Select the newest item and delete it; loop past undecodable rows, stop on a veto."""
        core = self._core_or_raise()
        async with core.suspend_auto_commit():
            while True:
                rows = await self._select(core, _SELECT_NEWEST_SQL, session_id)
                if not rows:
                    return None
                thought_id = str(rows[0]["thought_id"])
                content = str(rows[0]["content"])
                deleted = await core.delete_thought(thought_id)
                if not deleted:
                    return None
                try:
                    return cast("TResponseInputItem", json.loads(content))
                except json.JSONDecodeError:
                    logger.warning(
                        "Dropped a session item with undecodable content on pop "
                        "(thought_id=%s, session_id=%s)",
                        thought_id,
                        session_id,
                    )
                    continue

    async def _clear_session(self, session_id: str) -> None:
        """Select every record id of the session, delete each in id order, one transaction.

        A delete the store refuses raises :class:`SessionWriteVetoedError` inside the
        transaction, so the whole clear is rolled back.
        """
        core = self._core_or_raise()
        async with core.suspend_auto_commit():
            rows = await self._select(core, _SELECT_IDS_SQL, session_id)
            for thought_id in sorted(str(row["thought_id"]) for row in rows):
                if not await core.delete_thought(thought_id):
                    msg = f"the store refused to remove thought {thought_id!r}"
                    raise SessionWriteVetoedError(msg)

    # -- shared SQL/decoding helpers --------------------------------------

    async def _select(
        self,
        core: SqliteEngravaCore,
        sql: str,
        session_id: str,
        *extra_params: object,
    ) -> list[MindQLRow]:
        """Run one SELECT passthrough for "items of session S", under the write lock."""
        params = (*session_items_where_params(session_id), *extra_params)
        query = MindQLQuery(command=MindQLCommand.SELECT, raw_sql=sql, select_params=params)
        result = await core.execute_mindql(query)
        return result.rows

    def _decode_rows(self, rows: list[MindQLRow]) -> list[TResponseInputItem]:
        """Decode every row's ``content``, dropping (with a WARNING) one that fails."""
        items: list[TResponseInputItem] = []
        for row in rows:
            content = str(row["content"])
            try:
                items.append(cast("TResponseInputItem", json.loads(content)))
            except json.JSONDecodeError:
                logger.warning(
                    "Skipped a session item with undecodable content (thought_id=%s)",
                    row.get("thought_id"),
                )
        return items
