"""``EngravaSession``: a cheap, per-session view onto a shared ``EngravaSessionStore``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agents import TResponseInputItem
    from agents.memory import SessionSettings

    from engrava_integrations.openai_agents._store import EngravaSessionStore


class EngravaSession:
    """Satisfies the OpenAI Agents SDK ``Session`` protocol, structurally.

    Every method runs as one coroutine on the owning store's bridge loop: a
    caller may be synchronous, on a worker thread, or on its own event loop,
    and the result is marshalled back to it either way. ``EngravaSession``
    is not constructed directly -- call ``EngravaSessionStore.session(...)``.
    """

    def __init__(
        self,
        session_id: str,
        session_settings: SessionSettings | None,
        store: EngravaSessionStore,
    ) -> None:
        """Bind this view to one session id on one store. See the class docstring.

        Args:
            session_id: The session id this view reads and writes under.
            session_settings: Optional default window for ``get_items``
                when its own ``limit`` argument is not given.
            store: The store this view's four methods are all marshalled
                through.

        """
        self.session_id = session_id
        self.session_settings = session_settings
        self._store = store

    # `EngravaSession` and `EngravaSessionStore` are each other's only
    # collaborator -- a session is a view a store alone constructs (see
    # `EngravaSessionStore.session`) -- so the four calls below deliberately
    # cross the leading-underscore boundary rather than widen the store's
    # public surface with a method only this class should ever call.

    async def get_items(self, limit: int | None = None) -> list[TResponseInputItem]:
        """Retrieve this session's conversation history. See ``Session.get_items``.

        Args:
            limit: The number of most recent items to return, oldest first;
                ``None`` (the default) falls back to ``session_settings``'
                own limit, then to every item. Ignored if negative, the
                same as ``None``.

        Returns:
            The matching items, in chronological order.

        Raises:
            SessionStoreClosedError: If the owning store has already closed.
            SessionReentryError: If called from the store's own bridge
                thread or loop (a collaborator calling back in).
            SessionStoreDiedError: If the store's bridge loop ended
                abnormally, before or during the call.

        """
        return await self._store._run_session_call(  # noqa: SLF001
            lambda: self._store._get_items(  # noqa: SLF001
                self.session_id, self.session_settings, limit
            )
        )

    async def add_items(self, items: list[TResponseInputItem]) -> None:
        """Append items to this session's history. See ``Session.add_items``.

        Args:
            items: The items to append, in order. Every item is validated
                and encoded before any of this call's own keys is
                allocated, so a batch that fails validation never moves
                this store's ordering counter.

        Raises:
            TypeError: If any item is not JSON-serializable. Nothing in the
                batch is written.
            SessionStoreClosedError: If the owning store has already closed.
            SessionReentryError: If called from the store's own bridge
                thread or loop (a collaborator calling back in).
            SessionStoreDiedError: If the store's bridge loop ended
                abnormally, before or during the call.

        """
        await self._store._run_session_call(  # noqa: SLF001
            lambda: self._store._add_items(self.session_id, items)  # noqa: SLF001
        )

    async def pop_item(self) -> TResponseInputItem | None:
        """Remove and return the most recent item. See ``Session.pop_item``.

        Returns:
            The removed item. An item whose content cannot be decoded is
            dropped (logged, not returned) and the next-newest item is
            tried in its place, so a decode failure alone never yields
            ``None`` while an older, valid item remains. ``None`` is
            returned only once the session has no item left to try, or a
            delete trigger vetoed the removal.

        Raises:
            SessionStoreClosedError: If the owning store has already closed.
            SessionReentryError: If called from the store's own bridge
                thread or loop (a collaborator calling back in).
            SessionStoreDiedError: If the store's bridge loop ended
                abnormally, before or during the call.

        """
        return await self._store._run_session_call(  # noqa: SLF001
            lambda: self._store._pop_item(self.session_id)  # noqa: SLF001
        )

    async def clear_session(self) -> None:
        """Clear all items for this session. See ``Session.clear_session``.

        The items are deleted in one transaction. When the store refuses one of
        those deletes, the transaction is rolled back and
        :class:`SessionWriteVetoedError` is raised (see its docstring for a
        rollback that itself fails).

        Raises:
            SessionStoreClosedError: If the owning store has already closed.
            SessionReentryError: If called from the store's own bridge
                thread or loop (a collaborator calling back in).
            SessionStoreDiedError: If the store's bridge loop ended
                abnormally, before or during the call.
            SessionWriteVetoedError: If the store refuses to remove one of
                the items and the clear has been rolled back.

        """
        await self._store._run_session_call(  # noqa: SLF001
            lambda: self._store._clear_session(self.session_id)  # noqa: SLF001
        )
