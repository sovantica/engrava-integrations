"""Shared pieces of the clear tests: ids in a known order, the thought table, a delete spy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final
from uuid import UUID

from engrava import MindQLCommand, MindQLQuery

from engrava_integrations.openai_agents import _store

if TYPE_CHECKING:
    import pytest
    from engrava import SqliteEngravaCore

    from engrava_integrations.openai_agents import EngravaSessionStore

#: The integer values of the ids the store hands out, in the order it hands them out. Neither
#: ascending nor descending, so a session's thought-id order differs both from its insertion
#: order and from the reverse of it (newest first).
UNSORTED_ID_VALUES: Final = (4, 2, 1, 3, 5)


def hand_out_unsorted_ids(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Make the store give its next records the ids of :data:`UNSORTED_ID_VALUES`, in that order.

    Returns those ids as the store stores them, in the order it hands them out. A test that adds
    more records than there are values fails at the extra one.
    """
    values = iter(UNSORTED_ID_VALUES)
    monkeypatch.setattr(_store, "uuid4", lambda: UUID(int=next(values)))
    return [str(UUID(int=value)) for value in UNSORTED_ID_VALUES]


def select_clear_ids_in(
    monkeypatch: pytest.MonkeyPatch, store: EngravaSessionStore, order: list[str]
) -> None:
    """Make the clear's own id select return its rows in ``order``, whatever order SQLite uses.

    The select carries no ``ORDER BY``, so SQLite promises no order for it. Fixing the order the
    adapter receives makes a clear that deletes in that order differ, every time, from one that
    deletes in thought-id order. Every other select is left as it is.
    """
    original = store._select
    rank = {thought_id: index for index, thought_id in enumerate(order)}

    async def _select(
        core: SqliteEngravaCore, sql: str, session_id: str, *extra_params: object
    ) -> list[dict[str, object]]:
        rows = await original(core, sql, session_id, *extra_params)
        if sql == _store._SELECT_IDS_SQL:
            return sorted(rows, key=lambda row: rank[str(row["thought_id"])])
        return rows

    monkeypatch.setattr(store, "_select", _select)


async def thought_table(core: SqliteEngravaCore) -> list[dict[str, object]]:
    """Every column of every row of the store's ``thought`` table, ordered by thought id."""
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT, raw_sql="SELECT * FROM thought ORDER BY thought_id"
        )
    )
    return [dict(row) for row in result.rows]


def record_deletes(core: SqliteEngravaCore) -> list[str]:
    """Wrap ``delete_thought`` to record, in call order, the id each call is given."""
    calls: list[str] = []
    original_delete = core.delete_thought

    async def _delete(thought_id: str, **kwargs: object) -> bool:
        calls.append(thought_id)
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]

    core.delete_thought = _delete  # type: ignore[method-assign]  # a spy, for the test only
    return calls
