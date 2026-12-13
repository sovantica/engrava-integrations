"""Behavioural parity with ``agents.SQLiteSession``.

Cancellation is explicitly excluded -- this adapter follows Engrava's own
cancellation behaviour instead (see ``test_bridge_contract.py`` for that,
pinned separately).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import agents
import pytest
from agents.memory import SessionSettings

if TYPE_CHECKING:
    from collections.abc import Iterator

    from agents import TResponseInputItem

    from engrava_integrations.openai_agents import EngravaSessionStore

pytestmark = pytest.mark.integration


ITEMS: list[TResponseInputItem] = [
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi there"},
    {"role": "user", "content": "how are you"},
]


@pytest.fixture
def sqlite_session() -> Iterator[agents.SQLiteSession]:
    session = agents.SQLiteSession("parity-session")
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def engrava_session(opened_store: EngravaSessionStore) -> object:
    return opened_store.session("parity-session")


async def test_add_then_get_items_preserves_order(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    await sqlite_session.add_items(ITEMS)
    await engrava_session.add_items(ITEMS)
    assert await sqlite_session.get_items() == await engrava_session.get_items()


@pytest.mark.parametrize("limit", [None, 1, 2, 3, 10, 0, -1, -5])
async def test_get_items_limit_variants_match(
    sqlite_session: agents.SQLiteSession,
    engrava_session: agents.memory.Session,
    limit: int | None,
) -> None:
    await sqlite_session.add_items(ITEMS)
    await engrava_session.add_items(ITEMS)
    assert await sqlite_session.get_items(limit) == await engrava_session.get_items(limit)


async def test_session_settings_limit_matches(
    opened_store: EngravaSessionStore,
) -> None:
    settings = SessionSettings(limit=2)
    sqlite_session = agents.SQLiteSession("settings-session", session_settings=settings)
    try:
        engrava_session = opened_store.session("settings-session", session_settings=settings)
        await sqlite_session.add_items(ITEMS)
        await engrava_session.add_items(ITEMS)
        assert await sqlite_session.get_items() == await engrava_session.get_items()
        assert len(await engrava_session.get_items()) == 2
    finally:
        sqlite_session.close()


async def test_explicit_limit_overrides_session_settings(
    opened_store: EngravaSessionStore,
) -> None:
    settings = SessionSettings(limit=2)
    sqlite_session = agents.SQLiteSession("settings-session-2", session_settings=settings)
    try:
        engrava_session = opened_store.session("settings-session-2", session_settings=settings)
        await sqlite_session.add_items(ITEMS)
        await engrava_session.add_items(ITEMS)
        assert await sqlite_session.get_items(1) == await engrava_session.get_items(1)
        assert len(await engrava_session.get_items(1)) == 1
    finally:
        sqlite_session.close()


async def test_pop_item_on_empty_session_returns_none(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    assert await sqlite_session.pop_item() is None
    assert await engrava_session.pop_item() is None


async def test_pop_item_on_nonempty_session_matches(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    await sqlite_session.add_items(ITEMS)
    await engrava_session.add_items(ITEMS)
    assert await sqlite_session.pop_item() == await engrava_session.pop_item()
    assert await sqlite_session.get_items() == await engrava_session.get_items()


async def test_pop_item_drains_to_none_identically(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    await sqlite_session.add_items(ITEMS)
    await engrava_session.add_items(ITEMS)
    for _ in range(len(ITEMS) + 1):
        assert await sqlite_session.pop_item() == await engrava_session.pop_item()


async def test_clear_session_matches(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    await sqlite_session.add_items(ITEMS)
    await engrava_session.add_items(ITEMS)
    await sqlite_session.clear_session()
    await engrava_session.clear_session()
    assert await sqlite_session.get_items() == []
    assert await engrava_session.get_items() == []


async def test_add_items_with_empty_list_is_a_no_op(
    sqlite_session: agents.SQLiteSession, engrava_session: agents.memory.Session
) -> None:
    await sqlite_session.add_items([])
    await engrava_session.add_items([])
    assert await sqlite_session.get_items() == await engrava_session.get_items() == []


async def test_two_sessions_in_one_store_do_not_see_each_other(
    opened_store: EngravaSessionStore,
) -> None:
    one = opened_store.session("session-one")
    two = opened_store.session("session-two")
    await one.add_items([ITEMS[0]])
    await two.add_items([ITEMS[1]])
    assert await one.get_items() == [ITEMS[0]]
    assert await two.get_items() == [ITEMS[1]]


async def test_isinstance_of_session_protocol(engrava_session: agents.memory.Session) -> None:
    assert isinstance(engrava_session, agents.memory.Session)
