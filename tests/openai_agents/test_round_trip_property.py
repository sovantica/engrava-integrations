"""Round-trip property test over generated items."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

import hypothesis.strategies as st
import pytest
from engrava import MindQLCommand, MindQLQuery
from hypothesis import HealthCheck, given, settings

from engrava_integrations._mapping import SESSION_ITEMS_WHERE_SQL, session_items_where_params
from engrava_integrations.openai_agents import EngravaSessionStore

if TYPE_CHECKING:
    from pathlib import Path

    import agents

pytestmark = pytest.mark.integration


_EMOJI = ["🙂", "👋", "🚀", "日本語テスト", "héllo wörld", "😀🎉", "ñoño"]


@st.composite
def _content_text(draw: st.DrawFn) -> str:
    base = draw(
        st.one_of(
            st.text(min_size=0, max_size=40),
            st.sampled_from(_EMOJI),
            st.text(min_size=300, max_size=2000),  # large strings
        )
    )
    if draw(st.booleans()):
        # Inject a lone surrogate at a random position -- valid as a Python
        # `str`, invalid as UTF-8 on its own.
        position = draw(st.integers(min_value=0, max_value=len(base)))
        base = base[:position] + "\ud800" + base[position:]
    return base


@st.composite
def _item(draw: st.DrawFn) -> dict[str, object]:
    shape = draw(st.sampled_from(["message", "nested"]))
    if shape == "message":
        role = draw(st.sampled_from(["user", "assistant", "system"]))
        return {"role": role, "content": draw(_content_text())}
    leaf = st.one_of(
        _content_text(),
        st.integers(min_value=-(10**9), max_value=10**9),
        st.booleans(),
        st.none(),
    )
    return {
        "type": draw(st.sampled_from(["function_call", "reasoning", "tool_output"])),
        "payload": draw(st.lists(leaf, max_size=4)),
        "meta": draw(st.dictionaries(st.sampled_from(["a", "b", "c"]), leaf, max_size=3)),
    }


async def _round_trip(config_path: Path, items: list[dict[str, object]]) -> None:
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("property-session")
        await session.clear_session()  # a clean slate for every hypothesis example
        # These generated shapes deliberately go beyond the SDK's own item
        # union (see ``_item`` above) -- the cast only lets the adapter's
        # own generic storage and round-trip path, not the SDK's schema,
        # through the type checker.
        await session.add_items(cast("list[agents.TResponseInputItem]", items))
        got = await session.get_items()
        assert got == items

        core = store._core
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            # Bound via select_params below -- not interpolated caller input.
            raw_sql=(
                f"SELECT essence, pinned FROM thought WHERE {SESSION_ITEMS_WHERE_SQL}"  # noqa: S608
            ),
            select_params=session_items_where_params("property-session"),
        )
        # _core is Optional; always set once the fixture has opened it.
        result = await core.execute_mindql(query)  # type: ignore[union-attr]
        assert len(result.rows) == len(items)
        for row in result.rows:
            essence = row["essence"]
            assert isinstance(essence, str)
            assert 1 <= len(essence) <= 200
            # Every session record this adapter writes is pinned: never
            # auto-archived or swept by age/priority -- its lifetime is the
            # session's own, not the core's retention policy.
            assert row["pinned"]
    finally:
        await asyncio.to_thread(store.close)


@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(items=st.lists(_item(), min_size=1, max_size=6))
def test_round_trip_and_valid_essence(config_path: Path, items: list[dict[str, object]]) -> None:
    asyncio.run(_round_trip(config_path, items))
