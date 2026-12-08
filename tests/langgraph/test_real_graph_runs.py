"""Real LangGraph runs: a compiled graph whose nodes use the store."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypedDict

import pytest
from langgraph.config import get_store
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import GetOp

from tests.conftest import write_config
from tests.langgraph.conftest import get_dicts, item_dict

if TYPE_CHECKING:
    from pathlib import Path

    from langgraph.graph.state import CompiledStateGraph
    from langgraph.runtime import Runtime

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration


class _State(TypedDict):
    user_id: str
    note: str
    recalled: str


def _sync_write_node(state: _State) -> dict[str, object]:
    """Writes a note through ``get_store()``, synchronously."""
    store = get_store()
    assert store is not None
    store.put(("notes", state["user_id"]), "last", {"text": state["note"]})
    return {}


def _sync_read_node(state: _State, runtime: Runtime[None]) -> dict[str, object]:
    """Reads the note back through ``runtime.store``, synchronously."""
    store = runtime.store
    assert store is not None
    item = store.get(("notes", state["user_id"]), "last")
    return {"recalled": item.value["text"] if item is not None else ""}


async def _async_read_node(state: _State, runtime: Runtime[None]) -> dict[str, object]:
    """Reads the note back through ``runtime.store``, asynchronously."""
    store = runtime.store
    assert store is not None
    item = await store.aget(("notes", state["user_id"]), "last")
    return {"recalled": item.value["text"] if item is not None else ""}


def _build_sync_graph(store: EngravaStore) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A graph whose every node is synchronous -- the only shape ``.invoke()`` can run."""
    graph = StateGraph(_State)
    graph.add_node("write", _sync_write_node)
    graph.add_node("read", _sync_read_node)
    graph.add_edge(START, "write")
    graph.add_edge("write", "read")
    graph.add_edge("read", END)
    return graph.compile(store=store)


def _build_mixed_graph(store: EngravaStore) -> CompiledStateGraph[Any, Any, Any, Any]:
    """A graph mixing a sync node (write) with an async node (read) -- runnable via ``.ainvoke()``.

    Source: "sync graph execution runs nodes in worker threads and
    async execution can offload sync nodes" -- the sync write node runs
    offloaded to a worker thread under async execution.
    """
    graph = StateGraph(_State)
    graph.add_node("write", _sync_write_node)
    graph.add_node("read", _async_read_node)
    graph.add_edge(START, "write")
    graph.add_edge("write", "read")
    graph.add_edge("read", END)
    return graph.compile(store=store)


def test_sync_invoke_with_a_sync_node_using_get_store(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: a sync graph.invoke() whose node writes through get_store() returns the note
    its next node read back, and a get on the store returns the complete written item.

    Source: "a compiled StateGraph whose nodes use the store (sync
    invoke with a sync node... through get_store())."
    """
    del batch_clock  # every batch below reads the fixed instant
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        compiled = _build_sync_graph(store)
        result = compiled.invoke({"user_id": "u1", "note": "remember this", "recalled": ""})
        assert result["recalled"] == "remember this"
        # Outcome asserted on the store too, independent of the graph result.
        assert get_dicts(store.batch([GetOp(("notes", "u1"), "last")])) == [
            item_dict(("notes", "u1"), "last", {"text": "remember this"})
        ]
    finally:
        store.close()


def test_create_react_agent_with_a_scripted_model_whose_tool_writes_and_searches_memories(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: a react agent's scripted tool calls write, then search, through the store:
    the graph result ends with the model's final message and holds both tool results (the
    write's "remembered", the search's found text), and a get on the store returns the
    complete written item.

    Source: "a create_react_agent with a scripted model whose tool
    writes and searches memories; outcomes asserted on the store and
    the graph result." The scripted model calls both tools, so the
    search path is exercised as well as the write.
    """
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.prebuilt import create_react_agent

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph._scripted_chat_model import ScriptedChatModel

    del batch_clock  # every batch below reads the fixed instant
    config_path = write_config(tmp_path)
    store = EngravaStore.open(config_path)
    try:

        @tool
        def remember(user_id: str, text: str) -> str:
            """Remember a note for a user."""
            tool_store = get_store()
            assert tool_store is not None
            tool_store.put(("notes", user_id), "last", {"text": text})
            return "remembered"

        @tool
        def recall(user_id: str) -> str:
            """Recall the user's note, by searching their notes."""
            tool_store = get_store()
            assert tool_store is not None
            results = tool_store.search(("notes", user_id), query=None)
            return results[0].value["text"] if results else ""

        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "remember",
                            "args": {"user_id": "agent-user", "text": "likes tea"},
                            "id": "call-1",
                        }
                    ],
                ),
                # A subsequent recall call, so the tool's own search
                # path through the store runs too.
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "recall",
                            "args": {"user_id": "agent-user"},
                            "id": "call-2",
                        }
                    ],
                ),
                AIMessage(content="noted"),
            ]
        )
        agent = create_react_agent(model=model, tools=[remember, recall], store=store)
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "remember that I like tea"}]}
        )

        # Outcome asserted on the graph result.
        final_message = result["messages"][-1]
        assert final_message.content == "noted"
        tool_messages = [m for m in result["messages"] if type(m).__name__ == "ToolMessage"]
        assert any(m.content == "remembered" for m in tool_messages)
        # The recall tool's own output: the text remember just wrote,
        # found back through the store's own search -- not merely that
        # the tool was invoked, but that its search path actually
        # found the right thing.
        assert any(m.content == "likes tea" for m in tool_messages)

        # Outcome asserted on the store too.
        assert get_dicts(store.batch([GetOp(("notes", "agent-user"), "last")])) == [
            item_dict(("notes", "agent-user"), "last", {"text": "likes tea"})
        ]
    finally:
        store.close()


async def test_async_invoke_with_an_async_node_using_runtime_store(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: an async graph.ainvoke() whose async node reads through runtime.store returns
    the note written before it, and an abatch get returns the complete written item.

    Source: "...ainvoke with an async node, both through get_store() or
    the runtime."
    """
    import asyncio

    del batch_clock  # every batch below reads the fixed instant
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        compiled = _build_mixed_graph(store)
        result = await compiled.ainvoke({"user_id": "u2", "note": "async note", "recalled": ""})
        assert result["recalled"] == "async note"
        assert get_dicts(await store.abatch([GetOp(("notes", "u2"), "last")])) == [
            item_dict(("notes", "u2"), "last", {"text": "async note"})
        ]
    finally:
        await asyncio.to_thread(store.close)
