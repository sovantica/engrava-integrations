"""Real ADK runs: a scripted ``BaseLlm``, a real ``Runner``, real sessions.

No network: the model is :class:`~tests.google_adk._scripted_llm.ScriptedLlm`,
a test double that never leaves the process. Everything else -- the
agent, the runner, the session service, the memory service -- is the
real ADK machinery.
"""

from __future__ import annotations

import asyncio
import threading
from typing import TYPE_CHECKING

import pytest
from google.adk import Agent, Runner
from google.adk.events.event import Event
from google.adk.sessions import InMemorySessionService
from google.adk.tools.load_memory_tool import load_memory_tool
from google.adk.tools.preload_memory_tool import preload_memory_tool
from google.genai import types

from tests.google_adk._scripted_llm import ScriptedLlm, function_call_response, text_response

if TYPE_CHECKING:
    from google.adk.agents.callback_context import CallbackContext
    from google.adk.models.llm_request import LlmRequest

    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration


def _user_message(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _texts_of(request_contents: list[types.Content]) -> list[str]:
    return [
        part.text for content in request_contents for part in (content.parts or []) if part.text
    ]


def _preload_memory_text_of(request: LlmRequest) -> str:
    """Where ``preload_memory`` put its recalled text differs by ADK version.

    At the floor it appends a system instruction (a plain string); the
    resolved version instead inserts a transient user ``Content`` into
    ``contents``. This reads whichever one the installed version used,
    so the test asserts what actually matters -- that the captured
    request carries the text -- rather than pinning one mechanism's own
    internal placement.
    """
    system_instruction = getattr(request.config, "system_instruction", None)
    parts = [system_instruction] if isinstance(system_instruction, str) else []
    parts.extend(_texts_of(list(request.contents)))
    return "\n".join(parts)


class TestPreloadMemory:
    """``after_agent_callback`` adds the session to memory; a later turn's request carries it.

    Expected: the second turn's captured model request contains the
    first turn's recalled text, inserted by ``preload_memory``.
    Source: ADK's own documented ``preload_memory`` contract and
    ``BaseMemoryService.add_session_to_memory``.
    """

    async def test_a_later_turns_request_carries_the_earlier_turns_recalled_text(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A later turns request carries the earlier turns recalled text.

        Both of the earlier turn's texts -- the user's message and the
        model's reply, each stored by the after-agent callback -- appear
        verbatim in the later turn's captured request. Neither occurs in the
        later turn's own message, so each one there was recalled.

        Source: ADK's own documented ``preload_memory`` contract and
        ``BaseMemoryService.add_session_to_memory``.
        """
        session_service = InMemorySessionService()

        async def _remember_the_session(callback_context: CallbackContext) -> None:
            # The Context's own route, not the service directly: this is
            # what a real ADK callback calls, and it must reach the
            # service the Runner was configured with, not bypass it.
            await callback_context.add_session_to_memory()

        llm = ScriptedLlm(responses=[text_response("noted, favoritecolormarker is blue")])
        agent = Agent(
            name="rememberer",
            model=llm,
            tools=[preload_memory_tool],
            after_agent_callback=_remember_the_session,
        )
        runner = Runner(
            app_name="realrun-app",
            agent=agent,
            session_service=session_service,
            memory_service=opened_memory_service,
        )

        first_session = await session_service.create_session(
            app_name="realrun-app", user_id="real-user"
        )
        async for _event in runner.run_async(
            user_id="real-user",
            session_id=first_session.id,
            new_message=_user_message("favoritecolormarker remember blue"),
        ):
            pass

        llm.responses = [text_response("second reply")]
        second_session = await session_service.create_session(
            app_name="realrun-app", user_id="real-user"
        )
        async for _event in runner.run_async(
            user_id="real-user",
            session_id=second_session.id,
            new_message=_user_message("what is my favoritecolormarker"),
        ):
            pass

        assert len(llm.captured_requests) == 2
        second_request = llm.captured_requests[1]
        combined_text = _preload_memory_text_of(second_request)
        assert "favoritecolormarker remember blue" in combined_text, combined_text
        assert "noted, favoritecolormarker is blue" in combined_text, combined_text


class TestLoadMemoryTool:
    """A scripted call to the ``load_memory`` tool carries the recalled memory in its result.

    Expected: the tool's own ``function_response`` event contains the
    memory text ``add_session_to_memory`` stored earlier.
    Source: ADK's own documented ``load_memory`` tool contract.
    """

    @pytest.mark.filterwarnings(
        # ADK's own load_memory tool declaration warns that it uses an
        # experimental feature flag on every call; this test exercises
        # that real tool directly, so it is the one place the warning is
        # actually expected -- filtered here, by its own exact message,
        # rather than globally, so a real new warning elsewhere still
        # surfaces.
        r"ignore:\[EXPERIMENTAL\] feature FeatureName\.JSON_SCHEMA_FOR_FUNC_DECL "
        r"is enabled\.:UserWarning"
    )
    async def test_the_tools_function_response_carries_the_recalled_memory(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: The tools function response carries the recalled memory.

        Source: ADK's own documented ``load_memory`` tool contract.
        """
        session_service = InMemorySessionService()
        llm = ScriptedLlm(responses=[text_response("remembered")])
        agent = Agent(name="rememberer", model=llm)
        runner = Runner(
            app_name="realrun-app",
            agent=agent,
            session_service=session_service,
            memory_service=opened_memory_service,
        )
        first_session = await session_service.create_session(
            app_name="realrun-app", user_id="real-user"
        )
        async for _event in runner.run_async(
            user_id="real-user",
            session_id=first_session.id,
            new_message=_user_message("loadmemorymarker the answer is purple"),
        ):
            pass
        full_session = await session_service.get_session(
            app_name="realrun-app", user_id="real-user", session_id=first_session.id
        )
        assert full_session is not None
        await opened_memory_service.add_session_to_memory(full_session)

        tool_agent = Agent(name="loader", model=llm, tools=[load_memory_tool])
        tool_runner = Runner(
            app_name="realrun-app",
            agent=tool_agent,
            session_service=session_service,
            memory_service=opened_memory_service,
        )
        second_session = await session_service.create_session(
            app_name="realrun-app", user_id="real-user"
        )
        llm.responses = [
            function_call_response("load_memory", {"query": "loadmemorymarker"}, "call-1"),
            text_response("final answer"),
        ]
        events: list[Event] = [
            event
            async for event in tool_runner.run_async(
                user_id="real-user",
                session_id=second_session.id,
                new_message=_user_message("what did I say earlier"),
            )
        ]

        tool_result_texts: list[str] = []
        for event in events:
            if event.content is None:
                continue
            tool_result_texts.extend(
                str(part.function_response.response)
                for part in event.content.parts or []
                if part.function_response is not None
            )
        assert any("loadmemorymarker" in text for text in tool_result_texts), tool_result_texts


class TestSyncRunnerOnTwoThreads:
    """Synchronous ``Runner.run`` twice on one service, each on its own thread and loop.

    Expected: both runs complete with their own scripted answer; each
    run's own ``after_agent_callback`` writes its session to memory
    through the same shared service; a search afterward finds each
    run's own memory only in its own scope.
    Source: the shared bridge's own documented contract -- any thread
    or loop may call the service -- exercised here through the memory
    write path itself, not just a reply string.
    """

    def test_two_concurrent_sync_runs_each_see_their_own_result(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Two concurrent sync runs each see their own result.

        Source: the shared bridge's own documented contract -- any thread or loop may call the
        service -- exercised here through the memory write path itself, not just a reply string.
        """
        session_service = InMemorySessionService()

        async def _create(user_id: str, session_id: str) -> None:
            await session_service.create_session(
                app_name="realrun-app", user_id=user_id, session_id=session_id
            )

        asyncio.run(_create("real-user-a", "sess-thread-a"))
        asyncio.run(_create("real-user-b", "sess-thread-b"))

        async def _remember_the_session(callback_context: CallbackContext) -> None:
            # The Context's own route, not the service directly: this is
            # what a real ADK callback calls, and it must reach the
            # service the Runner was configured with, not bypass it.
            await callback_context.add_session_to_memory()

        llm_a = ScriptedLlm(responses=[text_response("reply-from-a")])
        agent_a = Agent(name="tester_a", model=llm_a, after_agent_callback=_remember_the_session)
        runner_a = Runner(
            app_name="realrun-app",
            agent=agent_a,
            session_service=session_service,
            memory_service=opened_memory_service,
        )
        llm_b = ScriptedLlm(responses=[text_response("reply-from-b")])
        agent_b = Agent(name="tester_b", model=llm_b, after_agent_callback=_remember_the_session)
        runner_b = Runner(
            app_name="realrun-app",
            agent=agent_b,
            session_service=session_service,
            memory_service=opened_memory_service,
        )

        results: dict[str, list[str]] = {}

        def _run_a() -> None:
            events = list(
                runner_a.run(
                    user_id="real-user-a",
                    session_id="sess-thread-a",
                    new_message=_user_message("threadmarker hello from a"),
                )
            )
            results["a"] = [
                part.text
                for event in events
                if event.content is not None
                for part in (event.content.parts or [])
                if part.text
            ]

        def _run_b() -> None:
            events = list(
                runner_b.run(
                    user_id="real-user-b",
                    session_id="sess-thread-b",
                    new_message=_user_message("threadmarker hello from b"),
                )
            )
            results["b"] = [
                part.text
                for event in events
                if event.content is not None
                for part in (event.content.parts or [])
                if part.text
            ]

        thread_a = threading.Thread(target=_run_a)
        thread_b = threading.Thread(target=_run_b)
        thread_a.start()
        thread_b.start()
        thread_a.join(timeout=10)
        thread_b.join(timeout=10)
        assert not thread_a.is_alive()
        assert not thread_b.is_alive()

        assert results["a"] == ["reply-from-a"]
        assert results["b"] == ["reply-from-b"]

        async def _search(user_id: str) -> list[str]:
            response = await opened_memory_service.search_memory(
                app_name="realrun-app", user_id=user_id, query="threadmarker"
            )
            return [
                part.text
                for memory in response.memories
                for part in memory.content.parts or []
                if part.text
            ]

        texts_a = asyncio.run(_search("real-user-a"))
        texts_b = asyncio.run(_search("real-user-b"))
        assert texts_a == ["threadmarker hello from a"]
        assert texts_b == ["threadmarker hello from b"]


class TestContextAddMemoryAndAddEventsToMemory:
    """``Context.add_memory``/``add_events_to_memory`` reach the service with the session's scope.

    Expected: both calls persist under the invoking session's own
    ``app_name``/``user_id``, searchable afterward in that scope.
    Source: ADK's own documented ``Context`` delegation.
    """

    async def test_context_add_events_to_memory_reaches_the_service_in_scope(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Context add events to memory reaches the service in scope.

        Source: ADK's own documented ``Context`` delegation.
        """
        session_service = InMemorySessionService()

        async def _after_agent(callback_context: CallbackContext) -> None:
            event = Event(
                author="user",
                timestamp=1_700_000_000.0,
                content=types.Content(
                    role="user", parts=[types.Part(text="contextaddeventsmarker direct")]
                ),
            )
            await callback_context.add_events_to_memory(events=[event])

        llm = ScriptedLlm(responses=[text_response("ok")])
        agent = Agent(name="tester", model=llm, after_agent_callback=_after_agent)
        runner = Runner(
            app_name="realrun-app",
            agent=agent,
            session_service=session_service,
            memory_service=opened_memory_service,
        )
        session = await session_service.create_session(app_name="realrun-app", user_id="real-user")
        async for _event in runner.run_async(
            user_id="real-user", session_id=session.id, new_message=_user_message("hi")
        ):
            pass

        response = await opened_memory_service.search_memory(
            app_name="realrun-app", user_id="real-user", query="contextaddeventsmarker"
        )
        assert len(response.memories) == 1

    async def test_context_add_memory_reaches_the_service_in_scope(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Context add memory reaches the service in scope.

        Source: ADK's own documented ``Context`` delegation.
        """
        from google.adk.memory.memory_entry import MemoryEntry

        session_service = InMemorySessionService()

        async def _after_agent(callback_context: CallbackContext) -> None:
            entry = MemoryEntry(
                content=types.Content(
                    role="user", parts=[types.Part(text="contextaddmemorymarker direct entry")]
                )
            )
            await callback_context.add_memory(memories=[entry])

        llm = ScriptedLlm(responses=[text_response("ok")])
        agent = Agent(name="tester", model=llm, after_agent_callback=_after_agent)
        runner = Runner(
            app_name="realrun-app",
            agent=agent,
            session_service=session_service,
            memory_service=opened_memory_service,
        )
        session = await session_service.create_session(app_name="realrun-app", user_id="real-user")
        async for _event in runner.run_async(
            user_id="real-user", session_id=session.id, new_message=_user_message("hi")
        ):
            pass

        response = await opened_memory_service.search_memory(
            app_name="realrun-app", user_id="real-user", query="contextaddmemorymarker"
        )
        assert len(response.memories) == 1
