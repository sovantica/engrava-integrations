"""Differential scenario parity: real SDK ``Runner`` paths, through the shared harness.

Every scenario below runs identically on a fresh ``EngravaSession`` and a
fresh file-backed ``agents.SQLiteSession``, each driven by its own freshly
built scripted model carrying identical steps. A mismatch here is a finding,
not something this module decides how to resolve: it is reported, with its
evidence, rather than quietly reconciled by loosening an assertion.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import agents
import agents.testing as agents_testing
import pytest

from tests.openai_agents._differential import (
    assert_scenarios_match,
    run_differential,
    run_scenario_on,
    sqlite_session_in,
)

if TYPE_CHECKING:
    from pathlib import Path

    from agents.memory import Session

    from engrava_integrations.openai_agents import EngravaSessionStore


pytestmark = pytest.mark.integration


@agents.function_tool
def _echo(text: str) -> str:
    """Return ``text`` unchanged."""
    return text


async def _tool_call_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    agent = agents.Agent(name="tester", model=model, tools=[_echo])
    await agents.Runner.run(agent, "please echo hello", session=session)


async def test_tool_call_scenario_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """One function tool call and its output match SQLiteSession, stored items and model inputs.

    Expected: the same stored items and the same model-call inputs on
    both sides; this scenario has no adapter-specific behaviour.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.function_call("_echo", {"text": "hello"}, call_id="call-1")],
        [agents_testing.assistant_message("echoed")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="differential-tool-call",
        steps=steps,
        scenario=_tool_call_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    assert any(item.get("type") == "function_call" for item in engrava_result.items)
    assert any(item.get("type") == "function_call_output" for item in engrava_result.items)


async def _handoff_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    billing_agent = agents.Agent(name="billing", model=model, instructions="handle billing")
    triage_agent = agents.Agent(
        name="triage", model=model, instructions="route", handoffs=[billing_agent]
    )
    await agents.Runner.run(triage_agent, "I have a billing question", session=session)


async def test_handoff_scenario_matches(opened_store: EngravaSessionStore, tmp_path: Path) -> None:
    """A handoff to a second agent, its call and reply, matches SQLiteSession.

    Expected: the same stored items and the same model-call inputs on
    both sides; this scenario has no adapter-specific behaviour.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.function_call("transfer_to_billing", {}, call_id="handoff-1")],
        [agents_testing.assistant_message("billing agent reply")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="differential-handoff",
        steps=steps,
        scenario=_handoff_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    assert any(item.get("type") == "function_call" for item in engrava_result.items)


async def _streamed_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    agent = agents.Agent(name="tester", model=model)
    stream_result = agents.Runner.run_streamed(agent, "stream this please", session=session)
    async for _event in stream_result.stream_events():
        pass


async def test_streamed_run_scenario_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``Runner.run_streamed``, consumed to the end, matches SQLiteSession.

    Expected: the same stored items on both sides; this scenario has no
    adapter-specific behaviour.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [[agents_testing.assistant_message("streamed reply")]]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="differential-streamed",
        steps=steps,
        scenario=_streamed_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None


async def _session_limit_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    agent = agents.Agent(name="tester", model=model)
    for user_input in ("turn one", "turn two", "turn three"):
        await agents.Runner.run(agent, user_input, session=session)


async def test_session_limit_scenario_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """The session's own ``SessionSettings(limit=2)``, over three turns.

    Expected: the same stored items on both sides, and the third call's
    own model input limited to the two newest stored items, not the
    whole history.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.assistant_message("reply one")],
        [agents_testing.assistant_message("reply two")],
        [agents_testing.assistant_message("reply three")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="differential-limit",
        steps=steps,
        scenario=_session_limit_scenario,
        session_settings=agents.memory.SessionSettings(limit=2),
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    # The third call's model input is limited to the last two stored items
    # (from turn two) -- not the whole six-item history.
    third_call_input = engrava_result.model_call_inputs[2]
    assert "turn one" not in str(third_call_input)


async def _guardrail_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    call_count = 0

    def _trip_on_second_call(
        ctx: object, agent: object, input_data: object
    ) -> agents.GuardrailFunctionOutput:
        nonlocal call_count
        call_count += 1
        return agents.GuardrailFunctionOutput(output_info=None, tripwire_triggered=call_count >= 2)

    guardrail = agents.InputGuardrail(
        guardrail_function=_trip_on_second_call, run_in_parallel=False
    )
    agent = agents.Agent(name="tester", model=model, input_guardrails=[guardrail])
    await agents.Runner.run(agent, "first turn, allowed", session=session)
    await agents.Runner.run(agent, "second turn, trips", session=session)


async def test_input_guardrail_tripping_scenario_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """An input guardrail's tripwire firing on the second turn matches SQLiteSession.

    Expected: the same items stored before the run raised, on both
    sides.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.assistant_message("first reply")],
        [agents_testing.assistant_message("never reached")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="differential-guardrail",
        steps=steps,
        scenario=_guardrail_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is agents.InputGuardrailTripwireTriggered


async def _pop_correction_scenario(
    session: Session, model: agents_testing.ScriptedModel, popped: list[Any]
) -> None:
    """Run the correction loop, recording each pop's own result, in pop order.

    ``popped`` is the scenario's side channel: ``ScenarioFn`` itself takes
    only ``(session, model)``, so each side's own list is supplied by a
    closure built fresh per side in the test below, not shared between
    them -- the two lists are then compared directly, since neither
    ``ScenarioResult`` nor ``assert_scenarios_match`` carries which item a
    pop removed, only the session's final contents.
    """
    agent = agents.Agent(name="tester", model=model)
    await agents.Runner.run(agent, "first attempt", session=session)
    popped.append(await session.pop_item())  # the assistant reply, popped first: newest
    popped.append(await session.pop_item())  # the user input, popped second: now newest
    await agents.Runner.run(agent, "corrected attempt", session=session)


async def test_pop_correction_loop_scenario_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A turn, then two pops and a corrected re-run, pop the same values in the same order.

    Expected: the same item popped, in the same order, on both sides --
    not only the same final stored items.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.assistant_message("first reply")],
        [agents_testing.assistant_message("corrected reply")],
    ]

    engrava_popped: list[Any] = []
    engrava_result = await run_scenario_on(
        opened_store.session("differential-pop-correction"),
        agents_testing.ScriptedModel(list(steps)),
        lambda session, model: _pop_correction_scenario(session, model, engrava_popped),
    )

    sqlite_popped: list[Any] = []
    sqlite_session = sqlite_session_in(tmp_path, "differential-pop-correction")
    try:
        sqlite_result = await run_scenario_on(
            sqlite_session,
            agents_testing.ScriptedModel(list(steps)),
            lambda session, model: _pop_correction_scenario(session, model, sqlite_popped),
        )
    finally:
        sqlite_session.close()

    assert_scenarios_match(engrava_result, sqlite_result)
    # Which item each pop actually removed, in order -- not just that the
    # same two ended up gone.
    assert engrava_popped == sqlite_popped
    assert engrava_result.exception_type is None
    # Only the corrected turn survived the two pops.
    assert len(engrava_result.items) == 2
    assert "first attempt" not in str(engrava_result.items)


async def test_interleaved_sessions_in_one_store_match(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """Two session ids, turns alternating between them -- one store, one database file.

    Expected: one session's own writes never leak into the other's
    read, even interleaved inside the same store and database file.
    Source: same as SQLiteSession (the shared harness's own comparison).
    """
    steps = [
        [agents_testing.assistant_message("reply a1")],
        [agents_testing.assistant_message("reply b1")],
        [agents_testing.assistant_message("reply a2")],
        [agents_testing.assistant_message("reply b2")],
    ]

    async def _interleave(
        session_a: Session, session_b: Session, model: agents_testing.ScriptedModel
    ) -> None:
        agent = agents.Agent(name="tester", model=model)
        await agents.Runner.run(agent, "a1", session=session_a)
        await agents.Runner.run(agent, "b1", session=session_b)
        await agents.Runner.run(agent, "a2", session=session_a)
        await agents.Runner.run(agent, "b2", session=session_b)

    engrava_model = agents_testing.ScriptedModel(list(steps))
    engrava_a = opened_store.session("differential-interleaved-a")
    engrava_b = opened_store.session("differential-interleaved-b")
    await _interleave(engrava_a, engrava_b, engrava_model)
    engrava_items_a = await engrava_a.get_items()
    engrava_items_b = await engrava_b.get_items()

    sqlite_model = agents_testing.ScriptedModel(list(steps))
    sqlite_a = sqlite_session_in(tmp_path, "differential-interleaved-a")
    sqlite_b = sqlite_session_in(tmp_path, "differential-interleaved-b")
    try:
        await _interleave(sqlite_a, sqlite_b, sqlite_model)
        sqlite_items_a = await sqlite_a.get_items()
        sqlite_items_b = await sqlite_b.get_items()
    finally:
        sqlite_a.close()
        sqlite_b.close()

    assert engrava_items_a == sqlite_items_a
    assert engrava_items_b == sqlite_items_b
    assert [call.input for call in engrava_model.calls] == [
        call.input for call in sqlite_model.calls
    ]
    assert "b1" not in str(engrava_items_a)
    assert "a1" not in str(engrava_items_b)
