"""The SDK's other session-consuming paths: everything a real integration meets besides the
plain ``Runner.run`` differential scenarios -- a custom ``session_input_callback``, a run-level
settings override, an approved-and-resumed interruption, a nested agent-as-tool session, an
encrypted wrapper, and the ordinary (non-compacting) path of the SDK's compaction wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import agents
import agents.testing as agents_testing
import pytest
from agents.extensions.memory import EncryptedSession
from agents.memory import OpenAIResponsesCompactionSession, SessionABC, SessionSettings

from tests.openai_agents._differential import (
    assert_scenarios_match,
    run_differential,
    sqlite_session_in,
)

if TYPE_CHECKING:
    from pathlib import Path

    from agents import TResponseInputItem
    from agents.memory import Session

    from engrava_integrations.openai_agents import EngravaSessionStore


pytestmark = pytest.mark.integration


# --- 1. session_input_callback: reorder, and filter -------------------------------------


def _reordering_callback(
    history: list[TResponseInputItem], new_items: list[TResponseInputItem]
) -> list[TResponseInputItem]:
    return [*reversed(history), *new_items]


def _filtering_callback(
    history: list[TResponseInputItem], new_items: list[TResponseInputItem]
) -> list[TResponseInputItem]:
    return [item for item in history if "drop-me" not in str(item)] + new_items


async def _session_input_callback_scenario(
    session: Session, model: agents_testing.ScriptedModel, *, callback: object
) -> None:
    agent = agents.Agent(name="tester", model=model)
    await agents.Runner.run(agent, "first turn, keep", session=session)
    await agents.Runner.run(agent, "drop-me marker turn", session=session)
    config = agents.RunConfig(session_input_callback=callback)  # type: ignore[arg-type]
    await agents.Runner.run(
        agent, "third turn, callback active", session=session, run_config=config
    )


async def test_session_input_callback_reordering_persists_only_the_new_turn(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A reordering ``session_input_callback`` reshapes the model's input, never what is stored.

    Expected: the SDK persists only the new turn's items, on both
    sides.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    steps = [
        [agents_testing.assistant_message("reply one")],
        [agents_testing.assistant_message("reply two")],
        [agents_testing.assistant_message("reply three")],
    ]

    async def _scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
        await _session_input_callback_scenario(session, model, callback=_reordering_callback)

    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="other-paths-callback-reorder",
        steps=steps,
        scenario=_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    # Every turn's items are still there, in the order they were written --
    # the callback only ever reshaped what the *model* saw, not what the
    # session stored.
    assert len(engrava_result.items) == 6
    assert [item.get("content") for item in engrava_result.items[::2]] == [
        "first turn, keep",
        "drop-me marker turn",
        "third turn, callback active",
    ]


async def test_session_input_callback_filtering_persists_only_the_new_turn(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A filtering ``session_input_callback`` reshapes the model's input, never what is stored.

    Expected: the SDK persists only the new turn's items, on both
    sides.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    steps = [
        [agents_testing.assistant_message("reply one")],
        [agents_testing.assistant_message("reply two")],
        [agents_testing.assistant_message("reply three")],
    ]

    async def _scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
        await _session_input_callback_scenario(session, model, callback=_filtering_callback)

    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="other-paths-callback-filter",
        steps=steps,
        scenario=_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    # The filtered-out turn is still in the *stored* history -- the filter
    # only ever shaped the third call's model input.
    assert "drop-me marker turn" in str(engrava_result.items)
    third_call_input = engrava_result.model_call_inputs[2]
    assert "drop-me marker turn" not in str(third_call_input)


# --- 2. RunConfig.session_settings overrides the session's own settings ----------------


async def _session_settings_override_scenario(
    session: Session, model: agents_testing.ScriptedModel
) -> None:
    agent = agents.Agent(name="tester", model=model)
    await agents.Runner.run(agent, "turn one", session=session)
    config = agents.RunConfig(session_settings=SessionSettings(limit=1))
    await agents.Runner.run(agent, "turn two", session=session, run_config=config)


async def test_run_config_session_settings_overrides_the_session_s_own(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``RunConfig.session_settings`` beats the session's own settings for that one call.

    Expected: the run-level override wins for that one call, on both
    sides.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    steps = [
        [agents_testing.assistant_message("reply one")],
        [agents_testing.assistant_message("reply two")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="other-paths-settings-override",
        steps=steps,
        scenario=_session_settings_override_scenario,
        session_settings=SessionSettings(limit=10),
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    # RunConfig's limit=1 beat the session's own limit=10: the second
    # call's model input holds only the single newest stored item.
    second_call_input = engrava_result.model_call_inputs[1]
    assert "turn one" not in str(second_call_input)


# --- 3. Approval interruption resumed from RunState, ordinary path ---------------------


@agents.function_tool(needs_approval=True)
def _needs_approval_tool() -> str:
    """Return a fixed string once approved."""
    return "tool ran"


async def _approval_resume_scenario(session: Session, model: agents_testing.ScriptedModel) -> None:
    agent = agents.Agent(name="tester", model=model, tools=[_needs_approval_tool])
    first = await agents.Runner.run(agent, "please act", session=session)
    assert len(first.interruptions) == 1
    state = first.to_state()
    state.approve(first.interruptions[0])
    await agents.Runner.run(agent, state, session=session)


async def test_approval_interruption_resumed_from_run_state_matches(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A run stopped by a needs-approval interruption, approved and resumed, matches SQLiteSession.

    Expected: the same stored items on both sides.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    steps = [
        [agents_testing.function_call("_needs_approval_tool", {}, call_id="approve-1")],
        [agents_testing.assistant_message("final answer")],
    ]
    engrava_result, sqlite_result = await run_differential(
        opened_store=opened_store,
        tmp_path=tmp_path,
        session_id="other-paths-approval-resume",
        steps=steps,
        scenario=_approval_resume_scenario,
    )
    assert_scenarios_match(engrava_result, sqlite_result)
    assert engrava_result.exception_type is None
    assert any(item.get("type") == "function_call_output" for item in engrava_result.items)


# --- 4. Agent.as_tool with its own session: outer and inner compared separately --------


async def test_agent_as_tool_with_its_own_session_compares_outer_and_inner_separately(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``Agent.as_tool`` with its own inner session: outer and inner each match, separately.

    Expected: the outer and inner sessions each match SQLiteSession
    separately, including both models' recorded inputs.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    # Model-call order: the outer agent's tool-call step, then the nested
    # specialist run's own step (triggered while the tool executes), then
    # the outer agent's final-answer step.
    steps = [
        [agents_testing.function_call("consult_specialist", {"input": "q"}, call_id="tool-1")],
        [agents_testing.assistant_message("inner specialist answer")],
        [agents_testing.assistant_message("outer final answer")],
    ]

    def _build_agents(
        model: agents_testing.ScriptedModel, inner_session: Session
    ) -> agents.Agent[Any]:
        specialist = agents.Agent(name="specialist", model=model, instructions="help")
        specialist_tool = specialist.as_tool(
            "consult_specialist", "Ask the specialist", session=inner_session
        )
        return agents.Agent(name="outer", model=model, tools=[specialist_tool])

    engrava_model = agents_testing.ScriptedModel(list(steps))
    engrava_outer_session = opened_store.session("other-paths-as-tool-outer")
    engrava_inner_session = opened_store.session("other-paths-as-tool-inner")
    engrava_outer_agent = _build_agents(engrava_model, engrava_inner_session)
    await agents.Runner.run(
        engrava_outer_agent, "ask the specialist", session=engrava_outer_session
    )
    engrava_outer_items = await engrava_outer_session.get_items()
    engrava_inner_items = await engrava_inner_session.get_items()

    sqlite_model = agents_testing.ScriptedModel(list(steps))
    sqlite_outer_session = sqlite_session_in(tmp_path, "other-paths-as-tool-outer")
    sqlite_inner_session = sqlite_session_in(tmp_path, "other-paths-as-tool-inner")
    try:
        sqlite_outer_agent = _build_agents(sqlite_model, sqlite_inner_session)
        await agents.Runner.run(
            sqlite_outer_agent, "ask the specialist", session=sqlite_outer_session
        )
        sqlite_outer_items = await sqlite_outer_session.get_items()
        sqlite_inner_items = await sqlite_inner_session.get_items()
    finally:
        sqlite_outer_session.close()
        sqlite_inner_session.close()

    assert engrava_outer_items == sqlite_outer_items
    assert engrava_inner_items == sqlite_inner_items
    assert engrava_inner_items  # the inner session really did get written to
    assert any(item.get("type") == "function_call_output" for item in engrava_outer_items)
    # Both models received the same three calls' worth of input, in order --
    # the comparable result's third facet (the stored items are only two of
    # three), same as every other differential scenario in this module.
    engrava_inputs = [call.input for call in engrava_model.calls]
    sqlite_inputs = [call.input for call in sqlite_model.calls]
    assert engrava_inputs == sqlite_inputs


# --- 5. EncryptedSession over the adapter -----------------------------------------------


_ENCRYPTION_KEY = "0" * 43 + "="  # a syntactically valid urlsafe-b64 Fernet-shaped key for tests


@dataclass(frozen=True)
class _EncryptedTurnsResult:
    decrypted_items: list[Any]
    model_inputs: list[Any]


async def _run_two_encrypted_turns(encrypted: EncryptedSession) -> _EncryptedTurnsResult:
    steps = [
        [agents_testing.assistant_message("first encrypted reply")],
        [agents_testing.assistant_message("second encrypted reply")],
    ]
    model = agents_testing.ScriptedModel(list(steps))
    agent = agents.Agent(name="tester", model=model)
    await agents.Runner.run(agent, "first secret turn", session=encrypted)
    await agents.Runner.run(agent, "second secret turn", session=encrypted)
    return _EncryptedTurnsResult(
        decrypted_items=list(await encrypted.get_items()),
        model_inputs=[call.input for call in model.calls],
    )


async def test_encrypted_session_over_the_adapter_round_trips_and_stores_ciphertext(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``EncryptedSession`` over the adapter decrypts the same as over SQLiteSession.

    Expected: decrypted items equal on both underlying sessions, and
    the adapter's own stored content is ciphertext, not the plaintext.
    Source: same as SQLiteSession (the SDK's own documented contract).
    """
    session_id = "other-paths-encrypted"
    engrava_session = opened_store.session(session_id)
    # The SDK annotates `underlying_session` as `SessionABC`; `EngravaSession`
    # satisfies `Session` structurally rather than by subclassing it (see the
    # adapter's own design). The cast documents that intentional mismatch
    # rather than widening the parameter's own declared type.
    encrypted_engrava = EncryptedSession(
        session_id=session_id,
        underlying_session=cast("SessionABC", engrava_session),
        encryption_key=_ENCRYPTION_KEY,
    )
    engrava_result = await _run_two_encrypted_turns(encrypted_engrava)

    sqlite_dir = tmp_path / "sqlite-encrypted"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession(session_id, str(sqlite_dir / "s.db"))
    try:
        encrypted_sqlite = EncryptedSession(
            session_id=session_id,
            underlying_session=sqlite_session,
            encryption_key=_ENCRYPTION_KEY,
        )
        sqlite_result = await _run_two_encrypted_turns(encrypted_sqlite)
    finally:
        sqlite_session.close()

    # Decrypted items equal on both underlying sessions -- exact equality,
    # which already implies every assistant item survived and in order,
    # not merely that the two marker strings are present somewhere.
    assert engrava_result.decrypted_items == sqlite_result.decrypted_items
    # Both models received the same two turns' worth of input, in order --
    # the comparable result's third facet, same as every other
    # differential scenario in this suite.
    assert engrava_result.model_inputs == sqlite_result.model_inputs
    decrypted_items = engrava_result.decrypted_items
    assert any("first secret turn" in str(item) for item in decrypted_items)
    assert any("second secret turn" in str(item) for item in decrypted_items)

    # The adapter's own stored content is ciphertext, not the plaintext --
    # read straight from the underlying store, bypassing the wrapper.
    raw_items = await engrava_session.get_items()
    assert raw_items
    for raw_item in raw_items:
        assert "first secret turn" not in str(raw_item)
        assert "second secret turn" not in str(raw_item)


# --- 6. OpenAIResponsesCompactionSession over the adapter, ordinary path only -----------
#
# Confirmed at the SDK source (agents/memory/openai_responses_compaction_session.py):
# the client (`AsyncOpenAI`, lazily defaulted from `get_default_openai_client()`) is
# only ever touched inside the compaction-triggering path, gated by
# `should_trigger_compaction` (default: 10+ compaction candidates). Construction stores
# `client` unused, and `get_items`/`add_items`/`pop_item`/`clear_session` never reach
# that gate while the item count stays under the default threshold -- so the ordinary
# path below makes no network call on either end of the declared range.


@dataclass(frozen=True)
class _CompactionWrapperResult:
    after_add: list[Any]
    underlying_after_add: list[Any]
    popped: Any
    after_clear: list[Any]


async def _run_compaction_wrapper_ordinary_path(
    underlying: Session, items: list[TResponseInputItem], *, session_id: str
) -> _CompactionWrapperResult:
    wrapped = OpenAIResponsesCompactionSession(session_id=session_id, underlying_session=underlying)
    await wrapped.add_items(items)
    after_add = list(await wrapped.get_items())
    # Read straight from the underlying session, bypassing the wrapper --
    # confirms the ordinary path writes through verbatim, not merely that
    # the wrapper's own read reconstructs the same items some other way.
    underlying_after_add = list(await underlying.get_items())
    popped = await wrapped.pop_item()
    await wrapped.clear_session()
    after_clear = list(await wrapped.get_items())
    return _CompactionWrapperResult(after_add, underlying_after_add, popped, after_clear)


async def test_compaction_session_ordinary_path_never_triggers_compaction(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """The compaction wrapper's ordinary (non-compacting) path writes through verbatim.

    Expected: the wrapper's own read, the underlying write-through, the
    pop and the clear all match SQLiteSession; no network call below
    the compaction-candidate threshold.
    Source: the adapter's documented contract: confirmed at the SDK
    source (construction and the ordinary path make no network call
    below that threshold).
    """
    session_id = "other-paths-compaction"
    items: list[TResponseInputItem] = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]

    engrava_session = opened_store.session(session_id)
    engrava = await _run_compaction_wrapper_ordinary_path(
        engrava_session, items, session_id=session_id
    )
    assert engrava.after_add == items
    assert engrava.underlying_after_add == items  # the ordinary path wrote through verbatim

    sqlite_dir = tmp_path / "sqlite-compaction"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession(session_id, str(sqlite_dir / "s.db"))
    try:
        sqlite = await _run_compaction_wrapper_ordinary_path(
            sqlite_session, items, session_id=session_id
        )
    finally:
        sqlite_session.close()

    assert engrava.after_add == sqlite.after_add
    assert engrava.popped == sqlite.popped == items[-1]
    assert engrava.after_clear == sqlite.after_clear == []
