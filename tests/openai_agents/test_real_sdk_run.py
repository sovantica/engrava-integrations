"""A real SDK run, no network, two turns."""

from __future__ import annotations

from typing import TYPE_CHECKING

import agents
import agents.testing as agents_testing
import pytest

if TYPE_CHECKING:
    from engrava_integrations.openai_agents import EngravaSessionStore


pytestmark = pytest.mark.integration


async def test_runner_run_two_turns_replays_first_turn_into_the_second(
    opened_store: EngravaSessionStore,
) -> None:
    session = opened_store.session("real-run")
    model = agents_testing.ScriptedModel(
        [
            [agents_testing.assistant_message("Hello! First turn.")],
            [agents_testing.assistant_message("Second turn reply.")],
        ]
    )
    agent = agents.Agent(name="tester", model=model, instructions="test")

    result1 = await agents.Runner.run(agent, "first user message", session=session)
    assert result1.final_output == "Hello! First turn."

    result2 = await agents.Runner.run(agent, "second user message", session=session)
    assert result2.final_output == "Second turn reply."

    # The second turn's model input contains the first turn's items.
    second_call_input = model.calls[1].input
    flattened = str(second_call_input)
    assert "first user message" in flattened
    assert "Hello! First turn." in flattened

    stored = await session.get_items()
    assert len(stored) == 4  # two user inputs + two assistant outputs
