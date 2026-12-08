"""Shared differential-scenario harness, used by the real-run test modules.

Runs one scenario function against both a fresh ``EngravaSession`` (from a
store opened on a temporary database) and a fresh file-backed
``agents.SQLiteSession`` in a temporary directory, each with its own freshly
built ``agents.testing.ScriptedModel`` carrying identical steps. A scenario's
comparable result is: the stored items, the model input of every recorded
model call, and the type of any exception the run raised.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import agents
import agents.testing as agents_testing
from agents.memory import Session, SessionSettings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from engrava_integrations.openai_agents import EngravaSessionStore

#: One scenario: given a session and the model it must drive the run
#: through, perform the run(s) under test. Raises whatever the run raises;
#: the harness records the exception type rather than letting the test fail
#: on the comparison side's own raise.
ScenarioFn = Callable[[Session, agents_testing.ScriptedModel], Awaitable[None]]


@dataclass(frozen=True)
class ScenarioResult:
    """One scenario's comparable result, from one side of the differential."""

    items: list[Any]
    model_call_inputs: list[Any]
    exception_type: type[BaseException] | None


async def run_scenario_on(
    session: Session,
    model: agents_testing.ScriptedModel,
    scenario: ScenarioFn,
) -> ScenarioResult:
    """Run ``scenario`` against one side, recording its comparable result.

    Exported for a scenario that needs more than one session per side (an
    interleaved-sessions or multi-agent case) and so cannot go through
    :func:`run_differential`'s single-session shape.
    """
    exception_type: type[BaseException] | None = None
    try:
        await scenario(session, model)
    except Exception as exc:  # noqa: BLE001 -- recorded for comparison, never swallowed
        exception_type = type(exc)
    items = list(await session.get_items())
    inputs = [call.input for call in model.calls]
    return ScenarioResult(items=items, model_call_inputs=inputs, exception_type=exception_type)


def sqlite_session_in(
    tmp_path: Path, session_id: str, *, session_settings: SessionSettings | None = None
) -> agents.SQLiteSession:
    """Build a fresh file-backed ``SQLiteSession`` under ``tmp_path``, the harness's other side."""
    sqlite_dir = tmp_path / "sqlite-differential"
    sqlite_dir.mkdir(exist_ok=True)
    return agents.SQLiteSession(
        session_id, str(sqlite_dir / "sessions.db"), session_settings=session_settings
    )


async def run_differential(
    *,
    opened_store: EngravaSessionStore,
    tmp_path: Path,
    session_id: str,
    steps: Sequence[Any],
    scenario: ScenarioFn,
    session_settings: SessionSettings | None = None,
) -> tuple[ScenarioResult, ScenarioResult]:
    """Run ``scenario`` on a fresh ``EngravaSession`` and a fresh ``SQLiteSession``.

    Args:
        opened_store: The store the ``EngravaSession`` side is drawn from.
        tmp_path: Used for the ``SQLiteSession`` side's own database file, in
            a subdirectory distinct from the store's own.
        session_id: Passed verbatim to both sides.
        steps: The scripted model steps, identical on both sides. A fresh
            ``ScriptedModel`` is built from them for each side, so neither
            side's calls are visible to the other.
        scenario: Runs the actual scenario against one side at a time.
        session_settings: Forwarded to both sides' own session construction
            (not ``RunConfig``).

    Returns:
        ``(engrava_result, sqlite_result)``, each comparable independently.

    """
    engrava_session = opened_store.session(session_id, session_settings=session_settings)
    engrava_model = agents_testing.ScriptedModel(list(steps))
    engrava_result = await run_scenario_on(engrava_session, engrava_model, scenario)

    sqlite_session = sqlite_session_in(tmp_path, session_id, session_settings=session_settings)
    try:
        sqlite_model = agents_testing.ScriptedModel(list(steps))
        sqlite_result = await run_scenario_on(sqlite_session, sqlite_model, scenario)
    finally:
        sqlite_session.close()

    return engrava_result, sqlite_result


def assert_scenarios_match(engrava_result: ScenarioResult, sqlite_result: ScenarioResult) -> None:
    """Assert the three comparable facets are identical between both sides."""
    assert engrava_result.exception_type == sqlite_result.exception_type, (
        engrava_result.exception_type,
        sqlite_result.exception_type,
    )
    assert engrava_result.model_call_inputs == sqlite_result.model_call_inputs
    assert engrava_result.items == sqlite_result.items
