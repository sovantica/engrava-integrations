"""Failed writes inside real runs, then retry or resume.

The oracle is differential, with a fault-injecting ``SQLiteSession``
subclass on one side and the adapter's real core seams -- a hooks class for
a failure before the commit, a derived-records producer for one after it --
armed on the other. Both sides fire only on the first append whose batch
contains a content marker, and disarm themselves for the rest of the run, so
a multi-item batch containing the marker more than once still fails only
once.

The expected outcomes below were measured against the real SDK, on the
SDK's own ``SQLiteSession``, at both ends of the declared version range
(the scripts and their recorded output are kept with this suite's
evidence). The adapter must reproduce them exactly; a run that differs is
not something this module decides to loosen.
"""

from __future__ import annotations

import asyncio
import importlib.metadata
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import agents
import agents.testing as agents_testing
import pytest
from packaging.version import Version

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config
from tests.openai_agents._injected_failure_hooks import INJECTED_FAILURE_MARKER as MARKER

if TYPE_CHECKING:
    from pathlib import Path

    from agents.memory import Session


pytestmark = pytest.mark.integration

_INSTALLED_OPENAI_AGENTS = Version(importlib.metadata.version("openai-agents"))
_HAS_0_23_RESUME_REAPPEND = Version("0.23.0") <= _INSTALLED_OPENAI_AGENTS


class _FaultInjectingSQLiteSession(agents.SQLiteSession):
    """The oracle's own fault injection: fails ``add_items`` once, on the marked batch.

    ``mode`` is ``"before_commit"`` (raises before the SDK's own insert),
    ``"after_commit"`` (inserts, then raises), or ``None`` (no fault at all).
    """

    def __init__(self, session_id: str, db_path: str, mode: str | None) -> None:
        super().__init__(session_id, db_path)
        self._mode = mode
        self._armed = mode is not None

    async def add_items(self, items: list[Any]) -> None:
        has_marker = MARKER in json.dumps(items)
        if self._armed and has_marker and self._mode == "before_commit":
            self._armed = False
            msg = "injected"
            raise RuntimeError(msg)
        await super().add_items(items)
        if self._armed and has_marker and self._mode == "after_commit":
            self._armed = False
            msg = "injected"
            raise RuntimeError(msg)


def _spy_on_add_items(session: Session) -> list[tuple[str, ...]]:
    """Record every ``add_items`` call's item types, with ``"*"`` when the batch is marked."""
    calls: list[tuple[str, ...]] = []
    original = session.add_items

    async def _wrapped(items: list[Any]) -> None:
        item_types = tuple(item.get("type", item.get("role")) for item in items)
        has_marker = MARKER in json.dumps(items)
        calls.append((*item_types, "*") if has_marker else item_types)
        await original(items)

    session.add_items = _wrapped  # type: ignore[method-assign]
    return calls


def _adapter_extra_yaml(mode: str | None) -> str:
    if mode == "before_commit":
        return (
            'hooks:\n  class: "tests.openai_agents._injected_failure_hooks.FailBeforeCommitHooks"\n'
        )
    if mode == "after_commit":
        return (
            "derive:\n  enabled: true\n  on_error: raise\n"
            'hooks:\n  class: "tests.openai_agents._injected_failure_hooks.'
            'FailAfterCommitProducer"\n'
        )
    return ""


async def _adapter_session_for(tmp_path: Path, mode: str | None) -> tuple[Session, Any]:
    config_path = write_config(tmp_path, extra_yaml=_adapter_extra_yaml(mode))
    # Lifecycle calls refuse a thread with a running event loop; offloaded
    # through a worker thread, as every async caller in this suite does.
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    return store.session("failed-writes"), store


# --- Fresh-input retry --------------------------------------------------------------------


def _expected_user_item(content: str) -> dict[str, Any]:
    """The exact item the SDK stores for a plain user-text input."""
    return {"role": "user", "content": content}


def _expected_message_item(text: str) -> dict[str, Any]:
    """The exact item the SDK stores for ``agents_testing.assistant_message(text)``.

    Matches that factory's own fixed ``item_id`` and content-part shape --
    measured against the real SDK (see the module docstring), not a
    re-derivation of its internal format.
    """
    return {
        "id": "scripted-message",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }


@dataclass(frozen=True)
class _RetryExpectation:
    first_run: str
    second_run: str
    appends: tuple[tuple[str, ...], ...]
    final_items: tuple[dict[str, Any], ...]


_RETRY_EXPECTATIONS: dict[str | None, _RetryExpectation] = {
    None: _RetryExpectation(
        first_run="ok",
        second_run="ok",
        appends=(("user",), ("message", "*"), ("user",), ("message",)),
        final_items=(
            _expected_user_item("hi"),
            _expected_message_item(f"answer {MARKER}"),
            _expected_user_item("hi"),
            _expected_message_item("answer again"),
        ),
    ),
    "before_commit": _RetryExpectation(
        first_run="raise",
        second_run="ok",
        appends=(("user",), ("message", "*"), ("user",), ("message",)),
        # The marked batch never committed: only the first run's own user
        # input (a separate, unmarked append) survives alongside the
        # second run's full turn.
        final_items=(
            _expected_user_item("hi"),
            _expected_user_item("hi"),
            _expected_message_item("answer again"),
        ),
    ),
    "after_commit": _RetryExpectation(
        first_run="raise",
        second_run="ok",
        appends=(("user",), ("message", "*"), ("user",), ("message",)),
        final_items=(
            _expected_user_item("hi"),
            _expected_message_item(f"answer {MARKER}"),
            _expected_user_item("hi"),
            _expected_message_item("answer again"),
        ),
    ),
}


async def _run_retry_scenario(
    session: Session, model: agents_testing.ScriptedModel
) -> dict[str, Any]:
    calls = _spy_on_add_items(session)
    agent = agents.Agent(name="tester", model=model)
    outcome: dict[str, Any] = {}
    try:
        result = await agents.Runner.run(agent, "hi", session=session)
        outcome["run1"] = ("ok", result.final_output)
        outcome["run1_exception_type"] = None
    except RuntimeError as exc:
        outcome["run1"] = ("raise", str(exc))
        outcome["run1_exception_type"] = type(exc)
    try:
        result = await agents.Runner.run(agent, "hi", session=session)
        outcome["run2"] = ("ok", result.final_output)
        outcome["run2_exception_type"] = None
    except RuntimeError as exc:
        outcome["run2"] = ("raise", str(exc))
        outcome["run2_exception_type"] = type(exc)
    outcome["appends"] = tuple(calls)
    outcome["items"] = await session.get_items()
    outcome["model_call_count"] = len(model.calls)
    outcome["model_call_inputs"] = [call.input for call in model.calls]
    return outcome


_RETRY_STEPS = [
    [agents_testing.assistant_message(f"answer {MARKER}")],
    [agents_testing.assistant_message("answer again")],
]


@pytest.mark.parametrize("mode", [None, "before_commit", "after_commit"])
async def test_fresh_input_retry_matches_the_measured_table(
    tmp_path: Path, mode: str | None
) -> None:
    """Measured on the real SDK at both ends of the range (see the module docstring).

    Expected: the measured table's own outcomes (first/second run
    status, appends, final items, model-call inputs), identical on both
    sides.
    Source: engrava's documented behaviour, measured against the real
    SDK at both ends of the declared version range (see the module
    docstring).
    """
    expectation = _RETRY_EXPECTATIONS[mode]

    adapter_session, store = await _adapter_session_for(tmp_path, mode)
    try:
        adapter_model = agents_testing.ScriptedModel(list(_RETRY_STEPS))
        adapter_outcome = await _run_retry_scenario(adapter_session, adapter_model)
    finally:
        await asyncio.to_thread(store.close)

    sqlite_dir = tmp_path / "sqlite-retry"
    sqlite_dir.mkdir()
    sqlite_session = _FaultInjectingSQLiteSession("failed-writes", str(sqlite_dir / "s.db"), mode)
    try:
        sqlite_model = agents_testing.ScriptedModel(list(_RETRY_STEPS))
        sqlite_outcome = await _run_retry_scenario(sqlite_session, sqlite_model)
    finally:
        sqlite_session.close()

    assert adapter_outcome["run1"][0] == expectation.first_run == sqlite_outcome["run1"][0]
    assert adapter_outcome["run2"][0] == expectation.second_run == sqlite_outcome["run2"][0]
    assert adapter_outcome["appends"] == expectation.appends == sqlite_outcome["appends"]
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    # The exact original items (role/content/marker), not merely their
    # type names -- a changed role or a lost marker would otherwise pass.
    assert adapter_outcome["items"] == list(expectation.final_items)
    # Every run calls the model exactly once (two runs, two calls), with
    # the same input on both sides.
    assert adapter_outcome["model_call_count"] == 2 == sqlite_outcome["model_call_count"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    # The exact exception type, not only its message -- a relabelled
    # RuntimeError subclass carrying the same text would otherwise pass.
    assert adapter_outcome["run1_exception_type"] == sqlite_outcome["run1_exception_type"]
    assert adapter_outcome["run2_exception_type"] == sqlite_outcome["run2_exception_type"]
    if expectation.first_run == "raise":
        assert adapter_outcome["run1"][1] == "injected" == sqlite_outcome["run1"][1]
        assert adapter_outcome["run1_exception_type"] is RuntimeError


# --- Checkpoint resume --------------------------------------------------------------------


@agents.function_tool(needs_approval=True)
def _marked_tool() -> str:
    """Return a fixed string that carries the marker, once approved."""
    return f"done {MARKER}"


_RESUME_STEPS = [
    [agents_testing.function_call("_marked_tool", {}, call_id="resume-1")],
    [agents_testing.assistant_message("final answer")],
]


def _expected_resume_items(*, includes_tool_output: bool) -> list[dict[str, Any]]:
    """The exact items this suite's own scripted resume run is measured to store.

    Built from the same deterministic test-double factories the scenario
    itself uses (``_marked_tool``'s fixed call id, and the scripted final
    message) -- measured against the real SDK (see the module docstring),
    not a re-derivation of its internal item shape. ``includes_tool_output``
    is ``False`` only for the 0.22.x case where a failed resume loses the
    pending tool output entirely; the item *shapes* themselves do not vary
    by installed version, only whether that one item is there at all.
    """
    items: list[dict[str, Any]] = [
        _expected_user_item("go"),
        {
            "id": "resume-1",
            "call_id": "resume-1",
            "type": "function_call",
            "name": "_marked_tool",
            "arguments": "{}",
        },
    ]
    if includes_tool_output:
        items.append(
            {
                "call_id": "resume-1",
                "type": "function_call_output",
                "output": f"done {MARKER}",
            }
        )
    items.append(_expected_message_item("final answer"))
    return items


async def _run_resume_scenario(
    session: Session, model: agents_testing.ScriptedModel
) -> dict[str, Any]:
    calls = _spy_on_add_items(session)
    agent = agents.Agent(name="tester", model=model, tools=[_marked_tool])
    first = await agents.Runner.run(agent, "go", session=session)
    assert len(first.interruptions) == 1
    state = first.to_state()
    state.approve(first.interruptions[0])
    outcome: dict[str, Any] = {}
    try:
        second = await agents.Runner.run(agent, state, session=session)
        outcome["first_resume"] = ("ok", second.final_output)
        outcome["first_resume_exception_type"] = None
    except RuntimeError as exc:
        outcome["first_resume"] = ("raise", str(exc))
        outcome["first_resume_exception_type"] = type(exc)
        third = await agents.Runner.run(agent, state, session=session)
        outcome["second_resume"] = ("ok", third.final_output)
    outcome["appends"] = tuple(calls)
    outcome["items"] = await session.get_items()
    outcome["model_call_count"] = len(model.calls)
    outcome["model_call_inputs"] = [call.input for call in model.calls]
    return outcome


async def _resume_both_sides(
    tmp_path: Path, mode: str | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    adapter_session, store = await _adapter_session_for(tmp_path, mode)
    try:
        adapter_model = agents_testing.ScriptedModel(list(_RESUME_STEPS))
        adapter_outcome = await _run_resume_scenario(adapter_session, adapter_model)
    finally:
        await asyncio.to_thread(store.close)

    sqlite_dir = tmp_path / "sqlite-resume"
    sqlite_dir.mkdir()
    sqlite_session = _FaultInjectingSQLiteSession("failed-writes", str(sqlite_dir / "s.db"), mode)
    try:
        sqlite_model = agents_testing.ScriptedModel(list(_RESUME_STEPS))
        sqlite_outcome = await _run_resume_scenario(sqlite_session, sqlite_model)
    finally:
        sqlite_session.close()

    return adapter_outcome, sqlite_outcome


async def test_checkpoint_resume_no_fault_matches(tmp_path: Path) -> None:
    """No fault: one clean resume, same at 0.22.x and 0.23.x.

    Expected: one clean resume, with the exact measured items and model
    inputs, identical at both ends.
    Source: engrava's documented behaviour, measured against the real
    SDK at both ends of the declared version range (see the module
    docstring).
    """
    adapter_outcome, sqlite_outcome = await _resume_both_sides(tmp_path, None)

    for outcome in (adapter_outcome, sqlite_outcome):
        assert outcome["first_resume"] == ("ok", "final answer")
        assert outcome["appends"] == (
            ("user",),
            ("function_call",),
            ("function_call_output", "*"),
            ("message",),
        )
        assert outcome["items"] == _expected_resume_items(includes_tool_output=True)
        assert outcome["model_call_count"] == 2
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    assert (
        adapter_outcome["first_resume_exception_type"]
        == sqlite_outcome["first_resume_exception_type"]
    )


@pytest.mark.skipif(
    not _HAS_0_23_RESUME_REAPPEND,
    reason="the before-commit resume re-append is openai-agents 0.23.x behaviour",
)
async def test_checkpoint_resume_before_commit_0_23_reappends_the_pending_write(
    tmp_path: Path,
) -> None:
    """0.23.x: a failed resume re-appends the pending tool-output write on the next resume.

    Expected: the first resume raises, the second resume re-appends the
    pending tool-output write and completes, with the exact measured
    items and model inputs.
    Source: engrava's documented behaviour, measured against the real
    SDK at this end of the declared version range (see the module
    docstring).
    """
    adapter_outcome, sqlite_outcome = await _resume_both_sides(tmp_path, "before_commit")

    for outcome in (adapter_outcome, sqlite_outcome):
        assert outcome["first_resume"] == ("raise", "injected")
        assert outcome["first_resume_exception_type"] is RuntimeError
        assert outcome["second_resume"] == ("ok", "final answer")
        assert outcome["appends"] == (
            ("user",),
            ("function_call",),
            ("function_call_output", "*"),
            ("function_call_output", "*"),
            ("message",),
        )
        assert outcome["items"] == _expected_resume_items(includes_tool_output=True)
        assert outcome["model_call_count"] == 2
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    assert (
        adapter_outcome["first_resume_exception_type"]
        == sqlite_outcome["first_resume_exception_type"]
    )


@pytest.mark.skipif(
    _HAS_0_23_RESUME_REAPPEND,
    reason="this is openai-agents 0.22.x's own row; 0.23.x has its own test above",
)
async def test_checkpoint_resume_after_commit_0_22_re_appends_nothing(tmp_path: Path) -> None:
    """0.22.x: a failure after the commit stores the pending write once; resume appends nothing.

    Expected: the first resume raises, the second resume appends
    nothing new, with the exact measured items and model inputs.
    Source: engrava's documented behaviour, measured against the real
    SDK at this end of the declared version range (see the module
    docstring).
    """
    adapter_outcome, sqlite_outcome = await _resume_both_sides(tmp_path, "after_commit")

    for outcome in (adapter_outcome, sqlite_outcome):
        assert outcome["first_resume"] == ("raise", "injected")
        assert outcome["first_resume_exception_type"] is RuntimeError
        assert outcome["second_resume"] == ("ok", "final answer")
        assert outcome["appends"] == (
            ("user",),
            ("function_call",),
            ("function_call_output", "*"),
            ("message",),
        )
        assert outcome["items"] == _expected_resume_items(includes_tool_output=True)
        assert outcome["model_call_count"] == 2
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    assert (
        adapter_outcome["first_resume_exception_type"]
        == sqlite_outcome["first_resume_exception_type"]
    )


@pytest.mark.skipif(
    not _HAS_0_23_RESUME_REAPPEND,
    reason="this is openai-agents 0.23.x's own row; 0.22.x has its own test above",
)
async def test_checkpoint_resume_after_commit_0_23_re_appends_nothing(tmp_path: Path) -> None:
    """0.23.x: a failure after the commit stores the pending write once; resume appends nothing.

    Measured identically to the 0.22.x row above, but kept as its own
    test case per version, since each row is a separate, independently
    skipped measurement rather than one assumed to cover the other.

    Expected: the first resume raises, the second resume appends
    nothing new, with the exact measured items and model inputs.
    Source: engrava's documented behaviour, measured against the real
    SDK at this end of the declared version range (see the module
    docstring).
    """
    adapter_outcome, sqlite_outcome = await _resume_both_sides(tmp_path, "after_commit")

    for outcome in (adapter_outcome, sqlite_outcome):
        assert outcome["first_resume"] == ("raise", "injected")
        assert outcome["first_resume_exception_type"] is RuntimeError
        assert outcome["second_resume"] == ("ok", "final answer")
        assert outcome["appends"] == (
            ("user",),
            ("function_call",),
            ("function_call_output", "*"),
            ("message",),
        )
        assert outcome["items"] == _expected_resume_items(includes_tool_output=True)
        assert outcome["model_call_count"] == 2
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    assert (
        adapter_outcome["first_resume_exception_type"]
        == sqlite_outcome["first_resume_exception_type"]
    )


@pytest.mark.skipif(
    _HAS_0_23_RESUME_REAPPEND,
    reason="the lost-tool-output resume is openai-agents 0.22.x behaviour",
)
async def test_checkpoint_resume_before_commit_0_22_loses_the_tool_output(
    tmp_path: Path,
) -> None:
    """0.22.x: a failed resume loses the pending tool output -- the SDK's own behaviour too.

    Expected: the first resume raises, the second resume loses the
    pending tool-output write (it never re-appears), with the exact
    measured items and model inputs.
    Source: engrava's documented behaviour, measured against the real
    SDK at this end of the declared version range (see the module
    docstring).
    """
    adapter_outcome, sqlite_outcome = await _resume_both_sides(tmp_path, "before_commit")

    for outcome in (adapter_outcome, sqlite_outcome):
        assert outcome["first_resume"] == ("raise", "injected")
        assert outcome["first_resume_exception_type"] is RuntimeError
        assert outcome["second_resume"] == ("ok", "final answer")
        assert outcome["appends"] == (
            ("user",),
            ("function_call",),
            ("function_call_output", "*"),
            ("message",),
        )
        assert outcome["items"] == _expected_resume_items(includes_tool_output=False)
        assert outcome["model_call_count"] == 2
    assert adapter_outcome["items"] == sqlite_outcome["items"]
    assert adapter_outcome["model_call_inputs"] == sqlite_outcome["model_call_inputs"]
    assert (
        adapter_outcome["first_resume_exception_type"]
        == sqlite_outcome["first_resume_exception_type"]
    )
