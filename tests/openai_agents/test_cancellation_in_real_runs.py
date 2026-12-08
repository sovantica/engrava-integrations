"""Cancellation in real runs, and in the offloaded synchronous lifecycle.

Every held call below is held on a plain ``asyncio.Event`` native to
whichever loop actually runs it -- never an ``asyncio.to_thread``-wrapped
wait, which blocks a real OS thread that ``Task.cancel()`` cannot preempt
once it has started (confirmed by hand: that shape turns a cancellation
test into a hang, not a cancellation). Every signal back across a thread
boundary uses a ``threading.Event`` or ``call_soon_threadsafe``, per the
suite's own determinism rule.

Expected outcome, source: the SDK's own documented and observed behaviour,
identical on both sessions -- except where the cancellation lands inside a
session call, where the adapter follows its own store's cancellation
instead (the one documented difference from ``SQLiteSession``; see the
adapter's own README).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import threading
from typing import TYPE_CHECKING, Any

import agents
import agents.testing as agents_testing
import pytest

from engrava_integrations.openai_agents import EngravaSessionStore, SessionStoreClosedError
from tests.conftest import write_config
from tests.openai_agents._holding_hooks import HoldAfterCommitProducer, HoldBeforeCommitHooks

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from agents import TResponseInputItem
    from agents.memory import Session
    from engrava import SqliteEngravaCore


pytestmark = pytest.mark.integration

_POLL_INTERVAL_SECONDS = 0.01


async def _poll_until(predicate: Callable[[], bool], *, bound_seconds: float = 5.0) -> None:
    """Poll a condition with no event of its own to wait on, bounded by ``bound_seconds``.

    Used only for a private, in-process asyncio flag (``RunResultStreaming``'s
    own ``_waiting_on_event_queue``) that this suite has no other handshake
    for -- the same kind of bounded poll ``conftest.py``'s own
    ``main_thread_is_blocked_in_a_wait`` uses for an OS-thread condition with
    no event of its own.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + bound_seconds
    while not predicate():
        if loop.time() >= deadline:
            msg = f"condition never became true within {bound_seconds}s"
            raise AssertionError(msg)
        await asyncio.sleep(_POLL_INTERVAL_SECONDS)


async def _after_cancellation_store_is_still_usable(
    session: Session, *, store: EngravaSessionStore | None = None
) -> None:
    """One more real, scripted ``Runner.run`` turn on the same session succeeds.

    Shared postcondition for every cancelled-run case below: after the
    cancellation, the store stays open, the same session completes one more
    turn, and -- where ``store`` is given, since only the adapter's own
    store has a bridge to check at all -- its close then leaves the
    bridge's own loop thread exited, not merely called.
    """
    model = agents_testing.ScriptedModel([[agents_testing.assistant_message("still usable")]])
    agent = agents.Agent(name="tester-after-cancellation", model=model)
    result = await agents.Runner.run(agent, "one more turn", session=session)
    assert result.final_output == "still usable"

    if store is not None:
        bridge_thread = store._bridge._thread
        assert bridge_thread is not None
        await asyncio.to_thread(store.close)
        await asyncio.to_thread(bridge_thread.join, 5)
        assert not bridge_thread.is_alive(), "the bridge thread must have exited"


# --- (i) Runs: a Runner.run task cancelled while the model call is held -------------------


async def _run_cancelled_during_model_call(
    session: Session, model: agents_testing.ScriptedModel
) -> list[Any]:
    call_started = threading.Event()

    async def _hang(_call: agents_testing.ModelCall) -> list[Any]:
        call_started.set()
        # Bounded even though the only intended release is a cancellation:
        # a lost cancellation must fail the test, not hang it forever.
        await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
        return []  # pragma: no cover -- unreachable

    model.enqueue(agents_testing.ModelStep.respond(_hang))
    agent = agents.Agent(name="tester", model=model)
    task = asyncio.ensure_future(agents.Runner.run(agent, "hi", session=session))
    assert await asyncio.to_thread(call_started.wait, 5), "the model call never started"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return await session.get_items()


async def test_run_cancelled_while_model_call_held_matches_sqlite_session(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """Cancelling a run while its own model call hangs stores the same items as SQLiteSession.

    Expected: the same items on both sides -- the user's own input is
    already committed before the model is ever called, and nothing
    beyond that is left half-written.
    Source: same as SQLiteSession (the SDK's own documented behaviour).
    """
    engrava_session = opened_store.session("cancel-model-call")
    engrava_model = agents_testing.ScriptedModel([])
    engrava_items = await _run_cancelled_during_model_call(engrava_session, engrava_model)
    await _after_cancellation_store_is_still_usable(engrava_session, store=opened_store)

    sqlite_dir = tmp_path / "sqlite-cancel"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession("cancel-model-call", str(sqlite_dir / "s.db"))
    try:
        sqlite_model = agents_testing.ScriptedModel([])
        sqlite_items = await _run_cancelled_during_model_call(sqlite_session, sqlite_model)
        await _after_cancellation_store_is_still_usable(sqlite_session)
    finally:
        sqlite_session.close()

    # Both models received the same call's own input -- the comparable
    # result's third facet, same as every other differential scenario in
    # this suite.
    assert [c.input for c in engrava_model.calls] == [c.input for c in sqlite_model.calls]

    # The SDK persists the new turn's user input before ever calling the
    # model, on both sides -- so the held call's own item is already
    # committed by the time the cancellation lands; what is under test is
    # that nothing *beyond* that, on either side, is left half-written.
    assert engrava_items == sqlite_items == [{"role": "user", "content": "hi"}]


# --- (i) Runs: add_items cancelled before / after its commit -- engrava's own ---------


def _spy_on_add_items(session: Session) -> list[int]:
    """Record every ``add_items`` call's own batch size, in order."""
    calls: list[int] = []
    original = session.add_items

    async def _wrapped(items: list[TResponseInputItem]) -> None:
        calls.append(len(items))
        await original(items)

    session.add_items = _wrapped  # type: ignore[method-assign]
    return calls


async def test_add_items_cancelled_before_its_commit_rolls_back_and_cancels_the_caller(
    tmp_path: Path,
) -> None:
    """A mutation cancelled before its commit rolls back, like every other cancellation.

    The run's own input is two items, not one: the SDK saves both in a
    single ``add_items`` call (confirmed below, by a spy, at both ends of
    the declared range -- see the module docstring), so the first item is
    already inserted inside ``bulk_store``'s own transaction by the time
    the hold at the second item's own ``on_store`` call lands the
    cancellation. "The batch never committed" then depends on the
    adapter's own rollback of that already-run first insert, not on
    nothing having run at all.

    Expected: the batch never committed -- get_items() returns empty
    afterward -- and the caller receives the cancellation.
    Source: the adapter's documented contract: a cancellation delivered
    before a mutation's own commit rolls the whole scope back.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.openai_agents._holding_hooks.HoldBeforeCommitHooks"\n'
        ),
    )
    HoldBeforeCommitHooks.started = threading.Event()
    HoldBeforeCommitHooks.ended = threading.Event()
    HoldBeforeCommitHooks.outcome = []
    try:
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
        try:
            session = store.session("cancel-before-commit")
            add_items_calls = _spy_on_add_items(session)
            model = agents_testing.ScriptedModel([[agents_testing.assistant_message("reply")]])
            agent = agents.Agent(name="tester", model=model)
            items: list[TResponseInputItem] = [
                {"role": "user", "content": "item-a"},
                {"role": "user", "content": "item-b"},
            ]
            task = asyncio.ensure_future(agents.Runner.run(agent, items, session=session))
            assert await asyncio.to_thread(HoldBeforeCommitHooks.started.wait, 5), (
                "the before-commit hold never started"
            )
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            # The caller's own cancellation must have actually reached the
            # hold -- a hang-guard timeout there would also roll back (the
            # core catches any BaseException) and so would pass the checks
            # below for the wrong reason: false assurance, not real
            # coverage of cancellation propagation.
            assert await asyncio.to_thread(HoldBeforeCommitHooks.ended.wait, 5), (
                "the hold never ended"
            )
            assert HoldBeforeCommitHooks.outcome == ["cancelled"], HoldBeforeCommitHooks.outcome
            # Both input items travelled in the one call the hold caught --
            # confirms the premise above, not merely assumes it.
            assert add_items_calls == [2]
            # Checked before anything else: the batch never committed, not
            # even the first item whose own insert already ran.
            assert await session.get_items() == []
            await _after_cancellation_store_is_still_usable(session, store=store)
        finally:
            await asyncio.to_thread(store.close)
    finally:
        HoldBeforeCommitHooks.started = None
        HoldBeforeCommitHooks.ended = None
        HoldBeforeCommitHooks.outcome = None


async def test_add_items_cancelled_after_its_commit_keeps_the_items_stored(
    tmp_path: Path,
) -> None:
    """Once committed, a cancellation after it does not roll the work back.

    Expected: the committed item stays stored despite the caller's later
    cancellation.
    Source: the adapter's documented contract: once a mutation's scope
    has committed, a cancellation after that has nothing left to roll
    back.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n  enabled: true\n  on_error: log\n"
            'hooks:\n  class: "tests.openai_agents._holding_hooks.HoldAfterCommitProducer"\n'
        ),
    )
    HoldAfterCommitProducer.started = threading.Event()
    HoldAfterCommitProducer.ended = threading.Event()
    HoldAfterCommitProducer.outcome = []
    try:
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
        try:
            session = store.session("cancel-after-commit")
            model = agents_testing.ScriptedModel([[agents_testing.assistant_message("reply")]])
            agent = agents.Agent(name="tester", model=model)
            task = asyncio.ensure_future(agents.Runner.run(agent, "hi", session=session))
            assert await asyncio.to_thread(HoldAfterCommitProducer.started.wait, 5), (
                "the after-commit hold never started"
            )
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(HoldAfterCommitProducer.ended.wait, 5), (
                "the hold never ended"
            )
            assert HoldAfterCommitProducer.outcome == ["cancelled"], HoldAfterCommitProducer.outcome
            # The user turn's own item is committed and durable, even though
            # the caller that wrote it was cancelled.
            assert await session.get_items() == [{"role": "user", "content": "hi"}]
            await _after_cancellation_store_is_still_usable(session, store=store)
        finally:
            await asyncio.to_thread(store.close)
    finally:
        HoldAfterCommitProducer.started = None
        HoldAfterCommitProducer.ended = None
        HoldAfterCommitProducer.outcome = None


# --- (i) Runs: streamed cancellation ------------------------------------------------------


@agents.function_tool
async def _hanging_tool() -> str:
    """Signal that it was called, then hang until the test cancels or the run ends it."""
    _HANGING_TOOL_CALLED.set()
    # Bounded even though the only intended release is a cancellation: a
    # lost cancellation must fail the test, not hang it forever.
    await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
    return "unreachable"  # pragma: no cover


_HANGING_TOOL_CALLED = threading.Event()


def _two_turn_steps() -> list[Any]:
    return [
        [agents_testing.function_call("_hanging_tool", {}, call_id="stream-1")],
        [agents_testing.assistant_message("final answer")],
    ]


async def _stream_cancel_immediate(session: Session, model: agents_testing.ScriptedModel) -> None:
    _HANGING_TOOL_CALLED.clear()
    agent = agents.Agent(name="tester", model=model, tools=[_hanging_tool])
    stream_result = agents.Runner.run_streamed(agent, "go", session=session)

    async def _cancel_once_the_tool_is_hanging() -> None:
        # A separate task, not a check inside the consuming loop below: once
        # the tool hangs, no further event will ever arrive on its own, so a
        # check made only between received events would never run again.
        assert await asyncio.to_thread(_HANGING_TOOL_CALLED.wait, 5), "the tool never hung"
        stream_result.cancel(mode="immediate")

    canceller = asyncio.ensure_future(_cancel_once_the_tool_is_hanging())
    async for _event in stream_result.stream_events():
        pass
    await canceller


async def test_stream_cancel_immediate_matches_sqlite_session(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``RunResultStreaming.cancel(mode="immediate")`` stores the same items as SQLiteSession.

    Expected: the same items on both sides.
    Source: same as SQLiteSession (the SDK's own documented behaviour).
    """
    engrava_session = opened_store.session("cancel-stream-immediate")
    engrava_model = agents_testing.ScriptedModel(_two_turn_steps())
    await _stream_cancel_immediate(engrava_session, engrava_model)
    engrava_items = await engrava_session.get_items()
    await _after_cancellation_store_is_still_usable(engrava_session, store=opened_store)

    sqlite_dir = tmp_path / "sqlite-stream-immediate"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession("cancel-stream-immediate", str(sqlite_dir / "s.db"))
    try:
        sqlite_model = agents_testing.ScriptedModel(_two_turn_steps())
        await _stream_cancel_immediate(sqlite_session, sqlite_model)
        sqlite_items = await sqlite_session.get_items()
        await _after_cancellation_store_is_still_usable(sqlite_session)
    finally:
        sqlite_session.close()

    assert engrava_items == sqlite_items
    assert [c.input for c in engrava_model.calls] == [c.input for c in sqlite_model.calls]


async def _stream_cancel_after_turn(session: Session, model: agents_testing.ScriptedModel) -> None:
    agent = agents.Agent(name="tester", model=model)
    stream_result = agents.Runner.run_streamed(agent, "go", session=session)
    # Cancelled on the *second* event, not the first: the first event fires
    # before the model is even called, so cancelling there would stop a
    # turn that never started rather than let an in-progress one finish --
    # the opposite of what "after_turn" is being tested for here.
    index = 0
    async for _event in stream_result.stream_events():
        if index == 1:
            stream_result.cancel(mode="after_turn")
        index += 1


async def test_stream_cancel_after_turn_completes_the_turn_matches_sqlite_session(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """``cancel(mode="after_turn")`` lets the turn finish; the completed turn is stored.

    Expected: the SDK cancels nothing and completes the turn; the same
    items on both sides.
    Source: same as SQLiteSession (the SDK's own documented behaviour).
    """
    steps = [[agents_testing.assistant_message("reply one")]]
    engrava_session = opened_store.session("cancel-stream-after-turn")
    engrava_model = agents_testing.ScriptedModel(list(steps))
    await _stream_cancel_after_turn(engrava_session, engrava_model)
    engrava_items = await engrava_session.get_items()
    await _after_cancellation_store_is_still_usable(engrava_session, store=opened_store)

    sqlite_dir = tmp_path / "sqlite-stream-after-turn"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession("cancel-stream-after-turn", str(sqlite_dir / "s.db"))
    try:
        sqlite_model = agents_testing.ScriptedModel(list(steps))
        await _stream_cancel_after_turn(sqlite_session, sqlite_model)
        sqlite_items = await sqlite_session.get_items()
        await _after_cancellation_store_is_still_usable(sqlite_session)
    finally:
        sqlite_session.close()

    # The turn completed and was stored in full -- "after_turn" cancels
    # nothing of the turn already under way.
    assert len(engrava_items) == 2
    assert engrava_items == sqlite_items
    assert [c.input for c in engrava_model.calls] == [c.input for c in sqlite_model.calls]


async def _consumer_cancelled_awaiting_the_event_queue(
    session: Session, model: agents_testing.ScriptedModel
) -> tuple[list[Any], type[BaseException] | None]:
    """Cancel the consumer task while it is genuinely parked in the SDK's own queue wait."""
    _HANGING_TOOL_CALLED.clear()
    agent = agents.Agent(name="tester", model=model, tools=[_hanging_tool])
    stream_result = agents.Runner.run_streamed(agent, "go", session=session)
    events: list[Any] = []

    async def _consume() -> None:
        events.extend([event async for event in stream_result.stream_events()])

    consumer = asyncio.ensure_future(_consume())
    assert await asyncio.to_thread(_HANGING_TOOL_CALLED.wait, 5), "the tool never hung"
    # The tool is hanging, so no further model call -- and so no further
    # event -- will ever arrive; once the queue is drained the consumer has
    # nothing left to do but park in the SDK's own `_event_queue.get()`.
    await _poll_until(lambda: bool(stream_result._waiting_on_event_queue))
    consumer.cancel()
    exception_type: type[BaseException] | None = None
    try:
        await consumer
    except BaseException as exc:  # noqa: BLE001 -- recorded for comparison
        exception_type = type(exc)
    return events, exception_type


async def test_stream_consumer_cancelled_awaiting_the_event_queue_matches_sqlite_session(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A consumer cancelled while parked in the SDK's own event-queue wait matches SQLiteSession.

    Expected: the SDK's own run then calls its own ``cancel()``; the same
    items on both sides.
    Source: same as SQLiteSession (the SDK's own documented behaviour).
    """
    engrava_session = opened_store.session("cancel-stream-queue-wait")
    engrava_model = agents_testing.ScriptedModel(_two_turn_steps())
    _engrava_events, engrava_exc = await _consumer_cancelled_awaiting_the_event_queue(
        engrava_session, engrava_model
    )
    engrava_items = await engrava_session.get_items()
    await _after_cancellation_store_is_still_usable(engrava_session, store=opened_store)

    sqlite_dir = tmp_path / "sqlite-stream-queue-wait"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession("cancel-stream-queue-wait", str(sqlite_dir / "s.db"))
    try:
        sqlite_model = agents_testing.ScriptedModel(_two_turn_steps())
        _sqlite_events, sqlite_exc = await _consumer_cancelled_awaiting_the_event_queue(
            sqlite_session, sqlite_model
        )
        sqlite_items = await sqlite_session.get_items()
        await _after_cancellation_store_is_still_usable(sqlite_session)
    finally:
        sqlite_session.close()

    assert engrava_exc is asyncio.CancelledError is sqlite_exc
    assert engrava_items == sqlite_items
    assert [c.input for c in engrava_model.calls] == [c.input for c in sqlite_model.calls]


async def _consumer_cancelled_inside_its_own_handling(
    session: Session, model: agents_testing.ScriptedModel
) -> tuple[list[Any], type[BaseException] | None]:
    """Cancel the consumer while it is doing its own work, never inside the SDK's queue wait."""
    agent = agents.Agent(name="tester", model=model)
    stream_result = agents.Runner.run_streamed(agent, "go", session=session)
    events: list[Any] = []
    own_handling_started = asyncio.Event()

    async def _consume() -> None:
        first = True
        async for event in stream_result.stream_events():
            events.append(event)
            if first:
                first = False
                own_handling_started.set()
                # Bounded even though the only intended release is a
                # cancellation: a lost cancellation must fail the test,
                # not hang it forever.
                await asyncio.wait_for(asyncio.Event().wait(), timeout=10)

    consumer = asyncio.ensure_future(_consume())
    await asyncio.wait_for(own_handling_started.wait(), timeout=5)
    consumer.cancel()
    exception_type: type[BaseException] | None = None
    try:
        await consumer
    except BaseException as exc:  # noqa: BLE001 -- recorded for comparison
        exception_type = type(exc)
    # Cancelling the local consumer does not cancel the SDK's own
    # background run task: it keeps executing independently and will
    # still persist whatever turn it was in the middle of. Waiting for it
    # here, bounded, is what makes "what ended up stored" deterministic,
    # rather than a race against a task this test no longer consumes.
    if stream_result.run_loop_task is not None:
        # Only the background task's own cancellation is expected and
        # suppressed here -- it is not what this test is about. A
        # TimeoutError means the background work never finished at all and
        # must fail the test, not be swallowed along with it.
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.wait_for(stream_result.run_loop_task, timeout=10)
    return events, exception_type


async def test_stream_consumer_cancelled_inside_its_own_handling_matches_sqlite_session(
    opened_store: EngravaSessionStore, tmp_path: Path
) -> None:
    """A consumer cancelled during its own handling (not the SDK's queue) matches SQLiteSession.

    Expected: the same items on both sides.
    Source: same as SQLiteSession (the SDK's own documented behaviour).
    """
    steps = [[agents_testing.assistant_message("reply one")]]
    engrava_session = opened_store.session("cancel-stream-own-handling")
    engrava_model = agents_testing.ScriptedModel(list(steps))
    _engrava_events, engrava_exc = await _consumer_cancelled_inside_its_own_handling(
        engrava_session, engrava_model
    )
    engrava_items = await engrava_session.get_items()
    await _after_cancellation_store_is_still_usable(engrava_session, store=opened_store)

    sqlite_dir = tmp_path / "sqlite-stream-own-handling"
    sqlite_dir.mkdir()
    sqlite_session = agents.SQLiteSession("cancel-stream-own-handling", str(sqlite_dir / "s.db"))
    try:
        sqlite_model = agents_testing.ScriptedModel(list(steps))
        _sqlite_events, sqlite_exc = await _consumer_cancelled_inside_its_own_handling(
            sqlite_session, sqlite_model
        )
        sqlite_items = await sqlite_session.get_items()
        await _after_cancellation_store_is_still_usable(sqlite_session)
    finally:
        sqlite_session.close()

    assert engrava_exc is asyncio.CancelledError is sqlite_exc
    assert engrava_items == sqlite_items
    assert [c.input for c in engrava_model.calls] == [c.input for c in sqlite_model.calls]


# --- (ii)-(iv): cancelling the offloaded, synchronous lifecycle ---------------------------


#: A worker that never gets a real release (a failed phase assertion
#: elsewhere in the test, before it ever calls ``blocker_release.set()``)
#: still gives up on its own, well inside this suite's own global per-test
#: hang guard -- so a failure here reports promptly instead of hanging
#: executor shutdown (and so the whole process).
_BLOCKER_RELEASE_TIMEOUT_SECONDS = 15.0


def _saturate_the_default_executor(
    loop: asyncio.AbstractEventLoop,
) -> tuple[threading.Event, threading.Event, concurrent.futures.ThreadPoolExecutor]:
    """Occupy the loop's single-worker default executor so a queued job cannot start yet."""
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(executor)
    blocker_started = threading.Event()
    blocker_release = threading.Event()

    def _blocker() -> None:
        blocker_started.set()
        blocker_release.wait(timeout=_BLOCKER_RELEASE_TIMEOUT_SECONDS)

    loop.run_in_executor(None, _blocker)
    return blocker_started, blocker_release, executor


def _handshake_on_next_submission(
    executor: concurrent.futures.ThreadPoolExecutor,
) -> tuple[threading.Event, list[concurrent.futures.Future[object]]]:
    """Set the returned event the next time ``executor`` is given a job, capturing its future.

    ``asyncio.to_thread`` submits to the loop's default executor only once
    its own coroutine actually runs -- ``ensure_future`` alone only
    schedules that coroutine, it does not run even its first line. Without
    this handshake, cancelling immediately after ``ensure_future`` can beat
    the submission entirely, so "queued" never happens: the job never
    reaches the saturated executor at all.

    The captured future (there is ever at most one, for this suite's own
    use of this helper) lets the caller confirm that a forwarded
    cancellation has actually *landed* on it (``.cancelled()``) -- not
    merely that ``Task.cancel()`` was called, which does not synchronously
    complete that forwarding.
    """
    submitted = threading.Event()
    captured: list[concurrent.futures.Future[object]] = []
    original_submit = executor.submit

    def _tracking_submit(
        fn: Callable[..., object], /, *args: object, **kwargs: object
    ) -> concurrent.futures.Future[object]:
        future = original_submit(fn, *args, **kwargs)
        captured.append(future)
        submitted.set()
        return future

    executor.submit = _tracking_submit  # type: ignore[assignment]
    return submitted, captured


async def test_queued_to_thread_close_cancelled_before_its_worker_runs_never_closes(
    config_path: Path,
) -> None:
    """A queued close, cancelled before its worker runs, never closes; the store stays usable.

    Expected: the queued close never runs; the store stays open and
    usable.
    Source: the README: the adapter's offloaded-close contract (same as
    SQLiteSession's own synchronous API).
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    close_calls: list[str] = []
    original_close = core.close

    async def _tracking_close() -> None:
        close_calls.append("close")
        await original_close()

    core.close = _tracking_close  # type: ignore[method-assign]

    loop = asyncio.get_running_loop()
    blocker_started, blocker_release, executor = _saturate_the_default_executor(loop)
    try:
        await _poll_until(blocker_started.is_set)
        job_submitted, submitted_futures = _handshake_on_next_submission(executor)

        close_future = asyncio.ensure_future(asyncio.to_thread(store.close))
        # Only once the close's own job has actually reached the saturated
        # executor's queue is this a genuinely queued cancellation -- not
        # one that beat the job's own submission and cancelled nothing at
        # all. Polled from this coroutine itself, never via to_thread: that
        # would submit its own wait to the same single-worker executor
        # this is waiting on, and deadlock against the still-held blocker.
        await _poll_until(job_submitted.is_set)
        # Never picked up by the (single, occupied) worker, so this
        # cancels a queued job rather than a running one.
        close_future.cancel()
        # Task.cancel() does not synchronously finish forwarding the
        # cancellation into the submitted concurrent.futures.Future it
        # wraps -- releasing the blocker before that forwarding actually
        # lands would race the still-queued job against it, letting the
        # worker pick it up anyway. Wait, bounded, until the future itself
        # reports cancelled() before releasing.
        [submitted_future] = submitted_futures
        await _poll_until(submitted_future.cancelled)
    finally:
        # Always released, failed phase polls included: an unreleased
        # worker would otherwise hang executor shutdown instead of letting
        # the real failure above be reported.
        blocker_release.set()
    with pytest.raises(asyncio.CancelledError):
        await close_future

    assert close_calls == [], "the queued close must never have run"
    await store.session("queued-close-cancelled").get_items()  # still usable

    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    await asyncio.to_thread(store.close)
    assert close_calls == ["close"]
    await asyncio.to_thread(bridge_thread.join, 5)
    assert not bridge_thread.is_alive(), "the bridge thread must have exited"
    with pytest.raises(SessionStoreClosedError):
        await store.session("queued-close-cancelled").get_items()


async def test_running_to_thread_close_cancelled_finishes_on_its_own(
    config_path: Path,
) -> None:
    """A running close, cancelled, finishes on its own; a later call is refused as closed.

    Expected: the cancellation reaches the caller at once; the real close
    keeps running and finishes on its own; a later call is refused as
    closed.
    Source: the adapter's documented contract: cancelling a `to_thread`
    call already running delivers the cancellation at once.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    close_started = threading.Event()
    close_release = threading.Event()
    close_finished = threading.Event()
    original_close = core.close

    async def _tracking_close() -> None:
        close_started.set()
        # Held until the cancellation has actually been delivered to the
        # caller below -- a close fast enough to finish before that
        # delivery would complete this test without ever covering the
        # "cancelled while still running" branch at all.
        assert await asyncio.to_thread(close_release.wait, 15), "close_release was never set"
        await original_close()
        close_finished.set()

    core.close = _tracking_close  # type: ignore[method-assign]

    close_future = asyncio.ensure_future(asyncio.to_thread(store.close))
    assert await asyncio.to_thread(close_started.wait, 5), "the close never started"
    close_future.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_future

    # Only now, with the cancellation already delivered to the caller
    # above, let the real close proceed -- the close that was already
    # running keeps going independently of the now-cancelled caller.
    close_release.set()
    assert await asyncio.to_thread(close_finished.wait, 5), (
        "the close that was already running must finish on its own"
    )
    with pytest.raises(SessionStoreClosedError):
        await store.session("running-close-cancelled").get_items()

    # The core closing is not the whole close: it proves admission ended,
    # not that the bridge's own loop was torn down and its thread exited.
    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    await asyncio.to_thread(bridge_thread.join, 5)
    assert not bridge_thread.is_alive(), "the bridge thread must have exited"


async def test_running_to_thread_open_cancelled_completes_with_nobody_holding_the_store(
    config_path: Path,
) -> None:
    """A running open, cancelled, completes with no caller holding the store; it stays usable.

    Expected: the cancellation reaches the caller at once; the real open
    keeps running independently and admits calls once it finishes.
    Source: the adapter's documented contract: cancelling an offloaded
    `to_thread` open call already running does not stop the real open.
    """
    reached_stores: list[EngravaSessionStore] = []
    seed_started = threading.Event()
    seed_release = threading.Event()
    original_seed = EngravaSessionStore._seed_last_assigned

    async def _held_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        reached_stores.append(self)
        seed_started.set()
        assert await asyncio.to_thread(seed_release.wait, 5), "seed_release was never set"
        await original_seed(self, core)

    EngravaSessionStore._seed_last_assigned = _held_seed  # type: ignore[method-assign]

    try:
        open_future = asyncio.ensure_future(
            asyncio.to_thread(EngravaSessionStore.open, config_path)
        )
        assert await asyncio.to_thread(seed_started.wait, 5), "the seed read never started"
        open_future.cancel()
        seed_release.set()
        with pytest.raises(asyncio.CancelledError):
            await open_future
    finally:
        EngravaSessionStore._seed_last_assigned = original_seed  # type: ignore[method-assign]

    assert len(reached_stores) == 1
    store = reached_stores[0]
    # The cancellation reached the caller at once; the real open() call
    # keeps running in the background independently (confirmed by hand) --
    # so this waits, bounded, for it to actually finish admitting calls
    # before using the store, rather than assuming it already has.
    await _poll_until(lambda: store._bridge._admitting)
    # Reached only through the hold's own hook -- open()'s return value was
    # discarded by the cancellation -- and still fully open and usable.
    await store.session("open-cancelled").add_items([{"role": "user", "content": "x"}])
    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    await asyncio.to_thread(store.close)
    await asyncio.to_thread(bridge_thread.join, 2)
    assert not bridge_thread.is_alive()
