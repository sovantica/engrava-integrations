"""Cancellation of a write held before or after its commit, and the offloaded lifecycle.

Every held call is held on a plain ``asyncio.Event`` native to the bridge
loop that runs it -- never an ``asyncio.to_thread``-wrapped wait, which
blocks a real OS thread ``Task.cancel()`` cannot preempt. Every signal
back across a thread boundary uses a ``threading.Event``.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from typing import TYPE_CHECKING

import pytest
from engrava import MindQLCommand, MindQLQuery, SqliteEngravaCore

from engrava_integrations.google_adk import EngravaMemoryService, MemoryServiceClosedError
from tests.conftest import write_config
from tests.google_adk._holding_hooks import HoldBeforeCommitHooks
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

pytestmark = pytest.mark.integration


def _hold_before_commit_config(tmp_path: Path) -> Path:
    return write_config(
        tmp_path,
        extra_yaml=('hooks:\n  class: "tests.google_adk._holding_hooks.HoldBeforeCommitHooks"\n'),
    )


async def _row_count(service: EngravaMemoryService) -> int:
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
    )
    return len(result.rows)


async def _whole_thought_table(service: EngravaMemoryService) -> list[dict[str, object]]:
    """The store's own ``thought`` table as ``SELECT *`` returns it, ordered by id."""
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT, raw_sql="SELECT * FROM thought ORDER BY thought_id"
        )
    )
    return [dict(row) for row in result.rows]


class TestHeldBeforeCommit:
    """A mixed insert/update batch cancelled while held before its commit leaves nothing changed."""

    async def test_cancellation_before_the_commit_leaves_the_store_exactly_as_before(
        self, tmp_path: Path
    ) -> None:
        """Expected: Cancellation before the commit leaves the store exactly as before.

        "Exactly" is checked on the store itself: its own ``thought`` table,
        read with ``SELECT *`` just before the held batch starts and again
        once its cancellation has finished unwinding, compares equal -- then
        a search and a later write show the old text still there and the
        store still usable.

        Source: the class's own documented contract.
        """
        plain_config = write_config(tmp_path)
        service = await asyncio.to_thread(EngravaMemoryService.open, plain_config)
        try:
            existing = make_event("existing text", event_id="existing-1")
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[existing], session_id="s1"
            )
        finally:
            await asyncio.to_thread(service.close)

        HoldBeforeCommitHooks.started = threading.Event()
        HoldBeforeCommitHooks.ended = threading.Event()
        HoldBeforeCommitHooks.outcome = []
        holding_config = _hold_before_commit_config(tmp_path)
        service = await asyncio.to_thread(EngravaMemoryService.open, holding_config)
        try:
            table_before = await _whole_thought_table(service)
            assert len(table_before) == 1  # the one existing record, before the batch
            changed_existing = make_event("existing text CHANGED", event_id="existing-1")
            new_one = make_event("new one", event_id="new-1")
            new_two = make_event("new two", event_id="new-2")

            task = asyncio.ensure_future(
                service.add_events_to_memory(
                    app_name="app1",
                    user_id="user1",
                    events=[changed_existing, new_one, new_two],
                    session_id="s1",
                )
            )
            assert await asyncio.to_thread(HoldBeforeCommitHooks.started.wait, 5), (
                "the hold never started"
            )
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(HoldBeforeCommitHooks.ended.wait, 5), (
                "the hold never ended"
            )
            assert HoldBeforeCommitHooks.outcome == ["cancelled"]
            assert await _whole_thought_table(service) == table_before

            # Nothing of the cancelled batch is stored: the existing record
            # keeps its old text, and neither new record exists.
            response = await service.search_memory(
                app_name="app1", user_id="user1", query="existing"
            )
            assert len(response.memories) == 1
            assert [p.text for p in response.memories[0].content.parts or []] == ["existing text"]
            assert await _row_count(service) == 1

            # The store stays usable, and a later write succeeds normally.
            later = make_event("after cancellation", event_id="after-1")
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[later], session_id="s1"
            )
            assert await _row_count(service) == 2
        finally:
            await asyncio.to_thread(service.close)


class TestReadIsolation:
    """A search during a held, then cancelled, write never returns the held record.

    Expected: the search, serialized behind the held write's own core
    lock, returns neither record once the write rolls back.
    Source: the adapter's documented read-barrier contract, reused
    unchanged from the OpenAI Agents SDK adapter.
    """

    async def test_a_concurrent_search_never_sees_a_held_then_cancelled_write(
        self, tmp_path: Path
    ) -> None:
        """Expected: A concurrent search never sees a held then cancelled write.

        Source: the adapter's documented read-barrier contract, reused unchanged from the OpenAI
        Agents SDK adapter.
        """
        HoldBeforeCommitHooks.started = threading.Event()
        HoldBeforeCommitHooks.ended = threading.Event()
        HoldBeforeCommitHooks.outcome = []
        holding_config = _hold_before_commit_config(tmp_path)
        service = await asyncio.to_thread(EngravaMemoryService.open, holding_config)
        try:
            first = make_event("readisolation first", event_id="ri-1")
            held = make_event("readisolation held secret", event_id="ri-2")

            write_task = asyncio.ensure_future(
                service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[first, held], session_id="s1"
                )
            )
            assert await asyncio.to_thread(HoldBeforeCommitHooks.started.wait, 5), (
                "the hold never started"
            )

            search_entered_scope = threading.Event()
            async with _signal_when_suspend_auto_commit_is_entered(search_entered_scope):
                search_task = asyncio.ensure_future(
                    service.search_memory(app_name="app1", user_id="user1", query="readisolation")
                )
                assert await asyncio.to_thread(search_entered_scope.wait, 5), (
                    "search never reached its own read-scope entry"
                )

            # The search has now genuinely reached and is blocked
            # acquiring the held write's own scope lock -- it cannot race
            # ahead of it. A bounded wait that must time out, not a blind
            # sleep followed by a done-check: this actually blocks for
            # the full window rather than guessing it was long enough, so
            # a slow machine cannot turn a real race into a false pass.
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(search_task), timeout=0.2)

            write_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await write_task
            assert await asyncio.to_thread(HoldBeforeCommitHooks.ended.wait, 5), (
                "the hold never ended"
            )

            response = await search_task
            texts = [p.text for memory in response.memories for p in memory.content.parts or []]
            assert texts == [], texts

            # The store stays usable afterward.
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[first], session_id="s1"
            )
            assert await _row_count(service) == 1
        finally:
            await asyncio.to_thread(service.close)


@contextlib.asynccontextmanager
async def _signal_when_suspend_auto_commit_is_entered(
    entered_event: threading.Event,
) -> AsyncIterator[None]:
    """Patch ``suspend_auto_commit`` to signal the instant the next call reaches it.

    Installed right before creating the task whose own entry the test
    wants to observe, after every earlier caller has already passed this
    point -- one of them already parked inside its own held window and so
    will not call this again -- so the next signal can only be that new
    task's own call, proving it was genuinely scheduled and reached the
    real lock acquisition inside ``suspend_auto_commit`` (see that
    method's own docstring: it takes the store's write lock for its
    entire duration), rather than merely not having returned yet for some
    unrelated scheduling reason.

    A ``threading.Event``, not an ``asyncio.Event``: the patched call
    runs on the bridge's own loop/thread, while the caller waits on the
    test's own loop -- ``asyncio.Event.set()`` is documented thread-safe
    only when called from the loop that owns it, and calling it from a
    different thread does not reliably wake a waiter parked on another
    loop (confirmed: under ``PYTHONASYNCIODEBUG=1`` it raises outright).
    A plain ``threading.Event`` has no such restriction.
    """
    original = SqliteEngravaCore.suspend_auto_commit

    @contextlib.asynccontextmanager
    async def _patched(self: SqliteEngravaCore) -> AsyncIterator[None]:
        entered_event.set()
        async with original(self):
            yield

    SqliteEngravaCore.suspend_auto_commit = _patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        SqliteEngravaCore.suspend_auto_commit = original  # type: ignore[method-assign]


@contextlib.asynccontextmanager
async def _hold_suspend_auto_commit_after_commit(
    hold_event: asyncio.Event,
    started_event: threading.Event,
    outcome: list[str],
    outcome_recorded: threading.Event,
) -> AsyncIterator[None]:
    """Patch ``suspend_auto_commit`` so the outermost scope waits after its own commit.

    ``bulk_store`` opens its own nested ``suspend_auto_commit`` scope
    inside the adapter's own outer one; only the outer one's exit is the
    real commit (a nested exit commits nothing), so a depth counter is
    needed to hold only there.

    The wait itself has its own bounded timeout, like
    :class:`HoldBeforeCommitHooks`'s own hold -- a hang here (the caller's
    cancellation never reaching this await) must fail the test rather than
    hang it, and ``outcome`` records which of the two actually happened so
    the caller can assert real cancellation was observed, not a timeout
    quietly swallowed somewhere else. The bridge's own call stays in
    flight on its own loop, in its own thread, for a little while after
    the caller's ``await`` already raised ``CancelledError`` (see
    ``Bridge.call``'s own docstring) -- ``outcome_recorded``, a
    ``threading.Event``, is what the caller actually waits on before
    reading ``outcome``, not the mere fact that its own await returned.
    """
    original = SqliteEngravaCore.suspend_auto_commit
    depth = 0

    @contextlib.asynccontextmanager
    async def _patched(self: SqliteEngravaCore) -> AsyncIterator[None]:
        nonlocal depth
        depth += 1
        is_outermost = depth == 1
        try:
            async with original(self):
                yield
        finally:
            depth -= 1
        if is_outermost:
            started_event.set()
            try:
                await asyncio.wait_for(hold_event.wait(), timeout=5)
            except asyncio.CancelledError:
                outcome.append("cancelled")
                outcome_recorded.set()
                raise
            except TimeoutError:
                outcome.append("timed out")
                outcome_recorded.set()
                raise
            outcome.append("released")
            outcome_recorded.set()

    SqliteEngravaCore.suspend_auto_commit = _patched  # type: ignore[method-assign]
    try:
        yield
    finally:
        SqliteEngravaCore.suspend_auto_commit = original  # type: ignore[method-assign]


class TestHeldAfterCommit:
    """A write held after its own scope has committed, then cancelled, still stands."""

    async def test_cancellation_after_the_commit_leaves_the_write_standing(
        self, tmp_path: Path
    ) -> None:
        """Expected: Cancellation after the commit leaves the write standing.

        Source: the class's own documented contract.
        """
        config = write_config(tmp_path)
        service = await asyncio.to_thread(EngravaMemoryService.open, config)
        try:
            hold_event = asyncio.Event()
            started = threading.Event()
            outcome: list[str] = []
            outcome_recorded = threading.Event()
            async with _hold_suspend_auto_commit_after_commit(
                hold_event, started, outcome, outcome_recorded
            ):
                event = make_event("committed before hold", event_id="post-commit-1")
                task = asyncio.ensure_future(
                    service.add_events_to_memory(
                        app_name="app1", user_id="user1", events=[event], session_id="s1"
                    )
                )
                assert await asyncio.to_thread(started.wait, 5), "the post-commit hold never began"
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                # The caller's own await can raise CancelledError slightly
                # before the bridge-loop task itself finishes unwinding
                # (see Bridge.call's own docstring) -- wait for the hold's
                # own outcome to actually be recorded before asserting on
                # it, not just for the caller's await to have returned.
                assert await asyncio.to_thread(outcome_recorded.wait, 5), (
                    "the hold's own outcome was never recorded"
                )
                assert outcome == ["cancelled"], outcome
                # hold_event.wait() runs on the bridge's own loop/thread;
                # setting it directly from this (test) thread would be a
                # non-thread-safe call into another thread's event loop --
                # an asyncio.Event is not thread-safe, and
                # call_soon_threadsafe is the documented safe way to
                # deliver it. (Harmless by the time it is reached
                # here, since nothing is still waiting -- see the
                # outcome_recorded handshake just above -- but the call
                # shape should not model the unsafe pattern regardless.)
                bridge_loop = service._bridge._loop
                assert bridge_loop is not None
                bridge_loop.call_soon_threadsafe(hold_event.set)

            response = await service.search_memory(
                app_name="app1", user_id="user1", query="committed"
            )
            assert len(response.memories) == 1

            later = make_event("after post commit cancellation", event_id="after-2")
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[later], session_id="s1"
            )
            assert await _row_count(service) == 2
        finally:
            await asyncio.to_thread(service.close)


class TestOffloadedLifecycle:
    """``open``/``close`` offloaded through ``asyncio.to_thread`` and cancelled at each point."""

    async def test_a_queued_close_cancelled_before_it_runs_never_closes_the_store(
        self, tmp_path: Path
    ) -> None:
        """Expected: A queued close cancelled before it runs never closes the store.

        Source: the class's own documented contract.
        """
        import concurrent.futures

        # A single-worker executor processes to_thread calls one at a
        # time, deterministically -- the default pool sizes to the CPU
        # count, where a close offloaded behind an occupying call could
        # just as easily run on a second, idle worker instead of queuing.
        loop = asyncio.get_running_loop()
        single_worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        loop.set_default_executor(single_worker)
        try:
            config = write_config(tmp_path)
            service = await asyncio.to_thread(EngravaMemoryService.open, config)
            try:
                occupying_event = threading.Event()
                release_event = threading.Event()

                def _occupy() -> None:
                    occupying_event.set()
                    released = release_event.wait(5)
                    assert released, "the occupier's own release was never set"

                occupying = asyncio.ensure_future(asyncio.to_thread(_occupy))
                # Not `asyncio.to_thread(occupying_event.wait, 5)`: that call
                # would itself queue behind the single-worker executor's one
                # slot -- already given to `_occupy` -- and so could not
                # return until `_occupy` does, defeating the deadline. A
                # plain async poll never touches the executor.
                deadline = time.monotonic() + 5
                while not occupying_event.is_set():
                    if time.monotonic() >= deadline:
                        msg = "the occupier never started"
                        raise AssertionError(msg)
                    await asyncio.sleep(0.01)

                close_task = asyncio.ensure_future(asyncio.to_thread(service.close))
                # A real handshake on the close having been submitted to
                # the single worker's own queue (and so genuinely queued
                # behind the occupier, not merely "probably by now") --
                # not a blind sleep. `_work_queue` is the executor's own
                # pending-item queue; its one worker is already busy with
                # `_occupy`, so a size of 1 means close is enqueued, not started.
                deadline = time.monotonic() + 5
                while single_worker._work_queue.qsize() < 1:
                    if time.monotonic() >= deadline:
                        msg = "the close was never enqueued behind the occupier"
                        raise AssertionError(msg)
                    await asyncio.sleep(0.01)
                close_task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await close_task

                release_event.set()
                await occupying

                # The close never ran: the store is still open and usable.
                await service.search_memory(app_name="app1", user_id="user1", query="x")

                # The explicit close that follows really completes: not just
                # "the queued attempt never ran", but admission ends, the
                # bridge's own thread exits, and a later call is refused.
                bridge_thread = service._bridge._thread
                assert bridge_thread is not None
                await asyncio.to_thread(service.close)
                await asyncio.to_thread(bridge_thread.join, 5)
                assert not bridge_thread.is_alive(), "the bridge thread must have exited"
                with pytest.raises(MemoryServiceClosedError):
                    await service.search_memory(app_name="app1", user_id="user1", query="x")
            finally:
                await asyncio.to_thread(service.close)
        finally:
            # Not reset back to the loop's own lazily-created default: this
            # loop is torn down with the test (function-scoped), and
            # shutting this pool down here still reclaims its one thread.
            single_worker.shutdown(wait=True)

    async def test_a_running_close_cancelled_still_finishes_on_its_own(
        self, tmp_path: Path
    ) -> None:
        """Expected: cancelling the outer await never stops the real close already running.

        Source: ``asyncio.to_thread``'s own documented consequence --
        cancelling the awaiting task cannot preempt the OS thread already
        running the real call. A handshake proves close has genuinely
        started before cancelling (not a guessed sleep), and the hold is
        released only after the caller's own ``CancelledError`` is
        observed, so "cancelled" here means what it claims rather than
        "close happened to already finish". ``close_core_finished`` proves
        the real close is still genuinely held at the exact moment
        cancellation is observed -- not merely assumed from this test's
        own code ordering -- and that it does finish once released.
        """
        from unittest import mock

        config = write_config(tmp_path)
        service = await asyncio.to_thread(EngravaMemoryService.open, config)

        close_started = threading.Event()
        release_close = threading.Event()
        close_core_finished = threading.Event()
        original_close_core = EngravaMemoryService._close_core

        async def _held_close_core(self: EngravaMemoryService) -> None:
            close_started.set()
            # Runs on the bridge's own loop, which the outer cancellation
            # below never reaches (that is exactly what this test proves)
            # -- an `asyncio.to_thread` wait here is deliberately
            # uninterruptible, unlike this file's other holds, which hold
            # on a plain `asyncio.Event` precisely so a *real* propagated
            # cancellation can reach and release them.
            released = await asyncio.to_thread(release_close.wait, 5)
            assert released, "release_close was never set before the timeout"
            await original_close_core(self)
            close_core_finished.set()

        with mock.patch.object(EngravaMemoryService, "_close_core", _held_close_core):
            close_task = asyncio.ensure_future(asyncio.to_thread(service.close))
            assert await asyncio.to_thread(close_started.wait, 5), "close never started"

            close_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await close_task

            # The real close is still genuinely held right now, proven
            # directly rather than inferred from the order of this test's
            # own statements.
            assert not close_core_finished.is_set(), (
                "the close had already finished before cancellation was observed"
            )

            # Only now, with cancellation confirmed to have reached the
            # caller, let the real close -- still running in its worker
            # thread the whole time -- proceed to completion.
            release_close.set()

        bridge_thread = service._bridge._thread
        assert bridge_thread is not None
        await asyncio.to_thread(bridge_thread.join, 5)
        assert not bridge_thread.is_alive()
        assert close_core_finished.is_set(), "the real close never finished after being released"

        with pytest.raises(MemoryServiceClosedError):
            await service.search_memory(app_name="app1", user_id="user1", query="x")

    async def test_a_running_open_cancelled_completes_with_no_caller_holding_it(
        self, tmp_path: Path
    ) -> None:
        """Expected: the open finishes in its worker thread; the test reaches it via the held hook.

        Source: the shared bridge's own documented ``to_thread(open)``
        consequence: cancelling the await does not stop the open
        already running in its worker thread.
        """
        from unittest import mock

        config_path = write_config(tmp_path)
        started = threading.Event()
        release = threading.Event()
        captured: list[EngravaMemoryService] = []
        original_disclose = EngravaMemoryService._disclose

        def _held_disclose(
            self: EngravaMemoryService, config: object, config_path_arg: object
        ) -> None:
            captured.append(self)
            started.set()
            released = release.wait(5)
            assert released, "the held disclosure's own release was never set"
            original_disclose(self, config, config_path_arg)  # type: ignore[arg-type]

        with mock.patch.object(EngravaMemoryService, "_disclose", _held_disclose):
            open_task = asyncio.ensure_future(
                asyncio.to_thread(EngravaMemoryService.open, config_path)
            )
            assert await asyncio.to_thread(started.wait, 5), "the open never reached disclosure"
            open_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await open_task
            # The cancelled await does not stop the open already running in
            # its own worker thread -- let it proceed to completion.
            release.set()

        assert captured
        service = captured[0]
        deadline = time.monotonic() + 5
        while service._core is None:
            if time.monotonic() >= deadline:
                msg = "the abandoned open never finished in its worker thread"
                raise AssertionError(msg)
            await asyncio.sleep(0.01)

        try:
            response = await service.search_memory(app_name="app1", user_id="user1", query="x")
            assert response.memories == []
        finally:
            await asyncio.to_thread(service.close)
