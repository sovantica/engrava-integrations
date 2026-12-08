"""Threads, loops and cancellation: the shared bridge, wired up by this adapter."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from engrava import SqliteEngravaCore
from langgraph.store.base import GetOp, PutOp

from engrava_integrations.langgraph import (
    StoreClosedError,
    StoreOnEventLoopError,
    StoreReentryError,
)
from tests.conftest import (
    requires_a_real_signal_to_one_thread,
    sigint_to_main_thread_when,
    write_config,
)
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    NO_CORE_ACCESS,
    core_of,
    get_dicts,
    item_dict,
    observe_core_access,
    search_dicts,
    search_item_dict,
    whole_database,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration


def test_sync_batch_from_many_threads(opened_store: EngravaStore, batch_clock: BatchClock) -> None:
    """Expected: sync batch() from 16 concurrent threads all finish (each joined within a
    bound), and a get of every key then returns its complete item.

    Source: "sync batch from many threads."
    """
    del batch_clock  # every batch below reads the fixed instant

    def _worker(i: int) -> None:
        opened_store.batch([PutOp(("threads",), f"k{i}", {"n": i})])

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert [t.is_alive() for t in threads] == [False] * 16

    assert get_dicts(opened_store.batch([GetOp(("threads",), f"k{i}") for i in range(16)])) == [
        item_dict(("threads",), f"k{i}", {"n": i}) for i in range(16)
    ]


def test_abatch_from_several_loops(opened_store: EngravaStore, batch_clock: BatchClock) -> None:
    """Expected: abatch() called concurrently from 16 real event loops (one per thread, not
    several coroutines sharing one loop) all finish (each joined within a bound), and a get
    of every key then returns its complete item.

    Source: "abatch from several loops." Each worker thread here runs
    its own fresh loop (``asyncio.run``), the same way a real embedding
    application thread pool, each with its own loop, would call in.
    """
    del batch_clock  # every batch below reads the fixed instant

    def _worker(i: int) -> None:
        asyncio.run(opened_store.abatch([PutOp(("loops",), f"k{i}", {"n": i})]))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert [t.is_alive() for t in threads] == [False] * 16

    assert get_dicts(opened_store.batch([GetOp(("loops",), f"k{i}") for i in range(16)])) == [
        item_dict(("loops",), f"k{i}", {"n": i}) for i in range(16)
    ]


async def test_sync_batch_on_a_loop_thread_is_refused_before_admission(
    opened_store: EngravaStore,
) -> None:
    """Expected: calling sync batch() from a coroutine (a thread with a running loop) raises
    StoreOnEventLoopError with the adapter's own message naming abatch(), and the call
    reached the core at no entry point (no SQL statement, no core call, no write-lock entry).

    Source: "sync batch on a loop thread refused before admission" --
    naming abatch() as the alternative.
    """
    with (
        observe_core_access(opened_store) as access,
        pytest.raises(
            StoreOnEventLoopError,
            match=(
                r"^sync batch\(\) was called from a thread with a running event loop; "
                r"use abatch\(\) instead$"
            ),
        ),
    ):
        opened_store.batch([PutOp(("x",), "k", {"v": 1})])
    assert access.as_dict() == NO_CORE_ACCESS


def test_reentry_from_a_collaborator_is_refused(tmp_path: Path) -> None:
    """Expected: a collaborator hook calling back into the store from the bridge's own
    thread is refused.

    Source: "reentry refused" -- a collaborator running inside the task
    that already holds the store's write lock cannot re-enter through a
    *new* task without deadlocking, so the bridge refuses it instead.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml='hooks:\n  class: "tests.langgraph._reentering_hooks.ReenteringHooks"\n',
    )
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        from tests.langgraph._reentering_hooks import ReenteringHooks

        ReenteringHooks.target_store = store
        ReenteringHooks.captured_error = None
        store.put(("reentry",), "k", {"v": 1})
        assert isinstance(ReenteringHooks.captured_error, StoreReentryError)
    finally:
        ReenteringHooks.target_store = None
        store.close()


def test_closed_store_refuses_further_calls(opened_store: EngravaStore) -> None:
    """Expected: a call on a closed store raises the store-closed error, not a crash.

    Source: shared bridge close contract.
    """
    from engrava_integrations.langgraph import StoreClosedError

    opened_store.close()
    with pytest.raises(StoreClosedError):
        opened_store.get(("x",), "k")


async def test_cancelled_mixed_abatch_writes_nothing_and_later_use_succeeds(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: an abatch holding an update, a delete and two inserts, cancelled while held
    after its first insert (the hold's own handshake: started, then its own "cancelled"
    outcome), leaves the whole database (every table read raw, the full-text index's own
    tables included) as it was before the batch; gets then return the two complete
    pre-batch items and ``None`` for both inserts, and a later put and get on the same store
    return the complete new item.

    Source: "cancellation of a mixed abatch held after its update, its
    insert and its delete, by handshake, with nothing written and later
    use and close succeeding." Counter-state: a cancelled batch whose
    transaction commits instead of rolling back.
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import EngravaStore
    from tests.openai_agents._holding_hooks import HoldBeforeCommitHooks

    # Pre-create the two pre-existing rows through a plain store (no
    # holding hook), so the hook's own per-instance insert counter --
    # which holds at the SECOND thought a fresh ``bulk_store`` call ever
    # inserts -- starts fresh at the batch under test, counting only
    # that batch's two genuinely fresh inserts.
    plain_config_path = write_config(tmp_path)
    plain_store = await asyncio.to_thread(EngravaStore.open, plain_config_path)
    await plain_store.aput(("mix",), "to_update", {"v": "old"})
    await plain_store.aput(("mix",), "to_delete", {"v": "gone"})
    await asyncio.to_thread(plain_store.close)

    config_path = write_config(
        tmp_path,
        extra_yaml='hooks:\n  class: "tests.openai_agents._holding_hooks.HoldBeforeCommitHooks"\n',
    )

    HoldBeforeCommitHooks.started = threading.Event()
    HoldBeforeCommitHooks.ended = threading.Event()
    HoldBeforeCommitHooks.outcome = []

    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        before = await asyncio.to_thread(_whole_database, store)
        task = asyncio.ensure_future(
            store.abatch(
                [
                    PutOp(("mix",), "to_update", {"v": "new"}),
                    PutOp(("mix",), "to_delete", None),
                    PutOp(("mix",), "fresh_one", {"v": "new"}),
                    PutOp(("mix",), "fresh_two", {"v": "new"}),
                ]
            )
        )

        assert await asyncio.to_thread(HoldBeforeCommitHooks.started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Cancelling the caller's own wait does not mean the underlying
        # bridge-side task has actually finished unwinding -- so this
        # waits for the hook's own handshake that the cancellation
        # reached the hold, whose transaction then ends.
        assert await asyncio.to_thread(HoldBeforeCommitHooks.ended.wait, 5)
        assert HoldBeforeCommitHooks.outcome == ["cancelled"]

        # Nothing written: the whole table is as it was before the batch.
        assert await asyncio.to_thread(_whole_database, store) == before
        results = await store.abatch(
            [GetOp(("mix",), key) for key in ("to_update", "to_delete", "fresh_one", "fresh_two")]
        )
        assert get_dicts(results) == [
            item_dict(("mix",), "to_update", {"v": "old"}),
            item_dict(("mix",), "to_delete", {"v": "gone"}),
            None,
            None,
        ]

        # Later use still works.
        await store.aput(("mix",), "after", {"v": 1})
        assert get_dicts(await store.abatch([GetOp(("mix",), "after")])) == [
            item_dict(("mix",), "after", {"v": 1})
        ]
    finally:
        HoldBeforeCommitHooks.started = None
        HoldBeforeCommitHooks.ended = None
        HoldBeforeCommitHooks.outcome = None
        await asyncio.to_thread(store.close)


def _whole_database(store: EngravaStore) -> dict[str, list[dict[str, object]]]:
    """The store's whole database, every table read raw, through its own bridge (a plain thread)."""
    return store._bridge.call_sync(lambda: whole_database(core_of(store)))


@pytest.mark.real_signal
@requires_a_real_signal_to_one_thread
def test_a_real_sigint_during_sync_batch_releases_the_caller_but_the_whole_batch_still_commits(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: a real SIGINT, delivered once the hold is in effect (its own in-loop
    ``waiting`` signal) and the caller is blocked in its own wait, releases the caller
    (KeyboardInterrupt) while the batch is still held; once the hold is released, gets return
    the whole mixed batch committed in full -- the updated and both fresh items complete, the
    deleted one ``None`` -- and a later put and get, and close() itself, still work.

    Source: "interrupt of a public sync batch: deliver a real signal to the
    calling thread... while a mixed write is held after a mutation... the
    caller is released, and after release the whole batch commits and
    close drains." The gets are ordered after the batch by the core
    itself, not by time: the held batch keeps its transaction (and the
    core's write lock) until it ends, so a get issued after the release
    queues behind it and reads the state it leaves. Counter-state: a
    dispatch that turns the interrupt into an async cancellation of the
    admitted call (``call_sync`` cancelling its own future on the
    interrupt, the way an async caller's own cancelled await does), under
    which the held batch rolls back instead of committing.
    """
    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph._holding_hooks import HoldUntilReleasedThenCommitHooks

    plain_config_path = write_config(tmp_path)
    plain_store = EngravaStore.open(plain_config_path)
    try:
        plain_store.put(("sigint",), "to_update", {"v": "old"})
        plain_store.put(("sigint",), "to_delete", {"v": "gone"})
    finally:
        plain_store.close()

    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.langgraph._holding_hooks.HoldUntilReleasedThenCommitHooks"\n'
        ),
    )
    HoldUntilReleasedThenCommitHooks.started = threading.Event()
    HoldUntilReleasedThenCommitHooks.released = threading.Event()
    HoldUntilReleasedThenCommitHooks.waiting = threading.Event()

    later = FIXED_INSTANT + timedelta(seconds=1)
    store = EngravaStore.open(config_path)
    try:
        batch_clock.set(later)
        with (
            sigint_to_main_thread_when(
                HoldUntilReleasedThenCommitHooks.waiting, waiting_in="call_sync"
            ),
            pytest.raises(KeyboardInterrupt),
        ):
            store.batch(
                [
                    PutOp(("sigint",), "to_update", {"v": "new"}),
                    PutOp(("sigint",), "to_delete", None),
                    PutOp(("sigint",), "fresh_one", {"v": "new"}),
                    PutOp(("sigint",), "fresh_two", {"v": "new"}),
                ]
            )

        # The interrupt has now actually been observed -- caught, on this
        # (main) thread, right here -- so only now is the hold released.
        HoldUntilReleasedThenCommitHooks.released.set()

        later_text = later.isoformat()
        results = store.batch(
            [
                GetOp(("sigint",), key)
                for key in ("to_update", "to_delete", "fresh_one", "fresh_two")
            ]
        )
        assert get_dicts(results) == [
            item_dict(("sigint",), "to_update", {"v": "new"}, updated_at=later_text),
            None,
            item_dict(("sigint",), "fresh_one", {"v": "new"}, created_at=later_text),
            item_dict(("sigint",), "fresh_two", {"v": "new"}, created_at=later_text),
        ]

        # Later use still works.
        store.put(("sigint",), "after", {"v": 1})
        assert get_dicts(store.batch([GetOp(("sigint",), "after")])) == [
            item_dict(("sigint",), "after", {"v": 1}, created_at=later_text)
        ]
    finally:
        # Released unconditionally, before anything else in this block --
        # if an assertion above raised before the normal release, the hold
        # would otherwise still be waiting (bounded, per the hook's own
        # timeout). set() on an already-set Event is a harmless no-op.
        released = HoldUntilReleasedThenCommitHooks.released
        if released is not None:
            released.set()
        HoldUntilReleasedThenCommitHooks.started = None
        HoldUntilReleasedThenCommitHooks.released = None
        HoldUntilReleasedThenCommitHooks.waiting = None
        # close() drains: it waits until the admitted call above has
        # genuinely finished before it runs.
        store.close()


def test_hold_until_released_blocks_the_commit_until_explicitly_released(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: the hold used by the real-SIGINT test above reaches its own wait loop with
    ``released`` unset -- its in-loop ``waiting`` signal, awaited with a bound that fails on
    timeout -- and, once the test sets ``released``, passes the hold (``after_hold``) and lets
    the batch commit: the batch thread finishes within a bound and a get returns the held
    item, complete.

    Source: the fixture itself (``HoldUntilReleasedThenCommitHooks``),
    isolated from real signal delivery so this property holds on its
    own. Nothing here is inferred from elapsed time or from a signal's
    absence: ``waiting`` is set only from inside the wait loop, after
    the hook has itself seen ``released`` unset, so a hook with no wait
    loop never sets it, under any schedule. Counter-state: the wait loop
    removed (the hook signals ``started`` and returns at once).

    This checks the batch() call's own progress signals, not a
    concurrent read: a ``get()`` issued while this batch is genuinely
    held would itself queue behind it.
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph._holding_hooks import HoldUntilReleasedThenCommitHooks

    config_path = write_config(
        tmp_path,
        extra_yaml=(
            'hooks:\n  class: "tests.langgraph._holding_hooks.HoldUntilReleasedThenCommitHooks"\n'
        ),
    )
    HoldUntilReleasedThenCommitHooks.started = threading.Event()
    HoldUntilReleasedThenCommitHooks.released = threading.Event()
    HoldUntilReleasedThenCommitHooks.waiting = threading.Event()
    HoldUntilReleasedThenCommitHooks.after_hold = threading.Event()

    store = EngravaStore.open(config_path)
    try:
        thread = threading.Thread(
            target=store.batch,
            args=([PutOp(("hold",), "one", {"v": 1}), PutOp(("hold",), "two", {"v": 1})],),
        )
        thread.start()
        # The hold is in effect: the hook is inside its own wait loop,
        # having itself seen released unset.
        assert HoldUntilReleasedThenCommitHooks.waiting.wait(timeout=5)

        HoldUntilReleasedThenCommitHooks.released.set()
        assert HoldUntilReleasedThenCommitHooks.after_hold.wait(timeout=5)
        thread.join(timeout=5)
        assert not thread.is_alive()
        assert get_dicts(store.batch([GetOp(("hold",), "two")])) == [
            item_dict(("hold",), "two", {"v": 1})
        ]
    finally:
        # Released unconditionally, before anything else in this block:
        # a failure above would otherwise reach close() with the hold
        # still waiting (bounded by the hook's own timeout). set() on an
        # already-set Event is a harmless no-op.
        released = HoldUntilReleasedThenCommitHooks.released
        if released is not None:
            released.set()
        HoldUntilReleasedThenCommitHooks.started = None
        HoldUntilReleasedThenCommitHooks.released = None
        HoldUntilReleasedThenCommitHooks.waiting = None
        HoldUntilReleasedThenCommitHooks.after_hold = None
        store.close()


@contextlib.contextmanager
def _reads_reaching_the_core(
    store: EngravaStore, labels: list[str], order: list[str]
) -> Iterator[list[threading.Event]]:
    """Name each read by the order it first reaches the core; log each read's every statement.

    The k-th distinct task to reach the core -- through its transaction
    scope or straight through ``execute_mindql``, whichever comes first
    -- is ``labels[k]``, and its own event is set at that moment. Every
    ``execute_mindql`` call appends that task's label to ``order``, at
    call time, before the statement runs. ``order`` is the same list the
    held write's own hook appends its "cancelled" outcome to, and both
    run on the bridge's one loop thread, so ``order`` is the real order
    of those events.
    """
    core = core_of(store)
    reached = [threading.Event() for _ in labels]
    seen: dict[object, str] = {}
    original_scope = core.suspend_auto_commit
    original_execute = core.execute_mindql

    def _label() -> str:
        task = asyncio.current_task()
        if task not in seen:
            index = len(seen)
            seen[task] = labels[index] if index < len(labels) else f"other-{index}"
            if index < len(labels):
                reached[index].set()
        return seen[task]

    def _scope() -> contextlib.AbstractAsyncContextManager[None]:
        _label()
        return original_scope()

    async def _execute(query: object, **kwargs: object) -> object:
        order.append(_label())
        return await original_execute(query, **kwargs)  # type: ignore[arg-type]

    core.suspend_auto_commit = _scope  # type: ignore[method-assign,assignment]
    core.execute_mindql = _execute  # type: ignore[assignment,method-assign]
    try:
        yield reached
    finally:
        del core.suspend_auto_commit
        del core.execute_mindql


async def test_blocked_get_search_and_listing_observe_a_held_write_then_see_pre_batch_state(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: a get, a search and a listing, each issued while another batch's write is
    held and each shown to have reached the core (its own signal, awaited with a bound that
    fails on timeout), run no statement until that write has been cancelled: in the one
    ordered log both sides write to, the held write's "cancelled" outcome comes first and
    the three reads' statements after it. They then return the pre-batch state, complete:
    the pre-existing item, a search page of exactly it, and its namespace alone.

    Source: the README's "Reads wait on writes. A read runs inside the
    core's suspend_auto_commit() scope ... a read waits behind a slow
    write on the same store instance ... [and] never observes the
    partial, about-to-roll-back state of a write that is still in
    flight." The order is observed from inside the code path -- the
    hold's own outcome and each read's own statement, both appended on
    the bridge's loop -- never from elapsed time. Counter-state: a
    read-only batch that skips the transaction scope, so a read does
    not queue behind the held write.
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import EngravaStore
    from tests.openai_agents._holding_hooks import HoldBeforeCommitHooks

    plain_config_path = write_config(tmp_path)
    plain_store = await asyncio.to_thread(EngravaStore.open, plain_config_path)
    try:
        await plain_store.aput(("blocked",), "existing", {"v": "old"})
    finally:
        await asyncio.to_thread(plain_store.close)

    order: list[str] = []
    HoldBeforeCommitHooks.started = threading.Event()
    HoldBeforeCommitHooks.ended = threading.Event()
    HoldBeforeCommitHooks.outcome = order
    config_path = write_config(
        tmp_path,
        extra_yaml='hooks:\n  class: "tests.openai_agents._holding_hooks.HoldBeforeCommitHooks"\n',
    )
    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        # on_store fires once per fresh insert through bulk_store, and the
        # hold fires at the SECOND thought of the batch -- two fresh
        # inserts, not an update, are what actually reach it.
        write_task = asyncio.ensure_future(
            store.abatch(
                [
                    PutOp(("blocked",), "fresh_one", {"v": "new"}),
                    PutOp(("blocked",), "fresh_two", {"v": "fresh"}),
                ]
            )
        )
        assert await asyncio.to_thread(HoldBeforeCommitHooks.started.wait, 5)

        with _reads_reaching_the_core(store, ["get", "search", "listing"], order) as reached:
            get_task = asyncio.ensure_future(store.abatch([GetOp(("blocked",), "existing")]))
            assert await asyncio.to_thread(reached[0].wait, 5)
            search_task = asyncio.ensure_future(store.asearch(("blocked",)))
            assert await asyncio.to_thread(reached[1].wait, 5)
            listing_task = asyncio.ensure_future(store.alist_namespaces(prefix=("blocked",)))
            assert await asyncio.to_thread(reached[2].wait, 5)

            write_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await write_task
            assert await asyncio.to_thread(HoldBeforeCommitHooks.ended.wait, 5)
            get_results = await get_task
            search_results = await search_task
            listing_result = await listing_task

        assert (order[:1], sorted(order[1:])) == (["cancelled"], ["get", "listing", "search"])
        assert get_dicts(get_results) == [item_dict(("blocked",), "existing", {"v": "old"})]
        assert search_dicts(search_results) == [
            search_item_dict(("blocked",), "existing", {"v": "old"})
        ]
        assert listing_result == [("blocked",)]
    finally:
        HoldBeforeCommitHooks.started = None
        HoldBeforeCommitHooks.ended = None
        HoldBeforeCommitHooks.outcome = None
        await asyncio.to_thread(store.close)


@contextlib.asynccontextmanager
async def _hold_suspend_auto_commit_after_commit(
    hold_event: asyncio.Event,
    started_event: threading.Event,
    outcome: list[str],
    outcome_recorded: threading.Event,
) -> AsyncIterator[None]:
    """Patch ``suspend_auto_commit`` so the OUTERMOST scope waits after its own commit.

    ``bulk_store`` opens a nested scope inside the batch's own, and a
    nested exit commits nothing, so a depth counter holds only at the
    outermost exit, the real commit. The wait is bounded, so a hang
    fails the test rather than hanging it, and ``outcome`` records how
    it ended; ``outcome_recorded``, a ``threading.Event``, is what the
    caller waits on before reading it, since the bridge's own call can
    stay in flight briefly after the caller's ``await`` raised ``CancelledError``.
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


async def test_cancellation_after_the_commit_leaves_the_write_standing(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: cancelling the caller after the batch's own commit has already happened
    (the patched scope's own post-commit hold, which records "cancelled") leaves the write
    standing -- a get returns the complete item -- and a later put and get return the
    complete new item.

    Source: the README's "Cancellation is Engrava's ... rolled back if
    the cancellation landed before the commit, stored if after." This is
    the after-commit side; the mixed-abatch and held-write read tests
    above cancel BEFORE the commit and see nothing of the batch stored.
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import EngravaStore

    config_path = write_config(tmp_path)
    store = await asyncio.to_thread(EngravaStore.open, config_path)
    try:
        hold_event = asyncio.Event()
        started = threading.Event()
        outcome: list[str] = []
        outcome_recorded = threading.Event()
        async with _hold_suspend_auto_commit_after_commit(
            hold_event, started, outcome, outcome_recorded
        ):
            task = asyncio.ensure_future(
                store.aput(("postcommit",), "k", {"v": "committed before hold"})
            )
            assert await asyncio.to_thread(started.wait, 5), "the post-commit hold never began"
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert await asyncio.to_thread(outcome_recorded.wait, 5), (
                "the hold's own outcome was never recorded"
            )
            assert outcome == ["cancelled"], outcome
            # hold_event.wait() runs on the bridge's own loop/thread;
            # call_soon_threadsafe is the documented safe way to set an
            # asyncio.Event from a different thread.
            bridge_loop = store._bridge._loop
            assert bridge_loop is not None
            bridge_loop.call_soon_threadsafe(hold_event.set)

        assert get_dicts(await store.abatch([GetOp(("postcommit",), "k")])) == [
            item_dict(("postcommit",), "k", {"v": "committed before hold"})
        ]

        # The store stays usable afterward.
        await store.aput(("postcommit",), "after", {"v": 1})
        assert get_dicts(await store.abatch([GetOp(("postcommit",), "after")])) == [
            item_dict(("postcommit",), "after", {"v": 1})
        ]
    finally:
        await asyncio.to_thread(store.close)


async def test_a_queued_close_cancelled_before_it_runs_never_closes_the_store(
    tmp_path: Path,
) -> None:
    """Expected: a close offloaded behind an occupying call, cancelled while still queued
    (never started), never closes the store.

    Source: the README's shared lifecycle contract for every adapter in
    this package, "cancelling the await of to_thread(close) while it is
    still queued ... means it never runs at all, so the store stays
    open."
    """
    import concurrent.futures

    from engrava_integrations.langgraph import EngravaStore

    # A single-worker executor processes to_thread calls one at a
    # time, deterministically -- the default pool sizes to the CPU
    # count, where a close offloaded behind an occupying call could
    # just as easily run on a second, idle worker instead of queuing.
    loop = asyncio.get_running_loop()
    single_worker = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(single_worker)
    try:
        config = write_config(tmp_path)
        store = await asyncio.to_thread(EngravaStore.open, config)
        try:
            occupying_event = threading.Event()
            release_event = threading.Event()

            def _occupy() -> None:
                occupying_event.set()
                released = release_event.wait(5)
                assert released, "the occupier's own release was never set"

            occupying = asyncio.ensure_future(asyncio.to_thread(_occupy))
            deadline = time.monotonic() + 5
            while not occupying_event.is_set():
                if time.monotonic() >= deadline:
                    msg = "the occupier never started"
                    raise AssertionError(msg)
                await asyncio.sleep(0.01)

            close_task = asyncio.ensure_future(asyncio.to_thread(store.close))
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
            await store.aget(("x",), "k")

            # The explicit close that follows really completes.
            bridge_thread = store._bridge._thread
            assert bridge_thread is not None
            await asyncio.to_thread(store.close)
            await asyncio.to_thread(bridge_thread.join, 5)
            assert not bridge_thread.is_alive(), "the bridge thread must have exited"
            with pytest.raises(StoreClosedError):
                await store.aget(("x",), "k")
        finally:
            await asyncio.to_thread(store.close)
    finally:
        single_worker.shutdown(wait=True)


async def test_a_running_close_cancelled_still_finishes_on_its_own(tmp_path: Path) -> None:
    """Expected: a real close held while running in its own worker thread, its caller's await
    cancelled meanwhile, still finishes once released: the bridge thread exits and a later
    call raises StoreClosedError.

    Source: the README's shared lifecycle contract, "cancelling it once
    it is already running does not stop it either -- it keeps running to
    completion, your caller just stops waiting for the result."
    """
    from unittest import mock

    from engrava_integrations.langgraph import EngravaStore

    config = write_config(tmp_path)
    store = await asyncio.to_thread(EngravaStore.open, config)

    close_started = threading.Event()
    release_close = threading.Event()
    close_core_finished = threading.Event()
    original_close_core = EngravaStore._close_core

    async def _held_close_core(self: EngravaStore) -> None:
        close_started.set()
        released = await asyncio.to_thread(release_close.wait, 5)
        assert released, "release_close was never set before the timeout"
        await original_close_core(self)
        close_core_finished.set()

    with mock.patch.object(EngravaStore, "_close_core", _held_close_core):
        close_task = asyncio.ensure_future(asyncio.to_thread(store.close))
        assert await asyncio.to_thread(close_started.wait, 5), "close never started"

        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task

        assert not close_core_finished.is_set(), (
            "the close had already finished before cancellation was observed"
        )
        release_close.set()

    bridge_thread = store._bridge._thread
    assert bridge_thread is not None
    await asyncio.to_thread(bridge_thread.join, 5)
    assert not bridge_thread.is_alive()
    assert close_core_finished.is_set(), "the real close never finished after being released"

    with pytest.raises(StoreClosedError):
        await store.aget(("x",), "k")


async def test_a_running_open_cancelled_completes_with_no_caller_holding_it(
    tmp_path: Path,
) -> None:
    """Expected: the open finishes in its own worker thread even though the caller that
    started it was cancelled and never awaited its result.

    Source: the README's shared lifecycle contract, "cancelling the
    await of to_thread(open) does not stop the opening already running
    in its worker thread -- if it goes on to succeed, you now have an
    open store ... that nobody holds a reference to."
    """
    from unittest import mock

    from engrava_integrations.langgraph import EngravaStore

    config_path = write_config(tmp_path)
    started = threading.Event()
    release = threading.Event()
    captured: list[EngravaStore] = []
    original_disclose = EngravaStore._disclose

    def _held_disclose(self: EngravaStore, config: object, config_path_arg: object) -> None:
        captured.append(self)
        started.set()
        released = release.wait(5)
        assert released, "the held disclosure's own release was never set"
        original_disclose(self, config, config_path_arg)  # type: ignore[arg-type]

    with mock.patch.object(EngravaStore, "_disclose", _held_disclose):
        open_task = asyncio.ensure_future(asyncio.to_thread(EngravaStore.open, config_path))
        assert await asyncio.to_thread(started.wait, 5), "the open never reached disclosure"
        open_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await open_task
        release.set()

    assert captured
    store = captured[0]
    deadline = time.monotonic() + 5
    while store._core is None:
        if time.monotonic() >= deadline:
            msg = "the abandoned open never finished in its worker thread"
            raise AssertionError(msg)
        await asyncio.sleep(0.01)

    try:
        item = await store.aget(("x",), "k")
        assert item is None
    finally:
        await asyncio.to_thread(store.close)
