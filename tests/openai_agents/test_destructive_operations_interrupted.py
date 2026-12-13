"""Destructive operations interrupted: holds and faults around the real deletes.

Engrava has no deletion hook of its own, so each hold or fault here wraps a
real collaborator call the operation already makes: ``delete_thought``
(the per-row delete ``clear_session`` and ``pop_item`` both use) or
``suspend_auto_commit`` (the read-barrier scope both operations run inside).
Every hold is a plain ``asyncio.Event`` native to the loop the call runs on
-- never an ``asyncio.to_thread``-wrapped wait, which blocks a real OS
thread that ``Task.cancel()`` cannot preempt once started.

None of these outcomes is compared with ``agents.SQLiteSession``, which
completes before raising; the adapter's own cancellation-propagates-into-
the-store behaviour is pinned directly instead, exactly as the differential
suite pins it for ``add_items``.
"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
from typing import TYPE_CHECKING

import pytest

from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config
from tests.openai_agents._clear_support import (
    hand_out_unsorted_ids,
    record_deletes,
    select_clear_ids_in,
    thought_table,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from agents import TResponseInputItem
    from agents.memory import Session
    from engrava import SqliteEngravaCore


pytestmark = pytest.mark.integration

_THREE_ITEMS: list[TResponseInputItem] = [
    {"role": "user", "content": "item-1"},
    {"role": "user", "content": "item-2"},
    {"role": "user", "content": "item-3"},
]


async def _after_interruption_session_is_still_usable(session: Session) -> None:
    """The same session is used for one more turn successfully, after an interruption."""
    marker: TResponseInputItem = {"role": "user", "content": "still usable after interruption"}
    await session.add_items([marker])
    assert marker in await session.get_items()


async def _three_item_session(
    tmp_path: Path, session_id: str
) -> tuple[EngravaSessionStore, Session]:
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    session = store.session(session_id)
    await session.add_items(list(_THREE_ITEMS))
    return store, session


def _install_held_delete(
    core: SqliteEngravaCore, *, call_number: int
) -> tuple[threading.Event, threading.Event, list[str]]:
    """Hold once, AFTER the real delete has already run, still inside the adapter's own scope.

    The row is genuinely gone from the connection's own uncommitted state
    by the time this holds -- "the item is still there" afterward is then
    a real check of the scope's own rollback, not a fault that pre-empts
    the delegate call and so trivially leaves it untouched.

    Returns ``(started, ended, outcome)``. ``outcome`` gets exactly one
    entry, "cancelled" or "timed out", once ``ended`` is set: a hang-guard
    timeout that fires because the caller's cancellation never actually
    reached this hold is a real defect (the core only rolls back because it
    catches ``BaseException``, not because the caller's own cancellation
    propagated into it) -- so the test must tell the two apart, not accept
    either as proof that cancellation reached the hold.
    """
    started = threading.Event()
    ended = threading.Event()
    outcome: list[str] = []
    original_delete = core.delete_thought
    count = 0

    async def _wrapped(thought_id: str, **kwargs: object) -> bool:
        nonlocal count
        count += 1
        if count == call_number:
            # The keywords go on as the caller gave them. engrava 0.8.0 types one of
            # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
            deleted = await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]
            started.set()
            try:
                # Bounded even though the only intended release is a
                # cancellation: a lost cancellation must fail the test,
                # not hang it forever -- but reaching this timeout, rather
                # than being cancelled, is itself the failure signal below.
                await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
            except asyncio.CancelledError:
                outcome.append("cancelled")
                ended.set()
                raise
            except TimeoutError:
                outcome.append("timed out")
                ended.set()
                raise
            return deleted  # pragma: no cover -- unreachable; the wait above always raises
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]

    core.delete_thought = _wrapped  # type: ignore[method-assign]
    return started, ended, outcome


def _install_raising_delete(core: SqliteEngravaCore, *, call_number: int) -> None:
    """Raise once, AFTER the real delete has already run, still inside the adapter's own scope.

    Same reasoning as :func:`_install_held_delete`: the row is genuinely
    gone from the connection's own uncommitted state by the time this
    raises, so "the item is still there" afterward is a real check of the
    scope's own rollback.
    """
    original_delete = core.delete_thought
    count = 0

    async def _wrapped(thought_id: str, **kwargs: object) -> bool:
        nonlocal count
        count += 1
        if count == call_number:
            # The keywords go on as the caller gave them. engrava 0.8.0 types one of
            # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
            await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]
            msg = "injected"
            raise RuntimeError(msg)
        # The keywords go on as the caller gave them. engrava 0.8.0 types one of
        # them (expected_revision) and 0.7.2 does not, so the ignore is unused there.
        return await original_delete(thought_id, **kwargs)  # type: ignore[arg-type, unused-ignore]

    core.delete_thought = _wrapped  # type: ignore[method-assign]


def _install_held_after_commit(
    core: SqliteEngravaCore,
) -> tuple[threading.Event, threading.Event, list[str]]:
    """Wrap ``suspend_auto_commit`` so the first scope holds, once, after it commits.

    One-shot: every later scope -- including the "still usable" check every
    test runs afterward -- passes straight through, undisturbed.

    Returns ``(started, ended, outcome)``, recording "cancelled" or "timed
    out" exactly as :func:`_install_held_delete` does, for the same reason:
    a timeout firing here is a real cancellation-propagation defect, not a
    pass.
    """
    started = threading.Event()
    ended = threading.Event()
    outcome: list[str] = []
    original_suspend = core.suspend_auto_commit
    armed = True

    @contextlib.asynccontextmanager
    async def _held_after_commit() -> AsyncIterator[None]:
        nonlocal armed
        async with original_suspend():
            yield
        if armed:
            armed = False
            started.set()
            try:
                # Bounded even though the only intended release is a
                # cancellation: a lost cancellation must fail the test,
                # not hang it forever -- but reaching this timeout, rather
                # than being cancelled, is itself the failure signal below.
                await asyncio.wait_for(asyncio.Event().wait(), timeout=10)
            except asyncio.CancelledError:
                outcome.append("cancelled")
                ended.set()
                raise
            except TimeoutError:
                outcome.append("timed out")
                ended.set()
                raise

    core.suspend_auto_commit = _held_after_commit  # type: ignore[method-assign]
    return started, ended, outcome


# --- clear_session, held at the second deletion ---------------------------------------


async def test_clear_held_at_the_second_deletion_rolls_back_and_cancels_the_caller(
    tmp_path: Path,
) -> None:
    """A cancellation landing after the second delete rolls back the whole scope.

    Expected: every item is still there (the scope rolled back), and the
    caller gets the cancellation.
    Source: the adapter's documented contract: a cancellation delivered
    inside a destructive operation's own scope rolls the whole scope
    back.
    """
    store, session = await _three_item_session(tmp_path, "clear-held-second-delete")
    try:
        core = store._core
        assert core is not None
        started, ended, outcome = _install_held_delete(core, call_number=2)

        task = asyncio.ensure_future(session.clear_session())
        assert await asyncio.to_thread(started.wait, 5), "the hold never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The caller's own cancellation must have actually reached the
        # hold -- a hang-guard timeout there would also roll back (the
        # core catches any BaseException) and so would pass the checks
        # below for the wrong reason: false assurance, not real coverage.
        assert await asyncio.to_thread(ended.wait, 5), "the hold never ended"
        assert outcome == ["cancelled"], outcome

        # The scope rolled back: every item, including the first one whose
        # delete already ran, is still there -- the exact original items,
        # not merely their content.
        items = await session.get_items()
        assert items == _THREE_ITEMS
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


# --- clear_session, the second deletion raises -- wrapper, and trigger ----------------


async def test_clear_second_deletion_raises_via_wrapper_rolls_back_and_propagates(
    tmp_path: Path,
) -> None:
    """A raise at the second delete rolls back the whole scope and propagates the injected error.

    Expected: every item is still there, and the injected error
    propagates to the caller.
    Source: the adapter's documented contract: a collaborator fault
    inside a destructive operation's own scope rolls the whole scope
    back.
    """
    store, session = await _three_item_session(tmp_path, "clear-raise-second-delete-wrapper")
    try:
        core = store._core
        assert core is not None
        _install_raising_delete(core, call_number=2)

        with pytest.raises(RuntimeError, match="injected"):
            await session.clear_session()

        items = await session.get_items()
        assert items == _THREE_ITEMS
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


async def test_clear_second_deletion_raises_via_trigger_rolls_back_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real SQL trigger, not a raising wrapper, supplies the error, which propagates.

    Expected: the same rollback and propagation as the wrapper-based
    tests above, confirming they are not the only way the adapter sees
    this error shape. The records get the ids ``hand_out_unsorted_ids``
    hands out, so the clear, which deletes in thought-id order, deletes
    the third item first and raises at its second delete, the marked
    item's. (A spy records the deletes; it raises nothing itself.)
    Source: the adapter's documented contract: a collaborator fault
    inside a destructive operation's own scope rolls the whole scope
    back, exercised here through a real SQL trigger instead of a
    wrapper.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=('manifests:\n  - "tests.openai_agents._raise_manifest:MANIFEST"\n'),
    )
    inserted = hand_out_unsorted_ids(monkeypatch)
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    try:
        session = store.session("clear-raise-second-delete-trigger")
        trigger_items: list[TResponseInputItem] = [
            {"role": "user", "content": "item-1"},
            {"role": "user", "content": "clear-trigger-raise-marker"},
            {"role": "user", "content": "item-3"},
            {"role": "user", "content": "item-4"},
        ]
        await session.add_items(trigger_items)
        core = store._core
        assert core is not None
        rows = await store._bridge.call(lambda: thought_table(core))
        ids = [str(row["thought_id"]) for row in rows]
        # Ids 4, 2, 1, 3 in insertion order: the third item's (1) sorts first, the marked
        # item's (2) second.
        assert ids == sorted(inserted[:4])
        assert ids[:2] == [inserted[2], inserted[1]]
        select_clear_ids_in(monkeypatch, store, inserted[:4])
        deletes = record_deletes(core)

        with pytest.raises(sqlite3.IntegrityError):
            await session.clear_session()

        assert deletes == ids[:2]

        items = await session.get_items()
        assert items == trigger_items
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


# --- clear_session, held after the scope has committed ---------------------------------


async def test_clear_held_after_the_commit_cancels_the_caller_but_the_clear_stands(
    tmp_path: Path,
) -> None:
    """A cancellation landing after the scope committed still leaves the clear durable.

    Expected: every item is gone despite the caller never seeing the
    call return.
    Source: the adapter's documented contract: once a destructive
    operation's scope has committed, a cancellation after that has
    nothing left to roll back.
    """
    store, session = await _three_item_session(tmp_path, "clear-held-after-commit")
    try:
        core = store._core
        assert core is not None
        started, ended, outcome = _install_held_after_commit(core)

        task = asyncio.ensure_future(session.clear_session())
        assert await asyncio.to_thread(started.wait, 5), "the hold never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await asyncio.to_thread(ended.wait, 5), "the hold never ended"
        assert outcome == ["cancelled"], outcome

        # After the commit, the work stands: every item is gone despite the
        # caller never seeing the call return.
        assert await session.get_items() == []
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


# --- pop_item, held at its only deletion ------------------------------------------------


async def test_pop_held_at_its_deletion_rolls_back_and_cancels_the_caller(
    tmp_path: Path,
) -> None:
    """A cancellation landing at pop's own deletion rolls it back.

    Expected: the item is still there, and the caller gets the
    cancellation.
    Source: the adapter's documented contract: a cancellation delivered
    inside a destructive operation's own scope rolls the whole scope
    back.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        session = store.session("pop-held-delete")
        only_item: TResponseInputItem = {"role": "user", "content": "only-item"}
        await session.add_items([only_item])
        core = store._core
        assert core is not None
        started, ended, outcome = _install_held_delete(core, call_number=1)

        task = asyncio.ensure_future(session.pop_item())
        assert await asyncio.to_thread(started.wait, 5), "the hold never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await asyncio.to_thread(ended.wait, 5), "the hold never ended"
        assert outcome == ["cancelled"], outcome

        items = await session.get_items()
        assert items == [only_item]
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


async def test_pop_its_deletion_raises_rolls_back_and_propagates(tmp_path: Path) -> None:
    """A raise at pop's own deletion rolls it back and propagates the injected error.

    Expected: the item is still there, and the injected error propagates
    to the caller.
    Source: the adapter's documented contract: a collaborator fault
    inside a destructive operation's own scope rolls the whole scope
    back.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        session = store.session("pop-raise-delete")
        only_item: TResponseInputItem = {"role": "user", "content": "only-item"}
        await session.add_items([only_item])
        core = store._core
        assert core is not None
        _install_raising_delete(core, call_number=1)

        with pytest.raises(RuntimeError, match="injected"):
            await session.pop_item()

        items = await session.get_items()
        assert items == [only_item]
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)


async def test_pop_held_after_the_commit_cancels_the_caller_but_the_pop_stands(
    tmp_path: Path,
) -> None:
    """A cancellation landing after the scope committed still leaves the pop durable.

    Expected: the item is gone despite the caller never seeing the call
    return.
    Source: the adapter's documented contract: once a destructive
    operation's scope has committed, a cancellation after that has
    nothing left to roll back.
    """
    store = await asyncio.to_thread(EngravaSessionStore.open, write_config(tmp_path))
    try:
        session = store.session("pop-held-after-commit")
        only_item: TResponseInputItem = {"role": "user", "content": "only-item"}
        await session.add_items([only_item])
        core = store._core
        assert core is not None
        started, ended, outcome = _install_held_after_commit(core)

        task = asyncio.ensure_future(session.pop_item())
        assert await asyncio.to_thread(started.wait, 5), "the hold never started"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert await asyncio.to_thread(ended.wait, 5), "the hold never ended"
        assert outcome == ["cancelled"], outcome

        assert await session.get_items() == []
        await _after_interruption_session_is_still_usable(session)
    finally:
        await asyncio.to_thread(store.close)
