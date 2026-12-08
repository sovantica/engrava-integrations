"""The concurrency bridge's claims, exercised through the adapter itself:
marshalling parity, loop residency, scope integrity, concurrency left to the
core, and cancellation. The slow-step boundary has its own file:
``test_slow_step_boundary.py``.
"""

from __future__ import annotations

import asyncio
import contextlib
import http.server
import json
import sqlite3
import threading
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import agents
import agents.testing as agents_testing
import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    SqliteEngravaCore,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations._mapping import (
    ORDER_JSON_EXPR,
    SESSION_ITEMS_WHERE_SQL,
    SOURCE_LABEL,
    session_item_metadata,
    session_items_where_params,
)
from engrava_integrations.openai_agents import EngravaSessionStore
from tests.conftest import write_config

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable
    from pathlib import Path

    from engrava import MindQLResult
    from engrava.domain.models.thought import MetadataValue

pytestmark = pytest.mark.integration


ITEM: agents.TResponseInputItem = {"role": "user", "content": "x"}
ITEM_SEQUENCE: list[agents.TResponseInputItem] = [
    {"role": "user", "content": "first"},
    {"role": "user", "content": "second"},
]
_SLOW_EMBED_DELAY_SECONDS = 1.0


async def _direct_core_contents(opened_store: EngravaSessionStore, session_id: str) -> list[object]:
    """Read a session's items straight from the core, bypassing the adapter's own decode path.

    The baseline every marshalling-parity test compares against: comparing
    one caller's ``get_items()`` output to another's would still agree if
    the *same* decode bug affected both equally. A raw SELECT does not share
    that bug.
    """
    core = opened_store._core
    assert core is not None
    query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=(
            f"SELECT content FROM thought WHERE {SESSION_ITEMS_WHERE_SQL} "  # noqa: S608
            f"ORDER BY {ORDER_JSON_EXPR} ASC"
        ),
        select_params=session_items_where_params(session_id),
    )
    result = await core.execute_mindql(query)
    return [json.loads(str(row["content"])) for row in result.rows]


# --- 1. Marshalling parity: four caller shapes, each against a direct-core baseline --------


async def test_marshalling_parity_async_caller(opened_store: EngravaSessionStore) -> None:
    session_id = "marshal-async"
    await opened_store.session(session_id).add_items(ITEM_SEQUENCE)
    assert await _direct_core_contents(opened_store, session_id) == ITEM_SEQUENCE


async def test_marshalling_parity_worker_thread(opened_store: EngravaSessionStore) -> None:
    session_id = "marshal-worker"
    session = opened_store.session(session_id)

    def _worker() -> None:
        asyncio.run(session.add_items(ITEM_SEQUENCE))

    thread = threading.Thread(target=_worker)
    thread.start()
    thread.join(timeout=10)

    assert await _direct_core_contents(opened_store, session_id) == ITEM_SEQUENCE


async def test_marshalling_parity_foreign_event_loop(opened_store: EngravaSessionStore) -> None:
    """A loop that is neither this test's own nor the bridge's -- a fresh one on another thread."""
    session_id = "marshal-foreign"
    session = opened_store.session(session_id)
    foreign_loop = asyncio.new_event_loop()

    def _run_on_foreign_loop() -> None:
        try:
            foreign_loop.run_until_complete(session.add_items(ITEM_SEQUENCE))
        finally:
            foreign_loop.close()

    thread = threading.Thread(target=_run_on_foreign_loop)
    thread.start()
    thread.join(timeout=10)

    assert await _direct_core_contents(opened_store, session_id) == ITEM_SEQUENCE


async def test_marshalling_parity_runner_run_sync(opened_store: EngravaSessionStore) -> None:
    """A synchronous caller via ``Runner.run_sync`` -- a stub model, no network."""
    session_id = "marshal-sync"
    session = opened_store.session(session_id)
    model = agents_testing.ScriptedModel([[agents_testing.assistant_message("sync reply")]])
    agent = agents.Agent(name="tester", model=model, instructions="test")

    def _run_sync_caller() -> None:
        # Runner.run_sync refuses to run inside an already-running loop
        # (this test's own) -- the same constraint a real synchronous caller
        # would face, and the reason it needs a thread of its own here.
        try:
            agents.Runner.run_sync(agent, "sync user input", session=session)
        finally:
            # Runner.run_sync deliberately leaves this thread's default
            # loop open, by its own design, so a long-lived thread can
            # reuse it across repeated calls. This thread is one-shot, so
            # nothing else will ever reuse it -- close it here instead of
            # leaking it.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                loop = asyncio.get_event_loop_policy().get_event_loop()
            loop.close()

    thread = threading.Thread(target=_run_sync_caller)
    thread.start()
    thread.join(timeout=10)

    stored = await _direct_core_contents(opened_store, session_id)
    assert stored[0] == {"role": "user", "content": "sync user input"}
    assert any("sync reply" in json.dumps(item) for item in stored[1:])


# --- 2. Loop residency: every core call, across open, each Session op, and close -----------


@dataclass
class _CoreCall:
    name: str
    thread: threading.Thread | None
    task: object


def _instrument_core(
    monkeypatch: pytest.MonkeyPatch,
    records: list[_CoreCall],
) -> None:
    """Patch every core method this contract cares about to record thread and task.

    Patched on the class, before any instance exists, so the open step's own
    core (constructed deep inside ``from_config``) is instrumented too, not
    just the one the test later holds a reference to.
    """
    for name in ("execute_mindql", "bulk_store", "delete_thought", "close"):
        original = getattr(SqliteEngravaCore, name)

        async def _wrapped(
            self: SqliteEngravaCore,
            *args: object,
            _name: str = name,
            _original: Callable[..., Awaitable[object]] = original,
            **kwargs: object,
        ) -> object:
            records.append(_CoreCall(_name, threading.current_thread(), asyncio.current_task()))
            return await _original(self, *args, **kwargs)

        monkeypatch.setattr(SqliteEngravaCore, name, _wrapped)

    # from_config is a classmethod, not an instance method -- the open step's
    # own call to it needs residency checking too.
    original_from_config = SqliteEngravaCore.from_config

    async def _from_config_body(
        cls: type[SqliteEngravaCore],
        *args: Any,  # noqa: ANN401 -- a real forward, not a copy of today's defaults
        **kwargs: Any,  # noqa: ANN401 -- ditto
    ) -> SqliteEngravaCore:
        records.append(_CoreCall("from_config", threading.current_thread(), asyncio.current_task()))
        return await original_from_config(*args, **kwargs)

    # classmethod() applied to a plain function, not as a decorator on a
    # class body's own method -- the only way to hand monkeypatch.setattr a
    # bound-to-the-class replacement for a classmethod from outside a class
    # statement.
    _wrapped_from_config = classmethod(_from_config_body)

    monkeypatch.setattr(SqliteEngravaCore, "from_config", _wrapped_from_config)

    original_suspend = SqliteEngravaCore.suspend_auto_commit

    @contextlib.asynccontextmanager
    async def _wrapped_suspend(self: SqliteEngravaCore) -> AsyncIterator[None]:
        thread, task = threading.current_thread(), asyncio.current_task()
        records.append(_CoreCall("suspend_auto_commit.enter", thread, task))
        async with original_suspend(self):
            try:
                yield
            finally:
                thread, task = threading.current_thread(), asyncio.current_task()
                records.append(_CoreCall("suspend_auto_commit.exit", thread, task))

    monkeypatch.setattr(SqliteEngravaCore, "suspend_auto_commit", _wrapped_suspend)


async def test_every_core_call_runs_on_the_bridge_thread(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[_CoreCall] = []
    _instrument_core(monkeypatch, records)

    # exercises open's own seed read
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    session = store.session("residency-all-ops")
    await session.add_items([ITEM])
    await session.get_items()
    await session.pop_item()
    await session.add_items([ITEM])
    await session.clear_session()

    bridge_thread = store._bridge._thread
    assert bridge_thread is not None

    await asyncio.to_thread(store.close)  # exercises close, after the bridge thread is still known

    seen_names = {record.name for record in records}
    expected_names = {
        "from_config",
        "execute_mindql",
        "bulk_store",
        "delete_thought",
        "suspend_auto_commit.enter",
        "suspend_auto_commit.exit",
        "close",
    }
    assert seen_names == expected_names
    assert all(record.thread is bridge_thread for record in records), records


# --- 3. Scope integrity: enter, every core call inside, and exit share one task ------------


async def test_suspend_auto_commit_scope_runs_entirely_on_one_task_for_get_pop_and_clear(
    config_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records: list[_CoreCall] = []
    _instrument_core(monkeypatch, records)

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    session = store.session("scope-integrity")
    await session.add_items([ITEM, ITEM])

    operations = (
        ("get", session.get_items),
        ("pop", session.pop_item),
        ("clear", session.clear_session),
    )
    for label, operation in operations:
        records.clear()
        await operation()
        assert records, f"{label} made no core calls to check"
        tasks = {record.task for record in records}
        assert None not in tasks, f"{label}: a call ran outside any task: {records}"
        assert len(tasks) == 1, f"{label} spanned more than one task: {records}"
        names = [record.name for record in records]
        assert names[0] == "suspend_auto_commit.enter", names
        assert names[-1] == "suspend_auto_commit.exit", names

    await asyncio.to_thread(store.close)


# --- 4. Concurrency is the core's -------------------------------------------


def _build_records(count: int, *, session_id: str = "concurrency-direct") -> list[ThoughtRecord]:
    records = []
    for i in range(count):
        thought_id = str(uuid4())
        records.append(
            ThoughtRecord(
                thought_id=thought_id,
                thought_type=ThoughtType.NOTE,
                essence=f"direct item {i}",
                content=json.dumps(ITEM),
                priority=Priority.P3,
                lifecycle_status=LifecycleStatus.ACTIVE,
                source=SOURCE_LABEL,
                pinned=True,
                metadata=cast(
                    "dict[str, MetadataValue]",
                    session_item_metadata(session_id=session_id, thought_id=thought_id, order=i),
                ),
            )
        )
    return records


async def test_concurrency_matches_direct_core_use_of_the_same_scenario(
    opened_store: EngravaSessionStore,
) -> None:
    """The adapter introduces no concurrency behaviour of its own.

    The same two-concurrent-writers scenario, run directly against the core
    (through the bridge, since the core is only ever touched on its own
    loop -- bypassing just the *store's* ``add_items``, not the bridge
    itself) is compared against running it through the adapter: both the
    outcome (success or error) and the row count each writer actually
    produced. Checking only "the adapter raised nothing", as the previous
    version of this test did, would also be true if the adapter were
    silently serializing away concurrency the core actually tolerates, or
    silently losing a write under it -- neither of which this would catch
    without the direct-core comparison.
    """
    core = opened_store._core
    assert core is not None
    direct_results = await asyncio.gather(
        opened_store._bridge.call(lambda: core.bulk_store(_build_records(2), deduplicate=False)),
        opened_store._bridge.call(lambda: core.bulk_store(_build_records(3), deduplicate=False)),
        return_exceptions=True,
    )
    direct_lengths: list[int] = []
    for r in direct_results:
        assert not isinstance(r, BaseException)
        direct_lengths.append(len(r))
    assert direct_lengths == [2, 3]

    session_a = opened_store.session("concurrency-core-a")
    session_b = opened_store.session("concurrency-core-b")
    adapter_results = await asyncio.gather(
        session_a.add_items([ITEM, ITEM]),
        session_b.add_items([ITEM, ITEM, ITEM]),
        return_exceptions=True,
    )
    assert not any(isinstance(r, BaseException) for r in adapter_results)
    assert len(await session_a.get_items()) == 2
    assert len(await session_b.get_items()) == 3


@pytest.mark.slow
async def test_a_real_core_concurrency_error_matches_between_direct_use_and_the_adapter(
    tmp_path: Path,
) -> None:
    """A real lock-contention error the core raises, through the factory path, hits the adapter too.

    An external ``sqlite3`` connection holds ``BEGIN IMMEDIATE`` on the
    database file -- a genuine write-lock conflict the core's own
    ``busy_timeout`` (5 s) waits out before giving up with a real
    ``sqlite3.OperationalError``. Checking only "the adapter raised
    nothing" (as the test above does, for the case with no real
    contention) would not prove the adapter neither swallows nor
    replaces an error the core actually raises under genuine contention;
    this elicits one and compares it, and the resulting state, between a
    direct-core write and the adapter's own ``add_items`` against the
    identical conflict. Takes over 5 s twice (the busy_timeout each side
    waits out), hence ``slow``.
    """
    config_path = write_config(tmp_path)
    db_path = tmp_path / "engrava.db"

    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    core = store._core
    assert core is not None
    try:

        def _lock_externally() -> sqlite3.Connection:
            external = sqlite3.connect(str(db_path), timeout=0)
            external.execute("BEGIN IMMEDIATE")
            return external

        # Direct-core side.
        external = _lock_externally()
        try:
            direct_error: BaseException | None = None
            try:
                # Named to match the session the state assertion below
                # actually checks -- a mismatch here would let this test
                # pass while checking the wrong session entirely.
                await opened_store_bulk_store(
                    store, _build_records(1, session_id="concurrency-error-direct")
                )
            except BaseException as exc:  # noqa: BLE001 -- captured for comparison below
                direct_error = exc
        finally:
            external.rollback()
            external.close()
        assert isinstance(direct_error, sqlite3.OperationalError)
        assert "locked" in str(direct_error)

        direct_session = store.session("concurrency-error-direct")
        assert await direct_session.get_items() == []

        # Adapter side, the identical conflict.
        external = _lock_externally()
        try:
            adapter_session = store.session("concurrency-error-adapter")
            adapter_error: BaseException | None = None
            try:
                await adapter_session.add_items([ITEM])
            except BaseException as exc:  # noqa: BLE001 -- captured for comparison below
                adapter_error = exc
        finally:
            external.rollback()
            external.close()
        assert isinstance(adapter_error, sqlite3.OperationalError)
        assert "locked" in str(adapter_error)
        assert await adapter_session.get_items() == []

        assert type(direct_error) is type(adapter_error)
    finally:
        await asyncio.to_thread(store.close)


async def opened_store_bulk_store(store: EngravaSessionStore, records: list[ThoughtRecord]) -> None:
    """Call ``bulk_store`` directly on ``store``'s own core, through the bridge.

    Bypasses only the *store's* ``add_items``, not the bridge itself --
    the core is only ever touched on its own loop, the same residency
    this whole module holds every call to.
    """
    core = store._core
    assert core is not None
    await store._bridge.call(lambda: core.bulk_store(records, deduplicate=False))


# --- 5. The slow-step boundary: see test_slow_step_boundary.py --------------


# --- 7. Cancellation ---------------------------------------------------------


async def test_cancelling_a_read_leaves_the_loop_usable(
    opened_store: EngravaSessionStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation must reach the core's own call, not merely the caller's await.

    Checking only that the caller's ``await`` raised ``CancelledError``
    cannot tell a genuinely cancelled core call from one an adapter
    shielded or ran detached: cancelling the caller's own await always
    raises on that side regardless. This also instruments the stand-in for
    the core's own call itself, so an adapter that withheld the
    cancellation from it would leave that unset -- verified by running this
    exact check against a bridge temporarily patched to shield the inner
    call (``asyncio.shield``): the caller still observes ``CancelledError``,
    but the core-side flag below stays unset, which is exactly what this
    assertion is written to catch.
    """
    session = opened_store.session("cancel-read")
    await session.add_items([ITEM])

    core = opened_store._core
    # _core is Optional; always set once the fixture has opened it.
    original_execute = core.execute_mindql  # type: ignore[union-attr]

    core_call_reached = threading.Event()
    core_call_cancelled = threading.Event()

    async def _slow_execute(
        *args: Any,  # noqa: ANN401 -- a real forward, not a copy of today's signature
        **kwargs: Any,  # noqa: ANN401 -- ditto
    ) -> MindQLResult:
        core_call_reached.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            core_call_cancelled.set()
            raise
        return await original_execute(*args, **kwargs)

    monkeypatch.setattr(core, "execute_mindql", _slow_execute)

    task = asyncio.ensure_future(session.get_items())
    # A real handshake on the core's own call having started -- not a
    # blind sleep -- before cancelling it.
    await asyncio.to_thread(core_call_reached.wait)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The cross-thread relay (caller task -> concurrent.futures.Future ->
    # bridge-loop task) takes at least one more scheduling round-trip on
    # each loop after the caller's own await returns -- a short, bounded
    # wait for the flag, not a fixed sleep, gives it that round-trip
    # without weakening what this is actually proving.
    assert await asyncio.to_thread(core_call_cancelled.wait, 2), (
        "cancellation never reached the core's own call"
    )

    monkeypatch.setattr(core, "execute_mindql", original_execute)
    # The loop is still usable: an ordinary call completes normally.
    assert await session.get_items() == [ITEM]


def _make_slow_embedding_handler(
    request_log: list[float],
    request_arrived: threading.Event,
) -> type[http.server.BaseHTTPRequestHandler]:
    """A valid, successful embedding endpoint that is simply slow on every request.

    Logs a timestamp and signals ``request_arrived`` as soon as a request
    arrives, before sleeping -- a real handshake a caller can wait on to
    know *the real request was already sent* (and so the batch's own
    transaction was already open), rather than merely hoping the timing
    worked out.
    """

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            count = len(payload.get("input", []))
            request_log.append(time.monotonic())
            request_arrived.set()
            time.sleep(_SLOW_EMBED_DELAY_SECONDS)
            data = [{"index": i, "embedding": [0.0] * 8} for i in range(count)]
            body = json.dumps({"data": data}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return _Handler


async def test_cancelling_a_mutation_mid_transaction_leaves_the_loop_usable_and_all_or_nothing(
    tmp_path: Path,
) -> None:
    """Cancel while the real ``bulk_store`` is inside its own transaction.

    The previous version of this test mocked ``bulk_store`` to sleep
    *before* calling the real implementation, so the cancellation always
    landed before any real transaction existed -- there was nothing for it
    to roll back, and the test could not have caught a failure to do so. A
    real, slow embedding call during the batch's own write (the same
    technique ``test_slow_step_boundary.py`` uses) puts the cancellation
    genuinely inside the real transaction instead.
    """
    request_log: list[float] = []
    request_arrived = threading.Event()
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), _make_slow_embedding_handler(request_log, request_arrived)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            f'  base_url: "http://127.0.0.1:{port}"\n'
            '  api_key: "test"\n'
            "  auto_embed: true\n"
        ),
    )

    try:
        store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
        try:
            session = store.session("cancel-mid-transaction")

            task = asyncio.ensure_future(session.add_items([ITEM]))
            # A real handshake, signalled from inside the handler itself --
            # not a blind sleep hoping the request had arrived by then --
            # confirms the batch's own embed call is genuinely in flight,
            # inside its transaction, before cancelling it.
            await asyncio.to_thread(request_arrived.wait, _SLOW_EMBED_DELAY_SECONDS)
            assert len(request_log) == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # All-or-nothing: the transaction never committed, so nothing
            # was written -- and the loop is still usable to confirm it.
            assert await session.get_items() == []
            # A fresh call on the same session still works.
            await session.add_items([ITEM])
            assert await session.get_items() == [ITEM]
        finally:
            await asyncio.to_thread(store.close)
    finally:
        server.shutdown()
        server.server_close()  # shutdown() stops serve_forever(); this frees the socket itself
        thread.join(timeout=5)
