"""Lifecycle, disclosure and logging: startup disclosure, logging hygiene, trust boundary."""

from __future__ import annotations

import logging
import threading
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import pytest
from engrava import LifecycleStatus, Priority, ThoughtRecord, ThoughtType
from langgraph.store.base import GetOp

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.langgraph import StoreDiedError, _mapping
from tests.conftest import write_config
from tests.langgraph.conftest import core_of, get_dicts, item_dict, whole_database

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore

pytestmark = pytest.mark.integration

_LOGGER_NAMES = ("engrava_integrations.langgraph._store", "engrava_integrations.langgraph._batch")


def _bridge_threads() -> set[threading.Thread]:
    return {t for t in threading.enumerate() if t.name == "engrava-integrations-bridge"}


def test_raising_open_step_leaves_no_bridge_thread(tmp_path: Path) -> None:
    """Expected: a factory failure during open leaves no bridge thread behind.

    Source: shared bridge all-or-nothing open contract.
    """
    missing_dir = tmp_path / "does-not-exist"
    config_path = tmp_path / "engrava.yaml"
    config_path.write_text(
        f'database:\n  path: "{(missing_dir / "engrava.db").as_posix()}"\n',
        encoding="utf-8",
    )
    before = _bridge_threads()
    from engrava_integrations.langgraph import EngravaStore

    with pytest.raises(Exception):
        EngravaStore.open(config_path)
    for t in _bridge_threads() - before:
        t.join(timeout=5)
    assert _bridge_threads() == before


def _track_core_closes(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    from engrava import SqliteEngravaCore

    close_calls: list[object] = []
    original_close = SqliteEngravaCore.close

    async def _tracking_close(self: SqliteEngravaCore) -> None:
        close_calls.append(self)
        await original_close(self)

    monkeypatch.setattr(SqliteEngravaCore, "close", _tracking_close)
    return close_calls


def test_a_raising_disclosure_closes_the_core_and_leaves_no_bridge_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a raising disclosure handler leaves no thread or connection once the
    cleanup close succeeds -- the disclosure case beside the raising open step
    (``test_raising_open_step_leaves_no_bridge_thread`` above).

    Source: the README's "`open` is all-or-nothing: if opening the store,
    the open-time ordering read or a disclosure below fails, the store is
    closed again, the adapter's background thread is shut down and
    joined, and the original error is raised" -- the disclosure handler
    being this adapter's own ``_disclose`` step, called from
    ``_prepare``.
    """
    from engrava_integrations.langgraph import EngravaStore

    close_calls = _track_core_closes(monkeypatch)

    def _raising_disclose(self: EngravaStore, config: object, config_path_arg: object) -> None:
        msg = "disclosure sink failed"
        raise RuntimeError(msg)

    monkeypatch.setattr(EngravaStore, "_disclose", _raising_disclose)
    config_path = write_config(tmp_path)
    before = _bridge_threads()

    with pytest.raises(RuntimeError, match="disclosure sink failed"):
        EngravaStore.open(config_path)

    assert {t for t in _bridge_threads() - before if t.is_alive()} == set()
    assert len(close_calls) == 1


def test_a_disclosure_failure_whose_cleanup_close_also_raises_retains_the_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: when the cleanup close ALSO raises, the original disclosure error is
    still what's raised (with the cleanup failure attached as a note), and the attempt
    -- its bridge thread -- is retained rather than silently torn down.

    Source: the README's "The same holds when `open` fails and closing
    the just-opened store raises or ends in cancellation: you get the
    original error, with the close's outcome attached to it as a note,
    and that attempt's thread and loop stay."
    """
    import engrava_integrations.langgraph._store as store_module
    from engrava_integrations.langgraph import EngravaStore

    def _raising_disclose(self: EngravaStore, config: object, config_path_arg: object) -> None:
        msg = "disclosure sink failed"
        raise RuntimeError(msg)

    original_close_core_resource = store_module._close_core_resource

    async def _raising_close_core_resource(core: object) -> None:
        # The real close still runs first -- the connection it owns is
        # genuinely released -- then this simulates the cleanup step
        # itself reporting a failure; a close that never ran at all
        # would leak a real aiosqlite connection, caught at interpreter
        # shutdown as an unraisable ResourceWarning that fails the
        # whole test session, not just this one retained attempt.
        await original_close_core_resource(core)  # type: ignore[arg-type]
        msg = "simulated cleanup-close failure"
        raise RuntimeError(msg)

    monkeypatch.setattr(EngravaStore, "_disclose", _raising_disclose)
    monkeypatch.setattr(store_module, "_close_core_resource", _raising_close_core_resource)
    config_path = write_config(tmp_path)
    before = _bridge_threads()

    with pytest.raises(RuntimeError, match="disclosure sink failed") as excinfo:
        EngravaStore.open(config_path)

    notes = list(getattr(excinfo.value, "__notes__", []))
    assert any("simulated cleanup-close failure" in note for note in notes), notes
    (attempt_thread,) = _bridge_threads() - before
    assert attempt_thread.is_alive(), "the attempt must be retained, not shut down"


def test_startup_disclosure_names_ttl_and_embedding_posture_and_index_paths(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: opening a store with a default TTL discloses it with exactly one record about it,
    logged at WARNING level, with the pinned text below, notes the missing embedding provider at
    INFO, and names its index paths.

    Source: the README's TTL passage for the store: a store default TTL gives each new item an
    expiry, engrava's TTL cleanup keeps every record this adapter writes because all are pinned,
    an expired item stays absent, and its row stays until it is overwritten or deleted; the
    startup disclosure also states the embedding posture and the index paths.
    """
    config_path = write_config(tmp_path, extra_yaml="ttl:\n  default_ttl_seconds: 3600\n")
    from engrava_integrations.langgraph import EngravaStore

    with caplog.at_level(logging.INFO, logger="engrava_integrations.langgraph._store"):
        store = EngravaStore.open(config_path, index_fields=["title"])
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        messages = [message for _, message in records]
        assert any("index_fields" in m and "title" in m for m in messages)
        # The open-step log's own two positional args (config_path and
        # config.database_path) actually reach the formatted message --
        # not dropped to a placeholder -- and the message text itself
        # starts with the real, pinned sentence (not a changed string
        # literal that happens to still contain these substrings).
        assert any(str(config_path) in m for m in messages)
        assert any(str(tmp_path / "engrava.db") in m for m in messages)
        assert any(m.startswith("Engrava-backed LangGraph store opened (config=") for m in messages)
        # no provider configured: an ordinary setup, so INFO and not a warning
        assert any(level == logging.INFO and "not embedded" in m for level, m in records)
        assert not any(level >= logging.WARNING and "embed" in m for level, m in records)
        # The TTL warning's own exact text, not merely a substring any
        # change to its case or another fragment would still contain.
        expected_ttl_warning = (
            "This store has a default TTL configured: items get an expiry from it "
            "when they are written, and Engrava's TTL cleanup keeps every record "
            "this adapter writes, because all of them are pinned; an expired item "
            "stays absent, and its row stays until it is overwritten or deleted."
        )
        assert [r for r in records if "default TTL" in r[1]] == [
            (logging.WARNING, expected_ttl_warning)
        ]
    finally:
        store.close()


def test_no_default_ttl_logs_no_ttl_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: opening a store with no default TTL logs no warning that mentions a TTL or an
    expiry.

    Source: the README's TTL passage for the store: the TTL warning is logged only when the store
    has a default TTL configured.
    """
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    with caplog.at_level(logging.WARNING, logger="engrava_integrations.langgraph._store"):
        store = EngravaStore.open(config_path)
    try:
        messages = [r.getMessage() for r in caplog.records]
        assert not any("TTL" in m or "expir" in m for m in messages)
    finally:
        store.close()


def test_fully_configured_embeddings_logs_no_posture_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: with a real provider configured AND auto_embed enabled, NEITHER the
    "not embedded" NOR the "not re-embedded" posture warning is logged.

    Source: "_disclose_embedding_posture... warn when something is
    missing" -- when nothing is missing, nothing is warned.
    Counter-states: config.embeddings always read as None, and either
    condition inverted -- each warns here although everything is
    configured.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            '  base_url: "http://127.0.0.1:1"\n'
            '  api_key: "test"\n'
            "  auto_embed: true\n"
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    with caplog.at_level(logging.INFO, logger="engrava_integrations.langgraph._store"):
        store = EngravaStore.open(config_path)
    try:
        messages = [r.getMessage() for r in caplog.records]
        assert not any("not embedded" in m for m in messages)
        assert not any("not re-embedded" in m for m in messages)
    finally:
        store.close()


def test_no_provider_configured_logs_the_exact_not_embedded_info_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: with no embeddings provider configured, the "not embedded" message's
    EXACT full text is logged at INFO level, and nothing about embeddings at WARNING or
    above -- a missing provider is an ordinary setup, not a warning. The text is compared in
    full, not as a recognizable substring, which a change to any OTHER fragment of the same
    message would still contain.

    Source: "_disclose_embedding_posture... Items are not embedded on
    write for this store."
    """
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    with caplog.at_level(logging.INFO, logger="engrava_integrations.langgraph._store"):
        store = EngravaStore.open(config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        expected = (
            "Items are not embedded on write for this store, and no search "
            "query is embedded either: no embedding provider is configured, so "
            "no search uses vectors. See Engrava's embeddings guide."
        )
        assert [r for r in records if r[1] == expected] == [(logging.INFO, expected)]
        assert not any(
            level >= logging.WARNING and "embed" in message for level, message in records
        ), records
    finally:
        store.close()


def test_provider_without_auto_embed_logs_the_exact_not_reembedded_warning_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: with a provider configured but auto_embed disabled, the "not
    re-embedded" warning's EXACT full text is logged at WARNING level (and it is logged at all --
    a blanked message is still "a warning", so only the exact text proves it is not None).

    Source: "_disclose_embedding_posture... New and changed items are
    not re-embedded for this store."
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            '  base_url: "http://127.0.0.1:1"\n'
            '  api_key: "test"\n'
            "  auto_embed: false\n"
        ),
    )
    from engrava_integrations.langgraph import EngravaStore

    with caplog.at_level(logging.INFO, logger="engrava_integrations.langgraph._store"):
        store = EngravaStore.open(config_path)
    try:
        records = [(r.levelno, r.getMessage()) for r in caplog.records]
        expected = (
            "New and changed items are not re-embedded for this store: "
            "auto_embed is off, so a write never calls the provider. A new "
            "item is written without a vector, and a put over a live item "
            "leaves any vector it already has untouched, so an item whose "
            "text changes can be left with a stale one. See Engrava's "
            "embeddings guide."
        )
        assert (logging.WARNING, expected) in records
        assert not any("not embedded" in message for _, message in records)
    finally:
        store.close()


def test_open_from_a_thread_with_a_running_event_loop_is_refused(config_path: Path) -> None:
    """Expected: calling EngravaStore.open() from a thread with a running event loop
    raises the store's OWN StoreOnEventLoopError -- not the shared bridge's own default
    (BridgeOnEventLoopError, StoreOnEventLoopError's own parent class, which
    pytest.raises(StoreOnEventLoopError) would NOT also accept), and not a bare
    TypeError from a bridge misconfigured with None.

    Source: the shared bridge's own "event_loop_error" constructor
    argument is this adapter's own StoreOnEventLoopError, named
    explicitly at Bridge construction -- not left to the bridge's own
    default.
    """
    from engrava_integrations.langgraph import EngravaStore, StoreOnEventLoopError

    async def _open_from_running_loop() -> None:
        with pytest.raises(StoreOnEventLoopError):
            EngravaStore.open(config_path)

    import asyncio

    asyncio.run(_open_from_running_loop())


def test_unopened_store_has_the_documented_init_defaults() -> None:
    """Expected: a directly-constructed (never-opened) store starts with its own
    documented __init__ defaults -- index_fields ["$"], collapse_pool_factor 4 --
    independently of open()'s own later overwrite (open() unconditionally reassigns
    both right after construction, so this is only observable on an instance that is
    never opened -- exactly the case _core_or_raise's own docstring names: "an instance
    constructed directly, bypassing open").

    Source: "index_fields... None (the default) means [\"$\"]" and the
    store's own default collapse_pool_factor (4), both set once in
    __init__.
    """
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore()
    assert store._index_fields == ["$"]
    assert store._collapse_pool_factor == 4


def test_unopened_store_raises_the_pinned_closed_message() -> None:
    """Expected: calling batch() on a never-opened store (self._core is None from
    __init__, since only open() ever sets it) raises StoreClosedError with the exact
    pinned "the store is closed" message, the text _core_or_raise's own check raises
    there.

    Source: _core_or_raise's own docstring: "an instance constructed
    directly (bypassing open)... has it None from the start... every
    public method checks here first, before touching the bridge at
    all." The already-opened-then-closed case (test_closed_store_refuses_further_calls)
    exercises a DIFFERENT raise site -- the shared bridge's own
    closed-state check, reached because close() never clears self._core
    -- so it cannot pin this one.
    """
    from engrava_integrations.langgraph import EngravaStore, StoreClosedError

    store = EngravaStore()
    with pytest.raises(StoreClosedError, match=r"^the store is closed$"):
        store.batch([])


def test_died_store_maps_to_store_died_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a KeyboardInterrupt raised on the bridge loop during open maps to StoreDiedError.

    Source: shared bridge died-loop contract.
    """
    from engrava_integrations.langgraph import EngravaStore

    async def _interrupting_prepare(
        self: EngravaStore, core: object, config: object, path: object
    ) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(EngravaStore, "_prepare", _interrupting_prepare)
    config_path = write_config(tmp_path)
    # Exactly StoreDiedError, not permissively (StoreDiedError,
    # KeyboardInterrupt): an interrupt raised inside _prepare -- running
    # on the bridge's own loop, not in this call's own blocking wait --
    # deterministically maps to the configured died_error, both called
    # directly (as here) and through asyncio.to_thread; a bare
    # KeyboardInterrupt only escapes when the interrupt hits the CALLING
    # thread's own wait instead, which this construction does not
    # exercise.
    with pytest.raises(StoreDiedError):
        EngravaStore.open(config_path)


def test_no_debug_record_ever_contains_the_namespace_key_value_or_query_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: across open/put/get/search/listing and three error paths, no captured log
    record's message or exception text contains a unique marker.

    Source: "a DEBUG-level sweep over every path, including error
    paths, finds no value, key, label or query text, with a
    deliberately matching value as the control." The control proves the
    sweep itself would catch a leak: it is asserted as caught first,
    then excluded, before the real sweep's own assertion.

    The capture starts BEFORE open, not after, so the whole
    open/disclosure sequence runs inside the sweep; it also traverses
    three distinct, genuinely raised error paths, not one that silently
    no-ops: an actually-reserved root namespace (a namespace merely
    containing "langgraph" in a non-root position is valid and raises
    nothing), an unsupported filter operator, and an oversized metadata
    value.
    """
    from engrava_integrations.langgraph import EngravaStore

    marker = "nvr-leak-marker-7f3a"
    logger = logging.getLogger("engrava_integrations.langgraph")

    config_path = write_config(tmp_path)
    with caplog.at_level(logging.DEBUG, logger="engrava_integrations.langgraph"):
        # Control: a deliberate, direct leak, proving the harness below
        # would catch a real one.
        logger.debug("control leak check: %s", marker)
        assert any(marker in r.getMessage() for r in caplog.records)
        caplog.clear()

        store = EngravaStore.open(config_path)
        try:
            store.put((marker,), marker, {marker: marker})
            store.get((marker,), marker)
            store.search((marker,), query=marker, filter={marker: marker})
            store.list_namespaces(prefix=(marker,))
            # Three distinct, genuinely raised error paths -- each
            # checked to actually raise, so a no-op would be caught
            # here rather than silently passing the sweep below.
            with pytest.raises(Exception, match=marker):
                store.put(("langgraph", marker), marker, {marker: marker})
            with pytest.raises(Exception, match=marker):
                store.search((marker,), filter={marker: {f"${marker}": marker}})
            with pytest.raises(Exception):
                store.put((marker,), marker, {marker: marker * 100_000})
        finally:
            store.close()

    for record in caplog.records:
        assert marker not in record.getMessage()
        if record.exc_text:
            assert marker not in record.exc_text


def test_direct_write_with_matching_metadata_and_correct_identity_reads_as_an_item(
    opened_store: EngravaStore,
) -> None:
    """Expected: a record written directly through the core, matching the decoder, reads
    back through get as the complete item its stamped fields describe.

    Source: "a record written directly through the core with matching
    adapter metadata and a correct identity is read as an item when it
    satisfies the decoder (the trust boundary, as documented)."
    """
    namespace = ("trust",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = {
        "mapping_version": 1,
        "kind": _mapping.KIND,
        "thought_id": thought_id,
        "namespace_json": _mapping.frozen_json(list(namespace)),
        "ns": {"l0": "trust"},
        "ns_depth": 1,
        "key": key,
        "value_json": _mapping.frozen_json({"v": "direct"}),
        "indexed": True,
        "created_at": "2024-05-06T07:08:09.101112+00:00",
        "updated_at": "2024-05-06T07:08:10.000000+00:00",
    }
    record = ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="direct write",
        content="direct write content",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=_mapping.SOURCE_LABEL,
        pinned=True,
        metadata=cast("dict[str, Any]", {NAMESPACE_KEY: namespace_obj}),
    )

    async def _insert() -> None:
        core = core_of(opened_store)
        await core.bulk_store([record], deduplicate=False)

    opened_store._bridge.call_sync(_insert)
    assert get_dicts(opened_store.batch([GetOp(namespace, key)])) == [
        item_dict(
            namespace,
            key,
            {"v": "direct"},
            created_at="2024-05-06T07:08:09.101112+00:00",
            # Item.dict() renders a zero microsecond without its fraction.
            updated_at="2024-05-06T07:08:10+00:00",
        )
    ]


def test_direct_write_with_langgraph_root_is_not_read(opened_store: EngravaStore) -> None:
    """Expected: a direct write whose namespace root is "langgraph" is never read as an item.

    Source: same trust boundary, the negative side -- a "langgraph"
    root fails the decoder's own writable-domain rule even with a
    correct identity.
    """
    namespace = ("langgraph", "x")
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = {
        "mapping_version": 1,
        "kind": _mapping.KIND,
        "thought_id": thought_id,
        "namespace_json": _mapping.frozen_json(list(namespace)),
        "ns": {"l0": "langgraph", "l1": "x"},
        "ns_depth": 2,
        "key": key,
        "value_json": _mapping.frozen_json({"v": "direct"}),
        "indexed": True,
        "created_at": _mapping.format_timestamp(datetime.now(UTC)),
        "updated_at": _mapping.format_timestamp(datetime.now(UTC)),
    }
    record = ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence="direct write",
        content="direct write content",
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=_mapping.SOURCE_LABEL,
        pinned=True,
        metadata=cast("dict[str, Any]", {NAMESPACE_KEY: namespace_obj}),
    )

    async def _insert() -> None:
        core = core_of(opened_store)
        await core.bulk_store([record], deduplicate=False)

    opened_store._bridge.call_sync(_insert)
    assert opened_store.get(namespace, key) is None


def test_derivation_hook_fires_not_the_producer(tmp_path: Path) -> None:
    """Expected: with derivation enabled and a producer that derives one ``OBSERVATION``
    record from every source, a thought written directly through the core (the positive
    control) gets its derived thought and one ``DERIVED_FROM`` edge stored, the producer
    called once; a put through this store then calls the on-store hook once and the
    producer never, and adds exactly its own one row to the ``thought`` table -- no derived
    thought, the ``edge`` table unchanged.

    Source: "derivation: with an enabled producer and a working
    on-store hook as the positive control, a put triggers the hook and
    not the producer" -- derivation does not run inside the batch's own
    transaction, which is a documented difference from LangGraph's own
    in-memory store. That it does not run is a claim about storage, so
    the stored thoughts and edges are read, not only the producer's own
    call count. Counter-state: every put this store commits derived
    afterwards, the way a direct core write is.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n"
            "  enabled: true\n"
            "  on_error: log\n"
            "hooks:\n"
            '  class: "tests.langgraph._deriving_hooks.DerivingHooks"\n'
        ),
    )
    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph._deriving_hooks import DerivingHooks

    DerivingHooks.reset()
    store = EngravaStore.open(config_path)
    try:
        core = core_of(store)
        source = ThoughtRecord(
            thought_id="direct-source",
            thought_type=ThoughtType.NOTE,
            essence="direct source",
            content="direct source",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="direct",
        )

        async def _write_directly() -> None:
            await core.bulk_store([source], deduplicate=False)

        store._bridge.call_sync(_write_directly)
        control = store._bridge.call_sync(lambda: whole_database(core))
        assert {
            "thoughts": sorted((row["thought_type"], row["content"]) for row in control["thought"]),
            "edges": [(row["edge_type"], row["to_thought_id"]) for row in control["edge"]],
            "producer_calls": DerivingHooks.derive_records_calls,
        } == {
            "thoughts": [("NOTE", "direct source"), ("OBSERVATION", "derived from direct-source")],
            "edges": [("DERIVED_FROM", "direct-source")],
            "producer_calls": 1,
        }

        on_store_before = DerivingHooks.on_store_calls
        store.put(("deriv",), "k", {"v": 1})
        after = store._bridge.call_sync(lambda: whole_database(core))
        expected_ids = [str(row["thought_id"]) for row in control["thought"]]
        expected_ids.append(_mapping.thought_id(("deriv",), "k"))
        assert {
            "thought_ids": sorted(str(row["thought_id"]) for row in after["thought"]),
            "edges": after["edge"],
            "producer_calls": DerivingHooks.derive_records_calls,
            "on_store_calls": DerivingHooks.on_store_calls - on_store_before,
        } == {
            "thought_ids": sorted(expected_ids),
            "edges": control["edge"],
            "producer_calls": 1,
            "on_store_calls": 1,
        }
    finally:
        DerivingHooks.reset()
        store.close()


def test_default_dreaming_gates_admit_no_record_this_adapter_writes(
    opened_store: EngravaStore,
) -> None:
    """Expected: Engrava's default dreaming gates admit only OBSERVATION thoughts to
    clustering, and the row a put writes is a NOTE -- a type those defaults leave out.

    Source: the README's "Engrava's own dreaming (consolidation) only
    clusters the thought types named in its cluster_allowed_types
    setting, which defaults to ("OBSERVATION",) -- so a store running
    with its default dreaming configuration never clusters or reflects
    on these items." Counter-state: records written as OBSERVATION.
    """
    from engrava import DreamingGates, MindQLCommand, MindQLQuery

    opened_store.put(("dreaming",), "k", {"v": 1})
    thought_id = _mapping.thought_id(("dreaming",), "k")

    async def _written_type() -> str:
        result = await core_of(opened_store).execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT thought_type FROM thought WHERE thought_id = ?",
                select_params=(thought_id,),
            )
        )
        return str(result.rows[0]["thought_type"])

    assert {
        "default_cluster_allowed_types": DreamingGates().cluster_allowed_types,
        "written_type": opened_store._bridge.call_sync(_written_type),
    } == {"default_cluster_allowed_types": ("OBSERVATION",), "written_type": "NOTE"}
