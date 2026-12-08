"""Liveness: archived, expired, undecodable and copy rows are never live."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from typing import TYPE_CHECKING

import pytest
from engrava import LifecycleStatus
from langgraph.store.base import GetOp
from packaging.version import Version

from engrava_integrations.langgraph import StoreWriteVetoedError, _mapping
from tests.langgraph._row_builders import (
    build_namespace_object,
    future_timestamp,
    insert_raw_record,
    past_timestamp,
)
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    FIXED_INSTANT_TEXT,
    RANKING_BRANCHES,
    core_of,
    get_dicts,
    item_dict,
    recall_directly,
    search_dicts,
    search_item_dict,
    store_on_ranking_branch,
    whole_database,
)

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration

_LOGGER_NAME = "engrava_integrations.langgraph._batch"

#: Whether the installed engrava deletes a row it cannot read as a repair, journal or not: from
#: 0.8.0 it does; 0.7.2 fails that delete when its journal must rebuild the row's before-image.
_CORE_REPAIRS_A_DAMAGED_ROW = Version(version("engrava")) >= Version("0.8.0")


def test_archived_row_is_absent_from_get_search_and_listing(
    opened_store: EngravaStore,
) -> None:
    """Expected: with only an archived row in the store, get returns ``None`` and search and
    list_namespaces return empty lists.

    Source: "An item is live when its row is the adapter's... not
    archived." Counter-state: the lifecycle_status check removed, under
    which this row would be returned.
    """

    async def _do() -> None:
        namespace = ("archived",)
        key = "k"
        thought_id = _mapping.thought_id(namespace, key)
        namespace_obj = build_namespace_object(namespace=namespace, key=key)
        core = core_of(opened_store)
        await insert_raw_record(
            core,
            thought_id=thought_id,
            namespace_obj=namespace_obj,
            lifecycle_status=LifecycleStatus.ARCHIVED,
        )

    opened_store._bridge.call_sync(_do)
    assert opened_store.get(("archived",), "k") is None
    assert opened_store.search(("archived",)) == []
    assert opened_store.list_namespaces() == []


def test_expired_row_is_absent(opened_store: EngravaStore) -> None:
    """Expected: a row whose expires_at is in the past is invisible, by the core's own test.

    Source: "not expired by the core's own test (expires_at IS NULL OR
    expires_at > now)."
    """

    async def _do() -> None:
        namespace = ("expired",)
        key = "k"
        thought_id = _mapping.thought_id(namespace, key)
        namespace_obj = build_namespace_object(namespace=namespace, key=key)
        core = core_of(opened_store)
        await insert_raw_record(
            core,
            thought_id=thought_id,
            namespace_obj=namespace_obj,
            expires_at=past_timestamp(),
        )

    opened_store._bridge.call_sync(_do)
    assert opened_store.get(("expired",), "k") is None


def test_expiry_exactly_at_now_is_treated_as_expired(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a row whose expires_at equals the batch's own "now" EXACTLY is treated
    as expired (not live) -- the boundary is inclusive (<=), not exclusive (<).

    Source: "not expired by the core's own test" -- the live decoder's
    own liveness check order compares expires_at to "now" with <=, not
    <; forced to the exact same instant (through the batch-clock seam)
    so only the boundary operator itself, not an approximately-past
    time, can distinguish the two.
    """
    from engrava_integrations.langgraph import _batch

    namespace = ("expiry-boundary",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    boundary = datetime.now(UTC)
    monkeypatch.setattr(_batch, "_now", lambda: boundary)

    async def _do() -> None:
        namespace_obj = build_namespace_object(namespace=namespace, key=key)
        core = core_of(opened_store)
        await insert_raw_record(
            core,
            thought_id=thought_id,
            namespace_obj=namespace_obj,
            expires_at=boundary.isoformat(),
        )

    opened_store._bridge.call_sync(_do)
    assert opened_store.get(namespace, key) is None


def test_row_with_future_expiry_is_live(opened_store: EngravaStore) -> None:
    """Expected: a row whose expires_at is in the future is live: a get returns the complete
    item (the positive control).

    Source: same liveness rule as above, the non-expired side.
    """
    namespace, key = ("notexpired",), "k"

    async def _do() -> None:
        thought_id = _mapping.thought_id(namespace, key)
        namespace_obj = build_namespace_object(
            namespace=namespace,
            key=key,
            created_at=FIXED_INSTANT_TEXT,
            updated_at=FIXED_INSTANT_TEXT,
        )
        core = core_of(opened_store)
        await insert_raw_record(
            core,
            thought_id=thought_id,
            namespace_obj=namespace_obj,
            expires_at=future_timestamp(),
        )

    opened_store._bridge.call_sync(_do)
    assert get_dicts(opened_store.batch([GetOp(namespace, key)])) == [
        item_dict(namespace, key, {"text": "placeholder"})
    ]


# A small valid object whose text the too-deep variant's injected parser failure keys on.
_RECURSION_MARKER_JSON = '{"marker": "parser-raises-recursion-error"}'

_UNDECODABLE_VARIANTS: dict[str, dict[str, object]] = {
    "namespace_json_not_json": {"namespace_json": "not valid json"},
    "namespace_json_too_deep": {"namespace_json": _mapping.frozen_json(list(range(33)))},
    "namespace_json_langgraph_root": {"namespace_json": _mapping.frozen_json(["langgraph", "x"])},
    # json.loads accepts the bare NaN/Infinity extensions by default;
    # frozen_json never writes them (allow_nan=False), so a row
    # carrying one is forged or corrupt -- the live decoder's own
    # _strict_json_loads must refuse it the same way the archived
    # decoder (and the replay corpus) already does.
    "namespace_json_has_nan": {"namespace_json": "[NaN]"},
    "key_not_a_string": {"key": 123},
    "value_json_not_json": {"value_json": "not valid json"},
    "value_json_not_an_object": {"value_json": "[1, 2, 3]"},
    "value_json_has_nan": {"value_json": '{"a": NaN}'},
    # A syntactically ordinary JSON number (not the NaN/Infinity
    # literal token) whose magnitude overflows Python's own float
    # parser to inf -- parse_constant alone never sees this, since it
    # only fires for the three literal tokens; the write side's own
    # finite-float check means this can never be a value this adapter
    # itself wrote, so a row carrying one is forged or corrupt.
    "value_json_has_overflow_exponent": {"value_json": '{"a": 1e400}'},
    # A stored value the JSON parser fails on with RecursionError, as it
    # does for very deeply nested JSON. How deep that is differs between
    # Python versions (and the core's metadata limit caps what a row can
    # hold), so the failure is injected instead: the test makes the
    # decoder raise for exactly this text. The row is undecodable, not
    # fatal, on every Python.
    "value_json_parser_raises_recursion_error": {"value_json": _RECURSION_MARKER_JSON},
    "created_at_malformed": {"created_at": "not-a-date"},
    "updated_at_malformed": {"updated_at": "not-a-date"},
    # An impossible calendar date (month 99): syntactically shaped like
    # a timestamp but not one aware UTC datetimes can parse.
    "created_at_impossible_calendar_date": {"created_at": "2026-99-99T00:00:00.000000+00:00"},
    "ns_disagrees_with_namespace_json": {"ns": {"l0": "wrong"}},
    "ns_depth_disagrees": {"ns_depth": 99},
    "indexed_not_a_bool": {"indexed": "true"},
    "self_id_disagrees_with_row_id": {"thought_id": "00000000-0000-0000-0000-000000000000"},
    # Distinct from the self-id case above: the row's own stamped
    # thought_id still agrees with row_id (neither is overridden here),
    # but the stored key text ("different-key") means recomputing the
    # identity from the stamped (namespace, key) itself lands somewhere
    # else -- isolating the recomputed-identity check from the
    # independent stamped-self-id check above.
    "recomputed_identity_disagrees_with_row_id": {"key": "different-key"},
    # A stored namespace_json list with a non-string element (["ns", 123]):
    # a JSON list may freely mix types even though the writable-namespace
    # domain requires every label to be a str; is_writable_namespace's own
    # "not all isinstance(label, str)" check -- unreachable from the
    # write path, where _require_namespace_shape already excludes this
    # earlier -- is reachable only here, decoding untrusted stored data.
    "namespace_json_has_a_non_string_label": {"namespace_json": _mapping.frozen_json(["ns", 123])},
}


@pytest.mark.parametrize(("variant", "overrides"), sorted(_UNDECODABLE_VARIANTS.items()))
def test_undecodable_row_variant_is_absent_from_every_read(
    opened_store: EngravaStore,
    monkeypatch: pytest.MonkeyPatch,
    variant: str,
    overrides: dict[str, object],
) -> None:
    """Expected: with only a row breaking one decoder rule in the store, get returns ``None``
    and search and list_namespaces return empty lists -- for each rule, broken once.

    Source: "A row of the adapter's own kind that fails any rule is
    undecodable... so a row whose predicate fields disagree with its
    namespace is never returned under either."
    """
    real_loads = _mapping._strict_json_loads

    def _loads_raising_on_the_marker(text: str) -> object:
        if text == _RECURSION_MARKER_JSON:
            message = "maximum recursion depth exceeded while decoding a JSON object"
            raise RecursionError(message)
        return real_loads(text)

    monkeypatch.setattr(_mapping, "_strict_json_loads", _loads_raising_on_the_marker)

    namespace = ("undecodable", variant)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    base_kwargs: dict[str, object] = {"namespace": namespace, "key": key, "row_id": thought_id}
    base_kwargs.update(overrides)
    namespace_obj = build_namespace_object(**base_kwargs)  # type: ignore[arg-type]

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_do)

    assert opened_store.get(namespace, key) is None
    assert opened_store.search(namespace) == []
    assert opened_store.list_namespaces() == []


def test_decode_record_treats_a_lone_surrogate_namespace_label_as_undecodable() -> None:
    """Expected: decode_record returns None, never raises, for a row whose own namespace
    label contains a lone UTF-16 surrogate.

    Source: a row carrying a lone surrogate (as its stamped namespace
    label) cannot be recomputed into an identity at all (``uuid5``'s own
    payload encoding raises ``UnicodeEncodeError`` on it) -- the decoder
    must reject this before ever reaching that encode, not propagate
    the raise.

    Exercised directly against decode_record, not through a stored row:
    engrava's own core refuses to persist a surrogate-carrying value at
    all (metadata validation UTF-8-encodes it before any row with one
    could ever exist), so this case cannot be constructed through
    insert_raw_record the way every other variant above is -- it can
    only ever arise from a row bytes written outside engrava's own
    validated write path, which decode_record must still handle safely.
    """
    namespace_obj = build_namespace_object(
        namespace=("ns",),
        key="k",
        namespace_json=_mapping.frozen_json(["\ud800bad"]),
        ns={"l0": "\ud800bad"},
    )
    result = _mapping.decode_record(
        row_id="00000000-0000-0000-0000-000000000000", namespace_obj=namespace_obj
    )
    assert result is None


def test_an_undecodable_row_does_not_stop_the_scan_before_a_later_valid_one(
    opened_store: EngravaStore,
) -> None:
    """Expected: an undecodable row stored before a valid one in the same namespace is
    skipped, not fatal: the search returns exactly the valid row's complete item.

    Source: "a row whose metadata the core itself cannot parse is skipped
    by every read" -- skipped, not a reason to stop looking at the rest.
    A counter-state that stops scanning candidates at the first
    undecodable one (instead of skipping just that one) would pass every
    single-row undecodable-variant test, since none of them has a
    second, valid row after the broken one in the same search.
    """
    namespace = ("scan-order",)
    broken_key = "broken"
    valid_key = "valid"
    broken_id = _mapping.thought_id(namespace, broken_key)
    valid_id = _mapping.thought_id(namespace, valid_key)
    broken_obj = build_namespace_object(
        namespace=namespace, key=broken_key, row_id=broken_id, value_json="not valid json"
    )
    valid_obj = build_namespace_object(
        namespace=namespace,
        key=valid_key,
        row_id=valid_id,
        created_at=FIXED_INSTANT_TEXT,
        updated_at=FIXED_INSTANT_TEXT,
    )

    async def _do() -> None:
        core = core_of(opened_store)
        # Insertion order matters: the broken row must be read before the
        # valid one for this to discriminate "stops scanning" from "skips
        # one row" at all.
        await insert_raw_record(core, thought_id=broken_id, namespace_obj=broken_obj)
        await insert_raw_record(core, thought_id=valid_id, namespace_obj=valid_obj)

    opened_store._bridge.call_sync(_do)

    assert search_dicts(opened_store.search(namespace)) == [
        search_item_dict(namespace, valid_key, {"text": "placeholder"})
    ]


def test_search_and_listing_skip_a_row_with_malformed_metadata_json_and_log_nothing(
    opened_store: EngravaStore, batch_clock: BatchClock, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: with two rows whose ``metadata_json`` column text is not JSON at all -- one
    beside a valid item, one alone in its own namespace -- a search returns exactly the valid
    item, complete; a listing returns exactly the valid item's namespace (the namespace only
    the malformed row occupies is absent); and neither read logs any record at all.

    Source: "every read statement guards its JSON paths with
    json_valid(metadata_json)" -- search and listing exclude such a row
    in their own SQL, before any decoding, so it never reaches the
    undecodable-row warning (only a get, which looks a row up by id, can
    reach it; see the sibling get test). Without that guard SQLite
    itself raises evaluating json_extract on invalid JSON text.
    Constructed by corrupting the column directly with raw SQL --
    engrava's own write path validates JSON structure before writing.
    Counter-states: the guard removed (the read raises), and the reads
    decoding such a row instead of excluding it (it is then named in a
    warning).
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("guard",), "good", {"v": 1})
    opened_store.put(("only-malformed",), "k", {"v": 3})
    opened_store.put(("guard",), "fine", {"v": 2})
    core = core_of(opened_store)
    broken_ids = (
        _mapping.thought_id(("guard",), "good"),
        _mapping.thought_id(("only-malformed",), "k"),
    )

    def _corrupt_metadata_column() -> None:
        conn = core._db._conn
        for broken_id in broken_ids:
            conn.execute(
                "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
                (broken_id,),
            )
        conn.commit()

    opened_store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

    with caplog.at_level(logging.DEBUG, logger="engrava_integrations.langgraph"):
        assert search_dicts(opened_store.search(("guard",))) == [
            search_item_dict(("guard",), "fine", {"v": 2})
        ]
        assert opened_store.list_namespaces() == [("guard",)]
    assert [record.getMessage() for record in caplog.records] == []


def test_langgraph_root_with_a_valid_identity_is_undecodable(opened_store: EngravaStore) -> None:
    """Expected: a row whose own id matches a "langgraph"-rooted namespace is still undecodable.

    Source: the replay corpus's own named case: "a 'langgraph' root with
    a valid identity."
    """
    namespace = ("langgraph", "x")
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(namespace=namespace, key=key)

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_do)
    assert opened_store.get(namespace, key) is None


def test_delete_removes_an_archived_expired_and_undecodable_row(
    opened_store: EngravaStore,
) -> None:
    """Expected: a delete removes an archived row, an expired row, and an undecodable row.

    Source: "A delete removes each."
    """
    cases: list[tuple[str, LifecycleStatus, str | None]] = [
        ("del-archived", LifecycleStatus.ARCHIVED, None),
        ("del-expired", LifecycleStatus.ACTIVE, past_timestamp()),
    ]
    for label, lifecycle_status, expires_at in cases:
        namespace = (label,)
        key = "k"
        thought_id = _mapping.thought_id(namespace, key)
        namespace_obj = build_namespace_object(namespace=namespace, key=key)

        async def _do(
            thought_id: str = thought_id,
            namespace_obj: dict[str, object] = namespace_obj,
            lifecycle_status: LifecycleStatus = lifecycle_status,
            expires_at: str | None = expires_at,
        ) -> None:
            core = core_of(opened_store)
            await insert_raw_record(
                core,
                thought_id=thought_id,
                namespace_obj=namespace_obj,
                lifecycle_status=lifecycle_status,
                expires_at=expires_at,
            )

        opened_store._bridge.call_sync(_do)
        opened_store.delete(namespace, key)

        async def _still_exists(thought_id: str = thought_id) -> bool:
            from engrava import MindQLCommand, MindQLQuery

            core = core_of(opened_store)
            result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT,
                    raw_sql="SELECT thought_id FROM thought WHERE thought_id = ?",
                    select_params=(thought_id,),
                )
            )
            return bool(result.rows)

        assert not opened_store._bridge.call_sync(_still_exists)

    # Undecodable: namespace_json is not valid JSON.
    namespace = ("del-undecodable",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(
        namespace=namespace, key=key, namespace_json="not valid json"
    )

    async def _insert_undecodable() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_insert_undecodable)
    opened_store.delete(namespace, key)

    async def _gone() -> bool:
        from engrava import MindQLCommand, MindQLQuery

        core = core_of(opened_store)
        result = await core.execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT thought_id FROM thought WHERE thought_id = ?",
                select_params=(thought_id,),
            )
        )
        return not result.rows

    assert opened_store._bridge.call_sync(_gone)


def test_a_maintenance_copy_is_never_returned_or_listed(opened_store: EngravaStore) -> None:
    """Expected: with an original row and a second row carrying the SAME stamped
    (namespace, key) under a DIFFERENT real id, a search returns exactly the original's
    complete item, once, and a listing returns its namespace once.

    Source: "copies made by engrava's own maintenance carry another row
    id and are excluded everywhere" -- the decoder's own identity check
    (the row's real id must equal the identity recomputed from its own
    stored namespace/key) is what excludes it: a copy's real id can never
    equal that recomputation, because that identity already belongs to
    the original row.
    """
    namespace = ("copy",)
    key = "k"
    real_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(
        namespace=namespace,
        key=key,
        created_at=FIXED_INSTANT_TEXT,
        updated_at=FIXED_INSTANT_TEXT,
    )

    async def _insert_original() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=real_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_insert_original)

    # A copy: a DIFFERENT real row id, carrying the SAME (verbatim)
    # metadata namespace object -- exactly the shape engrava's own
    # maintenance (e.g. consolidation) could produce.
    copy_id = "11111111-1111-1111-1111-111111111111"

    async def _insert_copy() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=copy_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_insert_copy)

    assert search_dicts(opened_store.search(namespace)) == [
        search_item_dict(namespace, key, {"text": "placeholder"})
    ]
    assert opened_store.list_namespaces() == [namespace]


def test_undecodable_row_warning_names_only_the_thought_id(
    opened_store: EngravaStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: the undecodable-row warning, logged at WARNING level, carries the thought id
    only, no label or value text.

    Source: "the undecodable-row warning carries thought ids only."
    """
    namespace = ("warn",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(
        namespace=namespace, key=key, namespace_json="not valid json"
    )

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_do)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        opened_store.search(())

    relevant = [r for r in caplog.records if thought_id in r.getMessage()]
    assert relevant, [r.getMessage() for r in caplog.records]
    assert {record.levelno for record in relevant} == {logging.WARNING}
    for record in relevant:
        message = record.getMessage()
        assert "warn" not in message


def test_undecodable_row_warnings_are_aggregated_once_per_batch(
    opened_store: EngravaStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: skipping two different undecodable rows, through a get and a search in
    the SAME batch, produces exactly one log record, at WARNING level, naming both ids -- not one
    record per row read, and not one record per read operation.

    Source: the store's documented rule, "Undecodable rows are skipped
    with one warning per batch that names their thought ids only."
    Counter-state: a decoder that logs once per row as it is found,
    under which this one batch -- one row read by get, a different row
    read by the search -- would log two records instead of one.
    """
    from langgraph.store.base import GetOp, SearchOp

    namespace_a = ("warn-agg-a",)
    namespace_b = ("warn-agg-b",)
    key = "k"
    thought_id_a = _mapping.thought_id(namespace_a, key)
    thought_id_b = _mapping.thought_id(namespace_b, key)
    namespace_obj_a = build_namespace_object(
        namespace=namespace_a, key=key, namespace_json="not valid json"
    )
    namespace_obj_b = build_namespace_object(
        namespace=namespace_b, key=key, namespace_json="not valid json"
    )

    async def _do() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id_a, namespace_obj=namespace_obj_a)
        await insert_raw_record(core, thought_id=thought_id_b, namespace_obj=namespace_obj_b)

    opened_store._bridge.call_sync(_do)

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        opened_store.batch(
            [
                GetOp(namespace_a, key),
                SearchOp(()),
            ]
        )

    relevant = [
        r
        for r in caplog.records
        if thought_id_a in r.getMessage() or thought_id_b in r.getMessage()
    ]
    assert len(relevant) == 1, [r.getMessage() for r in caplog.records]
    assert relevant[0].levelno == logging.WARNING
    message = relevant[0].getMessage()
    assert thought_id_a in message
    assert thought_id_b in message
    # Exact formatting, not just substring presence: the two ids are
    # joined with ", " -- a different separator (or none) would still
    # contain both ids as substrings, so the checks above alone cannot
    # pin the join itself.
    joined = ", ".join(sorted([thought_id_a, thought_id_b]))
    expected = f"Skipped 2 store record(s) with undecodable stored data (thought_ids={joined})"
    assert message == expected


def test_a_get_reaching_malformed_outer_json_still_names_the_row_in_the_warning(
    opened_store: EngravaStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: a get() reaching a row whose metadata_json COLUMN TEXT is not valid JSON
    at all -- not merely a malformed field inside otherwise-valid JSON -- still adds that
    row's own id to the one-aggregated-warning set, logged at WARNING level, the same promise
    the README makes for every undecodable row.

    Source: the same documented rule as the sibling test above,
    exercised through the outer-JSON failure: get() has no json_valid()
    guard of its own (unlike the candidate and listing SQL, which
    exclude a row with malformed outer JSON before decoding is ever
    attempted), so it is the one read path that can actually reach this
    row, and the decoder's own early "except (ValueError,
    RecursionError)" branch for this exact failure must still add the
    row's id to the warning set. Counter-state: that branch returning
    without recording the id.
    """
    namespace = ("warn-malformed-outer",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    opened_store.put(namespace, key, {"text": "will be corrupted"})
    core = core_of(opened_store)

    def _corrupt_metadata_column() -> None:
        conn = core._db._conn
        conn.execute(
            "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
            (thought_id,),
        )
        conn.commit()

    opened_store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        result = opened_store.get(namespace, key)
    assert result is None

    relevant = [r for r in caplog.records if thought_id in r.getMessage()]
    assert len(relevant) == 1, [r.getMessage() for r in caplog.records]
    assert relevant[0].levelno == logging.WARNING
    assert relevant[0].getMessage() == (
        f"Skipped 1 store record(s) with undecodable stored data (thought_ids={thought_id})"
    )


def test_a_get_reaching_valid_json_that_is_not_an_object_still_names_the_row_in_the_warning(
    opened_store: EngravaStore, caplog: pytest.LogCaptureFixture
) -> None:
    """Expected: a get() reaching a row whose metadata_json COLUMN TEXT is valid JSON but
    not a JSON object (a list, a string, ...) still adds that row's own real id to the
    one-aggregated-warning set, logged at WARNING level -- not some other value -- the same
    promise the README makes for every undecodable row.

    Source: the same documented rule as the two sibling tests above,
    exercised through the one branch neither of them reaches: here
    ``json.loads`` succeeds (so the "not valid JSON at all" sibling's
    own except clause never fires), but the parsed result fails
    ``isinstance(metadata, dict)`` -- get() has no json_valid() guard of
    its own, so it is the one read path that can actually reach this
    row. The exact id is pinned, not merely that some warning fired:
    counter-state, the literal ``None`` added to the warning set instead
    of this row's own thought_id, which the sibling tests above do not
    catch on their own.
    """
    namespace = ("warn-not-an-object",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    opened_store.put(namespace, key, {"text": "will be corrupted"})
    core = core_of(opened_store)

    def _corrupt_metadata_column() -> None:
        conn = core._db._conn
        conn.execute(
            "UPDATE thought SET metadata_json = '[]' WHERE thought_id = ?",
            (thought_id,),
        )
        conn.commit()

    opened_store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

    with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
        assert opened_store.get(namespace, key) is None

    relevant = [r for r in caplog.records if thought_id in r.getMessage()]
    assert len(relevant) == 1, [r.getMessage() for r in caplog.records]
    assert relevant[0].levelno == logging.WARNING
    assert relevant[0].getMessage() == (
        f"Skipped 1 store record(s) with undecodable stored data (thought_ids={thought_id})"
    )


def test_write_over_a_row_the_core_cannot_decode_fails_the_batch(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a put targeting an existing row whose decode raises an exception the
    decoder itself does not catch raises that exception -- it is not silently treated as a
    replacement -- and leaves the whole database (every table read raw, the full-text
    index's own tables included) unchanged; a get with the real decoder then returns the
    complete original item.

    Source: the adapter's documented replacement rule ("a row that
    exists but is archived, expired or undecodable is replaced") only
    ever applies to a row that DECODES to undecodable (returns
    ``None``); it says nothing about a row the core cannot even finish
    reading. The decoder catches every exception it anticipates and
    returns ``None`` for it, so this test forces an unanticipated one
    through a real monkeypatch of the decoder itself -- what it
    establishes is that the batch propagates that exception rather than
    proceeding over a row it could not read: the put fails, and the
    database is unchanged.
    """
    namespace = ("corrupt-decode",)
    key = "k"
    thought_id = _mapping.thought_id(namespace, key)
    namespace_obj = build_namespace_object(
        namespace=namespace,
        key=key,
        created_at=FIXED_INSTANT_TEXT,
        updated_at=FIXED_INSTANT_TEXT,
    )

    async def _seed() -> None:
        core = core_of(opened_store)
        await insert_raw_record(core, thought_id=thought_id, namespace_obj=namespace_obj)

    opened_store._bridge.call_sync(_seed)
    before = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))

    class _UnanticipatedDecodeError(RuntimeError):
        """A stand-in for a decode failure no existing guard catches."""

    original_decode_record = _mapping.decode_record

    def _boom(*, row_id: str, namespace_obj: object) -> _mapping.DecodedRecord | None:
        if row_id == thought_id:
            message = "the core could not decode this row"
            raise _UnanticipatedDecodeError(message)
        return original_decode_record(row_id=row_id, namespace_obj=namespace_obj)

    # _batch.py's own module-level `_mapping` name is this exact same
    # module object, so patching the attribute here reaches the real call
    # site inside _apply_writes too.
    monkeypatch.setattr(_mapping, "decode_record", _boom)

    with pytest.raises(_UnanticipatedDecodeError):
        opened_store.put(namespace, key, {"v": "new"})

    monkeypatch.undo()  # the real decoder reads back the row below.
    after = opened_store._bridge.call_sync(lambda: whole_database(core_of(opened_store)))
    assert after == before
    assert get_dicts(opened_store.batch([GetOp(namespace, key)])) == [
        item_dict(namespace, key, {"text": "placeholder"})
    ]


@pytest.mark.skipif(
    _CORE_REPAIRS_A_DAMAGED_ROW,
    reason="engrava 0.8.0 deletes a damaged row as a repair: see the test after this one",
)
@pytest.mark.parametrize("as_delete", [True, False], ids=["plain-delete", "replacement-put"])
def test_a_genuinely_core_unreadable_row_fails_the_whole_batch_with_journaling(
    tmp_path: Path, as_delete: bool, batch_clock: BatchClock
) -> None:
    """Expected: on engrava 0.7.2, with journaling enabled, a row whose metadata_json COLUMN
    TEXT is not valid JSON at all makes the core itself raise while reconstructing its before-image
    (for a plain delete, or for the delete half of a replacement put) -- not a decoder
    guard, a real engrava failure -- and this fails the WHOLE batch with that
    ``json.JSONDecodeError``, leaving the whole database (every table read raw, the
    full-text index's and the journal's own tables included) as before it, an unrelated
    real mutation queued alongside included (a get returns its complete pre-batch item).
    Checked for both ways _apply_writes
    reaches delete_thought on an existing row: a plain delete, and a replacement put
    (the row is undecodable, so a put over it deletes then re-inserts).

    Source: the README's "The one exception is Engrava 0.7.2 with the
    store's audit journal enabled: the core must rebuild the row's
    before-image for the journal, cannot, and the write fails", and the batch's one-transaction
    contract: a failure before its commit stores nothing of the batch
    (its rollback succeeds here) -- engrava's own delete_thought only
    reads its journal before-image when journaling is enabled, so this is
    reachable only with it on; the test before this one forces an
    unanticipated exception through the ADAPTER's own decoder instead,
    which is a different, narrower claim than this one.

    The error is pinned to the actual type this scenario raises
    (``json.JSONDecodeError`` -- the journal's own before-image
    reconstruction calls ``json.loads`` on the corrupted column text),
    not a bare ``Exception`` an unrelated ``RuntimeError`` could also
    satisfy. Counter-state: the batch's own ``suspend_auto_commit``
    wrapped as a no-op context manager (the same technique the
    insert-phase rollback test uses) -- the JSONDecodeError still fires,
    unrelated to transaction scoping, but the unrelated row's own earlier
    write commits individually and is never rolled back, which the state
    assertions see.
    """
    import json

    from langgraph.store.base import PutOp

    from tests.conftest import write_config

    config_path = write_config(tmp_path, extra_yaml="journal:\n  enabled: true\n")
    from engrava_integrations.langgraph import EngravaStore

    del batch_clock  # every batch below reads the fixed instant
    store = EngravaStore.open(config_path)
    try:
        namespace = ("corrupt-core",)
        key = "k"
        store.put(namespace, key, {"text": "original"})
        broken_id = _mapping.thought_id(namespace, key)
        store.put(("unrelated",), "u", {"text": "unrelated_old"})
        core = core_of(store)

        def _corrupt_metadata_column() -> None:
            conn = core._db._conn
            conn.execute(
                "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
                (broken_id,),
            )
            conn.commit()

        store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

        async def _snapshot() -> dict[str, list[dict[str, object]]]:
            return await whole_database(core)

        before = store._bridge.call_sync(_snapshot)

        write_op = PutOp(namespace, key, None if as_delete else {"text": "replacement"})
        with pytest.raises(json.JSONDecodeError) as exc_info:
            store.batch([PutOp(("unrelated",), "u", {"text": "unrelated_new"}), write_op])
        assert not isinstance(exc_info.value, StoreWriteVetoedError)

        after = store._bridge.call_sync(_snapshot)
        assert after == before
        assert get_dicts(store.batch([GetOp(("unrelated",), "u")])) == [
            item_dict(("unrelated",), "u", {"text": "unrelated_old"})
        ]
    finally:
        store.close()


@pytest.mark.skipif(
    not _CORE_REPAIRS_A_DAMAGED_ROW,
    reason="engrava 0.7.2 fails this write: see the test before this one",
)
@pytest.mark.parametrize("as_delete", [True, False], ids=["plain-delete", "replacement-put"])
def test_a_core_unreadable_row_is_repaired_by_the_write_with_journaling(
    tmp_path: Path, as_delete: bool, batch_clock: BatchClock
) -> None:
    """Expected: from engrava 0.8.0, with journaling enabled, a delete of a row whose
    metadata_json COLUMN TEXT is not valid JSON at all, or a put over it, succeeds in one
    batch with an unrelated put queued alongside: the batch returns ``None`` for both, the row
    is gone after the delete and a get returns the complete new item after the put, the
    unrelated item reads its new value, and the journal holds exactly one deletion of the row,
    naming ``metadata_json`` under ``damaged_columns``.

    Source: the README's "From Engrava 0.8.0 the core deletes such a row as a repair, and its
    journal entry names the damaged column", which rests on engrava 0.8.0's own contract for a
    damaged stored record: ``delete_thought`` is one of its repair calls, and a repair's journal
    delta lists each damaged column under ``damaged_columns``, beside its before-image. Checked
    for both ways _apply_writes reaches delete_thought on an existing row, as the test before
    this one.

    Counter-state: the same store opened with journaling disabled; its batch still succeeds,
    and the test fails on the journal, which then holds no deletion of the row.
    """
    import json

    from engrava import MindQLCommand, MindQLQuery
    from langgraph.store.base import PutOp

    from tests.conftest import write_config

    config_path = write_config(tmp_path, extra_yaml="journal:\n  enabled: true\n")
    from engrava_integrations.langgraph import EngravaStore

    del batch_clock  # every batch below reads the fixed instant
    store = EngravaStore.open(config_path)
    try:
        namespace = ("corrupt-core",)
        key = "k"
        store.put(namespace, key, {"text": "original"})
        broken_id = _mapping.thought_id(namespace, key)
        store.put(("unrelated",), "u", {"text": "unrelated_old"})
        core = core_of(store)

        def _corrupt_metadata_column() -> None:
            conn = core._db._conn
            conn.execute(
                "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
                (broken_id,),
            )
            conn.commit()

        # engrava's private _execute helper is untyped; the call runs the corruption on its worker.
        store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

        new_value = None if as_delete else {"text": "replacement"}
        write_op = PutOp(namespace, key, new_value)
        assert store.batch([PutOp(("unrelated",), "u", {"text": "unrelated_new"}), write_op]) == [
            None,
            None,
        ]

        async def _query(raw_sql: str) -> list[dict[str, object]]:
            result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT, raw_sql=raw_sql, select_params=(broken_id,)
                )
            )
            return [dict(row) for row in result.rows]

        deletions = store._bridge.call_sync(
            lambda: _query(
                "SELECT delta FROM journal_entry "
                "WHERE mutation_type = 'DELETE_THOUGHT' AND target_id = ?"
            )
        )
        assert [json.loads(str(row["delta"])).get("damaged_columns") for row in deletions] == [
            ["metadata_json"]
        ]
        if as_delete:
            rows = store._bridge.call_sync(
                lambda: _query("SELECT thought_id FROM thought WHERE thought_id = ?")
            )
            assert rows == []
        else:
            assert get_dicts(store.batch([GetOp(namespace, key)])) == [
                item_dict(namespace, key, {"text": "replacement"})
            ]
        assert get_dicts(store.batch([GetOp(("unrelated",), "u")])) == [
            item_dict(("unrelated",), "u", {"text": "unrelated_new"})
        ]
    finally:
        store.close()


@pytest.mark.parametrize("as_delete", [True, False], ids=["plain-delete", "replacement-put"])
def test_a_core_unreadable_row_is_replaced_or_removed_without_a_journal(
    tmp_path: Path, as_delete: bool, batch_clock: BatchClock
) -> None:
    """Expected: with journaling disabled, a delete of a row whose metadata_json COLUMN TEXT
    is not valid JSON at all, or a put over it, returns ``None`` without error; afterwards
    the row is gone (no row with its id) after the delete, and a get returns the complete
    new item after the put.

    Source: the README's own "A `put` over such a row ... or a delete of
    it replaces or removes the row without error" -- engrava 0.7.2 reads
    a row's before-image only for its journal, so with none configured it
    never needs to parse the column at all, and 0.8.0 deletes a damaged
    row as a repair either way.
    Counter-state: on engrava 0.7.2, a core delete that parses the row's
    metadata even without a journal (it then raises, as with one).
    """
    from engrava import MindQLCommand, MindQLQuery
    from langgraph.store.base import PutOp

    from tests.conftest import write_config

    config_path = write_config(tmp_path, extra_yaml="journal:\n  enabled: false\n")
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        namespace, key = ("unreadable-no-journal",), "k"
        store.put(namespace, key, {"text": "original"})
        broken_id = _mapping.thought_id(namespace, key)
        core = core_of(store)

        def _corrupt_metadata_column() -> None:
            conn = core._db._conn
            conn.execute(
                "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
                (broken_id,),
            )
            conn.commit()

        store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]

        new_value = None if as_delete else {"text": "replacement"}
        assert store.batch([PutOp(namespace, key, new_value)]) == [None]

        async def _rows_with_its_id() -> list[dict[str, object]]:
            result = await core.execute_mindql(
                MindQLQuery(
                    command=MindQLCommand.SELECT,
                    raw_sql="SELECT thought_id FROM thought WHERE thought_id = ?",
                    select_params=(broken_id,),
                )
            )
            return [dict(row) for row in result.rows]

        if as_delete:
            assert store._bridge.call_sync(_rows_with_its_id) == []
        else:
            assert get_dicts(store.batch([GetOp(namespace, key)])) == [
                item_dict(namespace, key, {"text": "replacement"})
            ]
    finally:
        store.close()


#: Each case's own (row-column kwargs for insert_raw_record, namespace_obj
#: overrides for build_namespace_object) -- archived/expired break a
#: ROW column the decoder checks before even reaching decode_record;
#: undecodable breaks a field INSIDE the stamped namespace object
#: instead, so the two kinds of override cannot share one dict.
_REPLACEMENT_CASES: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "archived": ({"lifecycle_status": LifecycleStatus.ARCHIVED}, {}),
    # An hour before the batch instant every case's put reads (the
    # controlled batch clock), so expired as that batch sees it.
    "expired": ({"expires_at": (FIXED_INSTANT - timedelta(hours=1)).isoformat()}, {}),
    "undecodable": ({}, {"namespace_json": "not valid json"}),
}


@pytest.mark.parametrize(
    ("case", "row_kwargs", "namespace_overrides"),
    sorted(
        (case, row_kwargs, namespace_overrides)
        for case, (row_kwargs, namespace_overrides) in _REPLACEMENT_CASES.items()
    ),
)
@pytest.mark.parametrize("journal_enabled", [True, False], ids=["journal-on", "journal-off"])
def test_put_over_a_non_live_row_replaces_it_with_a_fresh_created_at(
    tmp_path: Path,
    case: str,
    row_kwargs: dict[str, object],
    namespace_overrides: dict[str, object],
    *,
    journal_enabled: bool,
    batch_clock: BatchClock,
) -> None:
    """Expected: after a put over an archived, expired, OR undecodable existing row (its own
    ``created_at`` in 2000), a get returns the complete new item with both timestamps at
    the put's batch instant, with journaling enabled or disabled; with journaling, the
    row's own journal shows its seed insert, then the replacement's delete, then its
    insert.

    Source: "a row that exists but is archived, expired or undecodable
    is replaced -- deleted, then inserted afresh (created_at = updated_at
    = the batch's time)." All three cases, each with journaling
    enabled and disabled.
    """
    from tests.conftest import write_config

    extra_yaml = f"journal:\n  enabled: {'true' if journal_enabled else 'false'}\n"
    config_path = write_config(tmp_path, extra_yaml=extra_yaml)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        namespace = ("replace", case, "journal-on" if journal_enabled else "journal-off")
        key = "k"
        thought_id = _mapping.thought_id(namespace, key)
        namespace_kwargs: dict[str, object] = {
            "namespace": namespace,
            "key": key,
            "row_id": thought_id,
            "created_at": _mapping.format_timestamp(datetime(2000, 1, 1, tzinfo=UTC)),
        }
        namespace_kwargs.update(namespace_overrides)
        namespace_obj = build_namespace_object(**namespace_kwargs)  # type: ignore[arg-type]

        async def _do() -> None:
            core = core_of(store)
            await insert_raw_record(
                core,
                thought_id=thought_id,
                namespace_obj=namespace_obj,
                **row_kwargs,  # type: ignore[arg-type]
            )

        store._bridge.call_sync(_do)
        del batch_clock  # the put below reads the fixed instant
        store.put(namespace, key, {"v": "new"})

        # A fresh created_at, the batch's own instant -- not the old 2000 stamp.
        assert get_dicts(store.batch([GetOp(namespace, key)])) == [
            item_dict(namespace, key, {"v": "new"})
        ]

        if journal_enabled:

            async def _journal_kinds() -> list[str]:
                from engrava import MindQLCommand, MindQLQuery

                result = await core_of(store).execute_mindql(
                    MindQLQuery(
                        command=MindQLCommand.SELECT,
                        raw_sql=(
                            "SELECT mutation_type FROM journal_entry "
                            "WHERE target_id = ? ORDER BY sequence_number"
                        ),
                        select_params=(thought_id,),
                    )
                )
                return [str(row["mutation_type"]) for row in result.rows]

            # The replacement's own delete, then its own insert -- on
            # the SAME id, since replacement reuses the existing row's
            # identity.
            assert store._bridge.call_sync(_journal_kinds) == [
                "INSERT_THOUGHT",  # the seed row, inserted directly above
                "DELETE_THOUGHT",  # the replacement's own delete
                "INSERT_THOUGHT",  # the replacement's own insert
            ]
    finally:
        store.close()


#: Each case's own (row-column kwargs for insert_raw_record, namespace_obj
#: overrides for build_namespace_object) for a row no read may return: not
#: live (archived, expired), undecodable by the adapter's own rules (its
#: label count disagreeing with its namespace), of another kind, or
#: unreadable by the core itself (its metadata_json column overwritten with
#: text that is not JSON after it is stored; no override needed for that).
_ABSENT_CASES: dict[str, tuple[dict[str, object], dict[str, object]]] = {
    "archived": ({"lifecycle_status": LifecycleStatus.ARCHIVED}, {}),
    "expired": ({"expires_at": (FIXED_INSTANT - timedelta(hours=1)).isoformat()}, {}),
    "undecodable": ({}, {"ns_depth": 5}),
    "foreign_kind": ({}, {"kind": "another_kind"}),
    "core_unreadable": ({}, {}),
}


@pytest.mark.parametrize("branch", RANKING_BRANCHES)
@pytest.mark.parametrize(
    ("case", "row_kwargs", "namespace_overrides"),
    [(case, *_ABSENT_CASES[case]) for case in sorted(_ABSENT_CASES)],
    ids=sorted(_ABSENT_CASES),
)
def test_a_row_no_read_may_return_is_absent_from_every_search_branch(
    tmp_path: Path,
    batch_clock: BatchClock,
    caplog: pytest.LogCaptureFixture,
    *,
    branch: str,
    case: str,
    row_kwargs: dict[str, object],
    namespace_overrides: dict[str, object],
) -> None:
    """Expected: beside one live item, a stored row that is archived, expired, undecodable,
    of another kind or unreadable by the core -- its text sharing the query's word -- is
    absent from a get and from both searches, on each of engrava's three ranking branches
    (full-text, fallback, semantic): the get returns ``None``; a no-query search and a query search
    each return exactly the live item, complete (the query search with the score engrava's
    own recall gives it in a window of one, ``None`` when that one slot goes to the other
    row); and the two searches log exactly one warning each, at WARNING level, naming the
    undecodable row, and nothing at all for every other case -- the core-unreadable row
    included.

    Source: a row failing any of the decoder's checks (own kind, not
    archived, not expired, decodes) is treated the same by every caller,
    "absent from every read"; the README's "A row the core itself cannot
    read ... is skipped by every read ...; search and list_namespaces
    exclude it in their own query, before anything is decoded, and log
    nothing for it." A query search reaches rows through engrava's
    recall, a different read on each ranking branch, so each branch is
    exercised. Counter-states: a recall hit outside the live candidates
    appended to the ranked part (the undecodable row, which recall ranks
    on every branch, then appears); the searches decoding a
    core-unreadable row instead of excluding it (it is then named in a
    warning).
    """
    del batch_clock  # every batch below reads the fixed instant
    namespace = ("absent",)
    shown_id = _mapping.thought_id(namespace, "shown")
    hidden_id = _mapping.thought_id(namespace, "hidden")
    with store_on_ranking_branch(tmp_path, branch) as store:
        store.put(namespace, "shown", {"text": "absentterm shown"})
        namespace_obj = build_namespace_object(
            namespace=namespace,
            key="hidden",
            value={"text": "absentterm hidden"},
            created_at=FIXED_INSTANT_TEXT,
            updated_at=FIXED_INSTANT_TEXT,
            **namespace_overrides,  # type: ignore[arg-type]
        )

        async def _seed() -> None:
            await insert_raw_record(
                core_of(store),
                thought_id=hidden_id,
                namespace_obj=namespace_obj,
                content="absentterm hidden",
                essence="absentterm hidden",
                **row_kwargs,  # type: ignore[arg-type]
            )

        store._bridge.call_sync(_seed)
        core = core_of(store)

        def _corrupt_metadata_column() -> None:
            conn = core._db._conn
            conn.execute(
                "UPDATE thought SET metadata_json = 'not valid json at all' WHERE thought_id = ?",
                (hidden_id,),
            )
            conn.commit()

        if case == "core_unreadable":
            store._bridge.call_sync(lambda: core._db._execute(_corrupt_metadata_column))  # type: ignore[no-untyped-call]
        stored = store._bridge.call_sync(lambda: whole_database(core))
        assert {
            "thought_ids": sorted(str(row["thought_id"]) for row in stored["thought"]),
            "embedded": len(stored["embedding"]),
        } == {
            "thought_ids": sorted([shown_id, hidden_id]),
            "embedded": 2 if branch == "semantic" else 0,
        }
        scores = dict(recall_directly(store, "absentterm", top_k=1, prefix=namespace))

        assert store.get(namespace, "hidden") is None
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="engrava_integrations.langgraph"):
            reads = [
                search_dicts(store.search(namespace)),
                search_dicts(store.search(namespace, query="absentterm")),
            ]
        shown = search_item_dict(namespace, "shown", {"text": "absentterm shown"})
        assert reads == [[shown], [{**shown, "score": scores.get(shown_id)}]]
        warning = (
            f"Skipped 1 store record(s) with undecodable stored data (thought_ids={hidden_id})"
        )
        assert [(record.levelno, record.getMessage()) for record in caplog.records] == (
            [(logging.WARNING, warning)] * 2 if case == "undecodable" else []
        )
