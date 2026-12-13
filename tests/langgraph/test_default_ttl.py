"""A store default TTL on items: stamped at write, kept by cleanup, absent from every read.

Every item is a pinned record, so engrava's own TTL cleanup keeps its row under both strategies,
while the store's reads treat an item whose expiry is past as absent. An expired item therefore
stays absent, its row stays until a put or delete over it, and a put over it creates a fresh item.
Time is moved without waiting: a row's expiry is set into the past with the core's own
``update_thought``, and the cleanup is called with an instant of the test's choosing.
"""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, TypeVar

import pytest

from engrava_integrations.langgraph import EngravaStore, _mapping
from tests._ttl_support import (
    CONTROL_ID,
    DEFAULT_TTL,
    PAST_EXPIRY,
    STRATEGIES,
    expected_cleanup,
    expiry_offset,
    move_expiry_into_the_past,
    read_rows,
    rows_after_cleanup,
    run_cleanup,
    ttl_config_yaml,
    with_past_expiry,
    write_control_row,
)
from tests.conftest import write_config
from tests.langgraph.conftest import (
    FIXED_INSTANT,
    core_of,
    item_dict,
    search_item_dict,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine
    from pathlib import Path

    from engrava import SqliteEngravaCore

    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration

T = TypeVar("T")

_NAMESPACE = ("ttl", "journey")
_QUERY = "ttlmarker"
_FIRST_KEY, _SECOND_KEY = "first", "second"
_FIRST_VALUE = {"text": "ttlmarker alpha entry"}
_SECOND_VALUE = {"text": "ttlmarker beta entry"}
_FRESH_VALUE = {"text": "ttlmarker fresh entry"}
_FIRST_ID = _mapping.thought_id(_NAMESPACE, _FIRST_KEY)
_SECOND_ID = _mapping.thought_id(_NAMESPACE, _SECOND_KEY)

#: What every record this adapter writes reads as right after the write: pinned, active, and
#: expiring the store's default TTL after its own creation.
_STAMPED = (1, "ACTIVE", DEFAULT_TTL)


def _open_store(
    tmp_path: Path, strategy: str, *, check_every_n_operations: int = 0
) -> EngravaStore:
    """A store on a fresh database with a default TTL, ``strategy`` and the given cadence."""
    config_path = write_config(
        tmp_path,
        extra_yaml=ttl_config_yaml(strategy, check_every_n_operations=check_every_n_operations),
    )
    return EngravaStore.open(config_path)


def _on_core(
    store: EngravaStore, work: Callable[[SqliteEngravaCore], Coroutine[object, object, T]]
) -> T:
    """Run ``work`` against the store's core, on the store's own loop."""
    return store._bridge.call_sync(lambda: work(core_of(store)))


def _write_both(store: EngravaStore) -> None:
    """Put the two items the journeys start from."""
    store.put(_NAMESPACE, _FIRST_KEY, _FIRST_VALUE)
    store.put(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE)


def _reads(store: EngravaStore) -> dict[str, object]:
    """Every read the store has over the journey's namespace, as plain data.

    A ranked search is read by the keys it returns, sorted: its scores and its order are
    engrava's own.
    """
    first = store.get(_NAMESPACE, _FIRST_KEY)
    second = store.get(_NAMESPACE, _SECOND_KEY)
    return {
        "get_first": None if first is None else first.dict(),
        "get_second": None if second is None else second.dict(),
        "search": [item.dict() for item in store.search(_NAMESPACE)],
        "ranked_search": sorted(item.key for item in store.search(_NAMESPACE, query=_QUERY)),
        "list_namespaces": store.list_namespaces(prefix=("ttl",)),
    }


#: What the reads return while both items are live.
_BOTH_LIVE = {
    "get_first": item_dict(_NAMESPACE, _FIRST_KEY, _FIRST_VALUE),
    "get_second": item_dict(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE),
    "search": [
        search_item_dict(_NAMESPACE, _FIRST_KEY, _FIRST_VALUE),
        search_item_dict(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE),
    ],
    "ranked_search": [_FIRST_KEY, _SECOND_KEY],
    "list_namespaces": [_NAMESPACE],
}

#: What the reads return while both items are expired.
_BOTH_ABSENT: dict[str, object] = {
    "get_first": None,
    "get_second": None,
    "search": [],
    "ranked_search": [],
    "list_namespaces": [],
}

_LATER = FIXED_INSTANT + timedelta(hours=1)

#: What the reads return once the first item has been put again at ``_LATER`` and the second is
#: still expired or gone.
_ONLY_FIRST_FRESH = {
    "get_first": item_dict(_NAMESPACE, _FIRST_KEY, _FRESH_VALUE, created_at=_LATER.isoformat()),
    "get_second": None,
    "search": [
        search_item_dict(_NAMESPACE, _FIRST_KEY, _FRESH_VALUE, created_at=_LATER.isoformat())
    ],
    "ranked_search": [_FIRST_KEY],
    "list_namespaces": [_NAMESPACE],
}


def test_without_a_default_ttl_an_item_has_no_expiry(tmp_path: Path) -> None:
    """Expected: with no default TTL configured, each item is stored as a pinned active row with no
    expiry at all.

    Source: the README's TTL passage for the store: this adapter sets no expiry of its own; only a
    store default TTL gives an item one.
    """
    store = EngravaStore.open(write_config(tmp_path))
    try:
        _write_both(store)

        rows = read_rows(tmp_path / "engrava.db")
        assert {
            thought_id: (row["pinned"], row["lifecycle_status"], row["expires_at"])
            for thought_id, row in rows.items()
        } == {_FIRST_ID: (1, "ACTIVE", None), _SECOND_ID: (1, "ACTIVE", None)}
    finally:
        store.close()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_an_expired_item_is_absent_from_every_read_and_a_put_over_it_creates_a_fresh_one(
    tmp_path: Path, strategy: str, batch_clock: BatchClock
) -> None:
    """Expected: with a default TTL, each item is stored as a pinned active row expiring the default
    TTL after its own creation, and every read returns it; once its expiry is past and no cleanup
    has run, get, search (with and without a query) and list_namespaces return nothing; a put
    over one expired item replaces its row -- a new creation time, a fresh default expiry -- and
    that item then reads back whole, while the other stays absent with its row untouched.

    Source: the README's TTL passage for the store: it sets no expiry of its own, a store default
    TTL gives each new item one at write time, an expired item is absent from get, search and
    list_namespaces, and a later put over it creates a fresh item.
    """
    database = tmp_path / "engrava.db"
    store = _open_store(tmp_path, strategy)
    try:
        _write_both(store)

        written = read_rows(database)
        assert {
            thought_id: (row["pinned"], row["lifecycle_status"], expiry_offset(row))
            for thought_id, row in written.items()
        } == {_FIRST_ID: _STAMPED, _SECOND_ID: _STAMPED}
        assert _reads(store) == _BOTH_LIVE

        _on_core(store, lambda core: move_expiry_into_the_past(core, written))

        assert read_rows(database) == with_past_expiry(written, written)
        assert _reads(store) == _BOTH_ABSENT

        batch_clock.set(_LATER)
        store.put(_NAMESPACE, _FIRST_KEY, _FRESH_VALUE)

        after_put = read_rows(database)
        assert after_put[_SECOND_ID] == {**written[_SECOND_ID], "expires_at": PAST_EXPIRY}
        assert (
            after_put[_FIRST_ID]["pinned"],
            after_put[_FIRST_ID]["lifecycle_status"],
            expiry_offset(after_put[_FIRST_ID]),
        ) == _STAMPED
        assert after_put[_FIRST_ID]["created_at"] != written[_FIRST_ID]["created_at"]
        assert _reads(store) == _ONLY_FIRST_FRESH
    finally:
        store.close()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_cleanup_keeps_every_item_row_until_a_put_or_delete_over_it(
    tmp_path: Path, strategy: str, batch_clock: BatchClock
) -> None:
    """Expected: with a default TTL, once every item's expiry is past, engrava's cleanup -- under
    either strategy -- reports exactly one record processed (an unpinned row written through the
    core, which it archives or deletes by strategy) and the items' rows kept; every item row is
    still stored, unchanged, and every read still returns nothing; a put over one item then
    replaces its row -- a new creation time, a fresh default expiry -- and reads back whole, and a
    delete over the other removes its row.

    Source: the README's TTL passage for the store: engrava's TTL cleanup keeps every record this
    adapter writes, under both strategies, because all of them are pinned, so an expired item's
    row stays in the database, and the item stays absent, until a put or delete over it.
    """
    database = tmp_path / "engrava.db"
    store = _open_store(tmp_path, strategy)
    try:
        _write_both(store)
        written = read_rows(database)
        assert {
            thought_id: (row["pinned"], row["lifecycle_status"], expiry_offset(row))
            for thought_id, row in written.items()
        } == {_FIRST_ID: _STAMPED, _SECOND_ID: _STAMPED}

        _on_core(store, lambda core: move_expiry_into_the_past(core, written))
        _on_core(store, write_control_row)
        _on_core(store, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
        before_cleanup = read_rows(database)
        assert before_cleanup == {
            **with_past_expiry(written, written),
            CONTROL_ID: {
                **before_cleanup[CONTROL_ID],
                "pinned": 0,
                "lifecycle_status": "ACTIVE",
                "expires_at": PAST_EXPIRY,
            },
        }

        result = _on_core(store, run_cleanup)

        assert result == expected_cleanup(strategy, pinned_kept_count=2)
        after_cleanup = rows_after_cleanup(strategy, before_cleanup)
        assert read_rows(database) == after_cleanup
        assert _reads(store) == _BOTH_ABSENT

        batch_clock.set(_LATER)
        store.put(_NAMESPACE, _FIRST_KEY, _FRESH_VALUE)
        store.delete(_NAMESPACE, _SECOND_KEY)

        after_writes = read_rows(database)
        assert {
            thought_id: row for thought_id, row in after_writes.items() if thought_id != _FIRST_ID
        } == {
            thought_id: row
            for thought_id, row in after_cleanup.items()
            if thought_id not in (_FIRST_ID, _SECOND_ID)
        }
        assert (
            after_writes[_FIRST_ID]["pinned"],
            after_writes[_FIRST_ID]["lifecycle_status"],
            expiry_offset(after_writes[_FIRST_ID]),
        ) == _STAMPED
        assert after_writes[_FIRST_ID]["created_at"] != written[_FIRST_ID]["created_at"]
        assert _reads(store) == _ONLY_FIRST_FRESH
    finally:
        store.close()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_write_cadence_cleans_up_an_unpinned_row_and_keeps_the_item_row(
    tmp_path: Path, strategy: str, batch_clock: BatchClock
) -> None:
    """Expected: with a default TTL and the cleanup cadence set to every operation, a put through
    the store runs engrava's cleanup: an expired unpinned row written through the core is archived
    or deleted by strategy, while the store's own expired item row is kept, unchanged, and the
    item stays absent from every read, which return only the item put after it.

    Source: the README's TTL passage for the store: engrava runs its TTL cleanup automatically
    every ``ttl.check_every_n_operations`` operations when the host sets it, and the cleanup keeps
    every record this adapter writes, because all of them are pinned.
    """
    del batch_clock  # every batch reads the fixed instant
    database = tmp_path / "engrava.db"
    store = _open_store(tmp_path, strategy, check_every_n_operations=1)
    try:
        store.put(_NAMESPACE, _FIRST_KEY, _FIRST_VALUE)
        record = read_rows(database)
        _on_core(store, write_control_row)
        _on_core(store, lambda core: move_expiry_into_the_past(core, record))
        _on_core(store, lambda core: move_expiry_into_the_past(core, [CONTROL_ID]))
        # Each update excludes only its own row from the cleanup it triggers, so the control
        # row, updated last, has not been cleaned up yet.
        before_write = read_rows(database)
        assert before_write == {
            **with_past_expiry(record, record),
            CONTROL_ID: {
                **before_write[CONTROL_ID],
                "pinned": 0,
                "lifecycle_status": "ACTIVE",
                "expires_at": PAST_EXPIRY,
            },
        }

        store.put(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE)

        after_write = read_rows(database)
        assert set(after_write) - set(before_write) == {_SECOND_ID}
        assert {
            thought_id: row for thought_id, row in after_write.items() if thought_id != _SECOND_ID
        } == rows_after_cleanup(strategy, before_write)
        assert (
            after_write[_SECOND_ID]["pinned"],
            after_write[_SECOND_ID]["lifecycle_status"],
            expiry_offset(after_write[_SECOND_ID]),
        ) == _STAMPED
        assert _reads(store) == {
            "get_first": None,
            "get_second": item_dict(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE),
            "search": [search_item_dict(_NAMESPACE, _SECOND_KEY, _SECOND_VALUE)],
            "ranked_search": [_SECOND_KEY],
            "list_namespaces": [_NAMESPACE],
        }
    finally:
        store.close()
