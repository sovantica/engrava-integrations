"""Shared pieces of the store default TTL tests: config, raw rows, expiry moves and cleanup.

Every adapter writes pinned records, so a store default TTL stamps them with an
expiry that engrava's own cleanup then leaves alone. The adapter tests observe
that through the adapter's own public calls and through the stored rows; what they
share is how the store is configured, how a row is read raw, how time is moved
without waiting, and what the cleanup returns.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from typing import TYPE_CHECKING, Final

from engrava import CleanupResult, LifecycleStatus, Priority, ThoughtRecord, ThoughtType

from tests._rollback_support import durable_rows

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from engrava import SqliteEngravaCore

#: Both strategies engrava's TTL cleanup has.
STRATEGIES: Final = ("archive", "delete")

#: The store's default TTL, in seconds -- a value no adapter could mistake for one of its own.
DEFAULT_TTL_SECONDS: Final = 7200
DEFAULT_TTL: Final = dt.timedelta(seconds=DEFAULT_TTL_SECONDS)

#: The one stand-in for elapsed time: a row's expiry, moved here, is long past.
PAST_EXPIRY: Final = "2000-01-01T00:00:00+00:00"

#: An expiry far in the future: a row moved here is live again, as engrava's own tools can leave it.
FUTURE_EXPIRY: Final = "2999-01-01T00:00:00+00:00"

#: The instant a cleanup runs at, written with a non-UTC offset on purpose; the cleanup
#: reports the same instant in UTC, which :data:`CLEANUP_INSTANT_UTC` spells out.
CLEANUP_INSTANT: Final = "2001-01-01T02:00:00+02:00"
CLEANUP_INSTANT_UTC: Final = "2001-01-01T00:00:00+00:00"

#: The id of the one row written straight through the core, which is not an adapter record.
CONTROL_ID: Final = "control-row-not-pinned"

#: Whether the installed engrava reports how many expired rows its cleanup applied and how many a
#: trigger vetoed: engrava 0.8.0 adds both counts to the cleanup result, 0.7.2 has neither.
_REPORTS_APPLIED_AND_VETOED: Final = {"applied_count", "vetoed_count"} <= {
    field.name for field in dataclasses.fields(CleanupResult)
}

#: The columns a test reads of a stored row.
_ROW_COLUMNS: Final = ("thought_id", "pinned", "lifecycle_status", "created_at", "expires_at")
_SELECT_ROWS: Final = (
    "SELECT thought_id, pinned, lifecycle_status, created_at, expires_at FROM thought"
)

#: One stored row, as read raw.
Row = dict[str, object]


def ttl_config_yaml(strategy: str, *, check_every_n_operations: int = 0) -> str:
    """The ``ttl`` section of a store config: the default TTL, ``strategy`` and the cleanup cadence.

    ``check_every_n_operations`` is stated even at its default of 0, so a test names what it
    relies on: with 0, engrava's cleanup runs only when something calls it.
    """
    return (
        "ttl:\n"
        f"  default_ttl_seconds: {DEFAULT_TTL_SECONDS}\n"
        f"  strategy: {strategy}\n"
        f"  check_every_n_operations: {check_every_n_operations}\n"
    )


def read_rows(database: Path) -> dict[str, Row]:
    """Every stored row, by thought id, read on a connection of its own."""
    rows = durable_rows(database, _SELECT_ROWS)
    return {str(values[0]): dict(zip(_ROW_COLUMNS, values, strict=True)) for values in rows}


def expiry_offset(row: Row) -> dt.timedelta:
    """How long after its own ``created_at`` the row expires."""
    expires_at = row["expires_at"]
    created_at = row["created_at"]
    assert isinstance(expires_at, str)
    assert isinstance(created_at, str)
    return dt.datetime.fromisoformat(expires_at) - dt.datetime.fromisoformat(created_at)


def with_past_expiry(rows: dict[str, Row], thought_ids: Iterable[str]) -> dict[str, Row]:
    """``rows`` as they read once ``thought_ids`` have their expiry moved to :data:`PAST_EXPIRY`."""
    moved = set(thought_ids)
    return {
        thought_id: {**row, "expires_at": PAST_EXPIRY} if thought_id in moved else row
        for thought_id, row in rows.items()
    }


async def move_expiry_into_the_past(core: SqliteEngravaCore, thought_ids: Iterable[str]) -> None:
    """Move each row's expiry to :data:`PAST_EXPIRY` with the core's own ``update_thought``.

    No sleep and no clock patching: the row simply reads as expired from here on.
    """
    for thought_id in thought_ids:
        await core.update_thought(thought_id, expires_at=PAST_EXPIRY)


async def restore_expiry(core: SqliteEngravaCore, thought_id: str) -> None:
    """Give the row an expiry far in the future, with the core's own ``update_thought``."""
    await core.update_thought(thought_id, expires_at=FUTURE_EXPIRY)


async def write_control_row(core: SqliteEngravaCore) -> None:
    """Write one row through the core directly: not pinned, and not an adapter record.

    The store's default TTL stamps it like any other new row. Whether an engrava cleanup ran
    shows on this row alone, because every adapter record is pinned.
    """
    await core.create_thought(
        ThoughtRecord(
            thought_id=CONTROL_ID,
            thought_type=ThoughtType.NOTE,
            essence="control row",
            content="a control row that no adapter wrote",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="control",
            pinned=False,
        )
    )


async def run_cleanup(core: SqliteEngravaCore) -> dict[str, object]:
    """Run engrava's TTL cleanup at :data:`CLEANUP_INSTANT`; its whole result, as a dict."""
    return dataclasses.asdict(await core.cleanup_expired(now=CLEANUP_INSTANT))


def expected_cleanup(strategy: str, *, pinned_kept_count: int) -> dict[str, object]:
    """What the cleanup returns when only the control row was due and some pinned rows were kept.

    On an engrava that reports them, the control row is also the one row applied, and no row is
    vetoed.
    """
    expected: dict[str, object] = {
        "expired_count": 1,
        "strategy_applied": strategy,
        "timestamp": CLEANUP_INSTANT_UTC,
        "pinned_kept_count": pinned_kept_count,
    }
    if _REPORTS_APPLIED_AND_VETOED:
        expected |= {"applied_count": 1, "vetoed_count": 0}
    return expected


def control_row_after_cleanup(strategy: str, before: Row) -> Row | None:
    """The control row as ``strategy`` leaves it: archived, with no expiry left, or removed."""
    if strategy == "delete":
        return None
    return {**before, "lifecycle_status": "ARCHIVED", "expires_at": None}


def rows_after_cleanup(strategy: str, before: dict[str, Row]) -> dict[str, Row]:
    """``before`` once the cleanup has run: adapter rows kept, the control row archived or removed.

    ``before`` holds the control row under :data:`CONTROL_ID`.
    """
    after = {thought_id: row for thought_id, row in before.items() if thought_id != CONTROL_ID}
    control = control_row_after_cleanup(strategy, before[CONTROL_ID])
    if control is not None:
        after[CONTROL_ID] = control
    return after
