"""Shared pieces of the failed-rollback tests: refusing ``ROLLBACK``, reading what is durable.

Each adapter's own test module drives its own write path; what they share is how
a failing write's own rollback is made to fail, and how the state left on disk is
read back without going through the store under test.
"""

from __future__ import annotations

import contextlib
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from engrava import SqliteEngravaCore

#: What SQLite itself says when the authorizer below refuses a ``ROLLBACK``.
REFUSED_ROLLBACK_CAUSE = (sqlite3.DatabaseError, "not authorized")

#: The message every call that reaches a quarantined store raises, up to its tail.
QUARANTINED_MESSAGE = r"^connection quarantined: outer transaction rollback failed"


async def refuse_rollback(core: SqliteEngravaCore) -> None:
    """Make SQLite itself refuse every ``ROLLBACK`` on the core's own connection.

    Test-only access to the aiosqlite connection's underlying ``sqlite3.Connection``
    (its private ``_conn``, through its own worker-thread dispatcher, ``_execute``, so
    this touches the connection on the one thread allowed to): an authorizer denying the
    ``ROLLBACK`` statement, so a failing write's own rollback fails too.
    """
    connection = core._db._conn

    def _authorize(action: int, argument: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_TRANSACTION and (argument or "").upper() == "ROLLBACK":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    await core._db._execute(connection.set_authorizer, _authorize)  # type: ignore[no-untyped-call]


def durable_rows(database: Path, select: str) -> list[tuple[object, ...]]:
    """Run one ``SELECT`` on a fresh read-only connection to ``database`` and return its rows.

    The connection is the test's own, opened on the file itself, so what it reads is what
    is durable -- not what any store object still holds.
    """
    with contextlib.closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as reader:
        return [tuple(row) for row in reader.execute(select)]
