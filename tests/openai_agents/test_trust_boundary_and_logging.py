"""The trust boundary (a matching direct write reads back as an ordinary item) and logging hygiene.

Writing the adapter's own namespace metadata under a record's own
``thought_id`` is a copy of the access pattern, not an authentication
check -- documented in the adapter's README. The second half of this module
pins the companion promise: nothing this adapter logs ever repeats session
content.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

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

from engrava_integrations._mapping import SOURCE_LABEL, session_item_metadata
from engrava_integrations.openai_agents import (
    EngravaSessionStore,
    InvalidSessionIdError,
    LifecycleOnEventLoopError,
    SessionReentryError,
    SessionStoreClosedError,
    SessionStoreDiedError,
)
from tests.conftest import write_config
from tests.openai_agents import _reentry_producer

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.openai_agents import EngravaSession


pytestmark = pytest.mark.integration

_LOGGER_NAMESPACE = "engrava_integrations"


def _direct_record(*, session_id: str, order: int, content: str, essence: str) -> ThoughtRecord:
    """Build a record exactly as if written straight through the core, bypassing the adapter.

    ``thought_id`` is generated here and repeated in the metadata -- a
    deliberate match, which is what the test is about -- not something
    ``session_item_metadata`` ever does on the adapter's own write path for
    anyone but itself.
    """
    thought_id = str(uuid4())
    return ThoughtRecord(
        thought_id=thought_id,
        thought_type=ThoughtType.NOTE,
        essence=essence,
        content=content,
        priority=Priority.P3,
        lifecycle_status=LifecycleStatus.ACTIVE,
        source=SOURCE_LABEL,
        pinned=True,
        metadata=cast(
            "dict[str, Any]",
            session_item_metadata(session_id=session_id, thought_id=thought_id, order=order),
        ),
    )


async def test_a_matching_direct_write_reads_back_as_an_ordinary_item(
    opened_store: EngravaSessionStore,
) -> None:
    """A matching direct write reads back as an ordinary item, at its own stamped position.

    Expected: the directly-written row reads back as an ordinary item,
    at its own stamped position.
    Source: the README: namespace metadata is not authentication.
    """
    session_id = "trust-boundary-direct-write"
    session = opened_store.session(session_id)
    await session.add_items([{"role": "user", "content": "before"}])

    core = opened_store._core
    assert core is not None

    # Placed between the two adapter-written items by its own order key --
    # read straight from the "before" item's own stamped order, so this
    # does not depend on guessing the adapter's clock.
    before_items = await session.get_items()
    assert before_items == [{"role": "user", "content": "before"}]

    order_query = MindQLQuery(
        command=MindQLCommand.SELECT,
        raw_sql=(
            "SELECT json_extract(metadata_json, '$.engrava_integrations.order') "
            "AS order_value FROM thought"
        ),
    )
    query_rows = await opened_store._bridge.call(lambda: core.execute_mindql(order_query))
    before_order = max(int(str(row["order_value"])) for row in query_rows.rows)

    direct = _direct_record(
        session_id=session_id,
        order=before_order + 1,
        content=json.dumps({"role": "user", "content": "direct"}),
        essence="direct write",
    )
    await core.bulk_store([direct], deduplicate=False)

    await session.add_items([{"role": "user", "content": "after"}])

    items = await session.get_items()
    assert items == [
        {"role": "user", "content": "before"},
        {"role": "user", "content": "direct"},
        {"role": "user", "content": "after"},
    ]


async def test_a_matching_direct_write_with_undecodable_content_is_skipped(
    opened_store: EngravaSessionStore,
) -> None:
    """A direct write with matching metadata but plain-text content is skipped as undecodable.

    Expected: the row is skipped as undecodable, not returned or
    raised.
    Source: the adapter's documented undecodable-row contract.
    """
    session_id = "trust-boundary-undecodable-direct-write"
    session = opened_store.session(session_id)
    await session.add_items([{"role": "user", "content": "only item"}])

    core = opened_store._core
    assert core is not None
    direct = _direct_record(
        session_id=session_id,
        order=1,  # before the only real item either way; position is not the point here
        content="not valid json at all",
        essence="undecodable direct write",
    )
    await core.bulk_store([direct], deduplicate=False)

    items = await session.get_items()
    assert items == [{"role": "user", "content": "only item"}]


# --- Content is never logged ------------------------------------------------------------


class _RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.formatted: list[str] = []
        self.warnings: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.formatted.append(self.format(record))
        if record.levelno == logging.WARNING:
            self.warnings.append(self.formatted[-1])
        if record.exc_info is not None:
            self.formatted.append(logging.Formatter().formatException(record.exc_info))


async def _session_and_store_for(tmp_path: Path) -> tuple[EngravaSessionStore, EngravaSession]:
    # The reentry producer is a no-op while its own `target` is unset (see
    # _reentry_producer.py), so enabling it here does not change any of the
    # other operations this module runs through the same store.
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "derive:\n"
            "  enabled: true\n"
            "  on_error: log\n"
            "hooks:\n"
            '  class: "tests.openai_agents._reentry_producer.ReentryProducer"\n'
        ),
    )
    store = await asyncio.to_thread(EngravaSessionStore.open, config_path)
    return store, store.session("logging-hygiene")


async def _exercise_each_typed_error_path(
    store: EngravaSessionStore, session: EngravaSession, marker: str
) -> None:
    not_json = {"role": "user", "content": {marker}}  # a set: not JSON
    with pytest.raises(TypeError):
        await session.add_items([cast("Any", not_json)])
    with pytest.raises(InvalidSessionIdError):
        store.session("")
    with pytest.raises(LifecycleOnEventLoopError):
        # A running event loop exists here (this is itself a coroutine) --
        # close() refuses synchronously before touching anything.
        store.close()

    _reentry_producer.ReentryProducer.target = session.get_items
    try:
        await session.add_items([{"role": "user", "content": marker}])
        assert isinstance(_reentry_producer.ReentryProducer.caught, SessionReentryError)
    finally:
        _reentry_producer.ReentryProducer.target = None
        _reentry_producer.ReentryProducer.caught = None


async def _exercise_the_undecodable_row_path(
    store: EngravaSessionStore, session: EngravaSession, marker: str
) -> None:
    """Insert a malformed row as the newest in the session, then get and pop past it.

    ``order`` must beat the adapter's own ``time.time_ns()``-based keys
    (currently around 1.79e18) for this row to actually be the newest --
    otherwise ``pop_item()`` removes a newer valid item and returns before
    ever reaching this one, and its own "dropped on pop" warning never
    fires at all.
    """
    core = store._core
    assert core is not None
    direct = _direct_record(
        session_id="logging-hygiene",
        order=time.time_ns() + 10**15,
        content=f"not valid json, but it still carries {marker}",
        essence="undecodable",
    )
    await core.bulk_store([direct], deduplicate=False)
    await session.get_items()
    await session.pop_item()


async def _exercise_the_died_bridge_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A throwaway store, killed during its own open-time seed read.

    A ``KeyboardInterrupt`` raised on the bridge loop there is the same
    class-3 regression the adapter's own open-failure tests use, and --
    unlike killing an already-open store -- leaves nothing of this store's
    own core left to close.
    """
    died_dir = tmp_path / "died"
    died_dir.mkdir()

    async def _interrupting_seed(self: EngravaSessionStore, core: SqliteEngravaCore) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(EngravaSessionStore, "_seed_last_assigned", _interrupting_seed)
    try:
        with pytest.raises(SessionStoreDiedError):
            await asyncio.to_thread(EngravaSessionStore.open, write_config(died_dir))
    finally:
        monkeypatch.undo()


async def test_no_log_record_ever_contains_the_session_content_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No record's formatted message or exception text ever repeats a unique content marker.

    Expected: no log record's formatted message or exception text
    repeats the content marker, across every typed error path, the
    undecodable-row path, and an ordinary
    open/add/get/pop/clear/close; and the undecodable-row path really ran, its
    "dropped on pop" record being one logged at WARNING level.
    Source: the adapter's documented logging-hygiene promise: content
    is never logged.
    """
    marker = "logging-hygiene-marker-9c21"
    handler = _RecordingHandler()
    logger = logging.getLogger(_LOGGER_NAMESPACE)
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        store, session = await _session_and_store_for(tmp_path)
        try:
            await session.add_items([{"role": "user", "content": marker}])
            await session.get_items()
            await session.pop_item()
            await session.add_items([{"role": "user", "content": marker}])
            await session.clear_session()

            await _exercise_each_typed_error_path(store, session, marker)
            await _exercise_the_undecodable_row_path(store, session, marker)
            await _exercise_the_died_bridge_path(tmp_path, monkeypatch)
        finally:
            await asyncio.to_thread(store.close)

        with pytest.raises(SessionStoreClosedError):
            await session.add_items([{"role": "user", "content": marker}])
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    assert handler.formatted, "the handler never received a single record to check"
    for formatted in handler.formatted:
        assert marker not in formatted
    # The malformed row was genuinely the newest when pop_item() ran, so its
    # own "dropped on pop" warning -- not merely get_items()'s own "skipped"
    # one -- must actually have fired.
    assert any(
        "Dropped a session item with undecodable content on pop" in formatted
        for formatted in handler.warnings
    ), handler.formatted
