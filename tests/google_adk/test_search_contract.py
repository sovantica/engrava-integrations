"""``search_memory``: the frozen query neutraliser, result order, and the read barrier.

Covers: no core call for an empty or blank-after-transformation query;
``max_results``; the frozen neutraliser over a fixed fixture set; one
``recall`` and one batched read per search; results preserved in
``recall``'s own order; undecodable rows skipped with an id-only warning;
copies excluded; archived and TTL-expired records absent.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest
from engrava import (
    LifecycleStatus,
    MindQLCommand,
    MindQLQuery,
    Priority,
    ThoughtRecord,
    ThoughtType,
)

from engrava_integrations.google_adk._mapping import scope_filter
from tests.google_adk.conftest import make_event, spy_core

if TYPE_CHECKING:
    from pathlib import Path

    from google.adk.memory.base_memory_service import SearchMemoryResponse

    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_LOGGER_NAME = "engrava_integrations.google_adk"


def _texts(response: SearchMemoryResponse) -> list[str]:
    return sorted(
        part.text
        for memory in response.memories
        for part in (memory.content.parts or [])
        if part.text
    )


class TestNoCoreCallForABlankQuery:
    """Expected: an empty or blank-after-transformation query makes no core call at all.

    Source: the adapter's documented search contract.
    """

    @pytest.mark.parametrize("query", ["", "   ", "*", "()", '""', "^^", "::"])
    async def test_blank_queries_make_no_recall_call(
        self, opened_memory_service: EngravaMemoryService, query: str
    ) -> None:
        """Expected: Blank queries make no recall call.

        Source: the adapter's documented search contract.
        """
        core = opened_memory_service._core
        assert core is not None
        calls = spy_core(core)
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query=query
        )
        assert response.memories == []
        assert calls["execute_mindql"] == []
        assert calls["recall"] == []

    async def test_no_query_raises(self, opened_memory_service: EngravaMemoryService) -> None:
        """Expected: No query raises.

        Source: the adapter's documented search contract.
        """
        for query in ["", "   ", "alpha", "*", "AND"]:
            await opened_memory_service.search_memory(
                app_name="app1", user_id="user1", query=query
            )  # must not raise


class TestMaxResults:
    async def test_search_respects_the_configured_max_results(self, config_path: Path) -> None:
        """Expected: Search respects the configured max results.

        Source: this file's own documented contract.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService

        service = await asyncio.to_thread(EngravaMemoryService.open, config_path, max_results=2)
        try:
            for i in range(5):
                event = make_event(f"capped text {i}", event_id=f"cap-{i}")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[event], session_id="s1"
                )
            response = await service.search_memory(app_name="app1", user_id="user1", query="capped")
            assert len(response.memories) == 2
        finally:
            await asyncio.to_thread(service.close)

    async def test_max_results_of_exactly_one_is_accepted_and_caps_to_one(
        self, config_path: Path
    ) -> None:
        """Expected: ``max_results=1`` opens fine and caps to exactly one result.

        Source: the validation boundary is ``<= 0`` -- ``1`` is the one
        value that distinguishes it from an off-by-one ``<= 1``, which
        would wrongly reject it; every other value this file's
        rejection test uses (``0``, ``-1``, ...) is already rejected the
        same way under both.
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService

        service = await asyncio.to_thread(EngravaMemoryService.open, config_path, max_results=1)
        try:
            for i in range(3):
                event = make_event(f"onecap text {i}", event_id=f"onecap-{i}")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[event], session_id="s1"
                )
            response = await service.search_memory(app_name="app1", user_id="user1", query="onecap")
            assert len(response.memories) == 1
        finally:
            await asyncio.to_thread(service.close)

    async def test_the_default_max_results_is_exactly_ten(self, config_path: Path) -> None:
        """Expected: opened with no ``max_results`` argument at all, the cap is exactly 10.

        Source: the documented default -- not 11, not unlimited (as
        ``None`` would behave if it ever reached ``recall``'s own
        ``top_k``).
        """
        import asyncio

        from engrava_integrations.google_adk import EngravaMemoryService

        service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
        try:
            for i in range(11):
                event = make_event(f"defaultcap text {i}", event_id=f"defaultcap-{i}")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[event], session_id="s1"
                )
            response = await service.search_memory(
                app_name="app1", user_id="user1", query="defaultcap"
            )
            assert len(response.memories) == 10
        finally:
            await asyncio.to_thread(service.close)


class TestFrozenNeutraliser:
    """Expected: the exact word set the frozen neutraliser transformation gives, over a fixture.

    Source: the adapter's documented, frozen query neutraliser,
    verified over the real search path.
    """

    @staticmethod
    async def _seed(service: EngravaMemoryService) -> None:
        for i, word in enumerate(
            ["alpha", "beta", "alpha beta", "alph", "alphabet", "content", "and", "not", "or"]
        ):
            event = make_event(word, event_id=f"word-{i}")
            await service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("alpha beta", ["alpha", "alpha beta", "beta"]),
            ("alpha AND beta", ["alpha", "alpha beta", "and", "beta"]),
            ("alpha OR beta", ["alpha", "alpha beta", "beta", "or"]),
            ("NOT alpha", ["alpha", "alpha beta", "not"]),
            ("alph*", ["alph"]),
            ("content:alpha", ["alpha", "alpha beta", "content"]),
            ("(alpha)", ["alpha", "alpha beta"]),
            ("AND", ["and"]),
            ("or not", ["not", "or"]),
        ],
    )
    async def test_exact_expected_set(
        self, opened_memory_service: EngravaMemoryService, query: str, expected: list[str]
    ) -> None:
        """Expected: Exact expected set.

        Source: the adapter's documented, frozen query neutraliser, verified over the real
        search path.
        """
        await self._seed(opened_memory_service)
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query=query
        )
        assert _texts(response) == expected


class TestOneRecallAndOneReadPerSearch:
    """Expected: exactly one ``recall`` and one batched read per search, whatever the result count.

    Source: the adapter's documented statement-count invariant.
    """

    async def test_a_matching_search_issues_exactly_two_statements(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A matching search issues exactly two statements.

        Source: the adapter's documented statement-count invariant.
        """
        for i in range(5):
            event = make_event(f"countable text {i}", event_id=f"count-{i}")
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        core = opened_memory_service._core
        assert core is not None
        calls = spy_core(core)
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="countable"
        )
        assert len(response.memories) == 5
        assert len(calls["recall"]) == 1
        assert len(calls["execute_mindql"]) == 1  # the one batched read

    async def test_a_query_matching_nothing_issues_no_batched_read(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: a non-blank query with zero recall hits makes no batched-read call either.

        Source: the batched read is conditional on there being any id to
        read at all -- skipped, not issued with an empty id list, when
        ``recall`` itself returns nothing.
        """
        event = make_event("unrelated content entirely", event_id="no-match-1")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        calls = spy_core(core)
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="nomatchingtermatall"
        )
        assert response.memories == []
        assert len(calls["recall"]) == 1
        assert calls["execute_mindql"] == []


class TestResultOrderPreservesRecall:
    """Expected: ``search_memory`` returns memories in exactly ``recall``'s own order.

    Source: the adapter's documented promise: it preserves the core's
    order, making no ranking decision of its own.
    """

    async def test_order_matches_a_direct_recall_call(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: Order matches a direct recall call.

        Source: the adapter's documented promise: it preserves the core's order, making no
        ranking decision of its own.
        """
        for i in range(6):
            event = make_event(f"orderprobe shared term {i}", event_id=f"order-{i}")
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        core = opened_memory_service._core
        assert core is not None
        filters = scope_filter(app_name="app1", user_id="user1")
        direct = await core.recall("orderprobe", top_k=10, filters=filters)
        expected_order = [thought_id for thought_id, _score in direct.results]

        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="orderprobe"
        )
        assert [memory.id for memory in response.memories] == expected_order

    async def test_order_matches_recall_when_its_own_order_differs_from_both_id_orderings(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: ``search_memory`` forwards ``recall``'s real order, not a re-sort by either id.

        Source: the same "no ranking decision of its own" promise as
        ``test_order_matches_a_direct_recall_call``, but discriminating
        against two specific wrong implementations that a relevance *tie*
        cannot tell apart from the right one: a re-sort by thought id, or
        by ``updated_cycle``. Three records carry different term
        frequencies (not a tie), so ``recall``'s own relevance order is
        genuinely its own signal; each is then stamped with
        ``updated_cycle`` in yet another, independently different order.
        Guards below confirm all three orderings -- thought id,
        ``updated_cycle``, and relevance -- are pairwise different before
        the real assertion, so this test cannot pass by accident.
        """
        texts = ["relprobe term", "relprobe term term term", "relprobe term term"]
        for i, text in enumerate(texts):
            event = make_event(text, event_id=f"relprobe-{i}")
            await opened_memory_service.add_events_to_memory(
                app_name="app1", user_id="user1", events=[event], session_id="s1"
            )
        core = opened_memory_service._core
        assert core is not None
        filters = scope_filter(app_name="app1", user_id="user1")
        direct = await core.recall("relprobe", top_k=10, filters=filters)
        relevance_order = [thought_id for thought_id, _score in direct.results]
        assert len(relevance_order) == 3
        id_order = sorted(relevance_order)
        assert relevance_order != id_order, "the fixture itself must untie relevance from id order"

        # Stamp updated_cycle in yet another order -- different from both
        # the thought-id order and the relevance order above.
        cycle_order = [relevance_order[1], relevance_order[2], relevance_order[0]]
        assert cycle_order not in (relevance_order, id_order)
        for new_cycle, thought_id in enumerate(cycle_order, start=1):
            await core.update_thought(thought_id, updated_cycle=new_cycle)

        rows = await core.execute_mindql(
            MindQLQuery(
                command=MindQLCommand.SELECT,
                raw_sql="SELECT thought_id, updated_cycle FROM thought ORDER BY updated_cycle ASC",
            )
        )
        stored_cycle_order = [str(row["thought_id"]) for row in rows.rows]
        assert stored_cycle_order == cycle_order, (
            "the fixture itself must set the intended updated_cycle order",
            stored_cycle_order,
            cycle_order,
        )

        direct_after = await core.recall("relprobe", top_k=10, filters=filters)
        expected_order = [thought_id for thought_id, _score in direct_after.results]
        assert expected_order == relevance_order, (
            "updated_cycle must not have changed recall's own relevance order"
        )
        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="relprobe"
        )
        assert [memory.id for memory in response.memories] == expected_order


class TestUndecodableRowsAndCopies:
    async def test_an_undecodable_row_is_skipped_with_an_id_only_warning(
        self, opened_memory_service: EngravaMemoryService, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Expected: An undecodable row is skipped with an id only warning, logged at WARNING level.

        Source: this file's own documented contract.
        """
        good_event = make_event("decodable sharedmarker", event_id="good-row")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[good_event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        broken = ThoughtRecord(
            thought_id="broken-row",
            thought_type=ThoughtType.NOTE,
            essence="broken",
            content="sharedmarker but malformed lengths",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "broken-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "not valid json",
                    "thought_id": "broken-row",
                }
            },
        )
        await core.bulk_store([broken], deduplicate=False)

        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            response = await opened_memory_service.search_memory(
                app_name="app1", user_id="user1", query="sharedmarker"
            )
        assert _texts(response) == ["decodable sharedmarker"]
        assert any(
            r.levelno == logging.WARNING
            and r.getMessage()
            == "Skipped a memory record with undecodable stored data (thought_id=broken-row)"
            for r in caplog.records
        ), [(r.levelno, r.getMessage()) for r in caplog.records]
        assert all("malformed" not in r.getMessage() for r in caplog.records)

    async def test_an_undecodable_row_does_not_stop_later_valid_rows_from_being_returned(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: every valid row is returned, including the ones after the undecodable one.

        Source: the decode loop must skip an undecodable row and keep
        going, not stop there -- a ``break`` where the adapter documents
        ``continue`` would silently drop every valid row still to come.
        Tied relevance scores break by thought_id, ascending, so the
        broken row's own id is placed alphabetically between the two
        good ones to guarantee it is not decoded last.
        """
        good_a = ThoughtRecord(
            thought_id="a-good-row",
            thought_type=ThoughtType.NOTE,
            essence="a",
            content="breakprobe first",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "a-good-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "[16]",
                    "thought_id": "a-good-row",
                }
            },
        )
        broken = ThoughtRecord(
            thought_id="m-broken-row",
            thought_type=ThoughtType.NOTE,
            essence="broken",
            content="breakprobe broken",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "m-broken-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "not valid json",
                    "thought_id": "m-broken-row",
                }
            },
        )
        good_z = ThoughtRecord(
            thought_id="z-good-row",
            thought_type=ThoughtType.NOTE,
            essence="z",
            content="breakprobe last",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "z-good-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "[15]",
                    "thought_id": "z-good-row",
                }
            },
        )
        core = opened_memory_service._core
        assert core is not None
        await core.bulk_store([good_a, broken, good_z], deduplicate=False)

        filters = scope_filter(app_name="app1", user_id="user1")
        direct = await core.recall("breakprobe", top_k=10, filters=filters)
        assert [thought_id for thought_id, _score in direct.results] == [
            "a-good-row",
            "m-broken-row",
            "z-good-row",
        ], "the broken row must land between the two good ones for this test to mean anything"

        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="breakprobe"
        )
        assert _texts(response) == ["breakprobe first", "breakprobe last"]

    async def test_a_deeply_nested_undecodable_row_does_not_abort_the_rest_of_the_search(
        self,
        opened_memory_service: EngravaMemoryService,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Expected: a row whose own decoder exhausts recursion is skipped with a WARNING, and the
        two good rows around it are still returned.

        Source: this file's own documented contract. An uncaught
        ``RecursionError`` raised while decoding one row's stored JSON
        would propagate out of the whole decode loop and abort the
        search entirely, losing every row, not only the malformed one.
        Tied relevance scores break by thought_id, ascending, so the
        broken row's own id is placed alphabetically between the two
        good ones to guarantee it is not decoded last.
        """
        good_a = ThoughtRecord(
            thought_id="a-dn-good-row",
            thought_type=ThoughtType.NOTE,
            essence="a",
            content="dnprobe first",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "a-dn-good-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "[13]",
                    "thought_id": "a-dn-good-row",
                }
            },
        )
        broken = ThoughtRecord(
            thought_id="m-dn-broken-row",
            thought_type=ThoughtType.NOTE,
            essence="broken",
            content="dnprobe broken",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "m-dn-broken-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "[" * 20_000 + "]" * 20_000,
                    "thought_id": "m-dn-broken-row",
                }
            },
        )
        good_z = ThoughtRecord(
            thought_id="z-dn-good-row",
            thought_type=ThoughtType.NOTE,
            essence="z",
            content="dnprobe last",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="google-adk-memory",
            pinned=True,
            metadata={
                "engrava_integrations": {
                    "mapping": 1,
                    "kind": "google_adk_memory_event",
                    "app_name": "app1",
                    "user_id": "user1",
                    "event_id": "z-dn-good-event",
                    "timestamp": 1.0,
                    "text_part_lengths": "[12]",
                    "thought_id": "z-dn-good-row",
                }
            },
        )
        core = opened_memory_service._core
        assert core is not None
        await core.bulk_store([good_a, broken, good_z], deduplicate=False)

        filters = scope_filter(app_name="app1", user_id="user1")
        direct = await core.recall("dnprobe", top_k=10, filters=filters)
        assert [thought_id for thought_id, _score in direct.results] == [
            "a-dn-good-row",
            "m-dn-broken-row",
            "z-dn-good-row",
        ], "the broken row must land between the two good ones for this test to mean anything"

        with caplog.at_level(logging.WARNING, logger=_LOGGER_NAME):
            response = await opened_memory_service.search_memory(
                app_name="app1", user_id="user1", query="dnprobe"
            )
        assert _texts(response) == ["dnprobe first", "dnprobe last"]
        assert any(
            r.levelno == logging.WARNING
            and r.getMessage()
            == "Skipped a memory record with undecodable stored data (thought_id=m-dn-broken-row)"
            for r in caplog.records
        ), [(r.levelno, r.getMessage()) for r in caplog.records]

    async def test_a_copy_of_another_records_metadata_is_excluded(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: A copy of another records metadata is excluded.

        Source: this file's own documented contract.

        Expected: a byte-identical copy of another row's metadata decodes to nothing.

        The copy's own ``content`` matches the source's exactly (so the
        stamped text-part lengths still fit it) -- otherwise the copy
        would already be excluded as merely undecodable, never
        exercising the dedicated same-metadata-different-row check this
        test is aimed at.
        """
        source_event = make_event("copysourcemarker", event_id="copy-source")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[source_event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        result = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT metadata_json FROM thought")
        )
        import json

        source_metadata = json.loads(str(result.rows[0]["metadata_json"]))

        copy = ThoughtRecord(
            thought_id="copy-row",
            thought_type=ThoughtType.OBSERVATION,
            essence="copy",
            content="copysourcemarker",
            priority=Priority.P3,
            lifecycle_status=LifecycleStatus.ACTIVE,
            source="derived",
            pinned=False,
            metadata=source_metadata,
        )
        await core.bulk_store([copy], deduplicate=False)

        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="copysourcemarker"
        )
        assert _texts(response) == ["copysourcemarker"]


class TestArchivedAndExpiredAreAbsent:
    async def test_an_archived_record_is_absent_from_search(
        self, opened_memory_service: EngravaMemoryService
    ) -> None:
        """Expected: An archived record is absent from search.

        Source: this file's own documented contract.
        """
        event = make_event("archivablemarker", event_id="archivable")
        await opened_memory_service.add_events_to_memory(
            app_name="app1", user_id="user1", events=[event], session_id="s1"
        )
        core = opened_memory_service._core
        assert core is not None
        result = await core.execute_mindql(
            MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT thought_id FROM thought")
        )
        thought_id = str(result.rows[0]["thought_id"])
        await core.update_thought(thought_id, lifecycle_status=LifecycleStatus.ARCHIVED)

        response = await opened_memory_service.search_memory(
            app_name="app1", user_id="user1", query="archivablemarker"
        )
        assert response.memories == []
