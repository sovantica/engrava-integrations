"""Write semantics and returned shape, differentially checked against ``SqliteMemoryService``.

Gated on ``google-adk >= 2.11.0``, the first version that ships
``SqliteMemoryService``: embeddings are disabled on both sides, so the
comparison is keyword-only. Id-less events are checked per service
against each one's own expected fallback-id formula, since the formulas
differ on purpose: a colon-joined string for ``SqliteMemoryService``,
frozen JSON for this adapter.

The behaviours this file compares are also exercised, independent of any
oracle, by the fixed-expectation tests elsewhere in this suite
(``test_write_semantics.py``, ``test_search_contract.py``) -- those run
at every version in the declared range, floor included, where
``SqliteMemoryService`` does not yet exist.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from engrava import MindQLCommand, MindQLQuery
from google.genai import types
from packaging.version import Version

from engrava_integrations._mapping import NAMESPACE_KEY
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from collections.abc import Iterator

    from google.adk.events.event import Event
    from google.adk.memory.base_memory_service import BaseMemoryService

    from engrava_integrations.google_adk import EngravaMemoryService

pytestmark = pytest.mark.integration

_INSTALLED_GOOGLE_ADK = Version(importlib.metadata.version("google-adk"))
_HAS_SQLITE_MEMORY_SERVICE = Version("2.11.0") <= _INSTALLED_GOOGLE_ADK
#: From google-adk 2.14.0, the memories ``SqliteMemoryService`` returns carry no thought part.
_SQLITE_DROPS_THOUGHTS = Version("2.14.0") <= _INSTALLED_GOOGLE_ADK
requires_sqlite_memory_service = pytest.mark.skipif(
    not _HAS_SQLITE_MEMORY_SERVICE,
    reason="SqliteMemoryService first ships in google-adk 2.11.0",
)


def _sqlite_fallback_event_id(event: Event) -> str:
    """The exact formula ``SqliteMemoryService`` uses for an id-less event.

    Read at source (``_sqlite_memory_service.py``): a colon-joined string
    of author, timestamp and the JSON-serialised content, sha256'd and
    truncated to 32 hex digits -- deliberately not what this adapter uses.
    """
    assert event.content is not None
    content_json = event.content.model_dump_json(exclude_none=True)
    author = event.author or ""
    payload = f"{author}:{float(event.timestamp)}:{content_json}".encode()
    return hashlib.sha256(payload).hexdigest()[:32]


@pytest.fixture
def oracle_db_path() -> Iterator[Path]:
    """A fresh on-disk path for ``SqliteMemoryService``'s own database file."""
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp) / "oracle.db"


@pytest.fixture
def sqlite_memory_service(oracle_db_path: Path) -> BaseMemoryService:
    from google.adk.memory import SqliteMemoryService

    return SqliteMemoryService(str(oracle_db_path))


#: One stored event record's identity: ``(app_name, user_id, session_id, event_id)``.
_StoredKey = tuple[str, str, str | None, str]


async def _engrava_stored_event_keys(service: EngravaMemoryService) -> list[_StoredKey]:
    """Every record in the adapter's store, as ``(app_name, user_id, session_id, event_id)``.

    Reads the store's own ``thought`` table directly -- not through
    ``search_memory`` -- so a record no query word would ever reach
    (whitespace-only text, say) is still seen.
    """
    core = service._core
    assert core is not None
    result = await core.execute_mindql(
        MindQLQuery(command=MindQLCommand.SELECT, raw_sql="SELECT metadata_json FROM thought")
    )
    keys: list[_StoredKey] = []
    for row in result.rows:
        metadata = json.loads(str(row["metadata_json"]))
        namespace = metadata[NAMESPACE_KEY]
        keys.append(
            (
                namespace["app_name"],
                namespace["user_id"],
                namespace.get("session_id"),
                namespace["event_id"],
            )
        )
    return sorted(keys, key=repr)


def _oracle_stored_event_keys(db_path: Path) -> list[_StoredKey]:
    """Every row in ``SqliteMemoryService``'s own ``memory_events`` table, same key shape.

    Read straight from the oracle's database file, for the same reason
    as :func:`_engrava_stored_event_keys`.
    """
    with closing(sqlite3.connect(db_path)) as connection:
        rows = connection.execute(
            "SELECT app_name, user_id, session_id, event_id FROM memory_events"
        ).fetchall()
    return sorted(((row[0], row[1], row[2], row[3]) for row in rows), key=repr)


async def _texts_and_metadata(
    service: BaseMemoryService, *, app_name: str, user_id: str, query: str
) -> list[tuple[str, dict[str, object]]]:
    response = await service.search_memory(app_name=app_name, user_id=user_id, query=query)
    out = []
    for memory in response.memories:
        text = " ".join(part.text for part in memory.content.parts or [] if part.text)
        out.append((text, memory.custom_metadata))
    return out


@requires_sqlite_memory_service
class TestWriteSemanticsMatchTheOracle:
    async def test_explicit_event_ids_produce_the_same_event_id_and_text_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: Explicit event ids produce the same event id and text on both sides.

        Source: this file's own documented contract.
        """
        event = make_event("oraclemarkeralpha", event_id="shared-explicit-id", author="alice")
        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )

        engrava_rows = await _texts_and_metadata(
            opened_memory_service, app_name="a", user_id="u", query="oraclemarkeralpha"
        )
        sqlite_rows = await _texts_and_metadata(
            sqlite_memory_service, app_name="a", user_id="u", query="oraclemarkeralpha"
        )
        assert engrava_rows == [
            ("oraclemarkeralpha", {"session_id": "s1", "event_id": "shared-explicit-id"})
        ]
        assert sqlite_rows == engrava_rows

    async def test_id_less_events_match_each_services_own_fallback_formula(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: Id less events match each services own fallback formula.

        Source: this file's own documented contract.
        """
        from engrava_integrations.google_adk import _mapping

        event = make_event(
            "oraclemarkeridless", force_empty_id=True, author="bob", timestamp=1_750_000_000.0
        )
        expected_sqlite_id = _sqlite_fallback_event_id(event)
        expected_engrava_id = _mapping.fallback_event_id(
            author="bob",
            timestamp=1_750_000_000.0,
            role="user",
            text_parts=["oraclemarkeridless"],
        )
        assert expected_sqlite_id != expected_engrava_id  # the formulas differ on purpose

        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )

        engrava_rows = await _texts_and_metadata(
            opened_memory_service, app_name="a", user_id="u", query="oraclemarkeridless"
        )
        sqlite_rows = await _texts_and_metadata(
            sqlite_memory_service, app_name="a", user_id="u", query="oraclemarkeridless"
        )
        assert engrava_rows[0][1]["event_id"] == expected_engrava_id
        assert sqlite_rows[0][1]["event_id"] == expected_sqlite_id

    async def test_whitespace_only_and_thought_only_events_are_skipped_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
        oracle_db_path: Path,
    ) -> None:
        """Expected: Whitespace only and thought only events are skipped on both sides.

        Each side's complete stored record set, read from its own table
        rather than through a search, is exactly the one eligible control
        event written in the same call -- so the control proves the read
        sees what was stored, and a stored whitespace-only or thought-only
        record would show up as an extra row. Neither side returns the
        thought text from a search either.

        Source: the adapter's documented eligibility rule (matching ADK's own
        ``SqliteMemoryService``), compared here against that oracle directly.
        """
        events = [
            make_event("   ", event_id="ws-1"),
            make_event("oraclemarkerthought", thought=True, event_id="thought-1"),
            make_event("oraclemarkereligible", event_id="eligible-1"),
        ]
        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=events, session_id="s1"
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=events, session_id="s1"
        )
        only_the_control = [("a", "u", "s1", "eligible-1")]
        assert await _engrava_stored_event_keys(opened_memory_service) == only_the_control
        assert _oracle_stored_event_keys(oracle_db_path) == only_the_control

        engrava_rows = await _texts_and_metadata(
            opened_memory_service, app_name="a", user_id="u", query="oraclemarkerthought"
        )
        sqlite_rows = await _texts_and_metadata(
            sqlite_memory_service, app_name="a", user_id="u", query="oraclemarkerthought"
        )
        assert engrava_rows == []
        assert sqlite_rows == []

    async def test_no_session_returns_the_same_placeholder_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: No session returns the same placeholder on both sides.

        Source: this file's own documented contract.
        """
        event = make_event("oraclemarkernosession", event_id="no-session-1")
        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id=None
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id=None
        )
        engrava_rows = await _texts_and_metadata(
            opened_memory_service, app_name="a", user_id="u", query="oraclemarkernosession"
        )
        sqlite_rows = await _texts_and_metadata(
            sqlite_memory_service, app_name="a", user_id="u", query="oraclemarkernosession"
        )
        assert engrava_rows[0][1]["session_id"] == "__unknown_session_id__"
        assert sqlite_rows[0][1]["session_id"] == "__unknown_session_id__"

    async def test_a_same_id_change_of_text_updates_rather_than_duplicates_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: A same id change of text updates rather than duplicates on both sides.

        Source: this file's own documented contract.
        """
        first = make_event("oraclemarkerbefore", event_id="changeable")
        second = make_event("oraclemarkerafter", event_id="changeable")
        for service in (opened_memory_service, sqlite_memory_service):
            await service.add_events_to_memory(
                app_name="a", user_id="u", events=[first], session_id="s1"
            )
            await service.add_events_to_memory(
                app_name="a", user_id="u", events=[second], session_id="s1"
            )
            before = await service.search_memory(
                app_name="a", user_id="u", query="oraclemarkerbefore"
            )
            after = await service.search_memory(
                app_name="a", user_id="u", query="oraclemarkerafter"
            )
            assert before.memories == []
            assert len(after.memories) == 1

    async def test_a_repeated_id_less_event_is_idempotent_with_exact_counts_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: adding the same id-less event three times leaves exactly one record, each side.

        Source: the same idempotence promise
        ``test_repeated_sessions_leave_equal_counts_and_are_idempotent_on_both_sides``
        proves for explicit-id events -- an id-less event derives its own
        fallback id from its content, so repeating it must collide on
        that derived id too, not merely on an id it was never given.
        """
        event = make_event(
            "oraclemarkeridlessrepeat",
            force_empty_id=True,
            author="dana",
            timestamp=1_740_000_000.0,
        )
        for service in (opened_memory_service, sqlite_memory_service):
            for _ in range(3):
                await service.add_events_to_memory(
                    app_name="a", user_id="u", events=[event], session_id="s1"
                )
            response = await service.search_memory(
                app_name="a", user_id="u", query="oraclemarkeridlessrepeat"
            )
            assert len(response.memories) == 1

    async def test_repeated_sessions_leave_equal_counts_and_are_idempotent_on_both_sides(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: Repeated sessions leave equal counts and are idempotent on both sides.

        Source: this file's own documented contract.
        """
        events = [
            make_event(f"oraclemarkerrepeat distinctword{i}", event_id=f"repeat-{i}")
            for i in range(3)
        ]
        for service in (opened_memory_service, sqlite_memory_service):
            for _ in range(3):
                await service.add_events_to_memory(
                    app_name="a", user_id="u", events=events, session_id="s1"
                )
            response = await service.search_memory(
                app_name="a", user_id="u", query="oraclemarkerrepeat"
            )
            assert len(response.memories) == 3


@requires_sqlite_memory_service
class TestReturnedShapeMatchesForATextOnlyEvent:
    """Expected: equal author, timestamp, custom_metadata and text parts for a text-only event.

    Source: the adapter's documented returned-shape contract;
    documented differences (id, non-text parts) asserted as such.
    """

    async def test_text_only_event_shape_matches_except_the_documented_id_difference(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: a text-only event's entry matches the oracle's but for two known differences.

        Equal on both sides: author, the content's role, timestamp,
        custom_metadata and the text of each part. Different, as documented:
        the id, and the part's own flags -- the adapter returns a plain text
        part, while the oracle keeps the part as written, with the event's
        own ``thought=False``. Each side's parts are compared field by field
        with an independently built expected value.

        Source: the adapter's documented returned-shape contract; documented
        differences (id, non-text parts) asserted as such.
        """
        event = make_event(
            "oracleshapemarker", event_id="shape-1", author="carol", timestamp=1_726_000_000.0
        )
        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[event], session_id="s1"
        )
        engrava_memory = (
            await opened_memory_service.search_memory(
                app_name="a", user_id="u", query="oracleshapemarker"
            )
        ).memories[0]
        sqlite_memory = (
            await sqlite_memory_service.search_memory(
                app_name="a", user_id="u", query="oracleshapemarker"
            )
        ).memories[0]

        assert engrava_memory.author == sqlite_memory.author == "carol"
        assert engrava_memory.content.role == sqlite_memory.content.role == "user"
        assert engrava_memory.timestamp == sqlite_memory.timestamp
        assert engrava_memory.custom_metadata == sqlite_memory.custom_metadata
        # Each side's complete parts list, every non-None field dumped, not
        # only each part's text: the adapter's is one plain text part; the
        # oracle's is the same text with the event's own thought=False kept.
        assert [
            part.model_dump(exclude_none=True) for part in engrava_memory.content.parts or []
        ] == [types.Part(text="oracleshapemarker").model_dump(exclude_none=True)]
        assert [
            part.model_dump(exclude_none=True) for part in sqlite_memory.content.parts or []
        ] == [types.Part(text="oracleshapemarker", thought=False).model_dump(exclude_none=True)]
        # Documented difference: the adapter's own deterministic thought id,
        # not SqliteMemoryService's row-number id.
        assert engrava_memory.id != sqlite_memory.id

    async def test_non_text_parts_are_kept_by_the_oracle_and_dropped_by_the_adapter(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: Non text parts are kept by the oracle and dropped by the adapter.

        The adapter's returned parts are exactly the one text part; the
        oracle's are exactly the text part followed by the function call.

        Source: the adapter's documented returned-shape contract; documented
        differences (id, non-text parts) asserted as such.
        """
        mixed_event = make_event(
            "oraclemixedmarker",
            event_id="mixed-1",
            extra_parts=[types.Part(function_call=types.FunctionCall(name="lookup", args={}))],
        )
        await opened_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[mixed_event], session_id="s1"
        )
        await sqlite_memory_service.add_events_to_memory(
            app_name="a", user_id="u", events=[mixed_event], session_id="s1"
        )
        engrava_memory = (
            await opened_memory_service.search_memory(
                app_name="a", user_id="u", query="oraclemixedmarker"
            )
        ).memories[0]
        sqlite_memory = (
            await sqlite_memory_service.search_memory(
                app_name="a", user_id="u", query="oraclemixedmarker"
            )
        ).memories[0]

        # Each side's complete parts list, not only its length: the adapter
        # returns exactly the one plain text part; the oracle keeps the
        # text part and the function_call part, verbatim and in order.
        assert [
            part.model_dump(exclude_none=True) for part in engrava_memory.content.parts or []
        ] == [{"text": "oraclemixedmarker"}]
        assert [
            part.model_dump(exclude_none=True) for part in sqlite_memory.content.parts or []
        ] == [
            {"text": "oraclemixedmarker", "thought": False},
            {"function_call": {"name": "lookup", "args": {}}},
        ]


@requires_sqlite_memory_service
class TestPreloadMemoryPromptForAMixedEntry:
    """``preload_memory``'s prompt for a mixed entry, against the oracle of the installed version.

    Expected: this adapter's injected prompt never contains the thought
    text, because a thought part was never kept in the first place. The
    oracle's prompt contains it below google-adk 2.14.0 (``preload_memory``
    joins every text part of a memory, thought included) and not from
    2.14.0, where ``SqliteMemoryService`` still stores thought parts but
    leaves them out of the memories it returns.
    Source: ADK's ``preload_memory`` contract, ``SqliteMemoryService``
    from 2.14.0 (``_row_to_memory_entry`` filters ``part.thought``), and
    this adapter's documented projection rule (non-thought text only).
    """

    async def test_the_injected_prompt_never_carries_the_thought_text(
        self,
        opened_memory_service: EngravaMemoryService,
        sqlite_memory_service: BaseMemoryService,
    ) -> None:
        """Expected: the adapter's injected prompt carries the visible text and not the thought
        text; the oracle's carries the thought text below 2.14.0 only.

        Source: as the class docstring. Counter-state: an adapter that keeps the thought part, or
        an oracle expectation that no longer matches the installed google-adk.
        """
        from google.adk import Agent, Runner
        from google.adk.sessions import InMemorySessionService
        from google.adk.tools.preload_memory_tool import preload_memory_tool

        from tests.google_adk._scripted_llm import ScriptedLlm, text_response

        mixed_event = make_event(
            "mixedpreloadmarker visible",
            event_id="mixed-preload-1",
            extra_parts=[
                types.Part(text="mixedpreloadmarker secretthought", thought=True),
            ],
        )

        async def _injected_prompt(service: BaseMemoryService) -> str:
            session_service = InMemorySessionService()
            await service.add_events_to_memory(
                app_name="a", user_id="u", events=[mixed_event], session_id="s1"
            )
            llm = ScriptedLlm(responses=[text_response("ack")])
            agent = Agent(name="preloader", model=llm, tools=[preload_memory_tool])
            runner = Runner(
                app_name="a", agent=agent, session_service=session_service, memory_service=service
            )
            session = await session_service.create_session(app_name="a", user_id="u")
            async for _event in runner.run_async(
                user_id="u",
                session_id=session.id,
                new_message=types.Content(
                    role="user", parts=[types.Part(text="mixedpreloadmarker ping")]
                ),
            ):
                pass
            request = llm.captured_requests[0]
            texts = [
                part.text
                for content in request.contents
                for part in (content.parts or [])
                if part.text
            ]
            return "\n".join(texts)

        engrava_prompt = await _injected_prompt(opened_memory_service)
        sqlite_prompt = await _injected_prompt(sqlite_memory_service)

        assert ("secretthought" in sqlite_prompt) is not _SQLITE_DROPS_THOUGHTS
        assert "secretthought" not in engrava_prompt
        assert "visible" in sqlite_prompt
        assert "visible" in engrava_prompt
