"""Semantic search: a deterministic loopback embedding fixture, under ``auto_embed``.

A query sharing no word with a stored memory still finds it, only
inside its scope; changing an event's text re-embeds it, so the old
meaning no longer matches. The existing timing fixtures elsewhere in
this suite's family return zero vectors and are unaffected -- this is a
new, separate fixture (``tests/google_adk/_loopback_embedding.py``) for
content, not timing.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import TYPE_CHECKING

import pytest
from google.adk.memory.memory_entry import MemoryEntry
from google.genai import types

from engrava_integrations.google_adk import EngravaMemoryService
from engrava_integrations.google_adk import _mapping as mapping
from tests.conftest import write_config
from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer, embed_text
from tests.google_adk.conftest import make_event

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


class TestLoopbackEmbeddingFixtureProperties:
    """Expected: finite, non-zero, input-dependent vectors, with stated positive/negative pairs.

    Source: the adapter's own test fixture contract -- the fixture's
    stated word pairs, not a general embedding-quality claim.
    """

    def test_vectors_are_finite_and_non_zero(self) -> None:
        """Expected: Vectors are finite and non zero.

        Source: the adapter's own test fixture contract -- the fixture's stated word pairs, not
        a general embedding-quality claim.
        """
        import math

        vector = embed_text("anything at all")
        assert all(math.isfinite(value) for value in vector)
        assert any(value != 0.0 for value in vector)

    def test_different_inputs_give_different_vectors(self) -> None:
        """Expected: Different inputs give different vectors.

        Source: the adapter's own test fixture contract -- the fixture's stated word pairs, not
        a general embedding-quality claim.
        """
        assert embed_text("alpha") != embed_text("beta")

    def test_a_stated_positive_pair_has_cosine_similarity_one(self) -> None:
        """Expected: A stated positive pair has cosine similarity one.

        Source: the adapter's own test fixture contract -- the fixture's stated word pairs, not
        a general embedding-quality claim.
        """
        assert _cosine(embed_text("cats"), embed_text("feline")) == pytest.approx(1.0)
        assert _cosine(embed_text("cats"), embed_text("kitten")) == pytest.approx(1.0)

    def test_a_stated_negative_pair_has_cosine_similarity_negative_one(self) -> None:
        """Expected: A stated negative pair has cosine similarity negative one.

        Source: the adapter's own test fixture contract -- the fixture's stated word pairs, not
        a general embedding-quality claim.
        """
        assert _cosine(embed_text("cats"), embed_text("dogs")) == pytest.approx(-1.0)


def _cosine(a: list[float], b: list[float]) -> float:
    import math

    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def _embedding_config(tmp_path: Path, port: int, *, auto_embed: bool = True) -> Path:
    return write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            f'  base_url: "http://127.0.0.1:{port}"\n'
            '  api_key: "test"\n'
            f"  auto_embed: {'true' if auto_embed else 'false'}\n"
        ),
    )


def _expected_cats_entry(*, user_id: str, event_id: str) -> MemoryEntry:
    """The entry a ``make_event("cats", event_id=...)`` written in ``app1``/``s1`` decodes to.

    Built independently of the decoder: ``make_event``'s own author, role
    and timestamp (formatted as naive local time, the adapter's documented
    formatting), the event's own session and id as custom metadata, and its
    documented identity.
    """
    return MemoryEntry(
        id=mapping.event_thought_id(
            app_name="app1", user_id=user_id, session_id="s1", event_id=event_id
        ),
        content=types.Content(role="user", parts=[types.Part(text="cats")]),
        author="user",
        timestamp=dt.datetime.fromtimestamp(1_700_000_000.0).isoformat(),  # noqa: DTZ006
        custom_metadata={"session_id": "s1", "event_id": event_id},
    )


class TestSemanticSearchFindsAMemoryWithNoSharedWord:
    async def test_a_query_sharing_no_word_with_a_stored_memory_still_finds_it_in_scope(
        self, tmp_path: Path
    ) -> None:
        """Expected: A query sharing no word with a stored memory still finds it in scope.

        Both users store the same text, so each user's result is pinned by
        identity, not by text or count: each search returns one entry equal
        to that user's own expected record -- its own id, content, author,
        timestamp and custom metadata -- not the other user's twin.

        Source: this file's own documented contract.
        """
        with LoopbackEmbeddingServer() as server:
            config_path = _embedding_config(tmp_path, server.port)
            service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
            try:
                user_a_event = make_event("cats", event_id="semantic-a")
                user_b_event = make_event("cats", event_id="semantic-b")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user-a", events=[user_a_event], session_id="s1"
                )
                await service.add_events_to_memory(
                    app_name="app1", user_id="user-b", events=[user_b_event], session_id="s1"
                )

                response = await service.search_memory(
                    app_name="app1", user_id="user-a", query="feline"
                )
                assert [memory.model_dump() for memory in response.memories] == [
                    _expected_cats_entry(user_id="user-a", event_id="semantic-a").model_dump()
                ]

                other_user_response = await service.search_memory(
                    app_name="app1", user_id="user-b", query="feline"
                )
                assert [memory.model_dump() for memory in other_user_response.memories] == [
                    _expected_cats_entry(user_id="user-b", event_id="semantic-b").model_dump()
                ]
            finally:
                await asyncio.to_thread(service.close)


class TestChangingTextReEmbeds:
    async def test_changing_an_events_text_re_embeds_it(self, tmp_path: Path) -> None:
        """Expected: Changing an events text re embeds it.

        Source: this file's own documented contract.
        """
        with LoopbackEmbeddingServer() as server:
            config_path = _embedding_config(tmp_path, server.port)
            service = await asyncio.to_thread(EngravaMemoryService.open, config_path)
            try:
                about_cats = make_event("cats", event_id="re-embed-1")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[about_cats], session_id="s1"
                )
                found_before = await service.search_memory(
                    app_name="app1", user_id="user1", query="feline"
                )
                assert len(found_before.memories) == 1

                about_dogs = make_event("dogs", event_id="re-embed-1")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[about_dogs], session_id="s1"
                )

                found_after_feline = await service.search_memory(
                    app_name="app1", user_id="user1", query="feline"
                )
                assert found_after_feline.memories == []

                found_after_canine = await service.search_memory(
                    app_name="app1", user_id="user1", query="canine"
                )
                assert len(found_after_canine.memories) == 1
                assert [p.text for p in found_after_canine.memories[0].content.parts or []] == [
                    "dogs"
                ]
            finally:
                await asyncio.to_thread(service.close)


class TestAutoEmbedOffKeepsAStaleVector:
    """Expected: with ``auto_embed`` off, a changed memory still matches by its OLD meaning.

    Source: the corrected disclosure contract -- ``update_thought``
    neither deletes nor refreshes an existing vector when ``auto_embed``
    is off, regardless of whether the text itself changed. The record is
    first written with ``auto_embed`` on (so it gets a real vector at
    all), then changed with ``auto_embed`` off, re-opening the same
    on-disk store -- proving the vector that matches afterward really is
    the stale, pre-change one, not a fresh one from this change.
    """

    async def test_a_changed_memory_still_matches_by_its_old_meaning_with_auto_embed_off(
        self, tmp_path: Path
    ) -> None:
        """Expected: A changed memory still matches by its old meaning with auto embed off.

        Source: the class's own documented contract.
        """
        with LoopbackEmbeddingServer() as server:
            embed_on_config = _embedding_config(tmp_path, server.port, auto_embed=True)
            service = await asyncio.to_thread(EngravaMemoryService.open, embed_on_config)
            try:
                about_cats = make_event("cats", event_id="stale-vector-1")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[about_cats], session_id="s1"
                )
                found_before = await service.search_memory(
                    app_name="app1", user_id="user1", query="feline"
                )
                assert len(found_before.memories) == 1
            finally:
                await asyncio.to_thread(service.close)

            embed_off_config = _embedding_config(tmp_path, server.port, auto_embed=False)
            service = await asyncio.to_thread(EngravaMemoryService.open, embed_off_config)
            try:
                about_dogs = make_event("dogs", event_id="stale-vector-1")
                await service.add_events_to_memory(
                    app_name="app1", user_id="user1", events=[about_dogs], session_id="s1"
                )

                # The text changed, but with auto_embed off update_thought
                # never re-embeds: a query for the OLD meaning still
                # matches, through the stale vector alone -- the new text
                # shares no word with "feline".
                found_by_old_meaning = await service.search_memory(
                    app_name="app1", user_id="user1", query="feline"
                )
                assert len(found_by_old_meaning.memories) == 1
                assert [p.text for p in found_by_old_meaning.memories[0].content.parts or []] == [
                    "dogs"
                ]

                # The NEW meaning never matches: nothing ever embedded it.
                found_by_new_meaning = await service.search_memory(
                    app_name="app1", user_id="user1", query="canine"
                )
                assert found_by_new_meaning.memories == []
            finally:
                await asyncio.to_thread(service.close)
