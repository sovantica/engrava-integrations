"""Semantic search: a deterministic loopback embedding provider, under auto_embed."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.conftest import write_config
from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer
from tests.langgraph.conftest import (
    all_search_pages,
    recall_directly,
    search_dicts,
    search_item_dict,
)

if TYPE_CHECKING:
    from pathlib import Path

    from tests.langgraph.conftest import BatchClock

#: The message engrava's own OpenAI-compatible provider raises once its
#: retries are spent against an address nothing listens on.
_PROVIDER_FAILURE = r"^OpenAI embeddings API request failed after \d+ attempt\(s\): ConnectError$"

pytestmark = pytest.mark.integration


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


def test_query_sharing_no_word_still_finds_the_item_through_the_vector_arm(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: for a query sharing no word with either stored item ("feline" against
    "cats" and "dogs"), engrava's own recall ranks the cat item first, and the search returns
    exactly the complete items in recall's order with recall's own scores, the cat item
    first.

    Source: "a semantic hit sharing no word, ranked identities, order
    and scores pinned against the recall result."
    """
    del batch_clock  # every batch below reads the fixed instant
    from engrava_integrations.langgraph import _mapping

    with LoopbackEmbeddingServer() as server:
        config_path = _embedding_config(tmp_path, server.port)
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            values = {"cat_item": {"text": "cats"}, "dog_item": {"text": "dogs"}}
            for key, value in values.items():
                store.put(("sem",), key, value)
            key_of = {_mapping.thought_id(("sem",), key): key for key in values}

            ranked = recall_directly(store, "feline", top_k=2, prefix=("sem",))
            assert [key_of[thought_id] for thought_id, _score in ranked][:1] == ["cat_item"]
            ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
            expected = [
                search_item_dict(
                    ("sem",), key_of[thought_id], values[key_of[thought_id]], score=score
                )
                for thought_id, score in ranked
            ] + [
                search_item_dict(("sem",), key, values[key])
                for key in sorted(values)
                if key not in ranked_keys
            ]
            assert search_dicts(store.search(("sem",), query="feline")) == expected
        finally:
            store.close()


def test_recording_provider_failure_fails_the_put_and_is_the_documented_difference(
    tmp_path: Path,
) -> None:
    """Expected: with a provider that fails, a put raises the provider's own RuntimeError
    (auto_embed is not optional insurance), and a later get returns ``None``.

    Source: "with a failing provider the put fails as the host
    configuration decides."
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            '  base_url: "http://127.0.0.1:1"\n'  # nothing listens here
            '  api_key: "test"\n'
            "  auto_embed: true\n"
        ),
    )
    from langgraph.store.base import GetOp

    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        with pytest.raises(RuntimeError, match=_PROVIDER_FAILURE):
            store.put(("fail",), "k", {"text": "anything"})
        assert store.batch([GetOp(("fail",), "k")]) == [None]
    finally:
        store.close()


def test_recording_provider_failure_fails_an_unindexed_placeholder_put_too(
    tmp_path: Path,
) -> None:
    """Expected: with a provider that fails, a put with NO indexable text -- whose own
    placeholder content still gets sent for embedding, per
    test_unindexed_insert_still_embeds_its_placeholder_with_auto_embed -- raises the
    provider's own RuntimeError too, and a later get returns ``None``.

    Source: the same "with a failing provider the put fails" clause as
    the sibling test above, for the unindexed-placeholder case, which
    the embedding-placeholder test elsewhere in this suite establishes
    also reaches the provider.
    """
    config_path = write_config(
        tmp_path,
        extra_yaml=(
            "embeddings:\n"
            "  provider: openai-compatible\n"
            '  base_url: "http://127.0.0.1:1"\n'  # nothing listens here
            '  api_key: "test"\n'
            "  auto_embed: true\n"
        ),
    )
    from langgraph.store.base import GetOp

    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        with pytest.raises(RuntimeError, match=_PROVIDER_FAILURE):
            store.put(("fail",), "k", {"text": "never indexed"}, index=False)
        assert store.batch([GetOp(("fail",), "k")]) == [None]
    finally:
        store.close()


def test_more_than_50_semantic_candidates_paginate_through_the_unranked_part(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: with 150 distinct-text indexed items written by one batch at a controlled
    instant, paging the query search 10 at a time returns, in order, exactly the complete
    ``SearchItem.dict()`` of every item once: first the at most 50 items engrava's own recall
    ranks (its order, its scores), then every other item in the documented no-query order
    (one shared ``updated_at``, so namespace then key ascending), each with score ``None`` --
    namespace, key, value (the fixture's own), both timestamps (the controlled instant) and
    score all compared.

    Source: "more than 50 semantic candidates with complete pagination
    through the unranked part" -- the store's documented ranking window
    is min(indexed candidates, 50, 935 // collapse_pool_factor). The
    query here ("distincttext", a literal substring of every item's own
    text) matches every item through BOTH the full-text and the vector
    arm, not the vector arm alone, so a construction well under the
    ceiling would let recall() rank everything and never discriminate
    the boundary this test exists to pin. 150 items, built in one batch
    per this suite's own construction convention, make the real ceiling
    (50) bite well before the corpus runs out. Counter-state: every
    result keeping its key and score but carrying a wrong namespace,
    value and timestamps.
    """
    del batch_clock  # every batch below reads the fixed instant
    from langgraph.store.base import PutOp

    from engrava_integrations.langgraph import _mapping

    with LoopbackEmbeddingServer() as server:
        config_path = _embedding_config(tmp_path, server.port)
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            namespace = ("many",)
            values = {f"k{i}": {"text": f"distincttextk{i}"} for i in range(150)}
            store.batch([PutOp(namespace, key, value) for key, value in values.items()])

            # The ranked part's own order and scores, pinned against a
            # direct recall() call -- never a freshly-recomputed
            # expectation. top_k matches the adapter's own computed window
            # (min(num_indexed=150, 50, 935 // default factor 4) = 50), not
            # num_indexed itself: a candidate pool raised to cover a larger
            # top_k would rank every item and never discriminate the
            # ceiling this test exists to pin.
            ranked = recall_directly(store, "distincttext", top_k=50, prefix=namespace)
            key_of = {_mapping.thought_id(namespace, key): key for key in values}
            ranked_keys = [key_of[thought_id] for thought_id, _score in ranked]
            # Non-vacuous: recall ranked something, within the ceiling, and
            # at least 100 of the 150 fall outside it, so the cap bites.
            assert 0 < len(ranked_keys) <= 50
            unranked_keys = sorted(key for key in values if key not in ranked_keys)
            assert len(unranked_keys) >= 100

            expected = [
                search_item_dict(
                    namespace, key_of[thought_id], values[key_of[thought_id]], score=score
                )
                for thought_id, score in ranked
            ] + [search_item_dict(namespace, key, values[key]) for key in unranked_keys]

            # Every page's complete SearchItem.dict(), in order -- a list,
            # so an item returned twice, or a field wrong on any page,
            # shows here.
            assert (
                all_search_pages(store, namespace, query="distincttext", page_size=10) == expected
            )
        finally:
            store.close()


def test_a_query_search_has_the_vector_arm_read_every_embedded_record_in_the_prefix(
    tmp_path: Path, batch_clock: BatchClock
) -> None:
    """Expected: with 30 embedded items in the searched prefix and 20 in a sibling prefix, a
    query search with limit 1 makes engrava's vector arm run exactly one statement over the
    stored vectors, and that statement, executed again exactly as SQLite traced it, yields
    the vectors of exactly the 30 items in the prefix -- every one of them, none outside it.

    Source: the documented search cost, "engrava's vector arm scores
    every embedded record in the prefix" -- whatever the page size. The
    vector arm's statement is read off SQLite's own trace of the real
    search, not reconstructed. Counter-state: the recall filter without
    its prefix labels, under which the arm reads every embedded record
    in the store.
    """
    del batch_clock  # every batch below reads the fixed instant
    import sqlite3

    from langgraph.store.base import PutOp

    from engrava_integrations.langgraph import _mapping
    from tests.langgraph.conftest import observe_core_access

    with LoopbackEmbeddingServer() as server:
        config_path = _embedding_config(tmp_path, server.port)
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            store.batch(
                [PutOp(("arm",), f"k{i}", {"text": f"cats {i}"}) for i in range(30)]
                + [PutOp(("other",), f"k{i}", {"text": f"cats {i}"}) for i in range(20)]
            )
            with observe_core_access(store) as access:
                store.search(("arm",), query="cats", limit=1)
        finally:
            store.close()

    vector_statements = [
        sql
        for sql in access.statements
        if sql.startswith("SELECT e.owner_id, e.dimension, e.vector_blob FROM embedding e")
    ]
    connection = sqlite3.connect(config_path.parent / "engrava.db")
    try:
        owner_ids = sorted(str(row[0]) for row in connection.execute(vector_statements[0]))
    finally:
        connection.close()
    assert {"vector_statements": len(vector_statements), "owner_ids": owner_ids} == {
        "vector_statements": 1,
        "owner_ids": sorted(_mapping.thought_id(("arm",), f"k{i}") for i in range(30)),
    }
