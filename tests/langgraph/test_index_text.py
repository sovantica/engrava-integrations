"""Index text: store paths, per-put paths, index=False, missing/empty fields, the 2.1.2 gate."""

from __future__ import annotations

import json
from importlib.metadata import version
from typing import TYPE_CHECKING

import pytest
from langgraph.store.base import GetOp
from packaging.version import Version

from tests.conftest import write_config
from tests.google_adk._loopback_embedding import LoopbackEmbeddingServer
from tests.langgraph.conftest import core_of, get_dicts, item_dict

if TYPE_CHECKING:
    from pathlib import Path

    from engrava_integrations.langgraph import EngravaStore
    from tests.langgraph.conftest import BatchClock

pytestmark = pytest.mark.integration

_LANGGRAPH_CHECKPOINT_VERSION = Version(version("langgraph-checkpoint"))
#: Non-ASCII text is escaped by the FIRST two patch releases of this
#: range (2.1.0, 2.1.1); from 2.1.2 onward it is kept literal, per
#: the installed package's own source.
_ESCAPES_NON_ASCII = Version("2.1.2") > _LANGGRAPH_CHECKPOINT_VERSION


async def _raw_content(store: EngravaStore, namespace: tuple[str, ...], key: str) -> str:
    from engrava import MindQLCommand, MindQLQuery

    from engrava_integrations.langgraph import _mapping

    thought_id = _mapping.thought_id(namespace, key)
    core = core_of(store)
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT content FROM thought WHERE thought_id = ?",
            select_params=(thought_id,),
        )
    )
    return str(result.rows[0]["content"])


def test_store_index_fields_default_is_whole_value(tmp_path: Path) -> None:
    """Expected: with index_fields=None at open, a put's default index is the whole value ("$").

    Source: "EngravaStore.open(..., index_fields=None) where None means
    ['$'] (the whole value)."
    """
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path)
    try:
        store.put(("ix",), "k", {"a": 1, "b": 2})
        content = store._bridge.call_sync(lambda: _raw_content(store, ("ix",), "k"))
        assert content == json.dumps({"a": 1, "b": 2}, sort_keys=True, ensure_ascii=False)
    finally:
        store.close()


def test_store_index_fields_override_at_open(tmp_path: Path) -> None:
    """Expected: an open-time index_fields list is used as the default when a put's
    own index is None.

    Source: "a list uses that list" for the store's own default paths.
    """
    config_path = write_config(tmp_path)
    from engrava_integrations.langgraph import EngravaStore

    store = EngravaStore.open(config_path, index_fields=["title"])
    try:
        store.put(("ix",), "k", {"title": "the title", "body": "ignored"})
        content = store._bridge.call_sync(lambda: _raw_content(store, ("ix",), "k"))
        assert content == "the title"
    finally:
        store.close()


def test_put_index_overrides_the_store_default(opened_store: EngravaStore) -> None:
    """Expected: a put's own index list overrides the store's default paths for that put.

    Source: "a put's index overrides them: None uses the store's paths,
    a list uses that list."
    """
    opened_store.put(("ix",), "k", {"title": "ignored", "body": "the body"}, index=["body"])
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == "the body"


def test_index_false_disables_indexing_for_this_put(
    opened_store: EngravaStore, batch_clock: BatchClock
) -> None:
    """Expected: a put with index=False stores the placeholder content (nothing indexed,
    whatever the store's defaults), and a get still returns the complete item.

    Source: "False indexes nothing."
    """
    del batch_clock  # every batch below reads the fixed instant
    opened_store.put(("ix",), "k", {"title": "would be indexed"}, index=False)
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == "langgraph store item"
    assert get_dicts(opened_store.batch([GetOp(("ix",), "k")])) == [
        item_dict(("ix",), "k", {"title": "would be indexed"})
    ]


def test_missing_field_in_index_path_is_skipped(opened_store: EngravaStore) -> None:
    """Expected: an index path naming a field the value does not have contributes no text.

    Source: "missing and empty fields."
    """
    opened_store.put(("ix",), "k", {"other": "x"}, index=["missing"])
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == "langgraph store item"


def test_multiple_index_paths_joined_with_newline(opened_store: EngravaStore) -> None:
    """Expected: index text from several paths joins with "\\n", in path order.

    Source: "the strings get_text_at_path(value, path) returns for
    each path, over the normalized value, in path order, joined with
    \\n."
    """
    opened_store.put(("ix",), "k", {"a": "first", "b": "second"}, index=["a", "b"])
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == "first\nsecond"


@pytest.mark.skipif(
    not _ESCAPES_NON_ASCII,
    reason="this installed langgraph-checkpoint (>= 2.1.2) keeps non-ASCII text literal",
)
def test_whole_value_path_escapes_non_ascii_before_2_1_2(opened_store: EngravaStore) -> None:
    """Expected: on langgraph-checkpoint < 2.1.2, the "$" path's index text -- the stored
    content -- is exactly ``{"text": "caf\\u00e9"}``: the non-ASCII character escaped.

    Source: "'$' escapes non-ASCII text before 2.1.2" (embed.py lacked
    ensure_ascii=False before that release); the expected text is
    written out by hand.
    """
    opened_store.put(("ix",), "k", {"text": "café"})
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == '{"text": "caf\\u00e9"}'


@pytest.mark.skipif(
    _ESCAPES_NON_ASCII,
    reason="this installed langgraph-checkpoint (< 2.1.2) escapes non-ASCII text",
)
def test_whole_value_path_keeps_non_ascii_literal_from_2_1_2(opened_store: EngravaStore) -> None:
    """Expected: on langgraph-checkpoint >= 2.1.2, the "$" path's index text -- the stored
    content -- is exactly ``{"text": "café"}``: the non-ASCII character literal.

    Source: same version gate, the other side; the expected text is
    written out by hand.
    """
    opened_store.put(("ix",), "k", {"text": "café"})
    content = opened_store._bridge.call_sync(lambda: _raw_content(opened_store, ("ix",), "k"))
    assert content == '{"text": "café"}'


def test_unindexed_insert_still_embeds_its_placeholder_with_auto_embed(
    tmp_path: Path,
) -> None:
    """Expected: with auto_embed, an unindexed item's placeholder content is still
    sent to the provider.

    Source: "with auto_embed, an unindexed item's placeholder is
    embedded like any record."
    """
    with LoopbackEmbeddingServer() as server:
        config_path = write_config(
            tmp_path,
            extra_yaml=(
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{server.port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: true\n"
            ),
        )
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            store.put(("ix",), "k", {"text": "never indexed"}, index=False)
            sent_texts = [text for batch in server.request_log for text in batch]
            assert "langgraph store item" in sent_texts
        finally:
            store.close()


def test_reembedding_after_a_changed_value_needs_auto_embed_disabled_case(
    tmp_path: Path,
) -> None:
    """Expected: with auto_embed off, the provider receives no request at all, after the
    first put or after the put of a changed value.

    Source: "re-embedding after a changed value needs auto_embed
    (asserted both ways)." This is the disabled side; the enabled side
    is the separate test below, so re-embedding disabled unconditionally
    fails that one while passing this one.
    """
    with LoopbackEmbeddingServer() as server:
        config_path = write_config(
            tmp_path,
            extra_yaml=(
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{server.port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: false\n"
            ),
        )
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            store.put(("ix",), "k", {"text": "original"})
            assert server.request_log == []  # never embedded: auto_embed is off
            store.put(("ix",), "k", {"text": "changed"})
            assert server.request_log == []
        finally:
            store.close()


def test_reembedding_after_a_changed_value_needs_auto_embed_enabled_case(
    tmp_path: Path,
) -> None:
    """Expected: with auto_embed ON, a changed value's text IS re-embedded -- the insert
    sends the original text, and the later update sends the changed text, as two
    distinct provider calls, not merely "some" request having been sent.

    Source: "re-embedding after a changed value needs auto_embed
    (asserted both ways)." The disabled side is the sibling test
    above.
    """
    with LoopbackEmbeddingServer() as server:
        config_path = write_config(
            tmp_path,
            extra_yaml=(
                "embeddings:\n"
                "  provider: openai-compatible\n"
                f'  base_url: "http://127.0.0.1:{server.port}"\n'
                '  api_key: "test"\n'
                "  auto_embed: true\n"
            ),
        )
        from engrava_integrations.langgraph import EngravaStore

        store = EngravaStore.open(config_path)
        try:
            store.put(("ix",), "k", {"text": "original reembed case"})
            sent_after_insert = [text for batch in server.request_log for text in batch]
            assert any("original reembed case" in text for text in sent_after_insert)

            store.put(("ix",), "k", {"text": "changed reembed case"})
            sent_after_update = [text for batch in server.request_log for text in batch]
            # The NEW text was sent too -- re-embedding genuinely
            # happened for the update, not only for the insert.
            assert any("changed reembed case" in text for text in sent_after_update)
            assert len(server.request_log) >= 2
        finally:
            store.close()
