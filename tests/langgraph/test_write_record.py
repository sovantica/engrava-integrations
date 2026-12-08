"""The live writer's complete record: the persisted row equals an independent expectation."""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Mapping
from importlib.metadata import version
from typing import TYPE_CHECKING

import pytest
from engrava import LifecycleStatus, MindQLCommand, MindQLQuery
from packaging.version import Version

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.langgraph import _batch, _mapping
from tests.langgraph.conftest import core_of

if TYPE_CHECKING:
    from engrava import SqliteEngravaCore

    from engrava_integrations.langgraph import EngravaStore

pytestmark = pytest.mark.integration

_WHITESPACE_RE = re.compile(r"\s+")
#: Non-ASCII text under the "$" index path is escaped by the first two
#: patch releases of this range (2.1.0, 2.1.1); from 2.1.2 onward it is
#: kept literal, per the installed package's own source (see
#: test_index_text.py's own version-gated tests for the dedicated check).
_ESCAPES_NON_ASCII = Version("2.1.2") > Version(version("langgraph-checkpoint"))

#: The batch clock frozen for every _check_row call below, and its exact
#: expected literal ISO text -- written out by hand, not produced by
#: calling format_timestamp, so the comparison cannot pass merely
#: because both sides share the same formatting bug.
_FROZEN_NOW = dt.datetime(2024, 3, 17, 9, 30, 45, 123456, tzinfo=dt.UTC)
_FROZEN_NOW_TEXT = "2024-03-17T09:30:45.123456+00:00"


def _independent_essence(content: str) -> str:
    """Whitespace-collapse, strip, 200-cut, empty-text fallback -- written out, not imported."""
    text = _WHITESPACE_RE.sub(" ", content).strip()[:200]
    return text or "langgraph store item"


def _independent_normalize(value: object) -> object:
    """Mapping -> dict, tuple -> list, everything else unchanged -- written out here, not
    imported from the production normalizer, so this stays a real, separate expectation."""
    if isinstance(value, Mapping):
        return {k: _independent_normalize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_independent_normalize(v) for v in value]
    return value


async def _raw_row(core: SqliteEngravaCore, thought_id: str) -> dict[str, object]:
    result = await core.execute_mindql(
        MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql="SELECT * FROM thought WHERE thought_id = ?",
            select_params=(thought_id,),
        )
    )
    assert result.rows
    return dict(result.rows[0])


def _written_and_expected_row(
    opened_store: EngravaStore,
    monkeypatch: pytest.MonkeyPatch,
    *,
    namespace: tuple[str, ...],
    key: str,
    value: Mapping[str, object],
    expected_content: str,
    index: object = None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Put one value at a controlled instant; return ``(the persisted row, the expected row)``.

    Both as the same dict of the fixed columns, content, essence and the
    WHOLE metadata object -- the expected one built independently here
    (written-out normalizer, essence rule and encoder parameters; the
    timestamps as literal text), never read back from the row itself.
    """
    # The batch clock controlled, not read back from the row this test
    # exists to check: created_at/updated_at are compared against the
    # literal text above.
    monkeypatch.setattr(_batch, "_now", lambda: _FROZEN_NOW)
    opened_store.put(namespace, key, value, index=index)  # type: ignore[arg-type]
    monkeypatch.undo()
    thought_id = _mapping.thought_id(namespace, key)
    core = core_of(opened_store)
    row = opened_store._bridge.call_sync(lambda: _raw_row(core, thought_id))

    columns = ("lifecycle_status", "thought_type", "priority", "source", "pinned", "visibility")
    actual = {column: row[column] for column in columns}
    actual |= {
        "expires_at": row["expires_at"],
        "content": row["content"],
        "essence": row["essence"],
        "metadata": json.loads(str(row["metadata_json"])),
    }
    expected_value = _independent_normalize(value)
    expected_namespace_obj = {
        "mapping_version": 1,
        "kind": "langgraph_store_item",
        "thought_id": thought_id,
        "namespace_json": json.dumps(list(namespace), ensure_ascii=False, separators=(",", ":")),
        "ns": {f"l{i}": label for i, label in enumerate(namespace)},
        "ns_depth": len(namespace),
        "key": key,
        "value_json": json.dumps(expected_value, ensure_ascii=False, separators=(",", ":")),
        "indexed": expected_content != "langgraph store item",
        "created_at": _FROZEN_NOW_TEXT,
        "updated_at": _FROZEN_NOW_TEXT,
    }
    expected = {
        "lifecycle_status": LifecycleStatus.ACTIVE.value,
        "thought_type": "NOTE",
        "priority": "P3",
        "source": "langgraph-store",
        "pinned": 1,
        # The adapter never passes visibility= or expires_at= when
        # building the record: ThoughtRecord's own default visibility and
        # no adapter-owned expiry.
        "visibility": "selective",
        "expires_at": None,
        "content": expected_content,
        "essence": _independent_essence(expected_content),
        # The WHOLE metadata object, not merely its own namespace key's
        # inner value: a root-level key the namespace object does not name
        # would pass a comparison scoped to metadata[NAMESPACE_KEY] alone.
        "metadata": {NAMESPACE_KEY: expected_namespace_obj},
    }
    return actual, expected


def test_simple_value_record_matches_independent_expectation(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a simple put's persisted row -- fixed columns, content, essence, the whole
    metadata object -- equals an independently built expected row exactly.

    Source: "for a range of puts, the persisted row... equals an
    independently built expected row."
    """
    value = {"text": "hello world"}
    expected_content = json.dumps(value, sort_keys=True, ensure_ascii=False)
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="simple",
        value=value,
        expected_content=expected_content,
    )
    assert actual == expected


def test_whitespace_collapse_before_the_200_character_cut(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: for a value whose text starts with 500 spaces, the persisted row equals the
    expected row whose essence collapses whitespace over the WHOLE text before cutting to
    200 characters (so the real text survives in it).

    Source: "including whitespace collapse before the 200-character
    cut" -- collapsing first, not after, is required so a long run of
    raw whitespace does not consume the whole truncation budget.
    """
    long_run = " " * 500 + "real text that must survive"
    value = {"text": long_run}
    expected_content = json.dumps(value, sort_keys=True, ensure_ascii=False)
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="whitespace",
        value=value,
        expected_content=expected_content,
    )
    assert actual == expected
    # The essence must have actually kept the real text, proving collapse
    # ran before truncation (truncating 500 raw spaces first would leave
    # nothing of the real text in a 200-character cut).
    expected_essence = _independent_essence(expected_content)
    assert "real text" in expected_essence


def test_empty_text_fallback_when_indexing_is_disabled(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a put with index=False (indexes nothing) persists the expected row with the
    fallback content and essence and ``indexed`` false.

    Source: "the empty-text fallback": "When the put indexes nothing...
    the item is stored with indexed False and content = 'langgraph
    store item'."
    """
    value = {"text": "this text is never indexed"}
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="empty",
        value=value,
        expected_content="langgraph store item",
        index=False,
    )
    assert actual == expected


def test_empty_text_fallback_when_every_indexed_field_is_an_empty_string(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a put indexing only a field whose own text is empty persists the expected row
    with the fallback content and essence.

    Source: same rule, the "every returned string is empty" branch
    (rather than "indexes nothing").
    """
    value = {"text": ""}
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="emptyfield",
        value=value,
        expected_content="langgraph store item",
        index=["text"],
    )
    assert actual == expected


def test_empty_text_fallback_when_multiple_indexed_fields_are_all_empty_strings(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: with MULTIPLE indexed fields that are all empty strings, the persisted row is
    the expected one with the fallback content -- joining several empty per-path texts with
    "\\n" must not itself become non-empty "\\n" content.

    Source: same "every returned string is empty" rule -- a single
    empty field cannot tell "or" from "and" apart here, since
    "\\n".join([""]) == "" either way; two empty fields can, since
    "\\n".join(["", ""]) == "\\n" under the wrong operator.
    """
    value = {"a": "", "b": ""}
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="emptyfields",
        value=value,
        expected_content="langgraph store item",
        index=["a", "b"],
    )
    assert actual == expected


def test_unicode_value_record_matches_independent_expectation(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: a unicode-heavy value's persisted row equals the independent expected row
    exactly.

    Source: "unicode."
    """
    value = {"text": "héllo wörld 日本語 émojis 🎉"}
    expected_content = json.dumps(value, sort_keys=True, ensure_ascii=_ESCAPES_NON_ASCII)
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="unicode",
        value=value,
        expected_content=expected_content,
    )
    assert actual == expected


def test_long_index_text_is_truncated_to_200_characters_in_essence(
    opened_store: EngravaStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Expected: for long index text, the persisted row equals the expected row: the text
    kept in full as content, the essence cut to its first 200 characters.

    Source: "long index text."
    """
    long_text = "word " * 100
    value = {"text": long_text}
    expected_content = json.dumps(value, sort_keys=True, ensure_ascii=False)
    actual, expected = _written_and_expected_row(
        opened_store,
        monkeypatch,
        namespace=("rec",),
        key="long",
        value=value,
        expected_content=expected_content,
    )
    assert actual == expected
    expected_essence = _independent_essence(expected_content)
    assert len(expected_essence) <= 200


def test_put_over_an_existing_live_row_updates_its_content_and_essence_columns(
    opened_store: EngravaStore,
) -> None:
    """Expected: putting a new value over an existing LIVE row updates its stored content
    and essence columns to the new value's own index text, not just its metadata -- the
    row's content/essence columns matter independently of the metadata-encoded value_json
    get() reads (the keyword-search and dedup-hash machinery reads them directly).

    Source: "the persisted row... equals an independently built
    expectation" extended to the update path -- a put over an existing
    live row must call update_thought with content= and essence=, not
    only metadata=.
    """
    namespace, key = ("updatecols",), "k"
    opened_store.put(namespace, key, {"text": "original indexed text"})
    opened_store.put(namespace, key, {"text": "brand new replacement text"})

    thought_id = _mapping.thought_id(namespace, key)
    core = core_of(opened_store)
    row = opened_store._bridge.call_sync(lambda: _raw_row(core, thought_id))

    expected_content = json.dumps(
        {"text": "brand new replacement text"}, sort_keys=True, ensure_ascii=False
    )
    assert row["content"] == expected_content
    assert row["essence"] == _independent_essence(expected_content)
