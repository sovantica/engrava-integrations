"""Unit tests for ``engrava_integrations._mapping`` (metadata, encoding, essence, ordering)."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from engrava import MindQLCommand, MindQLQuery

import engrava_integrations
from engrava_integrations._mapping import (
    MAPPING_VERSION,
    NAMESPACE_KEY,
    SESSION_ITEM_KIND,
    SESSION_ITEMS_WHERE_SQL,
    derive_essence,
    encode_content,
    session_item_metadata,
    session_items_where_params,
)

if TYPE_CHECKING:
    import agents

    from engrava_integrations.openai_agents import EngravaSessionStore


class TestSessionItemMetadata:
    def test_is_exactly_the_namespaced_mapping_stamp_kind_session_id_and_order(self) -> None:
        metadata = session_item_metadata(session_id="s1", thought_id="t1", order=42)
        assert metadata == {
            NAMESPACE_KEY: {
                "mapping": MAPPING_VERSION,
                "kind": SESSION_ITEM_KIND,
                "session_id": "s1",
                "thought_id": "t1",
                "order": 42,
            }
        }

    def test_thought_id_repeats_the_record_s_own_id(self) -> None:
        metadata = session_item_metadata(session_id="s1", thought_id="abc-123", order=1)
        # `session_item_metadata` returns `dict[str, object]`: indexing the
        # nested namespace dict's own value is only known to be `object`
        # statically, though it is always this module's own nested dict.
        assert metadata[NAMESPACE_KEY]["thought_id"] == "abc-123"  # type: ignore[index]

    def test_where_params_order_matches_predicate(self) -> None:
        assert session_items_where_params("s1") == (SESSION_ITEM_KIND, "s1")


class TestEncodeContent:
    def test_round_trips_an_ordinary_item(self) -> None:
        item = {"role": "user", "content": "hello"}
        content = encode_content(item)
        assert json.loads(content) == item

    def test_round_trips_unicode_and_emoji(self) -> None:
        item = {"role": "user", "content": "héllo 👋 日本語"}
        content = encode_content(item)
        assert json.loads(content) == item
        assert "\\u" not in content  # ensure_ascii=False path: stays literal

    def test_round_trips_a_lone_surrogate(self) -> None:
        item = {"role": "user", "content": "before\ud800after"}
        content = encode_content(item)
        assert json.loads(content) == item
        assert content.encode("utf-8")  # must not raise

    def test_round_trips_nested_structures(self) -> None:
        item = {
            "type": "function_call",
            "arguments": json.dumps({"a": [1, 2, {"b": None, "c": True}]}),
            "call_id": "call_1",
            "name": "do_thing",
        }
        content = encode_content(item)
        assert json.loads(content) == item

    def test_rejects_non_serializable_item_with_type_error(self) -> None:
        with pytest.raises(TypeError):
            encode_content({"role": "user", "content": {1, 2, 3}})


class TestDeriveEssence:
    def test_role_and_string_content(self) -> None:
        assert derive_essence({"role": "user", "content": "hi"}) == "user: hi"

    def test_list_content_joins_text_parts(self) -> None:
        item = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "hello"},
                {"type": "input_image", "image_url": "x"},
                {"type": "input_text", "text": "world"},
            ],
        }
        assert derive_essence(item) == "hello world"

    def test_falls_back_to_type(self) -> None:
        item = {"type": "function_call", "name": "do_thing"}
        assert derive_essence(item) == "function_call"

    def test_falls_back_to_session_item_when_nothing_usable(self) -> None:
        assert derive_essence({}) == "session item"
        assert derive_essence("not a mapping") == "session item"
        assert derive_essence(None) == "session item"

    def test_collapses_whitespace(self) -> None:
        item = {"role": "user", "content": "hello   \n\n  world"}
        assert derive_essence(item) == "user: hello world"

    def test_truncates_to_200_characters(self) -> None:
        item = {"role": "user", "content": "x" * 500}
        essence = derive_essence(item)
        assert len(essence) == 200

    def test_replaces_unencodable_characters_with_replacement_char(self) -> None:
        item = {"role": "user", "content": "before\ud800after"}
        essence = derive_essence(item)
        assert essence == "user: before�after"
        assert essence.encode("utf-8")  # must not raise

    def test_never_empty_for_blank_content(self) -> None:
        item = {"role": "user", "content": ""}
        assert derive_essence(item) != ""

    def test_list_content_with_no_text_parts_falls_back(self) -> None:
        item = {"role": "user", "content": [{"type": "input_image", "image_url": "x"}]}
        assert derive_essence(item) == "session item"

    def test_a_multi_megabyte_item_still_truncates_to_200_characters_quickly(self) -> None:
        """The per-character UTF-8 check runs only after truncation -- at most 200 characters."""
        huge_content = "x" * 10_000_000  # 10 MB
        item = {"role": "user", "content": huge_content}
        started = time.monotonic()
        essence = derive_essence(item)
        elapsed = time.monotonic() - started
        assert essence == "user: " + "x" * 194  # 200 chars total, after "user: "
        assert elapsed < 0.5  # the one compiled-regex pass stays fast even over 10 MB

    def test_a_lone_surrogate_within_the_final_200_characters_is_replaced(self) -> None:
        content = ("x" * 100) + "\ud800" + ("x" * 100)
        item = {"role": "user", "content": content}
        assert "�" in derive_essence(item)

    def test_long_leading_whitespace_still_collapses_to_the_real_text_after_it(self) -> None:
        """Collapsing must run before truncation, or a prefix cut here loses "kept" entirely."""
        content = (" " * 2500) + "kept"
        item = {"role": "user", "content": content}
        assert derive_essence(item) == "user: kept"

    def test_string_content_with_a_non_string_role_is_not_treated_as_role_and_content(
        self,
    ) -> None:
        """A string ``content`` alone, with no string ``role`` alongside it, never pairs up.

        Expected: the essence falls back to the type/session-item
        label, not a role-and-content pairing.
        Source: the mapping's documented essence-derivation contract.
        """
        assert derive_essence({"content": "hi"}) == "session item"

    def test_a_non_string_type_is_never_returned_as_the_essence_itself(self) -> None:
        """The type fallback is gated on being a string -- never on being merely truthy.

        Expected: a non-string ``type`` value is never returned as the
        essence itself.
        Source: the mapping's documented essence-derivation contract.
        """
        assert derive_essence({"type": 42}) == "session item"

    def test_a_non_mapping_list_item_is_skipped_before_any_of_its_own_keys_are_read(self) -> None:
        """Checking ``Mapping`` first means a plain string in the list is never ``.get()``-ed.

        Expected: a non-mapping list item is skipped before any
        ``.get()`` is attempted on it.
        Source: the mapping's documented essence-derivation contract.
        """
        item = {"content": ["not a mapping", {"type": "input_text", "text": "hello"}]}
        assert derive_essence(item) == "hello"

    def test_an_empty_text_part_does_not_count_as_a_usable_text_part(self) -> None:
        """A blank ``text`` must not make the list content "usable" over the type fallback.

        Expected: an empty text part does not count as a usable text
        part; the type fallback still applies.
        Source: the mapping's documented essence-derivation contract.
        """
        item = {"content": [{"type": "input_text", "text": ""}], "type": "some_type"}
        assert derive_essence(item) == "some_type"

    def test_a_single_whitespace_only_text_part_still_falls_back_after_collapsing(self) -> None:
        """Passing the pre-collapse filter is not enough: collapsing can still empty it out.

        Expected: a whitespace-only text part still falls back to the
        type/session-item label, after whitespace collapsing empties
        it out.
        Source: the mapping's documented essence-derivation contract.
        """
        item = {"content": [{"type": "input_text", "text": " "}]}
        assert derive_essence(item) == "session item"


def _string_constants(tree: ast.AST) -> list[tuple[str, ast.Constant]]:
    """Every string-constant node in ``tree``, paired with its own text."""
    return [
        (node.value, node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


#: Each package's own mapping-stamp module may write the bare string
#: ``"mapping"`` -- its own per-kind stamp literal -- at most once (a
#: shared base-namespace builder, where one exists, keeps it to exactly
#: one site per file); every other module in ``src`` may not write it at
#: all. One entry per framework adapter's mapping module, so a later
#: adapter's own stamp is covered by adding its path here, not by raising
#: a repo-wide count.
_MAPPING_STAMP_MODULES: tuple[str, ...] = (
    "_mapping.py",
    "google_adk/_mapping.py",
)


class TestMappingIsWrittenNowhereRead:
    """``mapping`` is stamped but never read -- not at open, not in any predicate, anywhere under
    ``src/``.

    Checked over every string constant in ``src``, not by matching the
    *shape* of a read: a shape-based scan (subscript, attribute, ``.get()``)
    misses a read spelled as SQL (``json_extract(..., '$.engrava_integrations.mapping')``),
    one that goes through a variable used as a dict key
    (``key = "mapping"; metadata[key]``), or ``.pop("mapping", ...)`` --
    none of which share a shape with each other, let alone with the one
    this checked before. Two checks instead, over the literal text every
    one of those would still have to spell out somewhere: the bare string
    ``"mapping"`` must occur at most once in each of
    :data:`_MAPPING_STAMP_MODULES` -- the one legitimate write per
    framework adapter's own mapping module -- and not at all anywhere else
    under ``src``; and no string constant anywhere in ``src`` may contain
    the leaf's full dotted path, ``"engrava_integrations.mapping"``, which
    every one of the read shapes above still needs somewhere to name the
    leaf at all.
    """

    def test_the_string_mapping_occurs_at_most_once_per_mapping_module_and_nowhere_else(
        self,
    ) -> None:
        """Expected: The string mapping occurs at most once per mapping module and nowhere else.

        Source: the class's own documented contract.
        """
        src_root = Path(engrava_integrations.__file__).parent
        by_file: dict[Path, list[int]] = {}
        for path in sorted(src_root.rglob("*.py")):
            lines = [
                node.lineno
                for value, node in _string_constants(
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                )
                if value == "mapping"
            ]
            if lines:
                by_file[path] = lines

        allowed = {src_root / name for name in _MAPPING_STAMP_MODULES}
        unexpected = {path: lines for path, lines in by_file.items() if path not in allowed}
        assert unexpected == {}, unexpected
        over_budget = {path: lines for path, lines in by_file.items() if len(lines) > 1}
        assert over_budget == {}, over_budget

    def test_no_string_constant_in_src_names_the_mapping_leafs_dotted_path(self) -> None:
        src_root = Path(engrava_integrations.__file__).parent
        violations = [
            (path, node.lineno)
            for path in sorted(src_root.rglob("*.py"))
            for value, node in _string_constants(
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            )
            if "engrava_integrations.mapping" in value
        ]
        assert violations == []


class TestMappingVersionIsWrittenNowhereRead:
    """``mapping_version`` (the LangGraph adapter's own, differently-named stamp) is written
    once, in its own mapping module, and read nowhere -- not at open, not in any predicate,
    anywhere under ``src/``.

    ``TestMappingIsWrittenNowhereRead`` above matches the bare string ``"mapping"`` by exact
    equality -- a reader spelling ``"mapping_version"`` is a different string and passes it
    clean. This checks the langgraph adapter's own stamp the same way, with the same two-part
    shape: the bare key's exact text, occurring exactly once, only in its own writer module
    (:mod:`engrava_integrations.langgraph._mapping`); and any JSON-path form naming it (for
    example ``json_extract(metadata_json, '$.engrava_integrations.mapping_version')``), by
    substring on the dotted leaf, ``".mapping_version"`` -- *with* its own leading dot, which
    a JSON path always has in front of a leaf name and the module docstring's own bare,
    undotted mention of ``mapping_version`` never does. That is what keeps the docstring's
    prose from slipping through either check: the exact-equality check fails it (the
    docstring's own text is a whole paragraph, not equal to the bare key), and the
    leading-dot substring check fails it too (the docstring never writes ``.mapping_version``
    with a dot immediately before the word).
    """

    #: The one module allowed to write the bare string ``"mapping_version"`` -- the langgraph
    #: adapter's own mapping module, analogous to :data:`_MAPPING_STAMP_MODULES` above but for
    #: this differently-named stamp, which only this one adapter has.
    _MAPPING_VERSION_STAMP_MODULE = "langgraph/_mapping.py"

    def test_the_string_mapping_version_occurs_exactly_once_in_its_own_writer_module(
        self,
    ) -> None:
        """Expected: "mapping_version" occurs exactly once, in langgraph/_mapping.py (the
        writer), and nowhere else under src/.

        Source: the class's own documented contract.
        """
        src_root = Path(engrava_integrations.__file__).parent
        by_file: dict[Path, list[int]] = {}
        for path in sorted(src_root.rglob("*.py")):
            lines = [
                node.lineno
                for value, node in _string_constants(
                    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
                )
                if value == "mapping_version"
            ]
            if lines:
                by_file[path] = lines

        writer = src_root / self._MAPPING_VERSION_STAMP_MODULE
        unexpected = {path: lines for path, lines in by_file.items() if path != writer}
        assert unexpected == {}, unexpected
        assert len(by_file.get(writer, [])) == 1, by_file.get(writer, [])

    def test_no_string_constant_in_src_names_a_json_path_to_mapping_version(self) -> None:
        """Expected: no string constant anywhere in src names a JSON path to mapping_version.

        Source: the class's own documented contract.
        """
        src_root = Path(engrava_integrations.__file__).parent
        violations = [
            (path, node.lineno)
            for path in sorted(src_root.rglob("*.py"))
            for value, node in _string_constants(
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            )
            if ".mapping_version" in value
        ]
        assert violations == []


class TestMappingStampIsPersisted:
    """The stamp ``add_items`` writes is the same one that lands on disk, for every record."""

    async def test_every_record_of_a_batch_is_stamped_with_the_mapping_version_on_disk(
        self,
        opened_store: EngravaSessionStore,
    ) -> None:
        session_id = "mapping-stamp-persisted"
        items: list[agents.TResponseInputItem] = [
            {"role": "user", "content": f"item-{i}"} for i in range(5)
        ]
        await opened_store.session(session_id).add_items(items)

        core = opened_store._core
        assert core is not None
        query = MindQLQuery(
            command=MindQLCommand.SELECT,
            raw_sql=(
                f"SELECT metadata_json FROM thought WHERE {SESSION_ITEMS_WHERE_SQL}"  # noqa: S608
            ),
            select_params=session_items_where_params(session_id),
        )
        result = await core.execute_mindql(query)
        assert len(result.rows) == len(items)
        for row in result.rows:
            metadata = json.loads(str(row["metadata_json"]))
            assert metadata[NAMESPACE_KEY]["mapping"] == MAPPING_VERSION == 1
