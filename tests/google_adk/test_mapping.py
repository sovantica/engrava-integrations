"""Unit tests for ``engrava_integrations.google_adk._mapping``.

Projection/eligibility, essence, the content/length codec, the
custom-metadata domain and its codec, the scope filter, and the query
neutraliser -- the pure functions mapping v1 is built from.
"""

from __future__ import annotations

from typing import cast

from engrava import FieldOp
from google.genai import types

from engrava_integrations._mapping import NAMESPACE_KEY
from engrava_integrations.google_adk import _mapping as mapping
from engrava_integrations.google_adk._errors import InvalidMemoryEntryError


def _content(*parts: tuple[str | None, bool | None], role: str | None = None) -> types.Content:
    """Build a ``Content`` from ``(text, thought)`` pairs; a ``None`` text means a non-text part."""
    built = []
    for text, thought in parts:
        if text is None:
            built.append(types.Part(function_call=types.FunctionCall(name="f", args={})))
        else:
            built.append(types.Part(text=text, thought=thought))
    return types.Content(role=role, parts=built)


class TestEligibleTextParts:
    """Expected: only non-empty, non-thought text parts are projected, verbatim, in order.

    Source: the adapter's documented projection rule.
    """

    def test_plain_text_parts_are_kept_verbatim_in_order(self) -> None:
        """Expected: ordinary text parts project unchanged, in their original order.

        Source: the adapter's documented projection rule.
        """
        content = _content(("first", None), ("second", None))
        assert mapping.eligible_text_parts(content) == ["first", "second"]

    def test_thought_text_is_excluded(self) -> None:
        """Expected: a part with ``thought=True`` is dropped; a plain one beside it is kept.

        Source: the adapter's documented projection rule.
        """
        content = _content(("visible", False), ("hidden", True))
        assert mapping.eligible_text_parts(content) == ["visible"]

    def test_non_text_parts_are_excluded(self) -> None:
        """Expected: a non-text part (no ``text`` at all) is dropped; a text part beside it is kept.

        Source: the adapter's documented projection rule.
        """
        content = _content((None, None), ("visible", None))
        assert mapping.eligible_text_parts(content) == ["visible"]

    def test_whitespace_only_text_part_is_projected_but_not_eligible_alone(self) -> None:
        """Expected: a whitespace-only part is kept (it is still text) but is not eligible alone.

        Source: the adapter's documented projection rule; eligibility
        (:func:`has_eligible_text`) is the separate, later check.
        """
        content = _content(
            ("   ", None),
        )
        parts = mapping.eligible_text_parts(content)
        assert parts == ["   "]
        assert mapping.has_eligible_text(parts) is False

    def test_no_content_projects_nothing(self) -> None:
        """Expected: ``content=None`` projects no text parts at all.

        Source: the adapter's documented projection rule.
        """
        assert mapping.eligible_text_parts(None) == []

    def test_no_parts_projects_nothing(self) -> None:
        """Expected: a ``Content`` whose ``parts`` is an explicit empty list projects nothing.

        Source: the adapter's documented projection rule.
        """
        assert mapping.eligible_text_parts(types.Content(role="user", parts=[])) == []

    def test_a_content_with_no_parts_field_at_all_projects_nothing(self) -> None:
        """Expected: ``parts`` omitted entirely (``None``, not ``[]``) still projects nothing.

        Source: the adapter's own guard checks both "no content" and "no
        parts" together (``content is None or not content.parts``); a
        ``Content`` built with no ``parts=`` argument at all leaves that
        field ``None`` rather than ``[]`` -- a distinct input the
        ``[]`` case above does not exercise, since iterating an empty
        list and returning early give the same result either way.
        """
        assert mapping.eligible_text_parts(types.Content(role="user")) == []

    def test_an_empty_string_text_part_is_excluded(self) -> None:
        """Expected: an empty-string text part is dropped, not kept as a blank entry.

        Source: the adapter's own projection rule requires a *non-empty*
        string -- distinct from the whitespace-only case above, which is
        non-empty and so is kept (ineligible is a separate, later check).
        """
        content = _content(("", None), ("visible", None))
        assert mapping.eligible_text_parts(content) == ["visible"]

    def test_mixed_content_keeps_exactly_its_non_thought_text_parts(self) -> None:
        """Expected: text, thought text, a function call and a function response in one turn.

        Only the non-thought text parts survive projection, in their
        original order -- the function call/response and the thought
        text are all dropped.
        Source: the adapter's documented projection rule; the
        difference from ``SqliteMemoryService`` (which keeps everything).
        """
        content = types.Content(
            role="model",
            parts=[
                types.Part(text="before"),
                types.Part(text="thinking...", thought=True),
                types.Part(function_call=types.FunctionCall(name="lookup", args={"q": "x"})),
                types.Part(
                    function_response=types.FunctionResponse(name="lookup", response={"r": 1})
                ),
                types.Part(text="after"),
            ],
        )
        assert mapping.eligible_text_parts(content) == ["before", "after"]


class TestHasEligibleText:
    """Expected: eligible means at least one projected part is non-empty after ``strip()``.

    Source: the adapter's documented eligibility rule.
    """

    def test_at_least_one_non_blank_part_is_eligible(self) -> None:
        """Expected: one non-blank part beside a blank one is still eligible.

        Source: the class's own eligibility rule.
        """
        assert mapping.has_eligible_text(["   ", "x"]) is True

    def test_all_blank_parts_are_not_eligible(self) -> None:
        """Expected: every part blank after ``strip()`` (spaces, a newline, empty) is not eligible.

        Source: the class's own eligibility rule.
        """
        assert mapping.has_eligible_text(["   ", "\n", ""]) is False

    def test_no_parts_is_not_eligible(self) -> None:
        """Expected: an empty list of parts is not eligible.

        Source: the class's own eligibility rule.
        """
        assert mapping.has_eligible_text([]) is False


class TestRoleOf:
    """Expected: ``content.role``, or ``None`` when there is no content.

    Source: the adapter's own documented ``role_of`` contract.
    """

    def test_returns_the_content_role(self) -> None:
        """Expected: a ``Content`` with a role returns that exact role.

        Source: the class's own ``role_of`` contract.
        """
        assert mapping.role_of(types.Content(role="user", parts=[])) == "user"

    def test_returns_none_for_no_content(self) -> None:
        """Expected: ``content=None`` returns ``None``.

        Source: the class's own ``role_of`` contract.
        """
        assert mapping.role_of(None) is None

    def test_returns_none_when_role_is_unset(self) -> None:
        """Expected: a ``Content`` built with no ``role=`` argument returns ``None``.

        Source: the class's own ``role_of`` contract.
        """
        assert mapping.role_of(types.Content(parts=[])) is None


class TestDeriveEssence:
    """Expected: the specified helper's output, never the OpenAI adapter's fallback.

    Source: the adapter's documented essence contract.
    """

    def test_collapses_whitespace(self) -> None:
        """Expected: any run of whitespace, including a newline, collapses to one space.

        Source: the class's own essence contract.
        """
        assert mapping.derive_essence("hello   \n\n  world") == "hello world"

    def test_truncates_to_200_characters(self) -> None:
        """Expected: a long source text is truncated to exactly its first 200 characters.

        Every one of the source's 500 characters is distinct, so keeping
        any other 200 of them -- its last ones, or 200 after a skipped
        prefix of any length -- gives a different result.

        Source: the class's own essence contract.
        """
        source = "".join(chr(0x4E00 + index) for index in range(500))
        assert len(set(source)) == len(source) == 500
        essence = mapping.derive_essence(source)
        assert essence == source[:200]
        assert len(essence) == 200

    def test_replaces_unencodable_characters(self) -> None:
        """Expected: a lone surrogate is replaced with U+FFFD, leaving the result UTF-8 safe.

        Source: the class's own essence contract.
        """
        essence = mapping.derive_essence("before\ud800after")
        assert essence == "before�after"
        assert essence.encode("utf-8")

    def test_never_empty(self) -> None:
        """Expected: an empty source text still derives a non-empty essence (the fallback).

        Source: the class's own essence contract.
        """
        assert mapping.derive_essence("") != ""

    def test_long_leading_whitespace_still_collapses_to_the_real_text_after_it(self) -> None:
        """Expected: a long run of raw leading whitespace cannot consume the 200-character budget.

        Source: the class's own essence contract -- collapsing must
        happen before truncation, not after.
        """
        content = (" " * 2500) + "kept"
        assert mapping.derive_essence(content) == "kept"


class TestContentCodec:
    """Expected: ``split_content(join_text_parts(parts), text_part_lengths_json(parts)) == parts``.

    Source: the adapter's documented reconstruction contract -- exact,
    even for parts with embedded newlines or that are whitespace-only.
    """

    def test_round_trips_ordinary_parts(self) -> None:
        """Expected: Round trips ordinary parts.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        parts = ["hello", "world"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts

    def test_round_trips_a_part_with_an_embedded_newline(self) -> None:
        """Expected: Round trips a part with an embedded newline.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        parts = ["line one\nline two", "second part"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts

    def test_round_trips_a_single_part(self) -> None:
        """Expected: Round trips a single part.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        parts = ["only one"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts

    def test_round_trips_whitespace_only_parts_beside_eligible_text(self) -> None:
        """Expected: Round trips whitespace only parts beside eligible text.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        parts = ["real text", "   ", "more text"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts

    def test_round_trips_a_part_longer_than_64_kib(self) -> None:
        """Expected: Round trips a part longer than 64 kib.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        big = "y" * (70 * 1024)
        parts = ["before", big, "after"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts

    def test_two_different_part_boundaries_can_share_the_same_joined_content(self) -> None:
        """Expected: Two different part boundaries can share the same joined content.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.

        A literal newline in a part can coincide with the join separator.

        Same joined string, different splits.
        """
        as_two_parts = mapping.join_text_parts(["ab", "cd"])
        as_one_part = mapping.join_text_parts(["ab\ncd"])
        assert as_two_parts == as_one_part
        assert mapping.text_part_lengths_json(["ab", "cd"]) != mapping.text_part_lengths_json(
            ["ab\ncd"]
        )

    def test_malformed_lengths_json_is_undecodable(self) -> None:
        """Expected: Malformed lengths json is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", "not json") is None

    def test_lengths_not_a_list_is_undecodable(self) -> None:
        """Expected: Lengths not a list is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", "42") is None

    def test_empty_lengths_list_is_undecodable(self) -> None:
        """Expected: Empty lengths list is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", "[]") is None

    def test_lengths_that_do_not_split_content_is_undecodable(self) -> None:
        """Expected: Lengths that do not split content is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", "[2,2]") is None

    def test_lengths_summing_short_is_undecodable(self) -> None:
        """Expected: Lengths summing short is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello world", "[5]") is None

    def test_negative_length_is_undecodable(self) -> None:
        """Expected: Negative length is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", "[-1]") is None

    def test_a_missing_separator_is_undecodable(self) -> None:
        """Expected: A missing separator is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.

        Lengths that would require a '\\n' at a position that is not one.
        """
        assert mapping.split_content("helloworld", "[5,5]") is None

    def test_lengths_json_that_is_not_a_string_at_all_is_undecodable(self) -> None:
        """Expected: Lengths json that is not a string at all is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.
        """
        assert mapping.split_content("hello", None) is None
        assert mapping.split_content("hello", 123) is None

    def test_a_length_exceeding_the_remaining_content_mid_loop_is_undecodable(self) -> None:
        """Expected: A length exceeding the remaining content mid loop is undecodable.

        Source: the adapter's documented reconstruction contract -- exact, even for parts with
        embedded newlines or that are whitespace-only.

        A length overflows mid-loop, caught before the loop ever reaches the end.
        """
        assert mapping.split_content("hi", "[100]") is None
        assert mapping.split_content("hi there", "[2,100]") is None

    def test_a_non_integer_length_is_undecodable(self) -> None:
        """Expected: a JSON number with a fractional part is rejected, not truncated or used.

        Source: the length-validity check requires an ``int`` specifically
        -- a JSON float slips past it, and would otherwise reach a slice
        bound that is not a whole number.
        """
        assert mapping.split_content("xxx", "[2.5]") is None

    def test_a_boolean_length_is_undecodable(self) -> None:
        """Expected: ``true``/``false`` are rejected even though ``bool`` is an ``int`` subclass.

        Source: the length-validity check excludes ``bool`` explicitly;
        without that exclusion, ``true`` passes as the integer ``1`` and
        would silently split a one-character string.
        """
        assert mapping.split_content("x", "[true]") is None

    def test_a_negative_length_that_lands_on_a_real_separator_is_still_undecodable(self) -> None:
        """Expected: rejected by the length check itself, before any slicing is attempted.

        Source: a negative length can still slice and land on a position
        that happens to hold a literal ``"\\n"`` -- re-synchronising the
        rest of the parse by accident -- so the per-position separator
        check alone is not sufficient; the length-validity check must
        reject it first. Here, ``"ab\\n"`` sliced by ``-1`` leaves
        ``pos == -1``, and ``content[-1]`` is itself ``"\\n"``, so a
        decoder missing the negative-length check would carry on and
        return ``["ab", "ab\\n"]`` instead of failing.
        """
        assert mapping.split_content("ab\n", "[-1,3]") is None

    def test_an_empty_lengths_list_against_empty_content_is_still_undecodable(self) -> None:
        """Expected: rejected by the empty-lengths check, not coincidentally accepted.

        Source: an empty ``lengths`` list reconstructs empty content
        trivially (zero parts, position already at the end), so this is
        the one content value the final position check cannot catch on
        its own; the empty-lengths check itself must reject it.
        """
        assert mapping.split_content("", "[]") is None

    def test_no_separator_room_after_a_length_that_consumes_everything_is_undecodable(
        self,
    ) -> None:
        """Expected: rejected, not an index error, when a non-final part leaves no room to check.

        Source: a non-final length that exactly consumes the rest of
        content leaves no character position left for the separator this
        decoder expects next.
        """
        assert mapping.split_content("ab", "[2,1]") is None

    def test_a_zero_length_part_round_trips(self) -> None:
        """Expected: a length of exactly 0 is admitted -- a legitimate empty part, not rejected.

        Source: the length-validity check is "non-negative", not
        "positive"; ``0`` is the one boundary value a ``>``-vs-``>=0``
        slip, or an off-by-one on the lower bound, would wrongly reject.
        """
        parts = ["", "b"]
        content = mapping.join_text_parts(parts)
        lengths = mapping.text_part_lengths_json(parts)
        assert mapping.split_content(content, lengths) == parts


class TestCustomMetadataDomain:
    """Expected: the strict JSON domain admits nested lists/dicts of scalars and rejects the rest.

    Source: the adapter's documented custom-metadata domain.
    """

    def test_admits_nested_lists_and_dicts_of_scalars(self) -> None:
        """Expected: Admits nested lists and dicts of scalars.

        Source: the adapter's documented custom-metadata domain.
        """
        mapping.validate_custom_metadata_domain(
            {"a": [1, 2.5, "x", None, True, {"b": [1, 2]}]}
        )  # must not raise

    def test_rejects_a_tuple(self) -> None:
        """Expected: a tuple is not an admitted type, even though it looks list-like.

        Source: the class's own domain contract.
        """
        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain((1, 2))

    def test_rejects_a_set(self) -> None:
        """Expected: a set is not an admitted type.

        Source: the class's own domain contract.
        """
        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain({1, 2})

    def test_rejects_a_non_string_key_at_any_depth(self) -> None:
        """Expected: a non-string key is rejected at each depth checked here.

        Those depths are the root, one dict down, and three containers down
        through a list -- not one depth only; every value around the key is
        itself valid, so the key is the only thing there is to reject.

        Source: the adapter's documented custom-metadata domain.
        """
        import pytest

        for value in ({1: "b"}, {"a": {1: "b"}}, {"a": [{"b": {1: "c"}}]}):
            with pytest.raises(InvalidMemoryEntryError):
                mapping.validate_custom_metadata_domain(value)

    def test_rejects_nan(self) -> None:
        """Expected: NaN is not a finite number, so it is rejected.

        Source: the class's own domain contract.
        """
        import math

        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain(math.nan)

    def test_rejects_infinity(self) -> None:
        """Expected: infinity is not a finite number, so it is rejected.

        Source: the class's own domain contract.
        """
        import math

        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain(math.inf)

    def test_rejects_a_lone_surrogate_string(self) -> None:
        """Expected: Rejects a lone surrogate string.

        Source: the adapter's documented custom-metadata domain.
        """
        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain("before\ud800after")

    def test_rejects_a_lone_surrogate_key(self) -> None:
        """Expected: Rejects a lone surrogate key.

        Source: the adapter's documented custom-metadata domain.
        """
        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.validate_custom_metadata_domain({"before\ud800after": 1})

    def test_admits_a_deep_but_acyclic_six_hundred_level_structure(self) -> None:
        """Expected: 600 nested dicts, finite and acyclic, are admitted -- no recursion overflow.

        Source: the domain check is walked with an explicit stack, not
        Python's own call stack, precisely so a deep but valid structure
        is judged by the storage codec's own limits, not the
        interpreter's recursion limit.
        """
        deep: dict[str, object] = {}
        cursor = deep
        for _ in range(599):
            cursor["n"] = {}
            cursor = cast("dict[str, object]", cursor["n"])
        cursor["leaf"] = "bottom"
        mapping.validate_custom_metadata_domain(deep)  # must not raise

    def test_rejects_a_dict_that_contains_itself(self) -> None:
        """Expected: Rejects a dict that contains itself.

        Source: the adapter's documented custom-metadata domain.
        """
        import pytest

        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        with pytest.raises(InvalidMemoryEntryError, match="contains a cycle"):
            mapping.validate_custom_metadata_domain(cyclic)

    def test_rejects_a_list_that_contains_itself(self) -> None:
        """Expected: Rejects a list that contains itself.

        Source: the adapter's documented custom-metadata domain.
        """
        import pytest

        cyclic_list: list[object] = []
        cyclic_list.append(cyclic_list)
        with pytest.raises(InvalidMemoryEntryError, match="contains a cycle"):
            mapping.validate_custom_metadata_domain({"a": cyclic_list})

    def test_rejects_a_cycle_closed_through_a_chain_of_containers(self) -> None:
        """Expected: Rejects a cycle closed through a chain of containers.

        Source: the adapter's documented custom-metadata domain.

        Expected: a cycle closed through a chain of containers is caught, not only a self-loop.

        A dict holding a list that holds the dict back is a cycle too.
        """
        import pytest

        outer: dict[str, object] = {}
        middle: list[object] = [outer]
        outer["middle"] = middle
        with pytest.raises(InvalidMemoryEntryError, match="contains a cycle"):
            mapping.validate_custom_metadata_domain(outer)

    def test_a_shared_but_non_cyclic_reference_is_admitted_twice(self) -> None:
        """Expected: the same sub-object reachable from two siblings is not mistaken for a cycle.

        Source: cycle detection tracks only the containers currently
        open on the path from the root -- a container fully validated
        once and then revisited from a different branch is not an
        ancestor of itself.
        """
        shared: dict[str, object] = {"x": 1}
        mapping.validate_custom_metadata_domain({"a": shared, "b": shared})  # must not raise


class TestCustomMetadataCodec:
    """Expected: every admitted value round-trips through the storage codec exactly.

    Source: the adapter's documented custom-metadata codec contract.
    """

    def test_empty_dict_encodes_to_none(self) -> None:
        """Expected: Empty dict encodes to none.

        Source: the adapter's documented custom-metadata codec contract.
        """
        assert mapping.encode_custom_metadata({}) is None

    def test_round_trips_nested_structures(self) -> None:
        """Expected: Round trips nested structures.

        Through the codec's own two halves: the adapter's own decoder, not
        only a generic JSON reader, returns a value equal (``==``) to the
        one encoded.

        Source: the adapter's documented custom-metadata codec contract.
        """
        import json

        value = {"tags": ["a", "b"], "score": 0.5, "nested": {"x": None, "y": True}}
        encoded = mapping.encode_custom_metadata(value)
        assert encoded is not None
        assert json.loads(encoded) == value
        assert mapping.decode_custom_metadata(encoded) == value

    def test_decode_of_a_valid_encoding_round_trips(self) -> None:
        """Expected: Decode of a valid encoding round trips.

        Source: the adapter's documented custom-metadata codec contract.
        """
        value = {"a": 1}
        encoded = mapping.encode_custom_metadata(value)
        assert encoded is not None
        assert mapping.decode_custom_metadata(encoded) == value

    def test_decode_of_malformed_json_is_none(self) -> None:
        """Expected: Decode of malformed json is none.

        Source: the adapter's documented custom-metadata codec contract.
        """
        assert mapping.decode_custom_metadata("not json") is None

    def test_decode_of_a_non_dict_json_value_is_none(self) -> None:
        """Expected: Decode of a non dict json value is none.

        Source: the adapter's documented custom-metadata codec contract.
        """
        assert mapping.decode_custom_metadata("[1,2,3]") is None

    def test_decode_of_a_non_string_is_none(self) -> None:
        """Expected: Decode of a non string is none.

        Source: the adapter's documented custom-metadata codec contract.
        """
        assert mapping.decode_custom_metadata(42) is None

    def test_a_five_thousand_digit_integer_passes_the_type_rule_but_fails_the_codec(self) -> None:
        """Expected: the type domain admits it, but the storage codec rejects it.

        Source: the adapter's documented codec contract -- the type
        rule alone is not sufficient; the codec's own limits (Python's
        integer-to-string conversion limit) apply too.
        """
        huge_int = 10**5000
        mapping.validate_custom_metadata_domain({"n": huge_int})  # the type rule admits it
        import pytest

        with pytest.raises(InvalidMemoryEntryError):
            mapping.encode_custom_metadata({"n": huge_int})


class TestScopeFilter:
    """Expected: the filter matches this module's two kinds, this app and this user -- nothing else.

    Source: the adapter's documented scope contract.
    """

    def test_filter_has_exactly_three_predicates(self) -> None:
        """Expected: exactly kind, app_name and user_id -- no more, no fewer.

        The complete predicate list, each with its own path, operator and
        value -- not only how many there are.

        Source: the class's own scope contract.
        """
        built = mapping.scope_filter(app_name="app1", user_id="user1")
        assert [
            (predicate.path, predicate.op, predicate.value) for predicate in built.predicates
        ] == [
            (
                "$.engrava_integrations.kind",
                FieldOp.IN,
                (mapping.EVENT_KIND, mapping.ENTRY_KIND),
            ),
            ("$.engrava_integrations.app_name", FieldOp.EQ, "app1"),
            ("$.engrava_integrations.user_id", FieldOp.EQ, "user1"),
        ]

    def test_filter_paths_are_under_the_shared_namespace(self) -> None:
        """Expected: every predicate's path is under the shared ``engrava_integrations`` namespace.

        Source: the class's own scope contract.
        """
        built = mapping.scope_filter(app_name="app1", user_id="user1")
        paths = {predicate.path for predicate in built.predicates}
        assert paths == {
            "$.engrava_integrations.kind",
            "$.engrava_integrations.app_name",
            "$.engrava_integrations.user_id",
        }


def _event_namespace(author: str | None) -> dict[str, object]:
    metadata = mapping.event_metadata(
        app_name="app1",
        user_id="user1",
        session_id="s1",
        event_id="ev1",
        role="user",
        author=author,
        timestamp=1.0,
        text_parts=["x"],
        thought_id="t1",
    )
    return cast("dict[str, object]", metadata[NAMESPACE_KEY])


class TestBaseNamespaceMappingStamp:
    """Expected: the per-record mapping stamp is the literal lowercase key ``"mapping"``.

    Source: ``_base_namespace``'s own docstring -- this is the one place
    the per-kind mapping stamp literal is written; nothing in this
    package ever reads the key back (it is written, never read, by
    design), so only a direct assertion on the built namespace pins the
    string and its value.
    """

    def test_the_key_is_the_literal_lowercase_string_holding_the_version(self) -> None:
        """Expected: The key is the literal lowercase string holding the version.

        Source: ``_base_namespace``'s own docstring -- this is the one place the per-kind
        mapping stamp literal is written; nothing in this package ever reads the key back (it is
        written, never read, by design), so only a direct assertion on the built namespace pins
        the string and its value.
        """
        namespace = _event_namespace("alice")
        assert namespace["mapping"] == mapping.MAPPING_VERSION == 1


class TestEventMetadataAuthorOmission:
    """Expected: an event with no real author name stamps no ``author`` field at all.

    Source: the adapter's documented metadata shape -- ``author`` is
    omitted, not stored as an empty or null value, whenever there is
    nothing to say; the decoder's own default (``namespace.get("author")``
    returning ``None``) depends on the key being genuinely absent.
    """

    def test_a_none_author_is_not_stored(self) -> None:
        """Expected: ``author=None`` omits the ``author`` key entirely.

        Source: the class's own metadata-shape contract.
        """
        assert "author" not in _event_namespace(None)

    def test_an_empty_string_author_is_not_stored(self) -> None:
        """Expected: ``author=""`` also omits the ``author`` key entirely.

        Source: the class's own metadata-shape contract.
        """
        assert "author" not in _event_namespace("")

    def test_a_real_author_is_stored(self) -> None:
        """Expected: a real author name is stored verbatim.

        Source: the class's own metadata-shape contract.
        """
        assert _event_namespace("alice")["author"] == "alice"


class TestNeutralizeQuery:
    """Expected: the frozen neutraliser's exact transformation.

    Source: the adapter's documented, frozen query neutraliser.
    """

    def test_lowercases(self) -> None:
        """Expected: upper-case input lower-cases.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query("ALPHA BETA") == "alpha beta"

    def test_drops_a_double_quote(self) -> None:
        """Expected: a double quote (phrase syntax) is replaced with a space.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query('"alpha"') == " alpha "

    def test_drops_an_asterisk(self) -> None:
        """Expected: an asterisk (prefix syntax) is replaced with a space.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query("alph*") == "alph "

    def test_drops_a_caret(self) -> None:
        """Expected: a caret is replaced with a space.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query("alpha^2") == "alpha 2"

    def test_drops_a_colon(self) -> None:
        """Expected: a colon (column-filter syntax) is replaced with a space.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query("content:alpha") == "content alpha"

    def test_drops_parentheses(self) -> None:
        """Expected: both parentheses (grouping syntax) are replaced with a space each.

        Source: the class's own frozen neutraliser contract.
        """
        assert mapping.neutralize_query("(alpha)") == " alpha "

    def test_boolean_operators_survive_as_literal_lowercase_words(self) -> None:
        """Expected: AND/NOT survive as literal lower-case words, not as FTS operators.

        Source: the class's own frozen neutraliser contract -- lower-casing
        removes their operator meaning on purpose.
        """
        assert mapping.neutralize_query("alpha AND beta") == "alpha and beta"
        assert mapping.neutralize_query("NOT alpha") == "not alpha"
