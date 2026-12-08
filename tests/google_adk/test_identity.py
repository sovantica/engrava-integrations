"""Identity: the deterministic ``thought_id`` derivation, pinned by committed test vectors.

Mapping v1's identity scheme is a one-way door: these vectors must never
change once released. A naive colon-joined fallback id -- the scheme
this module's own docstring says it deliberately avoids -- collides on
exactly the two cases pinned here as staying distinct; the two
collision-reference tests below show that plainly, with no mapping
code of their own to call.
"""

from __future__ import annotations

from engrava_integrations.google_adk import _mapping as mapping


class TestEventThoughtIdVectors:
    """Expected: each committed (input -> id) vector is reproduced exactly.

    Source: the adapter's documented identity scheme (event key shape:
    ``["event", app_name, user_id, session_key, event_id]``, frozen JSON,
    uuid5 under the module's own namespace).
    """

    def test_event_with_a_session(self) -> None:
        """Expected: Event with a session.

        Source: the adapter's documented identity scheme (event key shape: ``["event", app_name,
        user_id, session_key, event_id]``, frozen JSON, uuid5 under the module's own namespace).
        """
        assert (
            mapping.event_thought_id(
                app_name="app1", user_id="user1", session_id="sess1", event_id="ev1"
            )
            == "43e6bf59-0d00-5bf0-bd74-df9b4cf91b42"
        )

    def test_event_with_no_session_given_as_none(self) -> None:
        """Expected: Event with no session given as none.

        Source: the adapter's documented identity scheme (event key shape: ``["event", app_name,
        user_id, session_key, event_id]``, frozen JSON, uuid5 under the module's own namespace).
        """
        assert (
            mapping.event_thought_id(
                app_name="app1", user_id="user1", session_id=None, event_id="ev1"
            )
            == "918dda6c-a3aa-52ae-82a3-488440fffd8c"
        )

    def test_event_with_no_session_given_as_empty_string(self) -> None:
        """Expected: Event with no session given as empty string.

        Source: the adapter's documented identity scheme (event key shape: ``["event", app_name,
        user_id, session_key, event_id]``, frozen JSON, uuid5 under the module's own namespace).

        Expected: ``None`` and ``""`` collide to the same identity -- both mean "no session".
        """
        assert (
            mapping.event_thought_id(
                app_name="app1", user_id="user1", session_id="", event_id="ev1"
            )
            == "918dda6c-a3aa-52ae-82a3-488440fffd8c"
        )

    def test_an_explicit_literal_unknown_session_id_stays_distinct_from_no_session(self) -> None:
        """Expected: ADK's own "no session" placeholder string is still a real session id here.

        Source: the adapter's documented identity scheme -- only Python
        ``None``/``""`` fold to "no session"; a caller-supplied string
        that happens to equal ADK's own placeholder is an ordinary,
        distinct session id.
        """
        literal_unknown = mapping.event_thought_id(
            app_name="app1",
            user_id="user1",
            session_id="__unknown_session_id__",
            event_id="ev1",
        )
        no_session = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id=None, event_id="ev1"
        )
        assert literal_unknown == "39cca607-6a6e-5e91-bb85-b63a7f805c45"
        assert literal_unknown != no_session

    def test_a_colon_in_the_session_id_does_not_collide_with_one_in_the_event_id(self) -> None:
        """Expected: ``"a:b"`` + ``"c"`` and ``"a"`` + ``"b:c"`` derive distinct ids.

        Source: the adapter's documented identity scheme -- frozen JSON
        encoding, chosen precisely because a colon-joined string would
        collide on this pair.
        """
        first = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="a:b", event_id="c"
        )
        second = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id="a", event_id="b:c"
        )
        assert first == "058cd005-a0b2-57bf-8fa9-2be346b583a0"
        assert second == "79dbbb4b-12ba-5f7b-b6b9-92d9748d3537"
        assert first != second

    def test_a_non_ascii_vector(self) -> None:
        """Expected: the committed vector for a non-ASCII scope, session and event id.

        Source: the adapter's documented identity scheme -- the frozen
        JSON encoding keeps non-ASCII characters literal (``ensure_ascii=
        False``); escaping them to ``\\uXXXX`` first would hash a
        different byte string and so land on a different id. This vector
        is a one-way door once released, the same as every other one
        here.
        """
        assert (
            mapping.event_thought_id(
                app_name="app-é", user_id="user-日本語", session_id="s-émoji-🎉", event_id="ev-ñ"
            )
            == "17deddf2-97e4-5485-a76c-0f849b69efca"
        )


class TestEntryThoughtIdVectors:
    """Expected: the committed entry vector is reproduced exactly.

    Source: the adapter's documented identity scheme (entry key shape:
    ``["entry", app_name, user_id, entry_key]``).
    """

    def test_entry_vector(self) -> None:
        """Expected: Entry vector.

        Source: the adapter's documented identity scheme (entry key shape: ``["entry", app_name,
        user_id, entry_key]``).
        """
        assert (
            mapping.entry_thought_id(app_name="app1", user_id="user1", entry_key="entry1")
            == "ecbeaa90-b9e1-5fd5-a1dd-5a7504002241"
        )

    def test_a_non_ascii_vector(self) -> None:
        """Expected: A non ascii vector.

        Source: the adapter's documented identity scheme (entry key shape: ``["entry", app_name,
        user_id, entry_key]``).
        """
        assert (
            mapping.entry_thought_id(
                app_name="app-é", user_id="user-日本語", entry_key="entry-ñ-🎉"
            )
            == "45909610-cf0b-5cf2-b8f8-5b30805a3cba"
        )

    def test_event_and_entry_namespaces_never_collide(self) -> None:
        """Expected: an event and an entry sharing scope and a matching key derive different ids.

        Source: the adapter's documented identity scheme -- the literal
        ``"event"``/``"entry"`` tag is the first element of the key, so
        the two families can never alias even with an identical
        remaining key.
        """
        event_id = mapping.event_thought_id(
            app_name="app1", user_id="user1", session_id=None, event_id="shared-key"
        )
        entry_id = mapping.entry_thought_id(
            app_name="app1", user_id="user1", entry_key="shared-key"
        )
        assert event_id != entry_id


class TestFallbackIdVectors:
    """Expected: each committed fallback-id vector is reproduced exactly.

    Source: the adapter's documented fallback-id scheme: the first 32 hex
    digits of the sha256 of the frozen JSON array, deliberately not a
    colon-joined string.
    """

    def test_fallback_event_id_vector(self) -> None:
        """Expected: Fallback event id vector.

        Source: the adapter's documented fallback-id scheme: the first 32 hex digits of the
        sha256 of the frozen JSON array, deliberately not a colon-joined string.
        """
        assert (
            mapping.fallback_event_id(
                author="alice", timestamp=1759999999.123, role="user", text_parts=["hello", "world"]
            )
            == "001b70184bb7ecdc22709e978761e553"
        )

    def test_fallback_event_id_hashes_an_empty_string_author_literally(self) -> None:
        """Expected: an empty-string author hashes as ``""``, not as ``None``.

        Source: the adapter's documented fallback-id scheme hashes the
        formula's inputs exactly as given -- ADK declares ``author: str
        = ''``, so an empty string is a real, distinct input value, not
        a synonym for "no author". This vector is a one-way door once
        released, the same as every other one here.
        """
        assert (
            mapping.fallback_event_id(
                author="", timestamp=1759999999.123, role="user", text_parts=["hello", "world"]
            )
            == "74228b79f27af214c417e336acce6c54"
        )
        assert mapping.fallback_event_id(
            author="", timestamp=1759999999.123, role="user", text_parts=["hello", "world"]
        ) != mapping.fallback_event_id(
            author=None, timestamp=1759999999.123, role="user", text_parts=["hello", "world"]
        )

    def test_fallback_entry_key_vector(self) -> None:
        """Expected: Fallback entry key vector.

        Source: the adapter's documented fallback-id scheme: the first 32 hex digits of the
        sha256 of the frozen JSON array, deliberately not a colon-joined string.
        """
        assert (
            mapping.fallback_entry_key(
                author="alice",
                timestamp="2026-01-01",
                role="user",
                text_parts=["hello"],
                custom_metadata_json=None,
            )
            == "37ffa861ce280bdbb9ca42f40a23d5cb"
        )

    def test_a_non_ascii_fallback_event_id_vector(self) -> None:
        """Expected: A non ascii fallback event id vector.

        Source: the adapter's documented fallback-id scheme: the first 32 hex digits of the
        sha256 of the frozen JSON array, deliberately not a colon-joined string.
        """
        assert (
            mapping.fallback_event_id(
                author="author-é", timestamp=1.0, role="role-日", text_parts=["text-🎉"]
            )
            == "c1b821386a5b3ec6fffa58a498f5f5c9"
        )

    def test_entry_custom_metadata_key_order_does_not_change_the_fallback_key(self) -> None:
        """Expected: non-ASCII custom metadata, two insertion orders, the same fallback key.

        Source: the storage codec sorts keys before hashing
        (``sort_keys=True``), so a caller's own dict insertion order
        must never matter; this is also the exact ``custom_metadata_json``
        committed for this value, with its non-ASCII characters literal
        and compact (no-space) separators -- any one of those surviving
        unpinned would make this vector a different kind of one-way door.
        """
        first_order = mapping.encode_custom_metadata({"ñame": "café", "zürich": "日本"})
        second_order = mapping.encode_custom_metadata({"zürich": "日本", "ñame": "café"})
        assert first_order == second_order == '{"zürich":"日本","ñame":"café"}'
        assert (
            mapping.fallback_entry_key(
                author=None,
                timestamp=None,
                role=None,
                text_parts=["x"],
                custom_metadata_json=first_order,
            )
            == mapping.fallback_entry_key(
                author=None,
                timestamp=None,
                role=None,
                text_parts=["x"],
                custom_metadata_json=second_order,
            )
            == "bb044c9eecb8ebba096d67e5d0c74645"
        )

    def test_fallback_event_id_does_not_collide_on_a_colon_split_differently(self) -> None:
        """Expected: ``author="a:b", role="c"`` and ``author="a", role="b:c"`` derive distinct ids.

        Source: the adapter's documented fallback-id scheme -- the same
        separator-collision concern the identity key itself avoids.
        """
        first = mapping.fallback_event_id(author="a:b", timestamp=1.0, role="c", text_parts=["x"])
        second = mapping.fallback_event_id(author="a", timestamp=1.0, role="b:c", text_parts=["x"])
        assert first != second

    def test_a_naive_colon_joined_fallback_would_have_collided_on_the_same_pair(self) -> None:
        """A reference counter-implementation, kept only to document the rejected design.

        Expected: the naive scheme this module's docstring says is
        deliberately avoided really does collide on the pair the
        previous test shows the real one keeps apart -- the real
        implementation's distinctness is not accidental.
        Source: the adapter's documented identity scheme's own stated
        reason for using frozen JSON instead of a colon-joined string.
        """

        def _naive(author: str, role: str) -> str:
            return f"{author}:{role}"

        assert _naive("a:b", "c") == _naive("a", "b:c")
