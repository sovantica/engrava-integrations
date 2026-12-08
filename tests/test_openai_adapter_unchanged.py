"""The OpenAI Agents SDK session adapter's public surface and mapping change only deliberately.

Expected: its ``__all__``, its public symbol names, and the OpenAI
adapter's own mapping constants equal exactly what they were on
``release/v0.1.0`` before the later adapters' work began, with one deliberate
addition: ``SessionWriteVetoedError``, which ``clear_session`` raises when the
store refuses one of its deletes.
Source: the later adapters' documented scope (no change to the OpenAI
adapter's behaviour or its mapping), and the one deliberate change since:
``clear_session``'s contract for a refused delete.
"""

from __future__ import annotations

import re

from engrava_integrations import _mapping as shared_mapping
from engrava_integrations import openai_agents


def test_public_all_is_unchanged() -> None:
    """Expected: Public all is the release-branch baseline plus SessionWriteVetoedError.

    Source: this file's own documented contract.
    """
    assert openai_agents.__all__ == [
        "EngravaSession",
        "EngravaSessionStore",
        "InvalidSessionIdError",
        "LifecycleOnEventLoopError",
        "SessionReentryError",
        "SessionStoreClosedError",
        "SessionStoreDiedError",
        "SessionWriteVetoedError",
    ]


def test_every_public_name_is_still_exported() -> None:
    """Expected: Every public name is still exported.

    Source: this file's own documented contract.
    """
    for name in openai_agents.__all__:
        assert hasattr(openai_agents, name)


def _compiled_view(pattern: re.Pattern[str]) -> tuple[str, int]:
    """A compiled regex as the two things that decide what it matches: pattern and flags."""
    return (pattern.pattern, pattern.flags)


def test_mapping_constants_are_unchanged() -> None:
    """Expected: Mapping constants are unchanged.

    Every module-level constant of the shared mapping module, public and
    private alike, compared by name and value -- so a changed, added or
    removed constant fails, not only a change to the four the OpenAI
    adapter's own records carry directly. A compiled regex is compared by
    both its pattern and its flags, against an independently compiled
    expected one: a flags-only change (``re.ASCII``, say) changes what it
    matches as surely as a pattern change does.

    Source: this file's own documented contract.
    """
    constants = {
        name: _compiled_view(value) if isinstance(value, re.Pattern) else value
        for name, value in vars(shared_mapping).items()
        if name.lstrip("_").isupper()
    }
    assert constants == {
        "MAPPING_VERSION": 1,
        "NAMESPACE_KEY": "engrava_integrations",
        "SESSION_ITEM_KIND": "openai_agents_session_item",
        "SOURCE_LABEL": "openai-agents-session",
        "_ESSENCE_MAX_LENGTH": 200,
        "_ESSENCE_FALLBACK": "session item",
        "_WHITESPACE_RE": _compiled_view(re.compile(r"\s+")),
        "_REPLACEMENT_CHAR": "\ufffd",
        "SESSION_ITEMS_WHERE_SQL": (
            "json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
            "AND json_extract(metadata_json, '$.engrava_integrations.session_id') = ? "
            "AND json_extract(metadata_json, '$.engrava_integrations.thought_id') = thought_id"
        ),
        "ORDER_JSON_EXPR": "json_extract(metadata_json, '$.engrava_integrations.order')",
        "ALL_SESSION_ITEMS_WHERE_SQL": (
            "json_extract(metadata_json, '$.engrava_integrations.kind') = ? "
            "AND json_extract(metadata_json, '$.engrava_integrations.thought_id') = thought_id"
        ),
    }
