"""``EngravaSessionStore``'s public surface is lifecycle and ``session()`` only."""

from __future__ import annotations

from engrava_integrations.openai_agents import EngravaSessionStore

_EXPECTED_NON_DUNDER_PUBLIC_NAMES = {"open", "close", "session"}
_EXPECTED_CONTEXT_MANAGER_DUNDERS = {"__enter__", "__exit__"}
_FORBIDDEN_ASYNC_LIFECYCLE_NAMES = {"aopen", "aclose", "__aenter__", "__aexit__"}


def test_public_surface_is_lifecycle_and_session_only() -> None:
    """Every operation that touches the store is private; only lifecycle and ``session()`` are not.

    Checked against the class's own namespace (``vars``), not ``dir()``, so
    inherited ``object`` members never participate -- this is a claim about
    what *this* class adds to its public surface, not about every attribute
    an instance happens to respond to. Lifecycle is synchronous only --
    there is no ``aopen``, no ``aclose``, and no ``async with``.
    """
    own_names = set(vars(EngravaSessionStore))
    non_dunder_public = {name for name in own_names if not name.startswith("_")}
    assert non_dunder_public == _EXPECTED_NON_DUNDER_PUBLIC_NAMES
    assert own_names >= _EXPECTED_CONTEXT_MANAGER_DUNDERS
    assert own_names.isdisjoint(_FORBIDDEN_ASYNC_LIFECYCLE_NAMES)
