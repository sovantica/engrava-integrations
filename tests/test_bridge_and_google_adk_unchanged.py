"""The shared bridge and the Google ADK adapter's public surface stay unchanged.

Expected: the shared bridge module's own public names, and the Google
ADK adapter's own ``__all__``, equal exactly the sets pinned below.
Source: this repository's documented contract -- the shared bridge's
public classes and the Google ADK adapter's public names are pinned,
so a change made for another adapter that alters either fails here.
``tests/test_openai_adapter_unchanged.py`` already covers the shared
mapping module (every module-level constant, public and private) and
the OpenAI adapter's own surface; this file covers the two pieces
that file does not: the shared bridge, and the Google ADK adapter.
"""

from __future__ import annotations

from engrava_integrations import _bridge, google_adk


def test_bridge_public_names_are_unchanged() -> None:
    """Expected: the shared bridge's own public names are unchanged.

    The bridge has no module-level constants worth comparing by value
    (unlike the shared mapping module); what every adapter depends on
    is that these exact names still exist and are still the same kind
    of object (a class), not any particular value.

    Source: this file's own documented contract.
    """
    expected_classes = {
        "Bridge",
        "BridgeClosedError",
        "BridgeDiedError",
        "BridgeOnEventLoopError",
        "BridgeReentryError",
    }
    for name in expected_classes:
        assert hasattr(_bridge, name), f"{name} is missing from engrava_integrations._bridge"
        assert isinstance(getattr(_bridge, name), type), f"{name} is no longer a class"
    # No unexpected new public class DEFINED IN this module either (as
    # opposed to one merely imported into its namespace, like Generic
    # or TypeVar) -- a name added here is as much a scope change as one
    # removed.
    actual_classes = {
        name
        for name in dir(_bridge)
        if not name.startswith("_")
        and isinstance(value := getattr(_bridge, name), type)
        and value.__module__ == _bridge.__name__
    }
    assert actual_classes == expected_classes


def test_google_adk_public_all_is_unchanged() -> None:
    """Expected: the Google ADK adapter's own __all__ is unchanged.

    Source: this file's own documented contract.
    """
    assert google_adk.__all__ == [
        "EngravaMemoryService",
        "InvalidMemoryEntryError",
        "InvalidMemoryEventError",
        "LifecycleOnEventLoopError",
        "MemoryServiceClosedError",
        "MemoryServiceDiedError",
        "MemoryServiceReentryError",
        "MemoryWriteVetoedError",
    ]


def test_every_google_adk_public_name_is_still_exported() -> None:
    """Expected: every name google_adk.__all__ promises is still importable from it.

    Source: this file's own documented contract.
    """
    for name in google_adk.__all__:
        assert hasattr(google_adk, name)
