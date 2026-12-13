"""A LangGraph ``BaseStore`` backed by an Engrava store.

Install with the ``langgraph`` extra::

    pip install "engrava-integrations[langgraph]"

Usage::

    from engrava_integrations.langgraph import EngravaStore

    with EngravaStore.open("engrava.yaml") as store:
        # pass `store` to graph.compile(store=...) or create_react_agent(..., store=...)
        ...

See the project README for the full usage guide, including the lifecycle
and trust-boundary contract, what a value keeps, and every documented
difference from LangGraph's own ``InMemoryStore``.
"""

from __future__ import annotations

try:
    import langgraph.store.base  # noqa: F401
except ImportError as exc:  # pragma: no cover -- exercised only without the extra installed
    msg = (
        "engrava_integrations.langgraph requires langgraph-checkpoint. "
        'Install it with: pip install "engrava-integrations[langgraph]"'
    )
    raise ImportError(msg) from exc

from engrava_integrations.langgraph._errors import (
    InvalidStoreOperationError,
    StoreClosedError,
    StoreDiedError,
    StoreOnEventLoopError,
    StoreReentryError,
    StoreWriteVetoedError,
    UnsupportedStoreConfigurationError,
)
from engrava_integrations.langgraph._store import EngravaStore

__all__ = [
    "EngravaStore",
    "InvalidStoreOperationError",
    "StoreClosedError",
    "StoreDiedError",
    "StoreOnEventLoopError",
    "StoreReentryError",
    "StoreWriteVetoedError",
    "UnsupportedStoreConfigurationError",
]
