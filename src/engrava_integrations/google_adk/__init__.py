"""A Google ADK ``BaseMemoryService`` backed by an Engrava store.

Install with the ``google-adk`` extra::

    pip install "engrava-integrations[google-adk]"

Usage::

    from engrava_integrations.google_adk import EngravaMemoryService

    with EngravaMemoryService.open("engrava.yaml") as memory_service:
        # pass `memory_service` to Runner(..., memory_service=memory_service)
        ...

See the project README for the full usage guide, including what a memory
keeps, the scope and trust boundary, idempotence, and the embedding
posture semantic search needs.
"""

from __future__ import annotations

try:
    import google.adk  # noqa: F401
except ImportError as exc:  # pragma: no cover -- exercised only without the extra installed
    msg = (
        "engrava_integrations.google_adk requires the Google ADK. "
        'Install it with: pip install "engrava-integrations[google-adk]"'
    )
    raise ImportError(msg) from exc

from engrava_integrations.google_adk._errors import (
    InvalidMemoryEntryError,
    InvalidMemoryEventError,
    LifecycleOnEventLoopError,
    MemoryServiceClosedError,
    MemoryServiceDiedError,
    MemoryServiceReentryError,
    MemoryWriteVetoedError,
)
from engrava_integrations.google_adk._service import EngravaMemoryService

__all__ = [
    "EngravaMemoryService",
    "InvalidMemoryEntryError",
    "InvalidMemoryEventError",
    "LifecycleOnEventLoopError",
    "MemoryServiceClosedError",
    "MemoryServiceDiedError",
    "MemoryServiceReentryError",
    "MemoryWriteVetoedError",
]
