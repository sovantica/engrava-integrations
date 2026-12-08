"""An OpenAI Agents SDK ``Session`` backed by an Engrava store.

Install with the ``openai-agents`` extra::

    pip install "engrava-integrations[openai-agents]"

Usage::

    from engrava_integrations.openai_agents import EngravaSessionStore

    with EngravaSessionStore.open("engrava.yaml") as store:
        session = store.session("thread-123")
        # pass `session` to agents.Runner.run(..., session=session)

See the project README for the full usage guide, including the ordering,
read-wait, cancellation and retention trade-offs this adapter makes.
"""

from __future__ import annotations

try:
    import agents  # noqa: F401
except ImportError as exc:  # pragma: no cover -- exercised only without the extra installed
    msg = (
        "engrava_integrations.openai_agents requires the OpenAI Agents SDK. "
        'Install it with: pip install "engrava-integrations[openai-agents]"'
    )
    raise ImportError(msg) from exc

from engrava_integrations.openai_agents._errors import (
    InvalidSessionIdError,
    LifecycleOnEventLoopError,
    SessionReentryError,
    SessionStoreClosedError,
    SessionStoreDiedError,
    SessionWriteVetoedError,
)
from engrava_integrations.openai_agents._session import EngravaSession
from engrava_integrations.openai_agents._store import EngravaSessionStore

__all__ = [
    "EngravaSession",
    "EngravaSessionStore",
    "InvalidSessionIdError",
    "LifecycleOnEventLoopError",
    "SessionReentryError",
    "SessionStoreClosedError",
    "SessionStoreDiedError",
    "SessionWriteVetoedError",
]
