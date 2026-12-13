"""A minimal scripted chat model for ``create_react_agent`` runs, cycling through fixed responses.

``langchain_core``'s own ``FakeMessagesListChatModel`` does the response
cycling already, but its inherited ``bind_tools`` is unimplemented
(raises ``NotImplementedError``) -- ``create_react_agent`` always calls
it once at construction. This subclass only adds a trivial override
(the tool schemas themselves are not used by anything in this fixture,
since the scripted responses already carry their tool calls verbatim).
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel


class ScriptedChatModel(FakeMessagesListChatModel):
    """Cycles through ``responses`` (inherited); ``bind_tools`` is a no-op returning self."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        return self
