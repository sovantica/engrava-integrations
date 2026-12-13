"""A scripted ``BaseLlm`` test double: no network, deterministic responses.

Each call to ``generate_content_async`` pops the next scripted
``LlmResponse`` and records the ``LlmRequest`` it was given, so a test
can assert on exactly what the model saw (including any memory text
``preload_memory`` inserted) and script exactly what it answers,
including a tool call.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from google.adk.models.base_llm import BaseLlm

# A real (not TYPE_CHECKING-only) import: this is a pydantic model field's
# annotation, and pydantic must resolve it to a real class at class-
# definition time, not merely a string, to build the model's validator.
from google.adk.models.llm_request import LlmRequest  # noqa: TC002
from google.adk.models.llm_response import LlmResponse
from google.genai import types

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


def text_response(text: str) -> LlmResponse:
    """A scripted turn: the model answers with one plain text part."""
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


def function_call_response(name: str, args: dict[str, object], call_id: str) -> LlmResponse:
    """A scripted turn: the model calls a function tool."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(function_call=types.FunctionCall(name=name, args=args, id=call_id))],
        )
    )


class ScriptedLlm(BaseLlm):
    """Pops one scripted :class:`LlmResponse` per call; records every request it received."""

    model: str = "scripted-test-double"
    # Pydantic model fields, not bare class attributes: pydantic gives each
    # instance its own copy of a mutable default, so this is not the
    # shared-mutable-default footgun RUF012 otherwise warns about.
    responses: list[LlmResponse] = []  # noqa: RUF012
    captured_requests: list[LlmRequest] = []  # noqa: RUF012

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        del stream
        self.captured_requests.append(llm_request)
        yield self.responses.pop(0)
