"""Model boundary. No provider receives a presentation adapter or a runtime handle."""

from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, Self

from pydantic import Field, model_validator

from numen.contracts import Identifier, Intention, Record, SchemaVersion


class Message(Record):
    role: Literal["system", "user"]
    content: str = Field(min_length=1, max_length=8192)


class LLMRequest(Record):
    schema_version: SchemaVersion = 1
    run_id: Identifier
    turn_id: Identifier
    character_id: Identifier
    messages: tuple[Message, ...] = Field(min_length=1, max_length=3)
    allowed_actions: tuple[Intention, ...] = Field(min_length=1, max_length=2)
    max_output_tokens: int = Field(ge=1, le=1024)


class LLMChunk(Record):
    schema_version: SchemaVersion = 1
    text: str | None = Field(default=None, min_length=1, max_length=4096)
    directive: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def exactly_one_fragment(self) -> Self:
        if (self.text is None) == (self.directive is None):
            raise ValueError("expected one text or directive fragment")
        return self


class LLMProvider(Protocol):
    def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]: ...


class FakeLLM:
    """Play one script per request in a cycle. Disable dialogue capture for the CLI."""

    def __init__(self, *scripts: Sequence[LLMChunk], capture: bool = True):
        if not scripts:
            raise ValueError("at least one script required")
        self.scripts = scripts
        self.capture = capture
        self.requests: list[LLMRequest] = []
        self.request_count = 0

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        script = self.scripts[self.request_count % len(self.scripts)]
        self.request_count += 1
        if self.capture:
            self.requests.append(request)
        for chunk in script:
            yield chunk
