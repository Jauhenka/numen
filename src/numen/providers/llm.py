"""Model boundary. No provider receives a presentation adapter or a runtime handle."""

import asyncio
import json
import os
import re
from collections.abc import AsyncIterator, Sequence
from typing import Literal, Protocol, Self

import httpx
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


class _ChatStream:
    """Shared bounded SSE protocol. Endpoints are selected by concrete providers."""

    def __init__(
        self,
        *,
        model: str = "default_model",
        thinking: bool = False,
        max_tokens: int = 1024,
        prompt_bytes: int = 8192,
        timeout_s: float = 60,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.:-]{0,127}", model):
            raise ValueError("expected a model alias")
        if not (
            1 <= max_tokens <= 1024 and 1 <= prompt_bytes <= 65536 and 0 < timeout_s <= 300
        ):
            raise ValueError("invalid inference limits")
        self.model = model
        self.max_tokens = max_tokens
        self.prompt_bytes = prompt_bytes
        self.thinking = thinking
        self.timeout_s = timeout_s
        self.transport = transport
        self.usage: tuple[int, int] | None = None

    def headers(self):
        return {"Accept-Encoding": "identity"}

    def options(self):
        return {"chat_template_kwargs": {"enable_thinking": self.thinking}}

    async def stream(self, request: LLMRequest) -> AsyncIterator[LLMChunk]:
        self.usage = None
        if sum(len(m.content.encode()) for m in request.messages) > self.prompt_bytes:
            raise ValueError("prompt exceeds byte budget")
        body = {
            "model": self.model,
            "messages": [m.model_dump() for m in request.messages],
            "max_tokens": min(request.max_output_tokens, self.max_tokens),
            **self.options(),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        async with (
            asyncio.timeout(self.timeout_s),
            httpx.AsyncClient(
                transport=self.transport,
                trust_env=False,
                follow_redirects=False,
                timeout=self.timeout_s,
            ) as client,
            client.stream("POST", self.url, json=body, headers=self.headers()) as response,
        ):
            response.raise_for_status()
            if response.headers.get("content-encoding", "identity") != "identity":
                raise ValueError("unsupported stream encoding")
            async for data in _events(response):
                if data == b"[DONE]":
                    return
                event = json.loads(data)
                if "error" in event:
                    raise ValueError("inference failed")
                if event.get("usage"):
                    usage = event["usage"]
                    self.usage = (int(usage["prompt_tokens"]), int(usage["completion_tokens"]))
                if not event["choices"]:
                    continue
                choice = event["choices"][0]
                delta = choice["delta"]
                if delta.get("tool_calls") or choice.get("finish_reason") not in (
                    None,
                    "stop",
                    "length",
                ):
                    raise ValueError("unsupported completion")
                if content := delta.get("content"):
                    yield LLMChunk(text=content)
            raise ValueError("truncated stream")


async def _events(response: httpx.Response) -> AsyncIterator[bytes]:
    """Expect one JSON data line per event. Bound incomplete lines too."""
    pending = b""
    total = 0
    async for block in response.aiter_bytes():
        total += len(block)
        if total > 2**21:
            raise ValueError("oversized response")
        lines = (pending + block).split(b"\n")
        pending = lines.pop()
        if len(pending) > 65536:
            raise ValueError("oversized fragment")
        for line in lines:
            if not line.strip() or line.startswith(b":"):
                continue
            if len(line) > 65536 or not line.startswith(b"data:"):
                raise ValueError("invalid event")
            yield line[5:].strip()


def loopback(base_url: str) -> str:
    match = re.fullmatch(
        r"http://(127\.0\.0\.1|localhost|\[::1\])(?::([0-9]{1,5}))?(?:/v1)?/?", base_url
    )
    if not match or not 1 <= int(match[2] or "80") <= 65535:
        raise ValueError("expected a loopback HTTP base URL")
    host = "127.0.0.1" if match[1] == "localhost" else match[1]
    return f"http://{host}:{match[2] or '80'}/v1"


class LocalLLM(_ChatStream):
    def __init__(self, *, base_url="http://127.0.0.1:8080/v1", **kwargs):
        super().__init__(**kwargs)
        self.url = loopback(base_url) + "/chat/completions"


class DeepSeekLLM(_ChatStream):
    url = "https://api.deepseek.com/chat/completions"

    def __init__(self, *, model="deepseek-flash", **kwargs):
        super().__init__(model=model, **kwargs)
        if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
            raise ValueError("set DEEPSEEK_API_KEY for the deepseek profile")

    def headers(self):
        return {
            **super().headers(),
            "Authorization": "Bearer " + os.environ["DEEPSEEK_API_KEY"].strip(),
        }

    def options(self):
        return {"thinking": {"type": "enabled" if self.thinking else "disabled"}}
