"""The model client: one OpenAI-compatible /chat/completions call with tools, plus retries.

The assistant message is returned exactly as the provider sent it and is sent back unchanged in the next request.
That matters: Gemini 3 attaches hidden "thought signatures" to tool calls and refuses the next turn without them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .config import Settings


class LLMError(Exception):
    pass


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    def add(self, raw: dict[str, Any] | None) -> None:
        self.calls += 1
        if raw:
            self.prompt_tokens += int(raw.get("prompt_tokens") or 0)
            self.completion_tokens += int(raw.get("completion_tokens") or 0)


@dataclass
class Reply:
    message: dict[str, Any]  # the assistant message, unchanged
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.message.get("content") or ""

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        return self.message.get("tool_calls") or []


class ChatModel(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply: ...


class OpenAICompatibleModel:
    RETRY_STATUS = {408, 429, 500, 502, 503, 504}

    def __init__(self, settings: Settings, client: httpx.Client | None = None, retries: int = 4):
        self.settings = settings
        self.retries = retries
        self.client = client or httpx.Client(timeout=settings.timeout_s)

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        body: dict[str, Any] = {"model": self.settings.model, "messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json"}
        url = f"{self.settings.base_url}/chat/completions"
        delay = 2.0
        for attempt in range(self.retries + 1):
            try:
                r = self.client.post(url, json=body, headers=headers)
            except httpx.HTTPError as err:
                if attempt == self.retries:
                    raise LLMError(f"Could not reach {self.settings.provider}: {err}") from err
            else:
                if r.status_code == 200:
                    data = r.json()
                    try:
                        message = data["choices"][0]["message"]
                    except (KeyError, IndexError, TypeError) as err:
                        raise LLMError(f"Unexpected answer from {self.settings.provider}: {str(data)[:300]}") from err
                    message.setdefault("role", "assistant")
                    return Reply(message=message, usage=data.get("usage") or {})
                if r.status_code not in self.RETRY_STATUS or attempt == self.retries:
                    hint = " (free-tier limit reached: wait a minute)" if r.status_code == 429 else ""
                    raise LLMError(f"{self.settings.provider} answered HTTP {r.status_code}{hint}: {r.text[:400]}")
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(float(retry_after), 60.0))
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
        raise LLMError("unreachable")  # pragma: no cover
