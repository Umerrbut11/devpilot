"""The model client: one OpenAI-compatible /chat/completions call with tools, plus retries.

The assistant message is returned exactly as the provider sent it and is sent back unchanged in the next request.
That matters: Gemini 3 attaches hidden "thought signatures" to tool calls and refuses the next turn without them.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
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
    model: str = ""  # the model that answered (may be a fallback)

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
    SWITCH_STATUS = {404: "not available", 429: "over its free limit", 503: "overloaded"}  # try the next model at once

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        retries: int = 4,
        notify: Callable[[str], None] | None = None,
        timeout_s: float | None = None,
    ):
        self.settings = settings
        self.retries = retries
        self.notify = notify or (lambda msg: print(msg, file=sys.stderr, flush=True))
        self.client = client or httpx.Client(timeout=httpx.Timeout(timeout_s or settings.timeout_s, connect=15.0))
        self.models = [settings.model, *settings.fallback_models]
        self.current = 0  # stays on the model that last worked

    @property
    def model(self) -> str:
        return self.models[self.current]

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Reply:
        body: dict[str, Any] = {"messages": messages}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        headers = {"Authorization": f"Bearer {self.settings.api_key}", "Content-Type": "application/json"}
        url = f"{self.settings.base_url}/chat/completions"
        name = self.settings.provider
        delay, attempt = 2.0, 0
        while True:
            body["model"] = self.model
            try:
                r = self.client.post(url, json=body, headers=headers)
            except httpx.TimeoutException as err:
                if attempt >= self.retries:
                    raise LLMError(
                        f"{name} did not answer in time ({err.__class__.__name__}). "
                        "Check your internet connection, or try again in a minute."
                    ) from err
                reason = "no answer in time"
            except httpx.HTTPError as err:
                if attempt >= self.retries:
                    raise LLMError(f"Could not reach {name}: {err}") from err
                reason = f"connection problem ({err.__class__.__name__})"
            else:
                if r.status_code == 200:
                    data = r.json()
                    try:
                        message = data["choices"][0]["message"]
                    except (KeyError, IndexError, TypeError) as err:
                        raise LLMError(f"Unexpected answer from {name}: {str(data)[:300]}") from err
                    message.setdefault("role", "assistant")
                    return Reply(message=message, usage=data.get("usage") or {}, model=self.model)
                if r.status_code in self.SWITCH_STATUS and self.current + 1 < len(self.models):
                    nxt = self.models[self.current + 1]
                    self.notify(f"  ... {self.model} is {self.SWITCH_STATUS[r.status_code]}; switching to {nxt}")
                    self.current += 1
                    continue
                if r.status_code not in self.RETRY_STATUS or attempt >= self.retries:
                    hint = " (free-tier limit reached: wait a minute)" if r.status_code == 429 else ""
                    if r.status_code == 503:
                        hint = " (all models are busy: try again in a few minutes)"
                    raise LLMError(f"{name} answered HTTP {r.status_code}{hint}: {r.text[:400]}")
                retry_after = r.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    delay = max(delay, min(float(retry_after), 60.0))
                reason = "rate limit reached" if r.status_code == 429 else f"server busy (HTTP {r.status_code})"
            attempt += 1
            self.notify(f"  ... {self.model}: {reason}; waiting {delay:.0f} s and retrying ({attempt}/{self.retries})")
            time.sleep(delay)
            delay = min(delay * 2, 60.0)
