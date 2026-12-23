"""The agent loop: goal -> plan -> (reason -> call a tool -> read the result) x N -> result.

Context management: tool outputs are clipped when they come in, and once the conversation grows past a budget the
oldest tool results are shortened (the plan, the goal and the latest steps always stay whole).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .llm import ChatModel, Usage
from .memory import Memory, RunLog
from .tools import SCHEMAS, ToolError, Workspace

CONTEXT_BUDGET = 120_000  # characters of conversation kept in full (roughly 30k tokens)
KEEP_RECENT = 6  # newest tool results never shortened


@dataclass
class AgentSpec:
    name: str
    role: str  # system prompt
    tools: list[str]


@dataclass
class AgentResult:
    agent: str
    text: str
    steps: int
    finished: bool
    tool_calls: list[str] = field(default_factory=list)


def compact(messages: list[dict[str, Any]], budget: int = CONTEXT_BUDGET) -> int:
    """Shorten the oldest tool results until the conversation fits the budget. Returns how many were shortened."""
    size = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    shortened = 0
    for i in tool_idx[:-KEEP_RECENT] if len(tool_idx) > KEEP_RECENT else []:
        if size <= budget:
            break
        content = messages[i].get("content") or ""
        if len(content) > 300:
            short = content[:200] + f"\n[older result shortened by DevPilot to save room: {len(content)} chars]"
            size -= len(content) - len(short)
            messages[i] = {**messages[i], "content": short}
            shortened += 1
    return shortened


def coerce_args(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Models sometimes send "False" or "5" as text. Convert to the type in the tool's schema, because Python treats
    any non-empty text as True (found in a real run: git_diff(staged="False") looked at the wrong changes)."""
    props = SCHEMAS[name]["function"]["parameters"]["properties"]
    out = dict(args)
    for key, value in args.items():
        kind = props.get(key, {}).get("type")
        if kind == "boolean" and isinstance(value, str):
            low = value.strip().lower()
            if low not in ("true", "false", "1", "0", "yes", "no", ""):
                raise ToolError(f"'{key}' must be true or false")
            out[key] = low in ("true", "1", "yes")
        elif kind == "integer" and isinstance(value, (str, float)) and not isinstance(value, bool):
            try:
                out[key] = int(float(value))
            except ValueError as err:
                raise ToolError(f"'{key}' must be a whole number") from err
    return out


class Agent:
    def __init__(
        self,
        spec: AgentSpec,
        model: ChatModel,
        ws: Workspace,
        memory: Memory,
        log: RunLog,
        usage: Usage,
        max_steps: int = 25,
        echo: Callable[[str], None] = print,
    ):
        self.spec, self.model, self.ws, self.memory, self.log = spec, model, ws, memory, log
        self.usage, self.max_steps, self.echo = usage, max_steps, echo

    def _call_tool(self, name: str, args: dict[str, Any]) -> str:
        if name not in self.spec.tools:
            raise ToolError(f"tool '{name}' is not available to the {self.spec.name}")
        if name == "remember":
            return self.memory.add(args.get("note", ""))
        fn = getattr(self.ws, name)
        try:
            return str(fn(**coerce_args(name, args)))
        except TypeError as err:
            raise ToolError(f"wrong arguments for {name}: {err}") from err

    def run(self, goal: str) -> AgentResult:
        system = (
            f"{self.spec.role}\n\nProject memory (facts saved in earlier runs):\n{self.memory.as_prompt()}\n\n"
            "Work like this: first write a short numbered PLAN (3-6 steps). Then use the tools step by step. "
            "Look before you change: read the relevant code and reproduce the problem first. Keep changes minimal. "
            "When you learn a lasting fact about this project, save it with the remember tool. "
            "Finish with a final answer and no tool call."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": goal}]
        tools = [SCHEMAS[t] for t in self.spec.tools]
        calls: list[str] = []
        for step in range(1, self.max_steps + 1):
            if (n := compact(messages)) > 0:
                self.log.event("compact", agent=self.spec.name, shortened=n)
            reply = self.model.complete(messages, tools)
            self.usage.add(reply.usage)
            self.log.event(
                "model",
                agent=self.spec.name,
                step=step,
                text=reply.text[:2000],
                tool_calls=[c.get("function", {}).get("name") for c in reply.tool_calls],
                usage=reply.usage,
            )
            messages.append(reply.message)  # unchanged: keeps provider fields such as thought signatures
            if reply.text.strip():
                self.echo(f"[{self.spec.name}] {reply.text.strip()}")
            if not reply.tool_calls:
                return AgentResult(self.spec.name, reply.text.strip(), step, True, calls)
            for call in reply.tool_calls:
                fn = call.get("function", {})
                name = fn.get("name", "")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                    if not isinstance(args, dict):
                        raise ValueError("arguments must be an object")
                except ValueError as err:
                    result, error = f"ERROR: could not read the arguments: {err}", True
                else:
                    self.echo(f"  -> {name}({', '.join(f'{k}={str(v)[:60]!r}' for k, v in args.items())})")
                    try:
                        result, error = self._call_tool(name, args), False
                    except ToolError as err:
                        result, error = f"ERROR: {err}", True
                calls.append(name)
                self.log.event(
                    "tool", agent=self.spec.name, name=name, args=fn.get("arguments"), error=error, result=result[:3000]
                )
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        messages.append(
            {
                "role": "user",
                "content": "You have used all your steps. Give your final answer now, "
                "including what is still unfinished. Do not call tools.",
            }
        )
        reply = self.model.complete(messages, [])
        self.usage.add(reply.usage)
        self.log.event("model", agent=self.spec.name, step=self.max_steps + 1, text=reply.text[:2000], tool_calls=[])
        return AgentResult(self.spec.name, reply.text.strip(), self.max_steps, False, calls)
