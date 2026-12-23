"""Test helpers: a scripted fake model (no API key, no network) and a small sample project with a real bug."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from devpilot.llm import Reply, Usage
from devpilot.memory import Memory, RunLog
from devpilot.tools import Workspace


def call(name: str, cid: str = "c1", **args: Any) -> dict[str, Any]:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def say(text: str = "", *calls: dict[str, Any], extra: dict[str, Any] | None = None) -> Reply:
    msg: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        msg["tool_calls"] = list(calls)
    if extra:
        msg.update(extra)
    return Reply(message=msg, usage={"prompt_tokens": 10, "completion_tokens": 5})


class FakeModel:
    """Plays back scripted replies and records every request it got."""

    def __init__(self, *replies: Reply):
        self.replies = list(replies)
        self.requests: list[tuple[list[dict[str, Any]], list[str]]] = []

    def complete(self, messages, tools):
        self.requests.append(([dict(m) for m in messages], [t["function"]["name"] for t in tools]))
        if not self.replies:
            return say("Done (script ended).")
        return self.replies.pop(0)


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "from calc import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8"
    )
    (tmp_path / ".env").write_text("API_KEY=sk-supersecretvalue1234567890\n", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "notes.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "-c", "user.email=t@t", "-c", "user.name=t", "add", "calc.py", "test_calc.py"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], cwd=tmp_path, check=True)
    return tmp_path


@pytest.fixture()
def answers() -> list[bool]:
    """Scripted answers to DevPilot's yes/no questions (empty = always no)."""
    return []


@pytest.fixture()
def ws(project: Path, answers: list[bool]) -> Workspace:
    asked: list[str] = []

    def ask(q: str) -> bool:
        asked.append(q)
        return answers.pop(0) if answers else False

    w = Workspace(root=project, ask=ask)
    w.asked = asked  # type: ignore[attr-defined]
    return w


@pytest.fixture()
def kit(project: Path, ws: Workspace):
    return ws, Memory(project), RunLog(project, "test"), Usage()
