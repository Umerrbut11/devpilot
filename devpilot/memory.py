"""Memory (lasting notes about the project) and observability (a log of every run).

.devpilot/memory.md  - short facts the agents saved ("tests run with: python -m pytest -q"). Read at the start of
                       every run, so DevPilot remembers your project. You can edit or delete it.
.devpilot/runs/*.jsonl - one line per event (model call, tool call, result, tokens, time) for every run.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

MAX_NOTES = 60
SECRET_LIKE = re.compile(r"(api[_-]?key|secret|password|token)\s*[:=]|sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}", re.I)


class Memory:
    def __init__(self, root: Path):
        self.path = root / ".devpilot" / "memory.md"

    def notes(self) -> list[str]:
        if not self.path.is_file():
            return []
        return [ln[2:].strip() for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]

    def as_prompt(self) -> str:
        notes = self.notes()
        return "\n".join(f"- {n}" for n in notes) if notes else "(nothing saved yet)"

    def add(self, note: str) -> str:
        note = " ".join(str(note).split())[:300]
        if not note:
            return "nothing to save"
        if SECRET_LIKE.search(note):
            return "not saved: it looks like it contains a secret"
        notes = self.notes()
        if note.lower() in (n.lower() for n in notes):
            return "already remembered"
        notes = (notes + [note])[-MAX_NOTES:]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("# DevPilot project memory\n\n" + "".join(f"- {n}\n" for n in notes), encoding="utf-8")
        return "saved"


class RunLog:
    def __init__(self, root: Path, command: str):
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = root / ".devpilot" / "runs" / f"{stamp}-{command}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.event("start", command=command)

    def event(self, kind: str, **data: Any) -> None:
        row = {"t": round(time.monotonic() - self.t0, 2), "event": kind, **data}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str)[:20_000] + "\n")


def summarize_run(path: Path) -> str:
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tools = [r for r in rows if r["event"] == "tool"]
    end = next((r for r in reversed(rows) if r["event"] == "end"), {})
    lines = [
        f"Run {path.stem}",
        f"  steps: {sum(r['event'] == 'model' for r in rows)} model calls, {len(tools)} tool calls",
        f"  time: {rows[-1]['t'] if rows else 0} s, tokens in/out: {end.get('prompt_tokens', '?')}/"
        f"{end.get('completion_tokens', '?')}",
        "  tools used:",
    ]
    lines += [
        f"    {r['t']:>7}s  {r.get('agent', '')}: {r['name']}({str(r.get('args', ''))[:80]})"
        + ("  [error]" if r.get("error") else "")
        for r in tools
    ]
    return "\n".join(lines)
