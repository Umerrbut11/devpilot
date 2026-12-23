"""Tools the agents can call, and the guardrails around them.

Guardrails:
- every path must stay inside the project folder (no "..", no absolute paths elsewhere, no symlink escapes);
- secret files (.env, keys, credentials) are never read, listed or edited;
- commands run without a shell (no pipes, no ";"), with a time limit; only well-known test/inspect commands run
  without asking, anything else needs your "y";
- every file edit shows a diff and needs your "y" (unless you passed --yes), and the original is backed up;
- tool output is cut to a size limit so one huge file cannot flood the model.
"""

from __future__ import annotations

import difflib
import fnmatch
import os
import re
import shlex
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_OUTPUT = 12_000  # characters returned to the model per tool call
SKIP_DIRS = {
    ".git",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    "dist",
    "build",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".devpilot",
    ".idea",
    ".vscode",
    ".next",
    "coverage",
    ".tox",
}
SECRET_PATTERNS = [
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "id_rsa*",
    "id_ed25519*",
    "*credentials*",
    "*secret*",
    ".devpilot.env",
    ".npmrc",
    ".pypirc",
    ".netrc",
]
SAFE_COMMANDS = [  # run without asking (read-only or test runners)
    ("pytest",),
    ("python", "-m", "pytest"),
    ("py", "-m", "pytest"),
    ("python3", "-m", "pytest"),
    ("npm", "test"),
    ("npm", "run", "test"),
    ("npm", "run", "lint"),
    ("npx", "vitest", "run"),
    ("npx", "tsc"),
    ("ruff", "check"),
    ("python", "-m", "ruff", "check"),
    ("git", "status"),
    ("git", "diff"),
    ("git", "log"),
    ("git", "show"),
    ("node", "--test"),
    ("go", "test"),
    ("cargo", "test"),
    ("mvn", "test"),
    ("dotnet", "test"),
]
# extra options a "safe" command may carry and still run without asking (everything else asks first):
# e.g. `git diff --output=FILE` writes anywhere and `pytest --basetemp=DIR` deletes DIR, so they must ask
SAFE_FLAGS = {
    "-q",
    "-qq",
    "-v",
    "-vv",
    "-x",
    "-s",
    "-k",
    "-m",
    "-r",
    "-ra",
    "-rA",
    "--tb",
    "--lf",
    "--ff",
    "--maxfail",
    "--no-header",
    "--color",
    "--stat",
    "--name-only",
    "--name-status",
    "--staged",
    "--cached",
    "--oneline",
    "-n",
    "--run",
    "--reporter",
    "--noEmit",
    "--statistics",
    "--quiet",
}
NEVER_COMMANDS = {
    "rm",
    "del",
    "rmdir",
    "rd",
    "format",
    "mkfs",
    "dd",
    "shutdown",
    "reboot",
    "curl",
    "wget",
    "powershell",
    "pwsh",
    "cmd",
    "bash",
    "sh",
    "sudo",
    "chmod",
    "chown",
    "scp",
    "ssh",
}


def clip(text: str, limit: int = MAX_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 2 // 3], text[-limit // 3 :]
    return f"{head}\n\n[... {len(text) - len(head) - len(tail)} characters cut by DevPilot ...]\n\n{tail}"


def is_secret(rel: str) -> bool:
    name = Path(rel).name.lower()
    return any(fnmatch.fnmatch(name, pat) for pat in SECRET_PATTERNS)


class ToolError(Exception):
    """Shown to the model as the tool's answer, so it can try something else."""


@dataclass
class Workspace:
    root: Path
    ask: Callable[[str], bool]  # asks the person; returns True for yes
    auto_yes: bool = False
    changed_files: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.root = self.root.resolve()

    # ---------- guardrails ----------
    def resolve(self, rel: str) -> Path:
        if not isinstance(rel, str) or not rel.strip():
            raise ToolError("path is empty")
        p = (self.root / rel.strip()).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"'{rel}' is outside the project folder; only files inside it can be used")
        rel_path = p.relative_to(self.root).as_posix()
        if ".git" in Path(rel_path).parts:
            raise ToolError("the .git folder is not available")
        if is_secret(rel_path):
            raise ToolError(f"'{rel}' looks like a secret file; DevPilot never opens it")
        return p

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    # ---------- tools ----------
    def list_files(self, path: str = ".", pattern: str = "*") -> str:
        base = self.resolve(path) if path not in ("", ".") else self.root
        if not base.is_dir():
            raise ToolError(f"'{path}' is not a folder")
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".git"))
            for f in sorted(filenames):
                rel = self.rel(Path(dirpath) / f)
                if fnmatch.fnmatch(f, pattern) and not is_secret(rel):
                    out.append(rel)
            if len(out) > 400:
                out.append("[... more files; narrow the folder or pattern ...]")
                break
        return "\n".join(out) or "(no files)"

    def read_file(self, path: str, start_line: int = 1, end_line: int | None = None) -> str:
        p = self.resolve(path)
        if not p.is_file():
            raise ToolError(f"'{path}' does not exist")
        if p.stat().st_size > 2_000_000:
            raise ToolError(f"'{path}' is too big to read (over 2 MB)")
        try:
            lines = p.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError as err:
            raise ToolError(f"'{path}' is not a text file") from err
        start = max(1, int(start_line or 1))
        end = min(len(lines), int(end_line) if end_line else len(lines))
        body = "\n".join(f"{i:5}| {lines[i - 1]}" for i in range(start, end + 1))
        return clip(f"{path} (lines {start}-{end} of {len(lines)})\n{body}")

    def search(self, pattern: str, path: str = ".", file_pattern: str = "*") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as err:
            raise ToolError(f"bad regular expression: {err}") from err
        hits: list[str] = []
        for rel in self.list_files(path, file_pattern).splitlines():
            p = self.root / rel
            if not p.is_file() or p.stat().st_size > 1_000_000:
                continue
            try:
                for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{rel}:{n}: {line.strip()[:200]}")
            except (UnicodeDecodeError, OSError):
                continue
            if len(hits) >= 200:
                hits.append("[... more matches; make the search more specific ...]")
                break
        return "\n".join(hits) or "(no matches)"

    def run_command(self, command: str, timeout_s: int = 300) -> str:
        try:
            argv = shlex.split(command, posix=os.name != "nt")
        except ValueError as err:
            raise ToolError(f"could not read the command: {err}") from err
        if os.name == "nt":  # Windows-style split keeps the quotes; remove them
            argv = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] == '"' else a for a in argv]
        if not argv:
            raise ToolError("empty command")
        if any(tok in command for tok in ("|", "&&", ";", ">", "<", "`", "$(")):
            raise ToolError("pipes, redirects and chained commands are not allowed; run one command")
        exe = Path(argv[0]).name.lower().removesuffix(".exe")
        if exe in NEVER_COMMANDS:
            raise ToolError(f"'{exe}' is blocked by DevPilot's guardrails")
        prefix = next((s for s in SAFE_COMMANDS if tuple(a.lower() for a in argv[: len(s)]) == s), None)
        safe = prefix is not None and all(self._safe_arg(a) for a in argv[len(prefix) :])
        if not safe and not self.auto_yes and not self.ask(f"Run command: {command}"):
            raise ToolError("the user did not allow this command")
        exe_path = shutil.which(argv[0])
        if exe_path is None:
            raise ToolError(f"'{argv[0]}' is not installed or not on PATH")
        argv[0] = exe_path  # full path: on Windows this also finds npm.cmd / npx.cmd without a shell
        self.commands_run.append(command)
        try:
            r = subprocess.run(
                argv,
                cwd=self.root,
                capture_output=True,
                text=True,
                timeout=min(int(timeout_s), 900),
                encoding="utf-8",
                errors="replace",
            )
        except subprocess.TimeoutExpired:
            return f"$ {command}\n[stopped after {timeout_s} s]"
        return clip(f"$ {command}\n[exit code {r.returncode}]\n{r.stdout}\n{r.stderr}".rstrip())

    def _safe_arg(self, arg: str) -> bool:
        if arg.startswith("-"):
            return arg.split("=", 1)[0] in SAFE_FLAGS
        # a test file, folder, node id (file.py::test) or git ref must stay inside the project. Windows does not call
        # "/etc" absolute (no drive letter), so also refuse a leading slash or backslash and any drive letter.
        target = arg.split("::", 1)[0].replace("\\", "/")  # treat Windows backslashes the same on every system
        if target[:1] == "/" or ":" in target or target[:1] == "~":
            return False
        try:
            resolved = (self.root / target).resolve()
        except (OSError, ValueError):
            return False
        return resolved == self.root or self.root in resolved.parents

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Replace one exact piece of text (must occur once). Empty old_text on a missing file creates it."""
        p = self.resolve(path)
        if p.exists():
            before = p.read_text(encoding="utf-8")
            if not old_text:
                raise ToolError("old_text is empty; give the exact text to replace")
            count = before.count(old_text)
            if count != 1:
                raise ToolError(f"old_text was found {count} times in {path}; it must match exactly once")
            after = before.replace(old_text, new_text, 1)
        else:
            if old_text:
                raise ToolError(f"'{path}' does not exist")
            before, after = "", new_text
        diff = "".join(difflib.unified_diff(before.splitlines(True), after.splitlines(True), f"a/{path}", f"b/{path}", n=2))
        if not self.auto_yes and not self.ask(f"Apply this change?\n{diff}"):
            raise ToolError("the user did not accept this change")
        if p.exists():
            backup = self.root / ".devpilot" / "backups" / path
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.exists():
                shutil.copy2(p, backup)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(after, encoding="utf-8")
        if p.suffix == ".py":  # Python may reuse stale bytecode when size and mtime second are unchanged
            for pyc in (p.parent / "__pycache__").glob(f"{p.stem}.*.pyc"):
                pyc.unlink(missing_ok=True)
        if path not in self.changed_files:
            self.changed_files.append(path)
        return f"Changed {path}:\n{clip(diff, 4000)}"

    def git_diff(self, base: str = "", staged: bool = False) -> str:
        argv = ["git", "diff"]
        if staged:
            argv.append("--staged")
        if base:
            if not re.fullmatch(r"[\w./~^-]{1,100}", base):
                raise ToolError("bad git ref")
            argv.append(f"{base}...HEAD")
        r = subprocess.run(argv, cwd=self.root, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            raise ToolError(r.stderr.strip() or "git diff failed (is this a git repository?)")
        kept, skip = [], False
        for line in r.stdout.splitlines(True):  # never show secret files to the model
            if line.startswith("diff --git"):
                skip = is_secret(line.split(" b/")[-1].strip())
            if not skip:
                kept.append(line)
        return clip("".join(kept), 40_000) or "(no changes)"


# ---------- schemas the model sees ----------
def _fn(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": required},
        },
    }


STR, INT = {"type": "string"}, {"type": "integer"}
SCHEMAS = {
    "list_files": _fn(
        "list_files",
        "List files in a project folder (secret files are hidden).",
        {"path": {**STR, "description": "folder, default ."}, "pattern": {**STR, "description": "e.g. *.py"}},
        [],
    ),
    "read_file": _fn(
        "read_file",
        "Read a text file with line numbers. Read only the lines you need for big files.",
        {"path": STR, "start_line": INT, "end_line": INT},
        ["path"],
    ),
    "search": _fn(
        "search",
        "Search the project with a regular expression (like grep). Returns file:line: text.",
        {"pattern": STR, "path": STR, "file_pattern": {**STR, "description": "e.g. *.py"}},
        ["pattern"],
    ),
    "run_command": _fn(
        "run_command",
        "Run ONE command in the project folder (no pipes). Test commands run directly; others need the user's permission.",
        {"command": STR, "timeout_s": INT},
        ["command"],
    ),
    "edit_file": _fn(
        "edit_file",
        "Replace exact text in a file (old_text must occur exactly once; keep it short but "
        "unique). To create a new file, use empty old_text.",
        {"path": STR, "old_text": STR, "new_text": STR},
        ["path", "old_text", "new_text"],
    ),
    "git_diff": _fn(
        "git_diff",
        "Show the code changes (git diff). base = branch to compare with, staged = only staged.",
        {"base": STR, "staged": {"type": "boolean"}},
        [],
    ),
    "remember": _fn(
        "remember",
        "Save one short, lasting fact about this project for future runs (conventions, how to "
        "run tests, a past root cause). Never save secrets.",
        {"note": STR},
        ["note"],
    ),
}
