"""DevPilot command line.

devpilot debug "pytest tests/test_api.py fails with KeyError 'id'"
devpilot fix "the login page crashes when the password is empty"      (debugger + reviewer loop)
devpilot review                    (uncommitted changes)   devpilot review --base main   (this branch vs main)
devpilot runs                      (list past runs)        devpilot runs --last          (details of the last run)
devpilot memory                    (what DevPilot remembers about this project)
devpilot doctor                    (check your settings and API key)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .agent import Agent
from .config import ConfigError, load_settings
from .llm import LLMError, OpenAICompatibleModel, Usage
from .memory import Memory, RunLog, summarize_run
from .orchestrator import DEBUGGER, REVIEWER, run_fix, verdict
from .tools import ToolError, Workspace


def ask_terminal(question: str) -> bool:
    print(f"\n{question}")
    try:
        return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}
    except EOFError:
        return False


def find_root(start: Path) -> Path:
    """The project folder is the folder you run DevPilot in (or --path). The agents cannot see above it."""
    if not start.is_dir():
        raise ConfigError(f"'{start}' is not a folder")
    return start


def build(args: argparse.Namespace, command: str):
    root = find_root(Path(args.path).resolve())
    settings = load_settings(root)
    model = OpenAICompatibleModel(settings)
    ws = Workspace(root=root, ask=ask_terminal, auto_yes=args.yes)
    memory, log, usage = Memory(root), RunLog(root, command), Usage()
    log.event("settings", provider=settings.provider, model=settings.model, root=str(root))
    steps = args.max_steps or settings.max_steps

    def make_agent(spec):
        return Agent(spec, model, ws, memory, log, usage, max_steps=steps)

    print(f"DevPilot {__version__} · {settings.provider}/{settings.model} · project: {root}")
    return make_agent, ws, log, usage


def finish(log: RunLog, usage: Usage, ws: Workspace) -> None:
    log.event(
        "end",
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        calls=usage.calls,
        changed_files=ws.changed_files,
        commands=ws.commands_run,
    )
    print(
        f"\n— {usage.calls} model calls, {usage.prompt_tokens}+{usage.completion_tokens} tokens · "
        f"changed: {', '.join(ws.changed_files) or 'nothing'} · log: {log.path}"
    )
    if ws.changed_files:
        print("  Originals are backed up in .devpilot/backups/ (or use git to undo).")


def cmd_debug(args):
    make_agent, ws, log, usage = build(args, "debug")
    res = make_agent(DEBUGGER).run(args.problem)
    print("\n================ RESULT ================\n" + res.text)
    finish(log, usage, ws)
    return 0 if res.finished else 2


def cmd_review(args):
    make_agent, ws, log, usage = build(args, "review")
    where = f"compared with {args.base}" if args.base else ("staged changes" if args.staged else "uncommitted changes")
    try:
        diff = ws.git_diff(base=args.base, staged=args.staged)
    except ToolError as err:
        print(f"Cannot review: {err}")
        log.event("end", prompt_tokens=0, completion_tokens=0, calls=0, reason=str(err))
        return 3
    if diff.strip() == "(no changes)":  # checked here, so an empty review costs no model calls
        print(f"Nothing to review: there are no {where}. (Use --base main to review a whole branch.)")
        log.event("end", prompt_tokens=0, completion_tokens=0, calls=0, reason="no changes")
        return 0
    goal = (
        f"Review these code changes ({where}). The diff is below, so you do not need to call git_diff again; "
        f"read surrounding code where needed.\n\n```diff\n{diff}\n```"
    )
    if args.focus:
        goal += f" Pay special attention to: {args.focus}"
    res = make_agent(REVIEWER).run(goal)
    print("\n================ REVIEW ================\n" + res.text)
    if args.out:
        Path(args.out).write_text(res.text + "\n", encoding="utf-8")
        print(f"(saved to {args.out})")
    finish(log, usage, ws)
    return 1 if verdict(res.text) == "CHANGES_NEEDED" else 0


def cmd_fix(args):
    make_agent, ws, log, usage = build(args, "fix")
    report = run_fix(make_agent, args.problem, rounds=args.rounds)
    for i, (dbg, rev) in enumerate(report.rounds, 1):
        print(f"\n================ ROUND {i}: DEBUGGER ================\n{dbg.text}")
        print(f"\n================ ROUND {i}: REVIEWER ({verdict(rev.text)}) ================\n{rev.text}")
    print(f"\nFinal reviewer verdict: {report.final_verdict}")
    finish(log, usage, ws)
    return 0 if report.final_verdict == "APPROVE" else 1


def cmd_runs(args):
    root = find_root(Path(args.path).resolve())
    runs = sorted((root / ".devpilot" / "runs").glob("*.jsonl"))
    if not runs:
        print("No runs yet.")
        return 0
    if args.last:
        print(summarize_run(runs[-1]))
    else:
        for p in runs[-20:]:
            print(p.stem)
    return 0


def cmd_memory(args):
    root = find_root(Path(args.path).resolve())
    m = Memory(root)
    print(f"{m.path}\n{m.as_prompt()}")
    return 0


def key_problems(key: str) -> list[str]:
    """Common copy-paste mistakes in an API key (never prints the key itself)."""
    problems = []
    if any(c.isspace() for c in key):
        problems.append("it contains a space or line break")
    if any(c in key for c in "\"'<>"):
        problems.append("it contains quotes or < >")
    if "..." in key or "your-key" in key.lower() or "paste" in key.lower():
        problems.append("it still contains example text ('...' or 'your-key'): paste only the real key")
    if key.count("AIza") > 1:
        problems.append("it looks like two keys pasted together")
    return problems


def cmd_doctor(args):
    root = find_root(Path(args.path).resolve())
    try:
        s = load_settings(root)
    except ConfigError as err:
        print(f"Problem: {err}")
        return 1
    print(f"Provider: {s.provider}\nModel: {s.model} (backups: {', '.join(s.fallback_models) or 'none'})\nEndpoint: {s.base_url}")
    print(f"API key: set ({len(s.api_key)} characters, starts with '{s.api_key[:4]}')\nProject: {root}")
    if problems := key_problems(s.api_key):
        print("Your API key looks wrong: " + "; ".join(problems) + ".")
        return 1
    print("Testing the model (one call, up to 45 s) ...", flush=True)
    try:
        model = OpenAICompatibleModel(s, retries=0, timeout_s=45)
        reply = model.complete([{"role": "user", "content": "Reply with the single word: ready"}], [])
    except LLMError as err:
        print(f"Model test FAILED: {err}")
        return 1
    print(f"Model test: OK with {reply.model} ({reply.text.strip()[:40]!r})")
    if reply.model != s.model:
        print(f"Note: {s.model} was busy, so {reply.model} answered. DevPilot switches like this by itself.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="devpilot", description="DevPilot: a debugging and code-review AI agent.")
    ap.add_argument("--version", action="version", version=f"devpilot {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, edits: bool = True):
        p.add_argument("--path", default=".", help="project folder (default: current folder)")
        p.add_argument("--max-steps", type=int, default=0, help="tool steps per agent (default 25)")
        p.add_argument(
            "--yes",
            action="store_true",
            help="do not ask before edits and other commands" if edits else argparse.SUPPRESS,
        )

    p = sub.add_parser("debug", help="find the root cause of a problem and fix it")
    p.add_argument("problem", help="the error message, failing command or a description of the bug")
    common(p)
    p.set_defaults(func=cmd_debug)

    p = sub.add_parser("fix", help="debugger fixes, reviewer checks, debugger corrects (AI review loop)")
    p.add_argument("problem")
    p.add_argument("--rounds", type=int, default=2, choices=range(1, 5), metavar="N", help="max reviews (default 2)")
    common(p)
    p.set_defaults(func=cmd_fix)

    p = sub.add_parser("review", help="review your code changes (read-only)")
    p.add_argument("--base", default="", help="compare this branch with BASE, e.g. main")
    p.add_argument("--staged", action="store_true", help="only staged changes")
    p.add_argument("--focus", default="", help="e.g. 'security' or 'the payment code'")
    p.add_argument("--out", default="", help="also save the review to this file")
    common(p, edits=False)
    p.set_defaults(func=cmd_review)

    for name, fn, helptext in [
        ("runs", cmd_runs, "list past runs"),
        ("memory", cmd_memory, "show project memory"),
        ("doctor", cmd_doctor, "check settings and the API key"),
    ]:
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--path", default=".")
        if name == "runs":
            p.add_argument("--last", action="store_true", help="show the steps of the last run")
        p.set_defaults(func=fn)

    args = ap.parse_args(argv)
    if getattr(args, "cmd", "") == "review":
        args.yes = False  # the reviewer never edits; commands it wants to run still ask
    try:
        return args.func(args)
    except ConfigError as err:
        print(f"Setup problem: {err}", file=sys.stderr)
        return 3
    except LLMError as err:
        print(f"Model problem: {err}", file=sys.stderr)
        return 4
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
