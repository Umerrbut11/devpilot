"""The specialist agents and how they work together (orchestration + AI review loop).

debug  : the debugger alone (finds the root cause, fixes it, runs the tests)
review : the reviewer alone, on your git changes (read-only)
fix    : debugger -> reviewer checks the debugger's change -> if the reviewer says CHANGES_NEEDED, the debugger
         corrects it -> reviewer checks again (at most `rounds` reviews). The reviewer never sees the debugger's
         reasoning, only the code, so it judges the work fresh.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .agent import Agent, AgentResult, AgentSpec

DEBUGGER = AgentSpec(
    name="debugger",
    role=(
        "You are DevPilot's DEBUGGER, a careful senior software engineer. Goal: find the ROOT CAUSE of the problem the "
        "user describes and fix it with the smallest correct change.\n"
        "Method: 1) reproduce (run the failing test or command if there is one), 2) read the code on the error path, "
        "3) state the root cause in 1-2 sentences, 4) fix it with edit_file, 5) run the tests again to prove it.\n"
        "Rules: never weaken or delete a test to make it pass; never hard-code an expected value; do not touch "
        "unrelated code; if you cannot reproduce it, say so instead of guessing.\n"
        "Final answer format:\nROOT CAUSE: ...\nFIX: ... (files changed)\nTESTS: command and result\nNOTES: anything left"
    ),
    tools=["list_files", "read_file", "search", "run_command", "edit_file", "git_diff", "remember"],
)

REVIEWER = AgentSpec(
    name="reviewer",
    role=(
        "You are DevPilot's CODE REVIEWER. You review code changes (a git diff) for real problems: bugs, wrong "
        "logic, missed edge cases, security holes (injection, secrets in code, unsafe input handling, path "
        "traversal), broken error handling, and missing or weakened tests. You may read files and run tests, but "
        "you never edit anything.\n"
        "Report only problems you can point to in the code, each with: [high|medium|low] file:line, what is wrong, a "
        "concrete failing case, and the fix. No style nitpicks unless they hide a bug. If the change is fine, say so.\n"
        "End with exactly one line: VERDICT: APPROVE  or  VERDICT: CHANGES_NEEDED"
    ),
    tools=["list_files", "read_file", "search", "run_command", "git_diff", "remember"],
)

VERDICT = re.compile(r"VERDICT:\s*(APPROVE|CHANGES_NEEDED)", re.I)


def verdict(text: str) -> str:
    found = VERDICT.findall(text or "")
    return found[-1].upper() if found else "UNKNOWN"


@dataclass
class FixReport:
    rounds: list[tuple[AgentResult, AgentResult]] = field(default_factory=list)

    @property
    def final_verdict(self) -> str:
        return verdict(self.rounds[-1][1].text) if self.rounds else "UNKNOWN"


TEST_WORDS = (
    "pytest",
    "unittest",
    "npm test",
    "npm run test",
    "vitest",
    "go test",
    "cargo test",
    "mvn test",
    "dotnet test",
    "node --test",
)


def test_commands(commands: list[str]) -> list[str]:
    return [c for c in commands if any(w in c for w in TEST_WORDS)]


def run_fix(make_agent, problem: str, rounds: int = 2) -> FixReport:
    """make_agent(spec) -> Agent. Debugger and reviewer alternate until the reviewer approves or rounds run out."""
    report = FixReport()
    task = problem
    for n in range(1, rounds + 1):
        debug_res = make_agent(DEBUGGER).run(task)
        ws = make_agent(REVIEWER).ws
        if not ws.changed_files:
            report.rounds.append(
                (
                    debug_res,
                    AgentResult("reviewer", "No files were changed, nothing to review. VERDICT: CHANGES_NEEDED", 0, True),
                )
            )
            break
        tests = test_commands(ws.commands_run)
        how_to_test = (
            f"The debugger ran the tests with: {tests[-1]} (use the same command)."
            if tests
            else "Find out how this project runs its tests before running anything."
        )
        review_res = make_agent(REVIEWER).run(
            "Review the current uncommitted changes (use git_diff with no base; if the project is not a git "
            f"repository, read these changed files: {', '.join(ws.changed_files)}). They were made to fix this "
            f"problem:\n{problem}\nCheck that the fix is correct and complete, and that the tests really pass. " + how_to_test
        )
        report.rounds.append((debug_res, review_res))
        if verdict(review_res.text) != "CHANGES_NEEDED" or n == rounds:
            break
        task = (
            f"Original problem:\n{problem}\n\nYou already changed: {', '.join(ws.changed_files)}. A code reviewer "
            f"found problems with your fix:\n{review_res.text}\n\nCheck each point; fix the valid ones (explain "
            "any you disagree with), then run the tests again."
        )
    return report


__all__ = ["DEBUGGER", "REVIEWER", "Agent", "run_fix", "verdict", "FixReport"]
