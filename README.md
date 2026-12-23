# DevPilot

[![CI](https://github.com/Umerrbut11/devpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Umerrbut11/devpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.13-blue) ![License](https://img.shields.io/badge/license-MIT-green)

**A small, transparent AI coding agent that debugs your code and reviews your changes, from the command line.**
It runs on the **free Gemini API** by default and switches to Claude, OpenAI or Groq with one setting.

![DevPilot fixing two bugs: the debugger edits, the reviewer approves, tests go from 2 failed to 3 passed](docs/devpilot-demo.gif)

*A real run (Windows, free Gemini tier, 23 Dec 2026) on [`examples/buggy-shop`](examples/buggy-shop): note the automatic switch to a backup model when two were overloaded.*

```text
$ devpilot fix "pytest fails in examples/buggy-shop"

[debugger] PLAN: 1. run the tests 2. read cart.py 3. fix the root cause 4. run the tests again
  -> run_command(command='python -m pytest -q')
  -> read_file(path='cart.py')
  -> edit_file(path='cart.py', ...)          (shows the diff and asks before changing anything)
  -> run_command(command='python -m pytest -q')
================ ROUND 1: REVIEWER (APPROVE) ================
Final reviewer verdict: APPROVE
— 9 model calls, 14210+1880 tokens · changed: cart.py · log: .devpilot/runs/20261223-171502-fix.jsonl
```

## What it does

| Command | What happens |
|---|---|
| `devpilot debug "<error or bug>"` | The **debugger** reproduces the problem, finds the root cause, makes the smallest fix and re-runs the tests. |
| `devpilot review [--base main]` | The **reviewer** reads your git changes and reports real bugs and security problems, ending with `VERDICT: APPROVE` or `CHANGES_NEEDED` (exit code 1 so you can use it in CI). |
| `devpilot fix "<bug>"` | **AI review loop**: the debugger fixes, an independent reviewer checks the fix, and the debugger corrects it if the reviewer finds problems (up to 2 rounds). |
| `devpilot runs --last` | Replays what the last run did: every model call, tool call, error, time and token count. |
| `devpilot memory` | Shows what DevPilot remembers about this project. |
| `devpilot doctor` | Checks your settings and makes one test call to the model. |

## How it works

```mermaid
flowchart LR
    G[Goal<br/>your command] --> P[Plan]
    P --> R{Reason<br/>LLM}
    R -- tool call --> T[Tools<br/>read · search · run · edit · git diff]
    T --> GR[Guardrails]
    GR -- result --> CM[Context management] --> R
    R -- final answer --> RES[Result]
    M[(Project memory)] --> R
    R -- remember --> M
    R & T -.-> O[(Run log<br/>observability)]
    subgraph Orchestration: devpilot fix
      D[Debugger] -- changed files --> V[Reviewer]
      V -- CHANGES_NEEDED + findings --> D
    end
```

Every idea from "agentic systems" is implemented in plain, readable Python. There's no framework, so you can see exactly how each part works:

| Concept | Where | How |
|---|---|---|
| **Agent loop** (reasoning + tools) | `devpilot/agent.py` | The model answers; if it asks for tools, they run and their results go back; this repeats until a final answer or the step limit. |
| **Planning** | system prompt in `agent.py` | The agent must write a short numbered plan before it acts. |
| **Tools** | `devpilot/tools.py` | `list_files`, `read_file`, `search` (regex), `run_command`, `edit_file` (exact-text replace), `git_diff`, `remember`. |
| **Retrieval** | `search` + `read_file` | The agent searches the code and reads only the lines it needs, instead of pasting the whole project. |
| **Memory** | `devpilot/memory.py` | Lasting facts go in `.devpilot/memory.md` and are put into every new run's prompt; notes that look like secrets are refused. |
| **Context management** | `compact()` in `agent.py` | Tool output is clipped to 12k characters; when the conversation grows too big, the oldest tool results are shortened (the goal, plan and newest steps stay whole). |
| **Specialists** | `devpilot/orchestrator.py` | The debugger can edit; the reviewer is read-only and only ever sees the code, not the debugger's reasoning. |
| **Orchestration + AI review loop** | `run_fix()` | Debugger, then reviewer, then debugger again with the reviewer's findings, until the reviewer says `APPROVE` or the rounds run out. |
| **Observability** | `RunLog` | Every event goes to `.devpilot/runs/*.jsonl`: step, tool, arguments, errors, tokens, time. |
| **Guardrails** | `Workspace` in `tools.py` | See below. |

### Guardrails (it's your code, so it asks first)
- Every path must stay **inside the project folder**: no `..`, no absolute paths, no symlink escapes, no `.git`.
- **Secret files are never read, listed, searched or edited**: `.env*`, `*.pem`, `*.key`, `*credentials*`, `*secret*` and others. They're also removed from `git diff` before the model sees it.
- Commands run **without a shell**, one at a time: no pipes, `;`, `&&` or redirects. `rm`, `curl`, `bash`, `powershell`, `ssh` and other risky programs are blocked. Test and inspect commands (`pytest`, `npm test`, `git diff` and so on) run directly only with known-safe options; anything else, including risky options like `git diff --output=` or `pytest --basetemp=`, **asks you first**.
- **Every edit shows a diff and asks first** (`--yes` skips this). The original is backed up to `.devpilot/backups/`.
- There are limits on steps per agent, time per command, output size and file size, and rate-limit errors are retried with backoff.
- The debugger is told never to weaken or delete a test, or hard-code an expected value, just to make it pass.

### One client for every provider
All providers are called through the OpenAI-compatible `/chat/completions` API (`devpilot/llm.py`), so switching is one setting. The model's message is sent back **exactly as received**, which keeps provider-specific fields such as Gemini 3's thought signatures; without them, tool calling breaks.

## Install (Windows, macOS, Linux)
```bash
git clone https://github.com/Umerrbut11/devpilot.git
cd devpilot
python -m pip install -e .
```
Get a **free** Gemini key at <https://aistudio.google.com/apikey>, then create `~/.devpilot.env` (on Windows, `C:\Users\<you>\.devpilot.env`):
```ini
DEVPILOT_PROVIDER=gemini
GEMINI_API_KEY=your-key
```
Check it: `devpilot doctor`. To switch, set `DEVPILOT_PROVIDER=claude` with `ANTHROPIC_API_KEY`, or `openai` / `groq`. `DEVPILOT_MODEL` overrides the model name. Never commit `.devpilot.env`.

## Try it
```bash
cd examples/buggy-shop
python -m pytest -q          # 3 tests, 2 planted bugs
devpilot fix "the tests in this folder fail"
devpilot runs --last
```
On your own project: `devpilot debug "python -m pytest tests/test_api.py fails"`, or before a commit, `devpilot review`.

## Development
```bash
python -m pip install -e ".[dev]"
python -m pytest -q     # 88 tests, no API key or network needed: a scripted fake model plays the LLM
ruff check . && ruff format --check .
```
The tests cover the guardrails (path escapes, symlinks, secret files, blocked commands, permission prompts, backups), the agent loop, tool-error recovery, the step limit, context compaction, memory, run logs, the HTTP client (retries and errors on a mock server), the debugger→reviewer loop and the CLI end to end.

## Limits
- It's only as good as the model: free-tier models make more mistakes, so read the diff before you accept it.
- Free tiers have rate limits; DevPilot waits and retries, but long runs can hit the daily cap.
- Code you send goes to the model provider (Google's free tier may use it to improve their products). Don't use it on code you're not allowed to share.

## License
MIT, © 2026 Umer Butt
