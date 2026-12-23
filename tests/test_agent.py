"""The agent loop, context management, memory, run logs and the debugger/reviewer loop, with a scripted model."""

import json

from conftest import FakeModel, call, say

from devpilot.agent import Agent, compact
from devpilot.config import ConfigError, load_settings
from devpilot.memory import Memory, summarize_run
from devpilot.orchestrator import DEBUGGER, REVIEWER, run_fix, verdict


def make(spec, model, kit, steps=10):
    ws, memory, log, usage = kit
    return Agent(spec, model, ws, memory, log, usage, max_steps=steps, echo=lambda s: None)


def test_full_debug_loop_reproduces_fixes_and_retests(kit, project):
    ws = kit[0]
    ws.auto_yes = True
    model = FakeModel(
        say("PLAN: 1. run tests 2. read code 3. fix 4. rerun", call("run_command", command="python -m pytest -q")),
        say("", call("read_file", path="calc.py")),
        say("Root cause: add subtracts.", call("edit_file", path="calc.py", old_text="a - b", new_text="a + b")),
        say(
            "",
            call("run_command", command="python -m pytest -q"),
            call("remember", "c2", note="tests run with python -m pytest -q"),
        ),
        say("ROOT CAUSE: add() used minus.\nFIX: calc.py\nTESTS: python -m pytest -q -> 1 passed"),
    )
    res = make(DEBUGGER, model, kit).run("test_add fails")
    assert res.finished and "ROOT CAUSE" in res.text
    assert "a + b" in (project / "calc.py").read_text()
    last_tool_results = [m["content"] for m in model.requests[-1][0] if m["role"] == "tool"]
    assert "[exit code 1]" in last_tool_results[0] and "[exit code 0]" in last_tool_results[-2]
    assert Memory(project).notes() == ["tests run with python -m pytest -q"]
    assert res.tool_calls == ["run_command", "read_file", "edit_file", "run_command", "remember"]


def test_assistant_message_is_sent_back_unchanged(kit):
    signature = {"extra_content": {"google": {"thought_signature": "sig-123"}}}
    tc = call("list_files")
    tc.update(signature)
    model = FakeModel(say("", tc, extra={"reasoning": "hidden"}), say("done"))
    make(REVIEWER, model, kit).run("look")
    sent = model.requests[1][0]
    assistant = next(m for m in sent if m["role"] == "assistant")
    assert assistant["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig-123"
    assert assistant["reasoning"] == "hidden"
    assert next(m for m in sent if m["role"] == "tool")["tool_call_id"] == "c1"


def test_tool_errors_go_back_to_the_model_instead_of_crashing(kit):
    model = FakeModel(
        say("", call("read_file", path="../../etc/passwd")),
        say("", {"id": "c9", "type": "function", "function": {"name": "read_file", "arguments": "{not json"}}),
        say("", call("edit_file", path="calc.py", old_text="a", new_text="b")),  # reviewer has no edit tool
        say("", call("read_file", path="calc.py", nonsense=1)),
        say("VERDICT: APPROVE"),
    )
    res = make(REVIEWER, model, kit).run("review")
    tool_msgs = [m["content"] for m in model.requests[-1][0] if m["role"] == "tool"]
    assert all(t.startswith("ERROR:") for t in tool_msgs) and len(tool_msgs) == 4
    assert "not available to the reviewer" in tool_msgs[2]
    assert res.finished


def test_reviewer_only_gets_read_only_tools(kit):
    model = FakeModel(say("VERDICT: APPROVE"))
    make(REVIEWER, model, kit).run("x")
    assert "edit_file" not in model.requests[0][1] and "git_diff" in model.requests[0][1]


def test_step_limit_forces_a_final_answer_without_tools(kit):
    model = FakeModel(*[say("", call("list_files", f"c{i}")) for i in range(3)], say("Stopped: partial answer"))
    res = make(DEBUGGER, model, kit, steps=3).run("loop forever")
    assert not res.finished and res.text == "Stopped: partial answer" and model.requests[-1][1] == []


def test_memory_is_in_the_prompt_and_secrets_are_not_saved(kit, project):
    mem = Memory(project)
    assert mem.add("frontend uses vitest") == "saved"
    assert mem.add("frontend uses vitest") == "already remembered"
    assert mem.add("API_KEY=AIzaSyA1234567890abcdefghijk").startswith("not saved")
    model = FakeModel(say("ok"))
    make(DEBUGGER, model, kit).run("x")
    assert "frontend uses vitest" in model.requests[0][0][0]["content"]


def test_compact_shortens_old_tool_results_but_keeps_recent_ones():
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"}]
    msgs += [{"role": "tool", "tool_call_id": str(i), "content": "x" * 5000} for i in range(12)]
    n = compact(msgs, budget=40_000)
    assert n > 0
    assert all(len(m["content"]) == 5000 for m in msgs[-6:])
    assert msgs[1]["content"] == "goal" and "shortened by DevPilot" in msgs[2]["content"]


def test_run_log_records_every_step(kit, project):
    ws, _, log, usage = kit
    model = FakeModel(say("", call("search", pattern="add")), say("VERDICT: APPROVE"))
    make(REVIEWER, model, kit).run("x")
    log.event("end", prompt_tokens=usage.prompt_tokens, completion_tokens=usage.completion_tokens)
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [r["event"] for r in rows] == ["start", "model", "tool", "model", "end"]
    assert "search" in summarize_run(log.path) and usage.calls == 2


def test_fix_loop_reviewer_finds_a_problem_then_approves(kit, project):
    ws = kit[0]
    ws.auto_yes = True
    model = FakeModel(
        # round 1: debugger "fixes" badly
        say("", call("edit_file", path="calc.py", old_text="a - b", new_text="a + b + 0*0")),
        say("ROOT CAUSE: minus.\nFIX: calc.py"),
        # round 1: reviewer
        say("", call("git_diff")),
        say("[low] calc.py:2 pointless '+ 0*0'. VERDICT: CHANGES_NEEDED"),
        # round 2: debugger corrects, reviewer approves
        say("", call("edit_file", path="calc.py", old_text="a + b + 0*0", new_text="a + b")),
        say("Removed the extra term."),
        say("Looks right. VERDICT: APPROVE"),
    )
    report = run_fix(lambda spec: make(spec, model, kit), "test_add fails", rounds=2)
    assert len(report.rounds) == 2 and report.final_verdict == "APPROVE"
    assert (project / "calc.py").read_text().endswith("return a + b\n")
    round2_goal = [m for m in model.requests[4][0] if m["role"] == "user"][0]["content"]
    assert "pointless" in round2_goal  # the reviewer's findings were handed to the debugger


def test_fix_loop_with_no_change_is_not_approved(kit):
    model = FakeModel(say("I could not reproduce it."))
    report = run_fix(lambda spec: make(spec, model, kit), "ghost bug")
    assert report.final_verdict == "CHANGES_NEEDED" and len(report.rounds) == 1


def test_verdict_reads_the_last_verdict_line():
    assert verdict("VERDICT: CHANGES_NEEDED ... later VERDICT: approve") == "APPROVE"
    assert verdict("no verdict") == "UNKNOWN"


def test_settings_need_a_key_and_a_known_provider(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for k in ("GEMINI_API_KEY", "DEVPILOT_PROVIDER", "DEVPILOT_MODEL", "GROQ_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    try:
        load_settings(tmp_path)
        raise AssertionError("expected ConfigError")
    except ConfigError as err:
        assert "aistudio.google.com" in str(err)
    (tmp_path / ".devpilot.env").write_text("DEVPILOT_PROVIDER=groq\nGROQ_API_KEY=gk_test\n", encoding="utf-8")
    s = load_settings(tmp_path)
    assert s.provider == "groq" and s.api_key == "gk_test" and "groq.com" in s.base_url
    monkeypatch.setenv("DEVPILOT_PROVIDER", "nope")
    try:
        load_settings(tmp_path)
        raise AssertionError("expected ConfigError")
    except ConfigError as err:
        assert "Unknown DEVPILOT_PROVIDER" in str(err)


def test_text_booleans_and_numbers_are_converted(kit, project):
    from devpilot.agent import coerce_args
    from devpilot.tools import ToolError

    assert coerce_args("git_diff", {"staged": "False"}) == {"staged": False}
    assert coerce_args("git_diff", {"staged": "true"}) == {"staged": True}
    assert coerce_args("read_file", {"path": "a", "start_line": "2", "end_line": 5.0}) == {
        "path": "a",
        "start_line": 2,
        "end_line": 5,
    }
    for bad in ({"staged": "maybe"},):
        try:
            coerce_args("git_diff", bad)
            raise AssertionError("expected ToolError")
        except ToolError:
            pass
    # real run: staged="False" must look at the unstaged change, not the (empty) staged area
    (project / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    model = FakeModel(say("", call("git_diff", staged="False")), say("VERDICT: APPROVE"))
    make(REVIEWER, model, kit).run("x")
    tool_out = [m["content"] for m in model.requests[-1][0] if m["role"] == "tool"][0]
    assert "+    return a + b" in tool_out


def test_reviewer_is_told_the_test_command_that_worked(kit, project):
    ws = kit[0]
    ws.auto_yes = True
    model = FakeModel(
        say("", call("edit_file", path="calc.py", old_text="a - b", new_text="a + b")),
        say("", call("run_command", command="python -m pytest -q")),
        say("FIX done"),
        say("VERDICT: APPROVE"),
    )
    run_fix(lambda spec: make(spec, model, kit), "test fails")
    reviewer_goal = [m for m in model.requests[3][0] if m["role"] == "user"][0]["content"]
    assert "python -m pytest -q (use the same command)" in reviewer_goal
