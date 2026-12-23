"""The HTTP client (with a fake server) and the command line (with a fake model)."""

import json

import httpx
import pytest
from conftest import FakeModel, call, say

from devpilot import cli
from devpilot.config import Settings
from devpilot.llm import LLMError, OpenAICompatibleModel

SETTINGS = Settings(provider="gemini", model="gemini-3.8-flash", base_url="https://example.test/v1", api_key="k-123")


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok(message):
    return httpx.Response(200, json={"choices": [{"message": message}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}})


def test_request_shape_and_reply(monkeypatch):
    seen = {}

    def handler(req):
        seen["url"], seen["auth"], seen["body"] = str(req.url), req.headers["authorization"], json.loads(req.content)
        return ok({"role": "assistant", "content": "hi"})

    tools = [{"type": "function", "function": {"name": "x", "parameters": {"type": "object", "properties": {}}}}]
    r = OpenAICompatibleModel(SETTINGS, client(handler)).complete([{"role": "user", "content": "q"}], tools)
    assert r.text == "hi" and r.usage["prompt_tokens"] == 7
    assert seen["url"] == "https://example.test/v1/chat/completions" and seen["auth"] == "Bearer k-123"
    assert seen["body"]["model"] == "gemini-3.8-flash" and seen["body"]["tool_choice"] == "auto"


def test_retries_rate_limits_then_succeeds(monkeypatch):
    monkeypatch.setattr("devpilot.llm.time.sleep", lambda s: None)
    replies = [httpx.Response(429, text="slow down"), httpx.Response(503), ok({"content": "ok"})]
    r = OpenAICompatibleModel(SETTINGS, client(lambda req: replies.pop(0))).complete([], [])
    assert r.text == "ok" and r.message["role"] == "assistant"


def test_clear_errors(monkeypatch):
    monkeypatch.setattr("devpilot.llm.time.sleep", lambda s: None)
    with pytest.raises(LLMError, match="HTTP 401"):
        OpenAICompatibleModel(SETTINGS, client(lambda r: httpx.Response(401, text="bad key"))).complete([], [])
    with pytest.raises(LLMError, match="free-tier limit"):
        OpenAICompatibleModel(SETTINGS, client(lambda r: httpx.Response(429)), retries=1).complete([], [])
    with pytest.raises(LLMError, match="Unexpected answer"):
        OpenAICompatibleModel(SETTINGS, client(lambda r: httpx.Response(200, json={"x": 1}))).complete([], [])


@pytest.fixture()
def fake_cli(monkeypatch, project):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("DEVPILOT_PROVIDER", raising=False)
    holder = {}

    def factory(settings):
        return holder["model"]

    monkeypatch.setattr(cli, "OpenAICompatibleModel", factory)
    monkeypatch.chdir(project)
    return holder


def test_cli_debug_end_to_end(fake_cli, project, capsys):
    fake_cli["model"] = FakeModel(
        say("", call("edit_file", path="calc.py", old_text="a - b", new_text="a + b")),
        say("", call("run_command", command="python -m pytest -q")),
        say("ROOT CAUSE: minus sign.\nFIX: calc.py\nTESTS: 1 passed"),
    )
    assert cli.main(["debug", "test_add fails", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "ROOT CAUSE: minus sign" in out and "changed: calc.py" in out
    assert "a + b" in (project / "calc.py").read_text()
    assert cli.main(["runs", "--last"]) == 0
    assert "edit_file" in capsys.readouterr().out


def test_cli_review_exit_code_follows_verdict(fake_cli, project, tmp_path, capsys):
    (project / "calc.py").write_text("def add(a, b):\n    return a * b\n", encoding="utf-8")
    fake_cli["model"] = FakeModel(say("", call("git_diff")), say("[high] calc.py:2 multiplies. VERDICT: CHANGES_NEEDED"))
    out_file = tmp_path / "review.md"
    assert cli.main(["review", "--out", str(out_file)]) == 1
    assert "multiplies" in out_file.read_text()


def test_cli_without_key_explains_setup(monkeypatch, project, capsys, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.chdir(project)
    assert cli.main(["debug", "x"]) == 3
    assert "GEMINI_API_KEY" in capsys.readouterr().err
