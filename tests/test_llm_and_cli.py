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


def test_retries_are_announced_not_silent(monkeypatch):
    monkeypatch.setattr("devpilot.llm.time.sleep", lambda s: None)
    said = []
    replies = [httpx.Response(429), ok({"content": "ok"})]
    OpenAICompatibleModel(SETTINGS, client(lambda req: replies.pop(0)), notify=said.append).complete([], [])
    assert len(said) == 1 and "rate limit" in said[0] and "retrying (1/4)" in said[0]


def test_timeout_gives_a_clear_message(monkeypatch):
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(LLMError, match="did not answer in time"):
        OpenAICompatibleModel(SETTINGS, client(handler), retries=0).complete([], [])


@pytest.mark.parametrize(
    "key,problem",
    [
        ("AIza...your-key...", "example text"),
        ("AIza...your-key...AIzaSyABCDEFGHIJKLMNOPQRSTUVWXYZ0123456", "example text"),
        ("AIzaSyAAAA AIzaSyBBBB", "space"),
        ('"AIzaSyABC"', "quotes"),
        ("AIzaSyAAAAAIzaSyBBBB", "two keys"),
    ],
)
def test_doctor_spots_copy_paste_mistakes_in_the_key(key, problem):
    assert any(problem in p for p in cli.key_problems(key))


def test_doctor_accepts_a_normal_key():
    assert cli.key_problems("AIzaSyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q") == []


def test_doctor_tries_once_and_reports(monkeypatch, project, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q")
    monkeypatch.delenv("DEVPILOT_PROVIDER", raising=False)
    made = {}

    class Fake:
        def __init__(self, settings, retries=4, timeout_s=None, **kw):
            made["retries"], made["timeout"] = retries, timeout_s

        def complete(self, messages, tools):
            raise LLMError("gemini answered HTTP 429 (free-tier limit reached: wait a minute): quota")

    monkeypatch.setattr(cli, "OpenAICompatibleModel", Fake)
    assert cli.main(["doctor", "--path", str(project)]) == 1
    out = capsys.readouterr().out
    assert made == {"retries": 0, "timeout": 45} and "Model test FAILED" in out and "starts with 'AIza'" in out
    assert "A1b2" not in out  # never prints the key


def test_overloaded_model_switches_to_the_next_one_and_stays(monkeypatch):
    monkeypatch.setattr("devpilot.llm.time.sleep", lambda s: (_ for _ in ()).throw(AssertionError("no waiting")))
    settings = Settings(
        provider="gemini", model="m1", base_url="https://example.test/v1", api_key="k", fallback_models=("m2", "m3")
    )
    asked, said = [], []

    def handler(req):
        model = json.loads(req.content)["model"]
        asked.append(model)
        return httpx.Response(503, text="busy") if model in ("m1", "m2") else ok({"content": "hi"})

    llm = OpenAICompatibleModel(settings, client(handler), notify=said.append)
    r = llm.complete([], [])
    assert r.model == "m3" and asked == ["m1", "m2", "m3"] and "m1 is overloaded; switching to m2" in said[0]
    llm.complete([], [])
    assert asked[-1] == "m3"  # keeps using the model that works


def test_all_models_busy_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr("devpilot.llm.time.sleep", lambda s: None)
    settings = Settings(provider="gemini", model="m1", base_url="https://example.test/v1", api_key="k", fallback_models=("m2",))
    with pytest.raises(LLMError, match="all models are busy"):
        OpenAICompatibleModel(settings, client(lambda r: httpx.Response(503)), retries=1, notify=lambda m: None).complete([], [])


def test_gemini_has_free_backup_models_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test")
    monkeypatch.delenv("DEVPILOT_PROVIDER", raising=False)
    monkeypatch.setenv("DEVPILOT_MODEL", "gemini-3.6-flash")
    monkeypatch.delenv("DEVPILOT_FALLBACK_MODELS", raising=False)
    from devpilot.config import load_settings

    s = load_settings(tmp_path)
    assert s.model == "gemini-3.6-flash" and "gemini-3.6-flash" not in s.fallback_models
    assert s.fallback_models[0] == "gemini-3.5-flash-lite"


def test_review_with_no_changes_costs_no_model_calls(fake_cli, project, capsys):
    fake_cli["model"] = FakeModel()  # would record any call
    assert cli.main(["review"]) == 0
    assert "Nothing to review" in capsys.readouterr().out and fake_cli["model"].requests == []


def test_review_puts_the_diff_in_the_goal(fake_cli, project):
    (project / "calc.py").write_text("def add(a, b):\n    return a * b\n", encoding="utf-8")
    fake_cli["model"] = FakeModel(say("[high] calc.py:2 multiplies. VERDICT: CHANGES_NEEDED"))
    assert cli.main(["review"]) == 1
    goal = [m for m in fake_cli["model"].requests[0][0] if m["role"] == "user"][0]["content"]
    assert "+    return a * b" in goal


def test_review_outside_git_explains(fake_cli, tmp_path_factory, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path_factory.mktemp("not_a_repo"))
    fake_cli["model"] = FakeModel()
    assert cli.main(["review"]) == 3
    assert "Cannot review" in capsys.readouterr().out
