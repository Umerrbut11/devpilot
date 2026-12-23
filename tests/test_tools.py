"""Guardrails and tools."""

import pytest

from devpilot.tools import ToolError, clip


@pytest.mark.parametrize("bad", ["../outside.txt", "/etc/passwd", "sub/../../x", "..", "  "])
def test_paths_outside_the_project_are_refused(ws, bad):
    with pytest.raises(ToolError):
        ws.read_file(bad)


@pytest.mark.parametrize("secret", [".env", ".env.production", "keys/server.pem", "my_credentials.json", ".devpilot.env"])
def test_secret_files_are_never_read_or_written(ws, project, secret):
    with pytest.raises(ToolError, match="secret"):
        ws.read_file(secret)
    with pytest.raises(ToolError, match="secret"):
        ws.edit_file(secret, "", "x")


def test_secret_files_are_hidden_from_listing_and_search(ws):
    assert ".env" not in ws.list_files().splitlines()
    assert "supersecret" not in ws.search("API_KEY|supersecret")


def test_git_folder_is_not_readable(ws):
    with pytest.raises(ToolError, match=".git"):
        ws.read_file(".git/config")


def test_symlink_escape_is_refused(ws, project, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "x.txt"
    outside.write_text("outside", encoding="utf-8")
    try:
        (project / "link.txt").symlink_to(outside)
    except OSError:  # Windows: creating symlinks needs admin rights or Developer Mode
        pytest.skip("this system does not allow creating symlinks")
    with pytest.raises(ToolError, match="outside"):
        ws.read_file("link.txt")


def test_read_file_numbers_lines_and_reads_a_range(ws):
    out = ws.read_file("calc.py", 2, 2)
    assert "    2|     return a - b" in out and "def add" not in out


def test_search_finds_code(ws):
    assert "calc.py:2:" in ws.search(r"return a - b")


def test_safe_test_command_runs_without_asking(ws):
    out = ws.run_command("python -m pytest -q")
    assert "[exit code 1]" in out and "assert" in out
    assert ws.asked == []


@pytest.mark.parametrize(
    "cmd", ["rm -rf /", "curl http://x", "bash -c ls", "python -m pytest | tee x", "ls; rm x", "git diff > out"]
)
def test_dangerous_commands_are_blocked(ws, cmd):
    with pytest.raises(ToolError):
        ws.run_command(cmd)


def test_other_commands_need_permission(ws, answers):
    with pytest.raises(ToolError, match="did not allow"):
        ws.run_command("python -c print(1)")
    answers.append(True)
    assert "1" in ws.run_command("python -c print(1)")
    assert len(ws.asked) == 2


def test_edit_needs_yes_shows_diff_and_backs_up(ws, project, answers):
    with pytest.raises(ToolError, match="did not accept"):
        ws.edit_file("calc.py", "a - b", "a + b")
    assert "a - b" in (project / "calc.py").read_text()
    assert "-    return a - b" in ws.asked[0] and "+    return a + b" in ws.asked[0]
    answers.append(True)
    ws.edit_file("calc.py", "a - b", "a + b")
    assert "a + b" in (project / "calc.py").read_text()
    assert "a - b" in (project / ".devpilot" / "backups" / "calc.py").read_text()
    assert ws.changed_files == ["calc.py"]


def test_edit_text_must_match_exactly_once(ws, project):
    (project / "dup.py").write_text("x = 1\nx = 1\n", encoding="utf-8")
    ws.auto_yes = True
    with pytest.raises(ToolError, match="2 times"):
        ws.edit_file("dup.py", "x = 1", "x = 2")
    with pytest.raises(ToolError, match="0 times"):
        ws.edit_file("dup.py", "y = 1", "x = 2")


def test_edit_can_create_a_new_file(ws, project):
    ws.auto_yes = True
    ws.edit_file("new/mod.py", "", "VALUE = 1\n")
    assert (project / "new" / "mod.py").read_text() == "VALUE = 1\n"


def test_git_diff_shows_changes_but_never_secret_files(ws, project):
    (project / "calc.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    out = ws.git_diff()
    assert "+    return a + b" in out
    with pytest.raises(ToolError, match="bad git ref"):
        ws.git_diff(base="main; rm -rf /")


def test_clip_keeps_head_and_tail():
    text = "A" * 10_000 + "B" * 10_000
    out = clip(text, 3000)
    assert out.startswith("A") and out.endswith("B") and "cut by DevPilot" in out and len(out) < 3200


@pytest.mark.parametrize(
    "cmd",
    [
        "git diff --output=../stolen.txt",
        "python -m pytest --basetemp=/tmp/x",
        "pytest -o cache_dir=/x",
        "git log --ext-diff",
        "python -m pytest /etc",
        "python -m pytest ../other_project",
        "python -m pytest C:/Windows",
        "python -m pytest ~/other",
        "python -m pytest sub/../../x",
    ],
)
def test_safe_commands_with_risky_options_ask_first(ws, cmd):
    with pytest.raises(ToolError, match="did not allow"):
        ws.run_command(cmd)
    assert len(ws.asked) == 1


@pytest.mark.parametrize(
    "cmd",
    [
        "python -m pytest -q -x test_calc.py",
        "python -m pytest -q test_calc.py::test_add",
        "python -m pytest -q sub",
        "python -m pytest -k add --tb=short",
        "git diff --stat",
    ],
)
def test_normal_test_options_still_run_directly(ws, cmd):
    ws.run_command(cmd)
    assert ws.asked == []


@pytest.mark.parametrize(
    "arg", ["/etc", r"\\server\share", r"..\other", "C:/Windows", r"D:\data", "~/x", "sub/../../x", r"sub\..\..\x"]
)
def test_paths_outside_the_project_are_never_safe_arguments(ws, arg):
    # checked directly, because on Windows "/etc" is not "absolute" and backslashes are separators
    assert ws._safe_arg(arg) is False


@pytest.mark.parametrize("arg", ["tests", "test_calc.py", "test_calc.py::test_add", r"sub\notes.txt", "HEAD~1", "main"])
def test_paths_inside_the_project_are_safe_arguments(ws, arg):
    assert ws._safe_arg(arg) is True
