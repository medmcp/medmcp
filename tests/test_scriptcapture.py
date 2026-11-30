"""Code the assistant wrote and ran is kept as files next to the chat's run log."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest

from medmcp import chat_export, distill, provenance, scriptcapture, server, sessions, settings

from .test_chat_export import MESSAGES, SESSION_ID, _write_chat
from .test_server import _connection

SID = "s1"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Provenance under tmp; returns the workspace folder."""
    monkeypatch.setattr(provenance, "VIBE_HOME", tmp_path / "vibe")
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


def _bash(command: str, **extra: object) -> dict[str, Any]:
    return {"toolName": "bash", "rawInput": {"command": command}, "status": "completed", **extra}


def _capture(ws: Path, info: dict[str, Any], tc_id: str = "c1") -> dict[str, Any] | None:
    return scriptcapture.capture(SID, tc_id, info, ["medmcp-neuro"], ws)


def _kept(name: str) -> str:
    return (provenance.provenance_dir(SID) / "scripts" / name).read_text()


def test_a_python_heredoc_is_kept_as_a_py_file_and_indexed(home: Path) -> None:
    """A python heredoc is kept as a py file and indexed."""
    code = "import pandas as pd\nprint(pd.read_csv('a.csv').shape)"
    record = _capture(home, _bash(f"python3 - <<'EOF'\n{code}\nEOF", decision="allow_once"))
    assert record is not None
    assert _kept("001_bash.py") == code + "\n"
    (entry,) = scriptcapture.read_index(SID)
    assert entry["label"] == "not a validated tool"
    assert entry["permission_decision"] == "allow_once"
    assert entry["files"][0]["sha256"] == hashlib.sha256((code + "\n").encode()).hexdigest()
    assert entry["files"][0]["kind"] == "heredoc"


def test_inline_code_and_awk_programs_are_kept(home: Path) -> None:
    """Inline code and awk programs are kept."""
    _capture(home, _bash("python -c 'print(1+1)'"))
    _capture(home, _bash("awk -F, '{s+=$2} END {print s}' t.csv"), "c2")
    _capture(home, _bash("Rscript -e 'summary(1:3)'"), "c3")
    assert _kept("001_bash.py") == "print(1+1)\n"
    assert _kept("002_bash.awk") == "{s+=$2} END {print s}\n"
    assert _kept("003_bash.R") == "summary(1:3)\n"


def test_a_script_file_it_runs_is_copied_as_it_was(home: Path) -> None:
    """A script file it runs is copied as it was."""
    (home / "analysis.py").write_text("print('v1')\n")
    record = _capture(home, _bash("python -W ignore analysis.py --n 3"))
    (home / "analysis.py").write_text("print('changed later')\n")
    assert _kept("001_bash.py") == "print('v1')\n"
    assert record is not None and record["files"][0]["source_path"] == "analysis.py"


def test_a_script_outside_the_workspace_is_named_not_copied(home: Path, tmp_path: Path) -> None:
    """A script outside the workspace is named not copied."""
    outside = tmp_path / "elsewhere.py"
    outside.write_text("print(2)\n")
    record = _capture(home, _bash(f"python {outside}"))
    assert record is not None
    assert record["not_kept"] == [{"path": str(outside), "reason": "outside the workspace"}]
    assert record["files"][0]["kind"] == "command"  # the command itself is still kept


def test_a_code_file_written_with_write_file_is_snapshotted(home: Path) -> None:
    """A code file written with write file is snapshotted."""
    target = home / "tools" / "fit.R"
    target.parent.mkdir()
    target.write_text("lm(y ~ x)\n")
    info = {"toolName": "write_file", "rawInput": {"path": str(target), "content": "x"}}
    _capture(home, info)
    assert _kept("001_write_file.R") == "lm(y ~ x)\n"


def test_two_heredocs_in_one_call_give_two_numbered_files(home: Path) -> None:
    """Two heredocs in one call give two numbered files."""
    cmd = "cat > a.py <<'A'\nprint('a')\nA\npython3 a.py && bash <<'B'\necho b\nB"
    (home / "a.py").write_text("print('a')\n")
    _capture(home, _bash(cmd))
    names = sorted(p.name for p in (provenance.provenance_dir(SID) / "scripts").iterdir())
    assert names[:2] == ["001_bash_1.py", "001_bash_2.sh"]


def test_tools_and_plain_commands_are_not_kept(home: Path) -> None:
    """Tools and plain commands are not kept."""
    assert _capture(home, _bash("ls -la data/")) is None
    stack = {"toolName": "medmcp-neuro_skull_strip", "rawInput": {"input_path": "/ws/t1.nii.gz"}}
    assert _capture(home, stack) is None
    assert not provenance.provenance_dir(SID).exists()


def test_numbers_keep_counting(home: Path) -> None:
    """Each call gets the next number."""
    _capture(home, _bash("python -c 'print(1)'"))
    _capture(home, _bash("python -c 'print(2)'"), "c2")
    entries = scriptcapture.read_index(SID)
    assert [e["files"][0]["file"] for e in entries] == [
        "scripts/001_bash.py",
        "scripts/002_bash.py",
    ]


def test_a_lost_index_line_never_lets_a_file_be_overwritten(home: Path) -> None:
    """The number also counts the files, so a call whose index line is gone keeps its file."""
    _capture(home, _bash("python -c 'print(1)'"))
    (provenance.provenance_dir(SID) / scriptcapture.INDEX_FILE).unlink()
    _capture(home, _bash("python -c 'print(2)'"), "c2")
    assert _kept("001_bash.py") == "print(1)\n"
    assert _kept("002_bash.py") == "print(2)\n"


@pytest.mark.parametrize(
    "info",
    [
        _bash("python3 analysis.py", status="failed", decision="reject_once"),
        _bash("python3 analysis.py", status="failed", decision="cancelled"),
        _bash(
            "python3 analysis.py",
            status="failed",
            rawOutput="Path check: … RETRY THIS CALL WITH A CORRECTED PATH.",
        ),
    ],
    ids=["rejected", "cancelled", "path-guard"],
)
def test_a_call_that_did_not_run_keeps_nothing(home: Path, info: dict[str, Any]) -> None:
    """Only code that ran is kept: a refused call is not recorded as run."""
    (home / "analysis.py").write_text("print(1)\n")
    assert _capture(home, info) is None
    assert not provenance.provenance_dir(SID).exists()


def test_an_auto_approved_call_is_kept(home: Path) -> None:
    """A decision that starts with allow (also an auto-approved one) ran."""
    info = _bash("python -c 'print(1)'", decision="allow_once (auto-approved: …)")
    assert _capture(home, info) is not None


@pytest.mark.parametrize(
    "command",
    [
        "python3 -u patients.csv",
        "python3 - patients.csv <<'EOF'\nimport sys\nEOF",
        "Rscript patients.csv",
    ],
    ids=["option-then-data", "stdin-then-data", "rscript-data"],
)
def test_a_data_file_is_never_copied(home: Path, command: str) -> None:
    """Only a file with a code extension counts as a script; data stays out of provenance."""
    (home / "patients.csv").write_text("name,dob\nA,1970-01-01\n")
    record = _capture(home, _bash(command))
    assert record is not None
    assert all(f.get("source_path") != "patients.csv" for f in record["files"])
    kept = (provenance.provenance_dir(SID) / "scripts").iterdir()
    assert all("1970-01-01" not in p.read_text() for p in kept)


def test_a_relative_script_after_cd_is_named_not_guessed(home: Path) -> None:
    """The folder it ran in is unknown after a cd, so the workspace's file is not taken for it."""
    (home / "analysis.py").write_text("print('top level')\n")
    record = _capture(home, _bash("cd sub && python analysis.py"))
    assert record is not None
    assert record["not_kept"] == [{"path": "analysis.py", "reason": "working folder unknown (cd)"}]
    assert record["files"][0]["kind"] == "command"


def test_a_named_pipe_is_not_read(home: Path) -> None:
    """A FIFO would block the read, and the chat's relay with it."""
    os.mkfifo(home / "pipe.py")
    record = _capture(home, _bash("python3 pipe.py"))
    assert record is not None
    assert record["not_kept"] == [{"path": "pipe.py", "reason": "not a regular file"}]


def test_a_script_too_large_is_named_not_copied(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The size cap holds while reading."""
    monkeypatch.setattr(scriptcapture, "MAX_BYTES", 8)
    (home / "big.py").write_text("print('more than eight')\n")
    record = _capture(home, _bash("python3 big.py"))
    assert record is not None
    assert record["not_kept"] == [{"path": "big.py", "reason": "larger than 8 bytes"}]


def test_capture_never_raises(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture never raises."""

    def _boom(_session_id: str) -> Path:
        raise PermissionError("read-only")

    monkeypatch.setattr(provenance, "provenance_dir", _boom)
    assert _capture(home, _bash("python -c 'print(1)'")) is None


def test_read_script_stays_inside_the_scripts_folder(home: Path) -> None:
    """Read script stays inside the scripts folder."""
    _capture(home, _bash("python -c 'print(1)'"))
    assert scriptcapture.read_script(SID, "scripts/001_bash.py") == "print(1)\n"
    assert scriptcapture.read_script(SID, "../../etc/passwd") is None


def test_the_chat_export_lists_the_kept_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chat export lists the kept code."""
    monkeypatch.setattr(provenance, "VIBE_HOME", tmp_path)

    def _title(_sid: str) -> str:
        return "t"

    monkeypatch.setattr(sessions, "chat_title", _title)
    _write_chat(tmp_path, MESSAGES)
    scriptcapture.capture(SESSION_ID, "c9", _bash("python -c 'print(\"<b>hi</b>\")'"), [], tmp_path)
    page = chat_export.render_chat_html(SESSION_ID)
    assert page is not None
    assert "Code the assistant wrote" in page
    assert "scripts/001_bash.py" in page
    assert "&lt;b&gt;hi&lt;/b&gt;" in page and "<b>hi</b>" not in page


def test_a_distilled_workflow_marks_assistant_code_as_unvalidated() -> None:
    """A distilled workflow marks assistant code as unvalidated."""
    label = distill._manual_step_label("bash", {"command": "python3 - <<'EOF'\nprint(1)\nEOF"})
    assert "not a validated tool" in label
    assert "not a validated tool" not in distill._manual_step_label("bash", {"command": "ls"})


async def test_a_settled_call_in_a_chat_keeps_its_code(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The relay keeps the code when vibe reports the call completed."""
    monkeypatch.setattr(server, "WORKSPACE_ROOT", home)
    monkeypatch.setattr(settings, "load_provenance_enabled", lambda: True)
    conn, queue = _connection()

    def _update(payload: dict[str, object]) -> dict[str, object]:
        return {"method": "session/update", "params": {"update": payload}}

    cmd = "python3 - <<'EOF'\nprint('kept')\nEOF"
    await queue.put(
        _update(
            {
                "sessionUpdate": "tool_call",
                "toolCallId": "call_7",
                "title": "bash",
                "status": "pending",
                "rawInput": {"command": cmd},
            }
        )
    )
    await queue.put(
        _update(
            {"sessionUpdate": "tool_call_update", "toolCallId": "call_7", "status": "completed"}
        )
    )
    conn.start_idle_pump()
    await asyncio.sleep(0.1)
    await conn._stop_idle_pump()
    kept = provenance.provenance_dir(conn.canonical_id) / "scripts"
    assert [p.read_text() for p in kept.iterdir()] == ["print('kept')\n"]
    index = (provenance.provenance_dir(conn.canonical_id) / "scripts.jsonl").read_text()
    assert json.loads(index.splitlines()[0])["tool_call_id"] == "call_7"
