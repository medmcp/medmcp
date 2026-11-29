"""Keep the code the assistant wrote and ran, as files next to the chat's run log.

A stack tool is a validated, versioned program; code the assistant writes itself
(a ``python`` heredoc, ``python -c``, an ``awk`` program, a ``.py`` it writes and
then runs) is not. :func:`medmcp.riskcheck.runs_assistant_code` already labels
such calls and the approval dialog always asks for them. This module makes them
traceable afterwards: when such a call settles, the exact code is written to
``<provenance>/<chat>/scripts/NNN_<tool>.<ext>`` and indexed in
``scripts.jsonl`` with its hash, approval decision, outcome and the paths it
named, labelled "not a validated tool".

What is kept, per call:

* inline code: the body of each heredoc, the string after ``-c``/``-e``, an
  ``awk`` program;
* a script file the command runs (``python analysis.py``, ``Rscript x.R``,
  ``bash run.sh``): a copy of that file as it is when the call settles;
* a code file written with ``write_file``/``edit``: the file after the write;
* nothing recognisable: the whole command, as ``.sh``.

Only files inside the workspace and at most :data:`MAX_BYTES` are copied; the
others are named in the index with the reason. Capture is best-effort and never
raises: provenance must not break a chat.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from medmcp import pathcheck, provenance, riskcheck
from medmcp.statefile import read_jsonl

JsonDict = dict[str, Any]

log: logging.Logger = logging.getLogger(__name__)

SCRIPTS_DIR = "scripts"
INDEX_FILE = "scripts.jsonl"
# A script copy larger than this is named in the index, not kept.
MAX_BYTES = 1_000_000
LABEL = "not a validated tool"

# Interpreter (by basename, version suffix dropped) → file extension.
_INTERPRETERS: dict[str, str] = {
    "python": ".py",
    "Rscript": ".R",
    "R": ".R",
    "node": ".js",
    "deno": ".js",
    "bun": ".js",
    "perl": ".pl",
    "ruby": ".rb",
    "julia": ".jl",
    "php": ".php",
    "lua": ".lua",
    "octave": ".m",
    "matlab": ".m",
    "bash": ".sh",
    "sh": ".sh",
    "zsh": ".sh",
    "ksh": ".sh",
    "dash": ".sh",
}
_CODE_EXTS = (".py", ".r", ".R", ".sh", ".bash", ".js", ".mjs", ".jl", ".pl", ".rb", ".m", ".php")
# ``<<EOF`` / ``<<-'EOF'`` / ``<< "PY"`` up to its terminator line.
_HEREDOC = re.compile(
    r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1[^\n]*\n(.*?)\n[ \t]*\2[ \t]*(?:\n|$)", re.S
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _interpreter_ext(token: str) -> str | None:
    """``.py`` for ``python3.12`` or ``/usr/bin/python``; None if not an interpreter."""
    name = Path(token).name
    name = re.sub(r"[0-9.]+$", "", name) or name
    return _INTERPRETERS.get(name)


def _code_ext(name: str) -> str | None:
    for ext in _CODE_EXTS:
        if name.endswith(ext):
            return ext
    return None


def _heredoc_pieces(command: str) -> list[tuple[str, str]]:
    """(extension, body) per heredoc, the extension from the command that reads it."""
    pieces: list[tuple[str, str]] = []
    for m in _HEREDOC.finditer(command):
        line_start = command.rfind("\n", 0, m.start()) + 1
        head = command[line_start : m.start()]
        ext = ".txt"
        target = re.search(r">\s*(\S+)\s*$", head) or re.search(r">\s*(\S+)", head)
        if target and _code_ext(target.group(1)):
            ext = cast("str", _code_ext(target.group(1)))
        else:
            for word in reversed(re.split(r"[\s;&|()]+", head)):
                found = _interpreter_ext(word) if word else None
                if found:
                    ext = found
                    break
        pieces.append((ext, m.group(3) + "\n"))
    return pieces


def _split(command: str) -> list[str]:
    try:
        return shlex.split(command, comments=False, posix=True)
    except ValueError:
        return command.split()


def _inline_and_files(command: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Inline code strings (extension, code) and script paths a shell command runs."""
    without_heredocs = _HEREDOC.sub("\n", command)
    tokens = _split(without_heredocs)
    inline: list[tuple[str, str]] = []
    files: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        ext = _interpreter_ext(tok)
        if Path(tok).name == "awk":
            for later in tokens[i + 1 :]:
                if later.startswith("-"):
                    continue
                if "{" in later or "}" in later:
                    inline.append((".awk", later + "\n"))
                break
        elif ext is not None:
            j = i + 1
            while j < len(tokens):
                arg = tokens[j]
                if arg in {"-c", "-e"} and j + 1 < len(tokens):
                    inline.append((ext, tokens[j + 1] + "\n"))
                    break
                if re.fullmatch(r"-\w*c", arg) and ext == ".sh" and j + 1 < len(tokens):
                    inline.append((".sh", tokens[j + 1] + "\n"))
                    break
                if arg.startswith("-"):
                    j += 1
                    if arg in {"-m", "-W", "-X"}:
                        j += 1  # takes a value; ``-m module`` runs no file of ours
                        break
                    continue
                if arg != "-" and (_code_ext(arg) or ext != ".sh"):
                    files.append(arg)
                break
        i += 1
    return inline, files


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _resolve(value: str, workspace: Path) -> Path:
    p = Path(value)
    return p if p.is_absolute() else workspace / p


def _read_copy(value: str, workspace: Path) -> tuple[bytes | None, str]:
    """The file's bytes, or None with the reason it was not kept."""
    path = _resolve(value, workspace)
    if not _inside(path, workspace):
        return None, "outside the workspace"
    try:
        size = path.stat().st_size
    except OSError:
        return None, "not found when the call settled"
    if size > MAX_BYTES:
        return None, f"larger than {MAX_BYTES} bytes"
    try:
        return path.read_bytes(), ""
    except OSError as exc:
        return None, f"unreadable ({exc.strerror or exc})"


def _pieces_for(
    tool: str, arguments: JsonDict, workspace: Path
) -> tuple[list[JsonDict], list[JsonDict]]:
    """What to keep for one call: pieces ``{kind, ext, data, source}`` and skipped files."""
    pieces: list[JsonDict] = []
    skipped: list[JsonDict] = []

    def _add_file(value: str, kind: str) -> None:
        data, reason = _read_copy(value, workspace)
        if data is None:
            skipped.append({"path": value, "reason": reason})
            return
        ext = _code_ext(value) or Path(value).suffix or ".txt"
        pieces.append({"kind": kind, "ext": ext, "data": data, "source": value})

    if tool in {"write_file", "edit"}:
        for key, value in arguments.items():
            if isinstance(value, str) and (
                "path" in key.lower() or key.lower() in {"file", "filename"}
            ):
                _add_file(value, "written_file")
        return pieces, skipped

    command = arguments.get("command")
    if not isinstance(command, str):
        command = json.dumps(arguments)
    for ext, body in _heredoc_pieces(command):
        pieces.append({"kind": "heredoc", "ext": ext, "data": body.encode()})
    inline, files = _inline_and_files(command)
    for ext, code in inline:
        pieces.append({"kind": "inline", "ext": ext, "data": code.encode()})
    for value in files:
        _add_file(value, "script_file")
    if not pieces:
        pieces.append({"kind": "command", "ext": ".sh", "data": (command.rstrip() + "\n").encode()})
    return pieces, skipped


def _exit_code(info: JsonDict) -> int | None:
    raw = info.get("rawOutput")
    if isinstance(raw, dict):
        for key in ("exit_code", "exitCode", "returncode", "return_code"):
            value = cast("JsonDict", raw).get(key)
            if isinstance(value, int):
                return value
    return None


def _next_number(index: Path) -> int:
    try:
        with index.open(encoding="utf-8") as f:
            return sum(1 for line in f if line.strip()) + 1
    except OSError:
        return 1


def capture(
    session_id: str,
    tc_id: str,
    info: JsonDict,
    server_names: list[str],
    workspace: Path,
) -> JsonDict | None:
    """Keep the code of one settled call if the assistant wrote it; return its index entry.

    ``info`` is the relay's tool-call state (``toolName``/``title``, ``rawInput``,
    ``status``, ``rawOutput``, ``decision``). Returns ``None`` for a call that runs
    no assistant-written code, or when anything goes wrong (logged, never raised).
    """
    try:
        name = str(info.get("toolName") or info.get("title") or "")
        server, tool = provenance.split_tool_name(name, server_names)
        if server != "builtin":
            return None
        arguments = pathcheck.coerce_arguments(info.get("rawInput"))
        if not riskcheck.runs_assistant_code(tool, arguments):
            return None
        pieces, skipped = _pieces_for(tool, arguments, workspace)
        base = provenance.provenance_dir(session_id)
        scripts = base / SCRIPTS_DIR
        scripts.mkdir(parents=True, exist_ok=True)
        index = base / INDEX_FILE
        number = _next_number(index)
        safe_tool = re.sub(r"[^A-Za-z0-9_-]+", "_", tool) or "tool"
        files: list[JsonDict] = []
        for k, piece in enumerate(pieces):
            suffix = "" if len(pieces) == 1 else f"_{k + 1}"
            fname = f"{number:03d}_{safe_tool}{suffix}{piece['ext']}"
            data = cast("bytes", piece["data"])
            (scripts / fname).write_bytes(data)
            entry: JsonDict = {
                "file": f"{SCRIPTS_DIR}/{fname}",
                "kind": piece["kind"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            if piece.get("source"):
                entry["source_path"] = piece["source"]
            files.append(entry)
        paths: list[str] = []
        with contextlib.suppress(Exception):
            findings = pathcheck.check_tool_call_paths(info.get("rawInput"), workspace)
            paths = sorted({str(f.get("value")) for f in findings if f.get("value")})
        record: JsonDict = {
            "ts": _now(),
            "tool_call_id": tc_id,
            "tool": tool,
            "label": LABEL,
            "files": files,
            "status": str(info.get("status") or ""),
        }
        if skipped:
            record["not_kept"] = skipped
        decision = info.get("decision")
        if decision is not None:
            record["permission_decision"] = str(decision)
        exit_code = _exit_code(info)
        if exit_code is not None:
            record["exit_code"] = exit_code
        if paths:
            record["paths"] = paths
        with index.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        return record
    except Exception:
        log.warning("could not keep the assistant's code for %s", tc_id, exc_info=True)
        return None


def read_index(session_id: str) -> list[JsonDict]:
    """The chat's kept-code entries, oldest first (empty when there are none)."""
    return read_jsonl(provenance.provenance_dir(session_id) / INDEX_FILE)


def read_script(session_id: str, rel: str) -> str | None:
    """Text of one kept file named by its index entry (``scripts/NNN_…``), else None."""
    base = provenance.provenance_dir(session_id)
    path = base / rel
    if not _inside(path, base / SCRIPTS_DIR):
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
