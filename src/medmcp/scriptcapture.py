"""Keep the code the assistant wrote and ran, as files next to the chat's run log.

A stack tool is a validated, versioned program; code the assistant writes itself
(a ``python`` heredoc, ``python -c``, an ``awk`` program, a ``.py`` it writes and
then runs) is not. :func:`medmcp.riskcheck.runs_assistant_code` already labels
such calls and the approval dialog always asks for them. This module makes them
traceable afterwards: when such a call settles, the exact code is written to
``<provenance>/<chat>/scripts/NNN_<tool>.<ext>`` and indexed in
``scripts.jsonl`` with its hash, approval decision, outcome and the paths it
named, labelled "not a validated tool". A call that did not run (rejected,
refused, turned back by the path guard) keeps nothing.

What is kept, per call:

* inline code: the body of each heredoc, the string after ``-c``/``-e``, an
  ``awk`` program;
* a script file the command runs (``python analysis.py``, ``Rscript x.R``,
  ``bash run.sh``): a copy of that file as it is when the call settles. Only a
  file with a code extension counts, so a data file handed to an interpreter
  (``python - data.csv``) is never copied, and a relative path in a command that
  changes folder (``cd``) is named, not guessed at;
* a code file written with ``write_file``/``edit``: the file after the write;
* nothing recognisable: the whole command, as ``.sh``.

Only regular files inside the workspace and at most :data:`MAX_BYTES` are
copied; the others are named in the index with the reason. Capture is best-effort and never
raises: provenance must not break a chat.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shlex
import stat
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from medmcp import harness, pathcheck, provenance, riskcheck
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
# Interpreter options that take a value, so the word after them is no script.
_VALUE_OPTIONS = frozenset({"-W", "-X", "-I", "-r", "--require", "--import"})
# Commands that change the working folder: a relative script path after one is
# not resolved, since the folder it was run from is unknown.
_CHANGES_FOLDER = frozenset({"cd", "pushd", "popd"})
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
                if arg == "-":
                    break  # the code comes from stdin (a heredoc, kept above)
                if arg == "-m":
                    break  # ``-m module`` runs no file of ours
                if arg.startswith("-"):
                    j += 2 if arg in _VALUE_OPTIONS else 1
                    continue
                if _code_ext(arg):
                    files.append(arg)
                break
        i += 1
    return inline, files


def _changes_folder(command: str) -> bool:
    """Whether *command* changes its working folder before something runs."""
    return any(tok in _CHANGES_FOLDER for tok in _split(_HEREDOC.sub("\n", command)))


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
    """The file's bytes, or None with the reason it was not kept.

    Opened without blocking and without following a final symlink, then checked
    to be a regular file: a named pipe would otherwise hang the read, and with it
    the chat's relay. The size cap holds while reading, not only before it.
    """
    path = _resolve(value, workspace)
    if not _inside(path, workspace):
        return None, "outside the workspace"
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return None, "not found when the call settled"
    except OSError as exc:
        return None, f"unreadable ({exc.strerror or exc})"
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None, "not a regular file"
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_BYTES + 1)
    except OSError as exc:
        return None, f"unreadable ({exc.strerror or exc})"
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_BYTES:
        return None, f"larger than {MAX_BYTES} bytes"
    return data, ""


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
    moved = _changes_folder(command)
    for value in files:
        if moved and not Path(value).is_absolute():
            skipped.append({"path": value, "reason": "working folder unknown (cd)"})
            continue
        _add_file(value, "script_file")
    if not pieces:
        pieces.append({"kind": "command", "ext": ".sh", "data": (command.rstrip() + "\n").encode()})
    return pieces, skipped


def _did_not_run(info: JsonDict) -> bool:
    """Whether the call never ran: rejected, refused, or turned back by the path guard."""
    decision = info.get("decision")
    if decision is not None and not str(decision).startswith("allow"):
        return True
    return harness.PATHGUARD_MARKER in json.dumps(info.get("rawOutput"), default=str)


def _next_number(index: Path, scripts: Path) -> int:
    """One past both the index's entries and the highest file number in *scripts*.

    Counting the files too means an entry whose index line was never written
    cannot have its files reused by the next call.
    """
    count = 0
    with contextlib.suppress(OSError), index.open(encoding="utf-8") as f:
        count = sum(1 for line in f if line.strip())
    highest = 0
    with contextlib.suppress(OSError):
        for child in scripts.iterdir():
            prefix = child.name.split("_", 1)[0]
            if prefix.isdigit():
                highest = max(highest, int(prefix))
    return max(count, highest) + 1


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
    no assistant-written code or did not run, or when anything goes wrong (logged,
    never raised).
    """
    try:
        name = str(info.get("toolName") or info.get("title") or "")
        server, tool = provenance.split_tool_name(name, server_names)
        if server != "builtin":
            return None
        arguments = pathcheck.coerce_arguments(info.get("rawInput"))
        if not riskcheck.runs_assistant_code(tool, arguments) or _did_not_run(info):
            return None
        pieces, skipped = _pieces_for(tool, arguments, workspace)
        base = provenance.provenance_dir(session_id)
        scripts = base / SCRIPTS_DIR
        scripts.mkdir(parents=True, exist_ok=True)
        index = base / INDEX_FILE
        number = _next_number(index, scripts)
        safe_tool = re.sub(r"[^A-Za-z0-9_-]+", "_", tool) or "tool"
        files: list[JsonDict] = []
        for k, piece in enumerate(pieces):
            suffix = "" if len(pieces) == 1 else f"_{k + 1}"
            fname = f"{number:03d}_{safe_tool}{suffix}{piece['ext']}"
            data = cast("bytes", piece["data"])
            with (scripts / fname).open("xb") as out:  # never over an earlier entry
                out.write(data)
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
