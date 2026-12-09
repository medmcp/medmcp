"""Reproduce: a stack result holding a number JSON cannot carry plainly breaks the chat.

``just e2e-large-numbers IMAGE`` runs the shipped ``docker-compose.ghcr.yml``
with a scripted model (``numbers_llm.py``) and a one-tool stack
(``numbers_stack.py``). The model calls ``measure`` four times in one turn; the
results hold positive infinity, NaN, an overflowed float and an integer of 5000
digits. A stack writes the first three as ``Infinity``/``NaN``, which no
browser accepts as JSON, and Python refuses to read the last one back.

The check reads every frame the way the browser does (strict JSON). FIXED
(exit 0) when every frame parses, the model gets the huge number as a result
(before the fix the core's MCP client dropped that answer and the call hung as
a background task for good), the turn ends, and a second chat still works;
else BROKEN (exit 1). Needs docker with compose >= 2.24.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import httpx
import websockets
from websockets.typing import Origin

JsonDict = dict[str, Any]

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PROJECT = "medmcp-e2e-numbers"
PORT = 18112
PASSWORD = "e2e-password-0123456789abcdef"
STACK_IMAGE = "medmcp-e2e-numbers-stack:latest"
BASE = f"http://127.0.0.1:{PORT}"
AUTH = {"Authorization": f"Bearer {PASSWORD}"}

OVERRIDE = """\
services:
  llm:
    image: {image}
    pull_policy: never
    entrypoint: ["python3", "-u", "/e2e/llm.py"]
    devices: !reset []
    volumes: !override
      - "{llm}:/e2e/llm.py:ro"
    healthcheck: !override
      test:
        - CMD
        - python3
        - -c
        - import socket; socket.create_connection(('127.0.0.1', 11434))
      interval: 2s
      retries: 30
  llm-init:
    profiles: [never]
  llm-warmup:
    profiles: [never]
  docker-guard:
    image: {image}
    pull_policy: never
  medmcp:
    image: {image}
    pull_policy: never
    depends_on: !override
      llm:
        condition: service_healthy
      docker-guard:
        condition: service_started
    environment:
      MEDMCP_LLM_SHIM: "1"
      MEDMCP_SHIM_TOOLS: "ollama"
      MEDMCP_UPDATE_CHECK: "0"
      MEDMCP_AUTO_TITLES: "0"
      MEDMCP_PASSWORD: "{password}"
      MEDMCP_CATALOG_URL: "/app/catalog.ghcr.json"
    ports: !override
      - "127.0.0.1:{port}:8100"
"""

STACK_DOCKERFILE = """\
FROM {image}
COPY server.py /e2e/server.py
COPY skills /e2e/skills
LABEL org.medmcp.stack='{{"name": "medmcp-e2e", "skills_path": "/e2e/skills"}}'
ENTRYPOINT ["python3", "/e2e/server.py"]
"""


def _docker_runtime_dir() -> str:
    """Where the compose file finds ``docker.sock``: the rootless socket, else the system one."""
    rootless = os.environ.get("XDG_RUNTIME_DIR", "")
    return rootless if rootless and Path(rootless, "docker.sock").exists() else "/var/run"


def _run(*args: str, env: dict[str, str], check: bool = True) -> str:
    proc = subprocess.run(args, capture_output=True, text=True, env=env, timeout=900)
    if check and proc.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout + proc.stderr


def _wait_healthy(timeout: float = 180) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with contextlib.suppress(httpx.HTTPError):
            if httpx.get(f"{BASE}/healthz", timeout=2).status_code == 200:
                return
        time.sleep(1)
    raise RuntimeError("the core did not come up")


def _strict(raw: str | bytes) -> JsonDict | None:
    """The frame as a browser's ``JSON.parse`` reads it, or None when it would throw."""

    def reject(token: str) -> object:
        raise ValueError(token)

    try:
        frame: object = json.loads(raw, parse_constant=reject)
    except ValueError:
        return None
    return cast("JsonDict", frame) if isinstance(frame, dict) else None


async def _chat(prompt: str) -> JsonDict:
    """Run one chat, approving each call; report its frames, calls and how it ended."""
    report: JsonDict = {"invalid_frames": [], "completed_calls": 0, "errors": [], "ended": False}
    async with websockets.connect(
        f"ws://127.0.0.1:{PORT}/ws/chat",
        origin=Origin(f"http://127.0.0.1:{PORT}"),
        additional_headers=AUTH,
        max_size=None,
    ) as ws:
        sent = False
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=120)
            except TimeoutError:
                return report
            frame = _strict(raw)
            if frame is None:
                report["invalid_frames"].append(str(raw)[:200])
                continue
            kind = frame.get("type")
            if kind == "ready" and not sent:
                await ws.send(json.dumps({"type": "prompt", "text": prompt}))
                sent = True
            elif kind == "permission_request":
                opts: list[JsonDict] = frame["options"]
                once = next((o for o in opts if o["kind"] == "allow_once"), opts[0])
                reply = {"requestId": frame["requestId"], "optionId": once["optionId"]}
                await ws.send(json.dumps({"type": "permission", **reply}))
            elif kind == "tool_call_update" and frame.get("status") == "completed":
                report["completed_calls"] += 1
            elif kind == "error":
                report["errors"].append(str(frame.get("message") or frame))
            elif kind == "done":
                report["ended"] = True
                return report


def _scenario(env: dict[str, str], compose: list[str]) -> bool:
    resp = httpx.post(
        f"{BASE}/api/stacks/install", json={"image": STACK_IMAGE}, headers=AUTH, timeout=300
    )
    if resp.status_code != 200:
        raise RuntimeError(f"stack install failed: {resp.status_code} {resp.text[:300]}")
    first = asyncio.run(_chat("measure it four ways"))
    second = asyncio.run(_chat("measure it again"))
    told = [
        json.loads(line.split("TOOL-RESULT ", 1)[1])
        for line in _run(*compose, "logs", "--no-log-prefix", "llm", env=env).splitlines()
        if "TOOL-RESULT " in line
    ]
    core_log = _run(*compose, "logs", "--no-log-prefix", "medmcp", env=env, check=False)
    crashed = "vibe-acp reader crashed" in core_log
    print("first chat:", json.dumps(first, indent=2))
    print("second chat:", json.dumps(second, indent=2))
    print("the model was told:", json.dumps([t[:160] for t in told], indent=2))
    print("reader crashed:", crashed)
    # The huge number reached the model as a result, not as a call still running.
    got_huge = any('"kind":"huge"' in t.replace(" ", "") for t in told)
    print("the model got the huge number:", got_huge)
    return (
        got_huge
        and not first["invalid_frames"]
        and not second["invalid_frames"]
        and first["ended"]
        and first["completed_calls"] >= 4
        and second["ended"]
        and not crashed
    )


def main() -> int:
    """Set up, run the chat, tear down."""
    parser = argparse.ArgumentParser(description="Reproduce: a huge number breaks the chat")
    parser.add_argument("--image", default="medmcp-core:dev", help="core image to test")
    parser.add_argument("--keep", action="store_true", help="leave the project running")
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="medmcp-e2e-numbers-")).resolve()
    workspace = tmp / "ws"
    workspace.mkdir()
    shutil.copy(HERE / "numbers_llm.py", tmp / "llm.py")
    stack = tmp / "stack"
    (stack / "skills" / "measure").mkdir(parents=True)
    shutil.copy(HERE / "numbers_stack.py", stack / "server.py")
    (stack / "skills" / "measure" / "SKILL.md").write_text(
        "---\nname: measure\ndescription: e2e skill\n---\nMeasure.\n"
    )
    (stack / "Dockerfile").write_text(STACK_DOCKERFILE.format(image=args.image))
    override = tmp / "override.yml"
    override.write_text(
        OVERRIDE.format(image=args.image, llm=tmp / "llm.py", password=PASSWORD, port=PORT)
    )
    env = {
        **os.environ,
        "MEDMCP_WORKSPACE": str(workspace),
        "XDG_RUNTIME_DIR": _docker_runtime_dir(),
    }
    compose = [
        "docker", "compose", "-p", PROJECT,
        "-f", str(REPO / "docker-compose.ghcr.yml"), "-f", str(override),
    ]  # fmt: skip
    fixed = False
    try:
        _run("docker", "build", "-q", "-t", STACK_IMAGE, str(stack), env=env)
        _run(*compose, "up", "-d", env=env)
        _wait_healthy()
        fixed = _scenario(env, compose)
    except RuntimeError as exc:
        print(f"could not run the scenario: {exc}", file=sys.stderr)
        print(_run(*compose, "logs", "--tail", "80", env=env, check=False), file=sys.stderr)
    finally:
        if not args.keep:
            _run(*compose, "down", "-v", env=env, check=False)
            leftovers = _run(
                "docker", "ps", "-aq", "--filter", f"label=org.medmcp.agent-of={PROJECT}-medmcp-1",
                env=env, check=False,
            ).split()  # fmt: skip
            if leftovers:
                _run("docker", "rm", "-f", *leftovers, env=env, check=False)
            _run("docker", "rmi", STACK_IMAGE, env=env, check=False)
            shutil.rmtree(tmp, ignore_errors=True)
    print("FIXED: every frame parsed and the chats went on" if fixed else "BROKEN")
    return 0 if fixed else 1


if __name__ == "__main__":
    sys.exit(main())
