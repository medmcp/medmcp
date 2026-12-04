"""Workspace UI server for MedMCP.

Serves the four-panel workspace frontend (file explorer, image viewer, workflow
manager, chat) and exposes, in this order below:

- a filesystem API rooted at ``WORKSPACE_ROOT`` (tree listing, raw file content
  for the viewer, rename/delete/mkdir/upload),
- settings, stacks (install/uninstall/catalog), GPUs and the update check,
- external MCP servers, the local and the cloud model,
- workflows: distill, replay (preview + streamed batch run), runs,
- the WebSocket chat endpoint that relays the vibe-acp agent loop to the
  browser (text chunks, tool calls, usage updates, interactive permission
  requests enriched with LLM explanations, risk tags and path checks),
- the sessions API behind the Chats menu (list/rename/archive/delete/fork/rewind).

Run with:  medmcp-workspace  (or ``just workspace``)

SECURITY MODEL
==============
1. The server binds to localhost only. There is no authentication — do NOT
   expose the port over a network.
2. Every tool call is gated by an interactive permission request forwarded to
   the browser; the user must click Approve before any side effect occurs.
   There is no auto-approval path. Do not add one. (One written, narrow
   exception: ``get_task`` reading a task of the same chat, see
   ``_ChatConnection._handle_permission``.)
3. Permission decisions are logged via the ``medmcp.audit`` logger (stderr)
   and mirrored to the session's provenance record when capture is enabled.
4. The filesystem API refuses paths that resolve outside ``WORKSPACE_ROOT``.

PROVENANCE
==========
When "Record provenance" is on, each chat session gets a Tier-1 record
(manifest on first prompt, run.jsonl per tool call, permissions.log).
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib
import io
import json
import logging
import os
import re
import shutil
import time
import zipfile
import zlib
from collections.abc import AsyncGenerator, Callable, Collection, Coroutine, Iterator
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import quote

import mcp.types as mcp_types
import uvicorn
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.types import ASGIApp, Receive, Scope, Send
from tree_sitter import Language, Node, Parser

from medmcp import (
    __version__,
    access,
    agentbox,
    approvals,
    batchplan,
    chat_export,
    distill,
    explain,
    gateway,
    harness,
    jobs,
    localmodels,
    origincheck,
    pathcheck,
    pathguard,
    previewgrant,
    provenance,
    replay,
    riskcheck,
    runrecord,
    runs,
    scriptcapture,
    sessions,
    settings,
    share,
    signing,
    tasks,
    titles,
    update,
    workflow,
)
from medmcp.acp import PROJECT_ROOT, JsonDict, VibeAcpClient
from medmcp.backend_broker import BackendBroker, CoreOp
from medmcp.backend_pool import BackendPool, BackendSpec
from medmcp.reasoning import ThoughtStripper
from medmcp.workspace_note import (
    build_dataset_notes,
    build_workspace_note,
    dataset_indexes,
    display_content_text,
    strip_workspace_note,
)
from medmcp.zipupload import MAX_BYTES as ZIP_MAX_BYTES
from medmcp.zipupload import ZipRejectedError, unpack_into

_audit: logging.Logger = logging.getLogger("medmcp.audit")
log: logging.Logger = logging.getLogger(__name__)

# Directory shown in the file explorer AND the agent's working directory (its
# tools run here, so it sees the same files as the explorer/viewer). Defaults
# to the repo's data/ directory; override with MEDMCP_WORKSPACE.
WORKSPACE_ROOT: Path = Path(
    os.environ.get("MEDMCP_WORKSPACE", str(Path(PROJECT_ROOT) / "data"))
).resolve()
FRONTEND_DIST: Path = Path(PROJECT_ROOT) / "frontend" / "dist"
DEFAULT_PORT: int = 8100

# What this instance was built from, baked in by the image build: a release
# tag (v1.2.3) for a released image, a commit sha for a rolling :main one,
# empty when running from a source checkout. The version alone cannot say
# which, since main carries the released version until the next bump.
BUILD: str = os.environ.get("MEDMCP_BUILD", "")

# Tool/VCS internals hidden from the explorer tree.
_SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".vibe",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".uv_cache",
    }
)
_TREE_MAX_DEPTH: int = 12
_TREE_MAX_ENTRIES_PER_DIR: int = 500
# Served by /api/raw under a CSP sandbox: these can carry script that would
# otherwise run with this origin when opened directly.
_SCRIPTABLE_SUFFIXES: frozenset[str] = frozenset(
    {".html", ".htm", ".xhtml", ".shtml", ".svg", ".svgz", ".xml", ".xsl", ".xslt"}
)
# Volume formats that are always stored uncompressed: /api/raw compresses them
# for the trip on request (``?gzip=1``). NRRD and MetaImage files may be either,
# as their header says, so they are sent as they are.
_RAW_VOLUME_SUFFIXES: frozenset[str] = frozenset({".nii", ".mgh", ".img", ".v16"})

# ── Persistent stack pool + broker (Layer 1; MEDMCP_STACK_POOL) ───────────────
# Created at startup only when the pool is enabled; None otherwise (the legacy
# per-call spawn). The pool lives in THIS process, so warm backends survive the
# vibe-acp restarts that stack/workflow changes trigger.
_pool: BackendPool | None = None
_broker: BackendBroker | None = None

# Replay runs in flight (see ``runs.py``). A run is a task in this process with a
# record on disk; sockets attach to it and detach from it without affecting it.
_runs: runs.RunManager = runs.RunManager()
# Stack calls approved in a chat, each spendable once by the broker: anything
# that reaches the broker socket without one is refused (see medmcp.approvals).
_approvals: approvals.ApprovalLedger = approvals.ApprovalLedger()
# Background jobs (see ``jobs.py``): containers the core starts for an approved
# stack call and leaves running. None when stacks cannot run jobs here.
_jobs: jobs.JobManager | None = None
# Ops the broker answers from this process for the agent-side helpers (the path
# guard, the LLM shim); each handler registers itself where it is defined.
_core_ops: dict[str, CoreOp] = {}


def _active_server(name: str) -> JsonDict | None:
    """An active stack's discovered server entry, or ``None``."""
    return next((s for s in settings.active_servers() if s["name"] == name), None)


# The path guard's recent denials of stack calls, until the LLM shim hands their
# reasons to the model (see pathguard.DenialNotes).
_denials: pathguard.DenialNotes = pathguard.DenialNotes()


def _record_denial_op(req: JsonDict) -> JsonDict:
    """Broker op ``record_denial``: the path guard denied a stack call, and why."""
    tool, reason = str(req.get("tool") or ""), str(req.get("reason") or "")
    if tool and reason:
        _denials.add(tool, reason)
    return {}


def _take_denial_op(req: JsonDict) -> JsonDict:
    """Broker op ``take_denial``: the reason of the oldest live denial of a tool, taken."""
    return {"reason": _denials.take(str(req.get("tool") or ""))}


_core_ops["record_denial"] = _record_denial_op
_core_ops["take_denial"] = _take_denial_op


def _record_job(started: jobs.Started) -> None:
    """Write a started job into the provenance of the chat that approved it."""
    job = started.job
    if not job.session or not settings.load_provenance_enabled():
        return
    provenance.record_job_started(
        job.session,
        job_id=job.id,
        server=job.stack,
        tool=job.tool,
        arguments=job.arguments or {},
        image=job.image,
        image_id=job.image_id,
        image_digest=started.image_digest,
        command=started.command,
        container=jobs.jobspec.container_name(job.id),
        gpu=job.gpu,
    )


async def _after_stack_call(
    stack: str, tool: str, args: JsonDict, approval: object, result: mcp_types.CallToolResult
) -> mcp_types.CallToolResult:
    """Broker hook: start the job an approved call's result asks for (if any)."""
    if _jobs is None:
        return result
    session = approval.session if isinstance(approval, approvals.Approval) else ""
    return await jobs.after_call(_jobs, stack, tool, args, session, result, _record_job)


def _tool_schema_op(req: JsonDict) -> JsonDict:
    """Broker op ``tool_schema``: a stack tool's input schema, if the pool knows it.

    The path guard asks for it to turn back a call whose arguments the schema
    rejects (:func:`medmcp.pathguard.check_schema`). *tool* is the route the
    harness names the call by (``mcp_<stack>.<tool>``) or MedMCP's
    ``<stack>_<tool>``. ``None`` when no known tool list has it: nothing is
    started to find out.
    """
    route = str(req.get("tool") or "")
    if _pool is None or not route:
        return {"schema": None}
    group, dot, tool = route.partition(".")
    # Longest name first so a stack whose name prefixes another cannot mis-bind.
    for stack in sorted(_pool.known_stacks(), key=len, reverse=True):
        if dot:
            if harness.mcp_group(stack) != group:
                continue
            name = tool
        elif route.startswith(f"{stack}_"):
            name = route[len(stack) + 1 :]
        else:
            continue
        return {"schema": (_pool.known_tools(stack) or {}).get(name)}
    return {"schema": None}


_core_ops["tool_schema"] = _tool_schema_op


# ── Tasks (a long stack call that finishes in the background; see tasks.py) ──
# None with the stack pool off (no broker, every call stays synchronous) and
# with MEDMCP_TASK_AFTER_SEC=0.
_tasks: tasks.TaskManager | None = None


def _task_args(req: JsonDict) -> tuple[JsonDict, str]:
    raw = req.get("args")
    args = cast("JsonDict", raw) if isinstance(raw, dict) else {}
    return args, str(args.get("task_id") or "")


def _task_get_op(req: JsonDict) -> JsonDict:
    """Broker op ``task_get``: what ``get_task`` returns for a task (reads only)."""
    _args, task_id = _task_args(req)
    result = (
        _tasks.tool_result(task_id) if _tasks is not None else tasks.unknown_task_result(task_id)
    )
    return {"result": result.model_dump(mode="json", by_alias=True, exclude_none=True)}


async def _task_cancel_op(req: JsonDict) -> JsonDict:
    """Broker op ``task_cancel``: stop a task, on the person's approval of exactly this call.

    Anything that reaches the socket can send the op, so like ``call_tool`` it
    runs only by spending the approval the person gave ``cancel_task`` with
    these arguments in the chat (see medmcp.approvals).
    """
    args, task_id = _task_args(req)

    def answer(text: str, *, error: bool = False) -> JsonDict:
        result = mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=text)], isError=error
        )
        return {"result": result.model_dump(mode="json", by_alias=True, exclude_none=True)}

    if not _approvals.consume(tasks.TASK_SERVER, tasks.CANCEL_TASK, args):
        _audit.warning("broker refused unapproved task cancel: %s", task_id)
        return answer("cancel_task was not approved for these arguments.", error=True)
    if _tasks is None or _tasks.get(task_id) is None:
        return await _stop_job_from_chat(task_id, answer)
    record = await _tasks.cancel(task_id)
    assert record is not None
    # The model asked for this stop and reads the outcome here: no automatic turn
    # to tell it again (a stop from the UI's list still is handed to the chat).
    _tasks.claim_delivery(record.session, [task_id])
    _audit.info("task cancelled from the chat: %s (%s)", task_id, record.status)
    if record.status == tasks.CANCELLED:
        return answer(f"Task {task_id} was stopped.")
    return answer(f"Task {task_id} had already ended: {record.status}.")


async def _stop_job_from_chat(job_id: str, answer: Callable[[str], JsonDict]) -> JsonDict:
    """cancel_task for a background job (its id from the job's start): stop it, as Stop does."""
    if _jobs is None:
        return answer(f"No task or job {job_id!r} is known.")
    try:
        job = await asyncio.to_thread(_jobs.get, job_id)
    except jobs.JobError:
        return answer(f"No task or job {job_id!r} is known.")
    if not job.running:
        return answer(f"Job {job_id} had already ended: {job.status}.")
    await asyncio.to_thread(_jobs.stop, job_id)
    _audit.info("job stopped from the chat: %s", job_id)
    return answer(f"Job {job_id} was stopped.")


_core_ops["task_get"] = _task_get_op
_core_ops["task_cancel"] = _task_cancel_op


def _chat_of(session: str) -> _ChatConnection | None:
    """The live connection of chat *session* (canonical id), if one is open."""
    return next((c for c in _connections if c.canonical_id == session), None)


async def _stop_task_backend(stack: str) -> None:
    """Stop *stack*'s backend for a cancelled task, unless another call still runs on it."""
    if _pool is not None and _pool.inflight(stack) == 0:
        await _pool.stop(stack)


async def _on_task_promoted(record: tasks.TaskRecord) -> None:
    """A stack call became a task: note it in the owning chat's provenance."""
    if not record.session or not settings.load_provenance_enabled():
        return
    waited = record.status_message.startswith("Waiting")
    with contextlib.suppress(Exception):
        await asyncio.to_thread(
            lambda: provenance.record_task_started(
                record.session,
                task_id=record.task_id,
                server=record.stack,
                tool=record.tool,
                arguments=record.arguments,
                waited=waited,
            )
        )


def _task_output(record: tasks.TaskRecord) -> tuple[str, object]:
    """A finished task's result as the model reads it, and its value for provenance."""
    if record.result is not None:
        result = mcp_types.CallToolResult.model_validate(record.result)
        return tasks.result_text(result), tasks.result_value(result)
    text = record.summary if record.status == tasks.COMPLETED else (record.error or "")
    return text, text


def _record_task_end(record: tasks.TaskRecord, call_event: JsonDict | None) -> None:
    """Write a finished task into its chat's transcript and provenance (blocking)."""
    text, value = _task_output(record)
    provenance.append_transcript(
        record.session, provenance.task_result_record(record.task_id, record.status, text)
    )
    if not settings.load_provenance_enabled():
        return
    provenance.record_task_finished(
        record.session,
        task_id=record.task_id,
        server=record.stack,
        tool=record.tool,
        status=record.status,
        duration_sec=record.elapsed_sec(time.time()),
        summary=tasks.clip(text, 500),
        call_event=call_event,
        output=value,
    )


async def _on_task_finished(record: tasks.TaskRecord) -> None:
    """A task ended: record it, settle its card and tell the chat (now or when opened)."""
    if not record.session:
        return
    call_event = _tasks.take_call_event(record.task_id) if _tasks is not None else None
    with contextlib.suppress(Exception):
        await asyncio.to_thread(_record_task_end, record, call_event)
    conn = _chat_of(record.session)
    if conn is not None:
        await conn.task_finished(record)


def tool_effect(stack: str, tool: str) -> str | None:
    """The effect *stack*'s *tool* declared (``read_only`` …), or ``None`` (untagged).

    Read from the pool's tool lists (see :mod:`medmcp.tooleffect`); nothing is
    started to find out. With the stack pool off — the host-native default — the
    core never lists a stack's tools itself, so every tool is untagged: the
    approval card then shows no effect, and nothing about approval changes.
    """
    return _pool.tool_effect(stack, tool) if _pool is not None else None


def _server_has_network(server: JsonDict) -> bool:
    """Whether a discovered stack runs as a container with network egress.

    Only an install the operator consented to network access for has that
    (``network: true`` on the image's label, see ``settings.install_stack_image``).
    """
    args = server.get("args")
    return (
        Path(str(server.get("command") or "")).name == "docker"
        and isinstance(args, list)
        and settings.stack_has_network([str(a) for a in cast("list[Any]", args)])
    )


def stack_tools(stack: str) -> list[JsonDict]:
    """*stack*'s tools as the pool last listed them: ``[{name, effect}]``, empty if unknown."""
    if _pool is None:
        return []
    effects = _pool.known_effects(stack) or {}
    return [{"name": name, "effect": effects.get(name)} for name in _pool.known_tools(stack) or {}]


def _resolve_backend_spec(name: str) -> BackendSpec | None:
    """Map an active stack name to its persistent-backend launch spec (pool callback)."""
    servers = settings.active_servers()
    entry = settings.build_backend_registry(servers).get(name)
    if entry is None:
        return None
    args = [str(a) for a in cast("list[Any]", entry["args"])]
    # Only the pooled backend is told the core runs jobs: its results come back
    # through the broker, which is what acts on a job request. A stack spawned
    # any other way (replay, the proxy's fallback) keeps its work in-container.
    declared = next((s.get("job") for s in servers if s["name"] == name), None)
    if _jobs is not None and declared and Path(str(entry["command"])).name == "docker":
        args = jobs.offer_args(args)
    return BackendSpec(
        name=name,
        command=str(entry["command"]),
        args=args,
        env={str(k): str(v) for k, v in cast("JsonDict", entry["env"]).items()},
        gpu=bool(entry["gpu"]),
        idle_ttl_sec=float(entry["idle_ttl_sec"]),
        startup_timeout_sec=float(entry["startup_timeout_sec"]),
        tool_timeout_sec=float(entry["tool_timeout_sec"]),
    )


@contextlib.asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Start the stack pool + broker on boot (when enabled); tear them down on exit."""
    global _pool, _broker, _gateway, _jobs, _tasks
    _audit.info("workspace password %s", "required" if access.required() else "not set")
    _audit.info(
        "agent runs %s",
        "in its own container" if agentbox.isolation_enabled() else "as a child process",
    )
    # The isolated agent's only way out, listening before the agent can start;
    # a core that cannot set it up leaves the agent unstartable, not unconfined.
    if _agent_launcher is not None:
        try:
            box = await asyncio.to_thread(_agent_launcher.prepare)
            # The agent's network reaches this server too; nothing on it may use the UI.
            access.refuse_network(box.subnet)
            _gateway = gateway.EgressGateway(box.gateway_host)
            await _gateway.start()
            agentbox.set_gateway_base(_gateway.base_url)
        except Exception:
            _audit.exception("agent isolation unavailable; the agent will not start")
    # Before any agent can run: fingerprint the legacy transcripts, so one that
    # appears in the agent-writable logs volume later is never replayed.
    recorded = await asyncio.to_thread(provenance.record_legacy_transcripts)
    if recorded:
        _audit.info("recorded %d legacy transcript(s)", recorded)
    # A run record still marked "running" was cut off by the previous process.
    interrupted = await asyncio.to_thread(runs.reconcile_interrupted)
    if interrupted:
        _audit.warning("marked %d interrupted replay run(s) as failed", interrupted)
    # An update helper that ran while no core was alive left its outcome on the
    # state volume; fold it in so the UI can say what happened.
    outcome = await asyncio.to_thread(update.collect_updater_result)
    if outcome:
        _audit.info("update outcome: %s", outcome)
    # Only a built image is ever updated from here, so only a built image looks:
    # a source checkout never contacts the release endpoint on its own.
    check_task = asyncio.create_task(_update_check_loop()) if BUILD else None
    outcome_task = (
        asyncio.create_task(_await_update_outcome())
        if outcome is None and await asyncio.to_thread(update.updater_pending)
        else None
    )
    # Stack manifests mount ``${MEDMCP_WORKSPACE}``, expanded from the environment
    # when they are loaded, and proxy children read it for their fallback cwd.
    # Assigned, not setdefault, so a relative value becomes the resolved path.
    os.environ["MEDMCP_WORKSPACE"] = str(WORKSPACE_ROOT)
    if settings.stack_pool_enabled():
        _pool = BackendPool(
            resolve_spec=_resolve_backend_spec,
            cwd=str(WORKSPACE_ROOT),
            schema_cache=settings.VIBE_STATE_DIR / "tool_schemas.json",
        )
        if settings.stack_jobs_enabled():
            _jobs = jobs.JobManager(
                workspace=str(WORKSPACE_ROOT),
                resolve_server=_active_server,
                max_jobs=settings.max_jobs,
            )
        if settings.stack_tasks_enabled():
            pool = _pool
            _tasks = tasks.TaskManager(
                after_sec=tasks.after_sec(),
                state_path=settings.VIBE_STATE_DIR / "tasks.json",
                is_gpu=pool.is_gpu,
                stop_backend=_stop_task_backend,
                on_promoted=_on_task_promoted,
                on_finished=_on_task_finished,
            )
            # A task the previous process was running did not survive it: its
            # chat is told on its next open, and its provenance says so now.
            for record in await asyncio.to_thread(_tasks.load):
                _audit.warning("task %s marked failed: %s", record.task_id, record.error)
                call_event = _tasks.take_call_event(record.task_id)
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(_record_task_end, record, call_event)
        _broker = BackendBroker(
            _pool,
            settings.backend_socket_path(),
            _approvals.spend,
            _after_stack_call,
            ops=_core_ops,
            tasks=_tasks,
        )
        try:
            await _broker.start()
            # Proxied config + backends.json exist from boot, before any tool call.
            await asyncio.to_thread(settings.sync_servers_to_vibe_config, settings.active_servers())
            log.info("stack pool enabled; broker at %s", settings.backend_socket_path())
        except Exception:
            log.exception("backend broker failed to start; proxy will direct-spawn")
    try:
        yield
    finally:
        for task in (check_task, outcome_task):
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
        await _runs.shutdown()
        # An isolated agent is a sibling container, not part of the compose
        # project: left running, it would outlive the core and hold its network.
        with contextlib.suppress(Exception):
            await _client.stop()
        if _broker is not None:
            await _broker.aclose()
        if _tasks is not None:
            await _tasks.aclose()
        if _pool is not None:
            await _pool.aclose()
        if _gateway is not None:
            await _gateway.aclose()
        # Job containers are left running on purpose: they are found again by
        # their labels when a core next starts (see medmcp.jobs).
        _broker = None
        _pool = None
        _gateway = None
        _jobs = None
        _tasks = None


async def _update_check_loop() -> None:
    """Look for a newer release once a day, starting a minute after boot.

    Off the boot path on purpose: a slow or absent network must never delay the
    UI. The hourly wake-up only re-evaluates the 24 h gate on ``checked_at``, so
    a restart does not reset the cadence and a long-running instance still
    checks daily. Failures are logged and retried at the next due time.
    """
    await asyncio.sleep(update.FIRST_CHECK_DELAY_SEC)
    while True:
        try:
            state = update.load_state()
            if update.auto_check_enabled(state) and update.check_due(state):
                await update.run_check()
        except Exception:
            log.exception("release check failed")
        await asyncio.sleep(3600)


async def _await_update_outcome() -> None:
    """Pick up the helper's result once it lands after this core came up.

    The helper's ``compose up`` returns — and its outcome is written — after
    the new core has already started, so the boot-time read usually finds
    nothing yet. Poll briefly; the page does the same on its side.
    """
    deadline = time.monotonic() + 15 * 60
    while time.monotonic() < deadline:
        await asyncio.sleep(5)
        try:
            outcome = await asyncio.to_thread(update.collect_updater_result)
        except Exception:
            log.exception("could not read the update outcome")
            return
        if outcome is not None:
            _audit.info("update outcome: %s", outcome)
            return


class OriginGuard:
    """Refuse browser requests that did not originate from the workspace's page.

    A pure-ASGI middleware rather than ``@app.middleware("http")`` because the
    exposure that matters most is the WebSocket one, which the HTTP decorator
    never sees: ``/ws/chat`` hands out a live agent session and ``/ws/replay``
    runs a workflow with no permission flow, and the same-origin policy does not
    apply to either — a page on any site can open them, and the server is the
    only thing that can say no. The upgrade is refused *before* ``accept``, so
    the handshake fails and no session is created.

    See :mod:`medmcp.origincheck` for what counts as acceptable and why the
    ``Host`` header is checked alongside ``Origin`` (DNS rebinding).
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap *app*, vetting every HTTP request and WebSocket upgrade."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request through, or refuse it without reaching the route."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        reason = origincheck.reject_reason(headers.get("host", ""), headers.get("origin", ""))
        if reason is None:
            await self.app(scope, receive, send)
            return
        _audit.warning("refused %s %s: %s", scope["type"], scope.get("path", ""), reason)
        if scope["type"] == "websocket":
            # The connect message has to be consumed before the close is sent;
            # closing before accept makes the handshake itself fail.
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        response = JSONResponse({"detail": reason}, status_code=403)
        await response(scope, receive, send)


class AccessGuard:
    """Refuse the isolated agent's network outright, and requests without the password.

    The origin check keeps other sites out, but lets a request with no ``Origin``
    through — every non-browser client. The agent container can reach this port
    over the network it shares with the core, and loopback is shared by every
    account on the machine (the password, when set). See :mod:`medmcp.access`.
    Pure ASGI for the same reason as :class:`OriginGuard`: the WebSocket upgrade
    is refused before ``accept``.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap *app*, checking the peer and the password on every request and upgrade."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request through, or refuse it without reaching the route."""
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        client = scope.get("client")
        if access.peer_refused(client[0] if client else None):
            await self._refuse(scope, receive, send, "agent network", 403)
            return
        if not access.needs_password(str(scope.get("path", ""))):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        if access.authorized(headers):
            await self.app(scope, receive, send)
            return
        await self._refuse(scope, receive, send, "no password", 401)

    @staticmethod
    async def _refuse(scope: Scope, receive: Receive, send: Send, reason: str, code: int) -> None:
        _audit.warning("refused %s %s: %s", scope["type"], scope.get("path", ""), reason)
        if scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008})
            return
        response = JSONResponse({"detail": reason}, status_code=code)
        await response(scope, receive, send)


app = FastAPI(title="MedMCP Workspace", lifespan=_lifespan)
# Outermost, so a refused request never reaches a route or a static file: the
# origin check first, then the peer and the password.
app.add_middleware(AccessGuard)
app.add_middleware(OriginGuard)

# One vibe-acp subprocess shared by every websocket connection. The subprocess
# cwd must stay PROJECT_ROOT — `uv run` resolves the project from it; the
# agent's working directory is set per session via session/new's cwd instead.
# The agent process is where an external server's credential — and a cloud
# model's API key — is needed; this process holds them so the operator does not
# have to plumb one into the deployment by hand. Passed as a provider, re-read
# on every (re)start.
# With MEDMCP_AGENT_ISOLATION=container it runs in a sibling container that has
# no docker socket, no state volume, a read-only view of its own config and no
# route out but this process's egress gateway, which holds the credentials — so
# the agent gets placeholders (see medmcp.agentbox, medmcp.gateway); otherwise as
# a child of this process, with the credentials themselves.
_agent_launcher: agentbox.ContainerLauncher | None = (
    agentbox.ContainerLauncher(os.environ.get("MEDMCP_WORKSPACE") or str(WORKSPACE_ROOT))
    if agentbox.isolation_enabled()
    else None
)
_client: VibeAcpClient = VibeAcpClient(
    extra_env=(
        (lambda: gateway.placeholder_env(settings.agent_secret_env()))
        if _agent_launcher is not None
        else settings.agent_secret_env
    ),
    launcher=_agent_launcher,
)
_gateway: gateway.EgressGateway | None = None

# Live websocket connections, so a settings-triggered vibe restart can close
# them (each client auto-reconnects into a fresh session on the new process).
_connections: set[_ChatConnection] = set()

# Strong refs to fire-and-forget background tasks (asyncio only keeps weak ones).
_background_tasks: set[asyncio.Task[Any]] = set()


def _spawn_background(coro: Coroutine[Any, Any, object]) -> None:
    """Run *coro* detached, holding a reference until it finishes."""
    task = asyncio.create_task(coro)
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


# ── Filesystem API ─────────────────────────────────────────


def _safe_path(rel: str) -> Path:
    """Resolve ``rel`` inside the workspace, rejecting traversal attempts."""
    if Path(rel).is_absolute():
        raise HTTPException(status_code=400, detail="absolute paths are not allowed")
    resolved = (WORKSPACE_ROOT / rel).resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT):
        raise HTTPException(status_code=400, detail="path escapes the workspace")
    return resolved


def _safe_entry(rel: str) -> Path:
    """Like :func:`_safe_path`, but the last component is kept as it is.

    For operations on the entry itself — delete, rename, upload — where following
    a final symlink would act on whatever it points at, possibly outside the
    workspace. The folder holding the entry is resolved and confined as usual.
    """
    name = Path(rel).name
    if name in {"", ".", ".."}:
        return _safe_path(rel)
    return _safe_path(str(Path(rel).parent)) / name


def _link_leaves_tree(path: Path) -> bool:
    """Whether *path* is a symlink the explorer must not look through.

    One pointing outside the workspace would list the host's files; one pointing
    at its own ancestor would recurse to the depth limit.
    """
    if not path.is_symlink():
        return False
    real = path.resolve()
    return not real.is_relative_to(WORKSPACE_ROOT) or path.parent.resolve().is_relative_to(real)


def _tree_node(path: Path, depth: int) -> JsonDict:
    """Build one explorer-tree node (recursing into directories)."""
    rel = str(path.relative_to(WORKSPACE_ROOT))
    node: JsonDict = {"id": rel, "name": path.name}
    leaves = _link_leaves_tree(path)
    if path.is_dir():
        children: list[JsonDict] = []
        if depth < _TREE_MAX_DEPTH and not leaves:
            try:
                entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            except PermissionError:
                entries = []
            shown = [e for e in entries if e.name not in _SKIP_DIRS]
            for child in shown[:_TREE_MAX_ENTRIES_PER_DIR]:
                children.append(_tree_node(child, depth + 1))
        node["children"] = children
    elif not leaves:
        with contextlib.suppress(OSError):
            node["size"] = path.stat().st_size
    return node


@app.get("/api/workspace")
async def get_workspace() -> JsonDict:
    """Return the workspace root path shown in the explorer header."""
    return {"root": str(WORKSPACE_ROOT)}


@app.get("/api/tree")
async def get_tree() -> JsonDict:
    """Return the full explorer tree for the workspace."""
    # The recursive walk stats every file; run it off the event loop so a
    # large (or network-mounted) workspace can't stall the chat websockets.
    root = await asyncio.to_thread(_tree_node, WORKSPACE_ROOT, 0)
    return {"tree": root.get("children", [])}


# One explorer folder level; the explorer asks for a folder's level when it is
# opened, so a large one is still listed whole (it renders virtualized).
_DIR_MAX_ENTRIES: int = 5000


def _dir_entry_node(entry: os.DirEntry[str], rel_dir: str) -> JsonDict:
    """One entry of a folder listing: a folder is marked ``dir``, a file carries its size."""
    path = Path(entry.path)
    rel = f"{rel_dir}/{entry.name}" if rel_dir else entry.name
    node: JsonDict = {"id": rel, "name": entry.name}
    leaves = entry.is_symlink() and _link_leaves_tree(path)
    try:
        is_dir = entry.is_dir()
    except OSError:
        is_dir = False
    if is_dir:
        node["dir"] = True
    elif not leaves:
        with contextlib.suppress(OSError):
            node["size"] = entry.stat().st_size
    return node


def _list_dir(rel: str) -> JsonDict:
    """One level of the explorer tree under workspace folder *rel* ("" = the root)."""
    parts = [p for p in Path(rel).parts if p not in {"", "."}]
    if ".." in parts:
        raise HTTPException(status_code=400, detail="'..' is not allowed")
    _safe_path(rel)  # confinement: the folder must resolve inside the workspace
    rel_dir = "/".join(parts)
    # Listed under the name it was asked by, so ids match the parent's listing
    # when the path passes through a link inside the workspace.
    path = WORKSPACE_ROOT.joinpath(*parts)
    # A link leaving the workspace, or pointing back at its own ancestor, is not
    # looked through at any depth (the tree shows such a folder as empty).
    through_link = any(
        _link_leaves_tree(WORKSPACE_ROOT.joinpath(*parts[: i + 1])) for i in range(len(parts))
    )
    if any(p in _SKIP_DIRS for p in parts) or through_link:
        return {"path": rel_dir, "children": [], "total": 0}
    if not path.is_dir():
        raise HTTPException(status_code=404, detail="folder not found")
    try:
        with os.scandir(path) as it:
            entries = [e for e in it if e.name not in _SKIP_DIRS]
    except PermissionError:
        entries = []

    def is_dir(e: os.DirEntry[str]) -> bool:
        try:
            return e.is_dir()
        except OSError:
            return False

    entries.sort(key=lambda e: (not is_dir(e), e.name.lower()))
    shown = entries[:_DIR_MAX_ENTRIES]
    return {
        "path": rel_dir,
        "children": [_dir_entry_node(e, rel_dir) for e in shown],
        "total": len(entries),
    }


@app.get("/api/tree/dir")
async def get_tree_dir(path: str = "") -> JsonDict:
    """Return one level of the explorer tree: the entries of folder ``path``.

    Folders carry ``dir`` (their own entries are fetched when they are opened),
    files their ``size``. ``total`` counts every entry, so a
    listing cut at the cap can say how many were left out.
    """
    return await asyncio.to_thread(_list_dir, path)


class _VolumeFileResponse(FileResponse):
    """``FileResponse`` reading in chunks sized for a volume, not a web page.

    Starlette's default is 64 KiB, which makes 3,600 read/await/send rounds of a
    225 MB CT, each one an anyio worker-thread hop. 1 MiB is what the upload and
    zip paths in this module already use.
    """

    chunk_size = 1024 * 1024


def _gzip_stream(path: Path) -> Iterator[bytes]:
    """Stream *path* as one gzip member, compressed a megabyte at a time.

    Level 1, because this is for a slow link and must keep ahead of it: on one
    EPYC 7413 core it compresses a 515 MB int16 CT at 82 MB/s of input to 47 %
    of its size, and a 515 MB label map at 632 MB/s to 1 %. zlib releases the
    GIL while it compresses, and Starlette runs this generator in its
    threadpool, as it does the zip download.
    """
    compressor = zlib.compressobj(1, zlib.DEFLATED, 31)
    with path.open("rb") as src:
        while chunk := src.read(_VolumeFileResponse.chunk_size):
            if out := compressor.compress(chunk):
                yield out
    yield compressor.flush()


def _if_none_match(header: str | None, etag: str) -> bool:
    """Whether an ``If-None-Match`` value matches *etag*.

    Weak comparison, which is what RFC 9110 prescribes for this header: the
    ``W/`` prefix is ignored on both sides and ``*`` matches any representation
    we hold. Splitting the list on commas is safe for the tags we issue (a
    quoted md5 of mtime and size, with no comma in it).
    """
    if not header or not etag:
        return False
    if header.strip() == "*":
        return True
    want = etag.removeprefix("W/")
    return any(tag.strip().removeprefix("W/") == want for tag in header.split(","))


@app.api_route("/api/raw/{rel_path:path}", methods=["GET", "HEAD"])
async def get_raw(
    rel_path: str, request: Request, optional: bool = False, gzip: bool = False
) -> Response:
    """Serve a file's raw bytes (viewer content, downloads).

    ``no-cache`` because a tool rewrites files in place: without it a browser
    treats a response for a days-old file as fresh for hours (heuristic
    freshness off ``Last-Modified``) and keeps showing the overlay from before
    the segmentation ran. ``no-cache`` means "revalidate", not "do not store",
    so an ``If-None-Match`` round trip is the whole cost of being sure a cached
    volume is still current — provided we answer it. Starlette's
    ``FileResponse`` reads only ``If-Range``, so without the branch below every
    revalidation re-sent the entire file, which for a 225 MB CT is the
    difference between a reload that is instant and one that is not. HEAD is
    answered too, as it was before conditional requests worked here.

    ``?optional=1`` answers a missing file with 204 instead of 404, for a file
    the caller only uses if it is there (a label map's name table): a browser
    logs every 404 to its console as an error, whatever the page does with it.
    The path is checked against the workspace either way.

    ``?gzip=1`` sends an uncompressed volume (``_RAW_VOLUME_SUFFIXES``)
    gzip-compressed, which the viewer asks for once it has measured a slow
    link; any other file is sent as it is. The framing is the viewer's, not
    HTTP's: ``application/gzip``, the file's size in ``X-Decoded-Length`` and no
    ``Content-Encoding``, so the browser hands over the compressed bytes, which
    the viewer counts for its progress and inflates itself, and nothing on the
    way decodes or re-encodes them. The validators are the file's, as on the
    plain path, so a copy the viewer holds is revalidated the same way. A HEAD
    gets the headers without anything being compressed; ranges are not served
    compressed.
    """
    path = _safe_path(rel_path)
    if not path.is_file():
        if optional:
            return Response(status_code=204, headers={"Cache-Control": "no-cache"})
        raise HTTPException(status_code=404, detail="file not found")
    headers = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}
    if path.suffix.lower() in _SCRIPTABLE_SUFFIXES:
        # Opened directly in a tab, a workspace HTML or SVG file would otherwise
        # run with this origin and could drive /ws/chat and /ws/replay. The
        # viewer's iframe is sandboxed the same way, so nothing it shows changes.
        headers["Content-Security-Policy"] = "sandbox allow-scripts"
    # Stat once, here: it gives the validators before the response is sent (so
    # they can be compared) and spares Starlette its own stat in a worker thread.
    stat = path.stat()
    response = _VolumeFileResponse(path, headers=headers, stat_result=stat)
    etag = response.headers.get("etag", "")
    if _if_none_match(request.headers.get("if-none-match"), etag):
        # The client's copy is current. A 304 carries the validators and no body.
        return Response(
            status_code=304,
            headers={
                "Cache-Control": headers["Cache-Control"],
                "ETag": etag,
                "Last-Modified": response.headers.get("last-modified", ""),
            },
        )
    if gzip and path.suffix.lower() in _RAW_VOLUME_SUFFIXES:
        framed = {
            **headers,
            "ETag": etag,
            "Last-Modified": response.headers.get("last-modified", ""),
            "X-Decoded-Length": str(stat.st_size),
        }
        body = iter(()) if request.method == "HEAD" else _gzip_stream(path)
        return StreamingResponse(body, media_type="application/gzip", headers=framed)
    return response


# The kernel writes a mount path's space, tab, newline and backslash as octal
# escapes (\040, \011, \012, \134); every other byte, non-ASCII included, raw.
_MOUNTINFO_ESCAPE = re.compile(rb"\\([0-7]{3})")


def _unescape_mount_path(raw: bytes) -> Path:
    """A ``/proc/self/mountinfo`` path field as a :class:`Path`."""
    unescaped = _MOUNTINFO_ESCAPE.sub(lambda m: bytes([int(m.group(1), 8)]), raw)
    return Path(os.fsdecode(unescaped))


def _mount_points() -> set[Path]:
    """Every mount point this process sees.

    Read from the mount table rather than :func:`os.path.ismount`, which compares
    device numbers and so misses a bind mount from the same filesystem — how a
    drive bind-mounted into the workspace on the host usually lands. Parsed as
    bytes: the table is not text, and decoding it as such mangles a non-ASCII
    path. Empty where there is no ``/proc``; callers also ask ``os.path.ismount``.
    """
    try:
        table = Path("/proc/self/mountinfo").read_bytes()
    except OSError:
        return set()
    points: set[Path] = set()
    for line in table.splitlines():
        fields = line.split(b" ")
        if len(fields) > 4:
            points.add(_unescape_mount_path(fields[4]))
    return points


def _refuse_mount_point(path: Path) -> None:
    """Reject moving or deleting a mount point, or a folder holding one.

    Deleting one would empty the whole drive behind it before failing on the
    mount point itself. Files and folders *on* the drive are handled like any
    others.
    """
    if os.path.ismount(path) or any(m.is_relative_to(path) for m in _mount_points()):
        raise HTTPException(
            status_code=400,
            detail="this is or holds a mounted drive; it cannot be moved or deleted",
        )


class _ZipSink(io.RawIOBase):
    """Unseekable write target that hands out what the zip writer produced so far.

    Being unseekable is the point: :mod:`zipfile` then writes each member's sizes
    in a trailing data descriptor instead of seeking back, so the archive can be
    streamed while it is built rather than staged on disk first.
    """

    def __init__(self) -> None:
        """Start with nothing buffered."""
        super().__init__()
        self._buf = bytearray()

    def writable(self) -> bool:
        """Accept writes (``io.RawIOBase`` defaults to read-only)."""
        return True

    def write(self, b: Any) -> int:  # noqa: ANN401 - io's buffer protocol type
        """Buffer *b* until the next :meth:`take`."""
        data = bytes(b)
        self._buf += data
        return len(data)

    def take(self) -> bytes:
        """Return and clear everything written since the last call."""
        out = bytes(self._buf)
        self._buf.clear()
        return out


def _zip_members(root: Path) -> Iterator[tuple[Path, str]]:
    """Yield ``(file, archive name)`` for every regular file under *root*.

    Symlinks are skipped, never followed — a link inside the workspace can point
    anywhere on the host, and the archive must not carry what it points at. The
    explorer's skip list (``.git``, virtualenvs, ...) applies here too.
    """
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SKIP_DIRS and not (here / d).is_symlink()
        )
        for name in sorted(filenames):
            path = here / name
            if path.is_symlink() or not path.is_file():
                continue
            yield path, str(Path(root.name) / path.relative_to(root))


def _zip_stream(root: Path) -> Iterator[bytes]:
    """Stream *root* as a zip archive, one megabyte of input at a time.

    Members are stored, not deflated: imaging data is mostly compressed already
    (``.nii.gz``), and storing keeps a multi-gigabyte download I/O-bound.
    """
    sink = _ZipSink()
    with zipfile.ZipFile(sink, "w", compression=zipfile.ZIP_STORED) as zf:
        for path, arcname in _zip_members(root):
            info = zipfile.ZipInfo.from_file(path, arcname)
            try:
                with path.open("rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                    while chunk := src.read(1024 * 1024):
                        dst.write(chunk)
                        yield sink.take()
            except OSError:
                log.warning("skipping unreadable file in zip download: %s", path)
            yield sink.take()
    yield sink.take()


@app.get("/api/files/download")
async def get_download(path: str) -> Response:
    """Download a file, or a directory as a streamed ``.zip``."""
    target = _safe_path(path)
    if target.is_file():
        return FileResponse(target, filename=target.name)
    if not target.is_dir():
        raise HTTPException(status_code=404, detail="not found")
    name = target.name or WORKSPACE_ROOT.name or "workspace"
    return StreamingResponse(
        _zip_stream(target),
        media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(name)}.zip"},
    )


class MkdirPayload(BaseModel):
    """Request body for directory creation."""

    path: str


@app.post("/api/files/mkdir")
async def post_mkdir(payload: MkdirPayload) -> JsonDict:
    """Create a directory (parents included)."""
    path = _safe_path(payload.path)
    path.mkdir(parents=True, exist_ok=True)
    return {"ok": True}


class RenamePayload(BaseModel):
    """Request body for rename/move."""

    path: str
    new_path: str


@app.post("/api/files/rename")
async def post_rename(payload: RenamePayload) -> JsonDict:
    """Rename or move a file/directory inside the workspace."""
    src = _safe_entry(payload.path)
    dst = _safe_entry(payload.new_path)
    _refuse_mount_point(src)
    if not (src.exists() or src.is_symlink()):
        raise HTTPException(status_code=404, detail="source not found")
    if dst.exists() or dst.is_symlink():
        raise HTTPException(status_code=409, detail="target already exists")
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dst)
    return {"ok": True}


@app.delete("/api/files")
async def delete_file(path: str) -> JsonDict:
    """Delete a file or directory (recursive). The UI confirms before calling."""
    target = _safe_entry(path)
    if target == WORKSPACE_ROOT:
        raise HTTPException(status_code=400, detail="refusing to delete the workspace root")
    _refuse_mount_point(target)
    if not (target.exists() or target.is_symlink()):
        raise HTTPException(status_code=404, detail="not found")
    if target.is_dir() and not target.is_symlink():
        await asyncio.to_thread(shutil.rmtree, target)
    else:
        target.unlink()
    return {"ok": True}


@app.post("/api/files/upload")
async def post_upload(file: UploadFile, dir: str = "") -> JsonDict:
    """Store an uploaded file under ``dir`` (workspace-relative)."""
    target_dir = _safe_path(dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    name = Path(file.filename or "upload.bin").name
    if name in {"", ".", ".."}:
        raise HTTPException(status_code=400, detail="invalid file name")
    target = target_dir / name
    try:
        # O_NOFOLLOW: a symlink under that name would take the upload wherever
        # it points, outside the workspace included.
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o666)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise HTTPException(status_code=400, detail="a link with that name exists") from exc
        if exc.errno == errno.EISDIR:
            raise HTTPException(status_code=409, detail="a folder with that name exists") from exc
        raise
    with os.fdopen(fd, "wb") as fh:
        while chunk := await file.read(1024 * 1024):
            await asyncio.to_thread(fh.write, chunk)
    return {"ok": True, "path": str(target.relative_to(WORKSPACE_ROOT))}


def _one_line(text: str) -> str:
    """*text* with anything unprintable replaced, so it cannot break a log line."""
    return "".join(c if c.isprintable() else "?" for c in text)


@app.post("/api/files/upload-zip")
async def post_upload_zip(file: UploadFile, dir: str = "") -> JsonDict:
    """Unpack an uploaded ``.zip`` into ``dir`` (workspace-relative).

    For when the browser cannot hand over a folder. Every member is checked
    before anything is written (no absolute paths, ``..``, links or device files;
    file-count and size caps), nothing that exists is replaced — an archive
    naming an existing file is refused whole — and a failed unpack leaves the
    folder as it was. Every outcome, refusals included, is audit-logged.
    """
    try:
        target_dir = _safe_path(dir)
        # The multipart parser has already spooled the upload to a seekable
        # temporary file, which is all zipfile needs: read it from there.
        if file.size is not None and file.size > ZIP_MAX_BYTES:
            raise HTTPException(status_code=413, detail="the archive is too large")
        try:
            done = await asyncio.to_thread(unpack_into, file.file, target_dir)
        except ZipRejectedError as exc:
            raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    except HTTPException as exc:
        _audit.info(
            "zip upload refused (%d): %s into %s: %s",
            exc.status_code,
            _one_line(file.filename or "?"),
            _one_line(dir or "."),
            _one_line(str(exc.detail)),
        )
        raise
    rel = "" if target_dir == WORKSPACE_ROOT else str(target_dir.relative_to(WORKSPACE_ROOT))
    _audit.info(
        "zip upload: %s, %d file(s) into %s",
        _one_line(file.filename or "?"),
        done.files,
        _one_line(rel or "."),
    )
    return {"ok": True, "path": rel, "files": done.files, "dirs": done.dirs, "bytes": done.bytes}


# ── Settings API ───────────────────────────────────────────


class ToggleEntry(BaseModel):
    """One named on/off switch as shown in the settings drawer."""

    name: str
    active: bool


class SettingsPayload(BaseModel):
    """Full settings state as submitted by the UI's settings drawer.

    ``stacks`` carries every entry the drawer knew about (name + active), so the
    server can tell "deactivated" apart from "unknown to this drawer" and
    preserve the state of stacks installed after the drawer fetched.
    """

    explain_tools: bool
    record_provenance: bool
    # Selected GPU (CDI device id) for container stacks; "" = leave unchanged.
    gpu: str = ""
    stacks: list[ToggleEntry]


def _settings_state() -> JsonDict:
    """Assemble the current settings state (runs blocking discovery)."""
    stacks = settings.load_mcp_servers()
    active = settings.load_active_server_names()
    return {
        "explain_tools": settings.load_explain_enabled(),
        "record_provenance": settings.load_provenance_enabled(),
        "gpu": settings.load_gpu_selection(),
        "llm_gpu": settings.LLM_GPU,
        "stacks": [
            {"name": s["name"], "version": s.get("version"), "active": s["name"] in active}
            for s in stacks
        ],
    }


@app.get("/api/settings")
async def get_settings() -> JsonDict:
    """Return toggles plus the discovered stacks with active state."""
    return await asyncio.to_thread(_settings_state)


@app.put("/api/settings")
async def put_settings(payload: SettingsPayload) -> JsonDict:
    """Persist settings; restart vibe-acp when its config inputs changed.

    Stack changes are baked into ``.vibe/config.toml`` at session start, so
    applying them requires a fresh vibe-acp process. All live chat sockets are
    closed; each client auto-reconnects into a new session.
    """

    def _apply() -> tuple[bool, set[str], set[str]]:
        old_stacks = settings.load_active_server_names()

        # An empty gpu means "leave unchanged"; a new value re-pins stack containers.
        gpu_changed = bool(payload.gpu) and payload.gpu != settings.load_gpu_selection()
        if gpu_changed:
            settings.save_gpu_selection(payload.gpu)

        settings.save_explain_enabled(payload.explain_tools)
        settings.save_provenance_enabled(payload.record_provenance)
        # Merge instead of overwrite: entries the drawer never saw keep their
        # current active state instead of being silently deactivated.
        known_stacks = {t.name for t in payload.stacks}
        new_stacks = {t.name for t in payload.stacks if t.active} | (old_stacks - known_stacks)
        # Cascade deactivation to any active stack that depends on a deactivated stack.
        deactivated = old_stacks - new_stacks
        if deactivated:
            deps_by_stack = {
                str(s["name"]): cast("list[str]", s.get("dependencies", []))
                for s in settings.list_installed_stacks()
            }
            changed_dep = True
            while changed_dep:
                changed_dep = False
                for stack_name in list(new_stacks):
                    if any(dep in deactivated for dep in deps_by_stack.get(stack_name, ())):
                        new_stacks.discard(stack_name)
                        deactivated.add(stack_name)
                        changed_dep = True
        settings.save_active_server_names(new_stacks)

        restart = new_stacks != old_stacks or gpu_changed
        if restart:
            settings.sync_servers_to_vibe_config(settings.active_servers())
        return restart, new_stacks - old_stacks, old_stacks - new_stacks

    restart_needed, newly_active, newly_inactive = await asyncio.to_thread(_apply)
    if restart_needed:
        _audit.info("settings changed; restarting vibe-acp")
        await _restart_vibe(newly_active | newly_inactive)
    await _apply_pool_changes(newly_active, newly_inactive)
    return {"ok": True, "restarted": restart_needed}


async def _apply_pool_changes(newly_active: set[str], newly_inactive: set[str]) -> None:
    """Evict deactivated stacks and pre-warm newly-activated ones (pool enabled only)."""
    if _pool is None:
        return
    for name in newly_inactive:
        with contextlib.suppress(Exception):
            await _pool.evict(name)
    if newly_active:
        # Pre-warm in the background so the settings response stays snappy; the
        # heavy spawn/import/CUDA cost is then paid before the first real call.
        _spawn_background(_pool.prewarm(newly_active))


async def _restart_vibe(changed_stacks: Collection[str] = ()) -> None:
    """Stop the shared vibe-acp process and drop every live chat socket.

    *changed_stacks* lose their cached tool lists while vibe-acp is down, so the
    next start asks them again (see :func:`settings.clear_tool_cache`).
    """
    await _client.stop()
    if changed_stacks:
        await asyncio.to_thread(settings.clear_tool_cache, changed_stacks)
    for conn in list(_connections):
        with contextlib.suppress(Exception):
            await conn.ws.close()


class StackInstallPayload(BaseModel):
    """Request body for installing a container stack from an image."""

    image: str
    # Set once the operator has been told the stack can reach off this machine.
    accept_network: bool = False


class StackUninstallPayload(BaseModel):
    """Request body for uninstalling a container stack by name."""

    name: str


def _apply_stack_change() -> None:
    """Re-discover stacks and re-sync vibe-acp config after an install/uninstall."""
    settings.load_mcp_servers.cache_clear()
    settings.sync_servers_to_vibe_config(settings.active_servers())


class LoginPayload(BaseModel):
    """Request body: the workspace password."""

    password: str


@app.post("/api/login")
async def post_login(payload: LoginPayload, response: Response) -> JsonDict:
    """Log this browser in: trade the password for a cookie.

    The one ``/api`` route that answers without the password (see
    :mod:`medmcp.access`). The cookie holds a value derived from the password,
    is ``HttpOnly`` so page script never holds it, and ``SameSite=Strict`` so no
    other site's request carries it.
    """
    if not access.required():
        return {"ok": True}
    if not access.password_matches(payload.password.strip()):
        _audit.warning("login refused: wrong password")
        raise HTTPException(status_code=403, detail="wrong password")
    response.set_cookie(
        access.COOKIE_NAME,
        access.cookie_value(),
        max_age=access.COOKIE_MAX_AGE_SEC,
        httponly=True,
        samesite="strict",
        path="/",
    )
    _audit.info("browser logged in")
    return {"ok": True}


@app.get("/api/access")
async def get_access() -> JsonDict:
    """Answer 200 when the request may use the API (the guard refuses it otherwise)."""
    return {"ok": True}


@app.get("/healthz")
async def healthz() -> JsonDict:
    """Liveness probe for container healthchecks (touches no dependencies).

    Carries the version and build identifier so an installed instance can say
    what it is — the first question any bug report has to answer.
    """
    return {"status": "ok", "version": update.effective_version(__version__), "build": BUILD}


# ── Update API ──────────────────────────────────────────────


class UpdateDismissBody(BaseModel):
    """Body of ``POST /api/update/dismiss``."""

    version: str


class UpdateAutoCheckBody(BaseModel):
    """Body of ``POST /api/update/auto-check``."""

    enabled: bool


async def _update_status() -> JsonDict:
    """The update payload; the apply plan is only computed when there is something to apply."""
    state = await asyncio.to_thread(update.load_state)
    latest = cast("JsonDict | None", state.get("latest"))
    current = update.effective_version(__version__)
    reason: update.PlanError | None = None
    if (
        latest
        and update.is_newer(str(latest.get("version", "")), current)
        and not update.rehearsal_target(state, current)
    ):
        reason = await asyncio.to_thread(update.plan_error)
    return update.status(current_version=current, build=BUILD, plan_error=reason, state=state)


@app.get("/api/update")
async def get_update() -> JsonDict:
    """Current version, the newest known release, and whether the UI can apply it."""
    return await _update_status()


@app.post("/api/update/check")
async def post_update_check() -> JsonDict:
    """Check for a release now (rate-limited; a no-op when checks are disabled)."""
    await update.run_check(force=True)
    return await _update_status()


@app.post("/api/update/dismiss")
async def post_update_dismiss(body: UpdateDismissBody) -> JsonDict:
    """Hide the header notice for one version; Settings keeps showing it."""
    await asyncio.to_thread(update.dismiss, body.version)
    return await _update_status()


@app.post("/api/update/auto-check")
async def post_update_auto_check(body: UpdateAutoCheckBody) -> JsonDict:
    """Switch the daily release check on or off (the one unattended request this server makes)."""
    if not update.check_enabled():
        raise HTTPException(400, "Release checks are disabled by MEDMCP_UPDATE_CHECK.")
    await asyncio.to_thread(update.set_auto_check, body.enabled)
    _audit.info("automatic release check %s", "enabled" if body.enabled else "disabled")
    return await _update_status()


@app.post("/api/update/ack-result")
async def post_update_ack_result() -> JsonDict:
    """Forget the last update's outcome once it has been shown."""
    await asyncio.to_thread(update.ack_result)
    return await _update_status()


@app.websocket("/ws/update")
async def ws_update(ws: WebSocket) -> None:
    """Apply the newest release with streamed progress.

    First client message: ``{"version": "0.3.0"}`` — it must name the release
    the last check found, so the image pulled is never a client-chosen one.
    Streams ``progress`` lines from the image pull (the old server is still up
    for that part, and a failed pull leaves everything untouched), then starts
    the helper and sends ``restarting``. The helper recreates this container,
    so the socket simply drops; the client polls ``/healthz`` until the new
    version answers.
    """
    await ws.accept()
    try:
        first = cast("JsonDict", await ws.receive_json())
    except WebSocketDisconnect:
        return
    version = str(first.get("version", "")).strip()
    state = await asyncio.to_thread(update.load_state)
    current = update.effective_version(__version__)
    rehearsal = update.rehearsal_target(state, current)
    latest = (
        update.rehearsal_release(rehearsal)
        if rehearsal
        else cast("JsonDict | None", state.get("latest"))
    )
    if not latest or latest.get("version") != version or not update.is_newer(version, current):
        await ws.send_json({"type": "error", "message": "That release is not the one on record."})
        await ws.close()
        return
    tag = str(latest.get("tag", ""))

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[JsonDict] = asyncio.Queue()

    def on_progress(line: str) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "line": line})

    plan: update.ApplyPlan | None = None
    if not rehearsal:
        try:
            plan = await asyncio.to_thread(update.current_plan)
        except update.UpdateNotApplicableError as exc:
            await ws.send_json({"type": "error", "message": str(exc)})
            await ws.close()
            return

    async def run_rehearsal() -> None:
        # Never touches docker; see ``update.run_rehearsal``. Same frames as the
        # real thing, so the client cannot tell them apart.
        _audit.info("update rehearsal: %s -> %s (nothing installed)", current, tag)
        await update.run_rehearsal(version, on_progress, previous=BUILD or f"v{current}")
        await queue.put(
            {
                "type": "restarting",
                "version": version,
                "host_commands": update.host_commands(BUILD or "latest", tag),
            }
        )

    async def run() -> None:
        assert plan is not None
        try:
            await asyncio.to_thread(settings.pull_image, plan.image(tag), on_progress)
            await asyncio.to_thread(update.verify_pulled_image, plan.image(tag), tag)
            # The signature is the guarantee; the label check above is only a
            # sanity check. Verified by digest, and the digest is what runs.
            verified = await asyncio.to_thread(signing.verify_image, plan.image(tag))
            on_progress(signing.describe(verified))
            _audit.info(
                "update started: %s -> %s (%s, container %s)",
                plan.current_tag,
                tag,
                verified.ref,
                plan.container_id,
            )
            helper = await asyncio.to_thread(update.start_updater, plan, tag, verified.digest)
            _audit.info("update helper started: %s", helper[:12])
            await queue.put(
                {
                    "type": "restarting",
                    "version": version,
                    "host_commands": update.host_commands(plan, tag),
                }
            )
        except Exception as exc:  # relayed to the client as an error frame
            _audit.warning("update to %s failed before restart: %s", tag, exc)
            await queue.put({"type": "error", "message": str(exc)})

    task = asyncio.create_task(run_rehearsal() if rehearsal else run())
    try:
        while True:
            frame = await queue.get()
            await ws.send_json(frame)
            if frame["type"] in ("restarting", "error"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        await task
        with contextlib.suppress(Exception):
            await ws.close()


@app.get("/api/gpus")
async def get_gpus() -> JsonDict:
    """Best-effort GPU list for the settings picker (empty if not enumerable)."""
    return {"gpus": await asyncio.to_thread(settings.list_gpus)}


@app.get("/api/stacks")
async def get_stacks() -> JsonDict:
    """List installed container stacks (from ``stacks.d`` manifests), each with its tools.

    ``tools`` is ``[{name, effect}]`` from the pool's last listing of the stack
    (:func:`stack_tools`); empty when that is unknown.
    """
    stacks = await asyncio.to_thread(settings.list_installed_stacks)
    return {"stacks": [{**s, "tools": stack_tools(str(s["name"]))} for s in stacks]}


@app.get("/api/catalog")
async def get_catalog() -> JsonDict:
    """Return the curated install catalog; each entry flagged whether it's installed."""

    def _build() -> list[JsonDict]:
        installed = {s["name"] for s in settings.list_installed_stacks()}
        return [{**e, "installed": e["name"] in installed} for e in settings.load_catalog()]

    return {"catalog": await asyncio.to_thread(_build)}


@app.post("/api/stacks/install")
async def post_stack_install(payload: StackInstallPayload) -> JsonDict:
    """Install a container stack from an image, then reload vibe-acp.

    Pulls the image if needed, reads its ``org.medmcp.stack`` label, resolves
    any missing stack dependencies from the catalog, extracts skills, writes the
    ``stacks.d`` manifests, and restarts vibe-acp so the stacks are available.
    The image is inspected, never executed, to read the label.
    """
    before = {str(s["name"]) for s in await asyncio.to_thread(settings.list_installed_stacks)}
    try:
        name = await asyncio.to_thread(
            partial(settings.install_stack_image, accept_network=payload.accept_network),
            payload.image,
        )
    except settings.NetworkConsentRequiredError as exc:
        # 409, not 400: the request is well-formed and becomes valid once the
        # operator has seen what they are agreeing to.
        raise HTTPException(
            status_code=409,
            detail={"needs_network_consent": True, "name": exc.name, "image": exc.image},
        ) from exc
    except settings.StackDependencyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except signing.SignatureError as exc:
        _audit.warning("stack install refused: %s", exc)
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    after = {str(s["name"]) for s in await asyncio.to_thread(settings.list_installed_stacks)}
    installed_deps = sorted(after - before - {name})
    changed = {name, *installed_deps}
    await asyncio.to_thread(_apply_stack_change)
    _audit.info(
        "stack installed: %s (%s)%s",
        name,
        payload.image,
        f" [deps: {', '.join(installed_deps)}]" if installed_deps else "",
    )
    await _restart_vibe(changed)
    # A reinstall replaces the image under a running backend: drop it, so the
    # next start runs the new image instead of the pool serving the old one.
    await _apply_pool_changes(changed, changed)
    return {"name": name, "installed_dependencies": installed_deps, "restarted": True}


@app.post("/api/stacks/uninstall")
async def post_stack_uninstall(payload: StackUninstallPayload) -> JsonDict:
    """Uninstall a container stack by name, then reload vibe-acp."""
    try:
        await asyncio.to_thread(settings.uninstall_stack, payload.name)
    except settings.StackDependencyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await asyncio.to_thread(_apply_stack_change)
    _audit.info("stack uninstalled: %s", payload.name)
    await _restart_vibe({payload.name})
    await _apply_pool_changes(set(), {payload.name})
    return {"ok": True, "restarted": True}


@app.websocket("/ws/stacks/install")
async def ws_stack_install(ws: WebSocket) -> None:
    """Install a stack with streamed progress.

    First client message: ``{"image": "...", "accept_network": bool}``. Streams
    ``{"type":"progress","line":...}`` frames during the pull/extract (including
    any auto-installed dependencies), then a final
    ``{"type":"done","name":...,"installed_dependencies":[...]}`` or
    ``{"type":"error","message":...}``. On success it reloads discovery and
    restarts vibe-acp (same as the POST path).

    An image that declares network egress ends the run with
    ``{"type":"needs_network_consent","name":...}`` instead of installing, so
    the client can put that to the operator and re-issue with consent. The
    image has been pulled and inspected by then, never executed.
    """
    await ws.accept()
    try:
        first = cast("JsonDict", await ws.receive_json())
    except WebSocketDisconnect:
        return
    image = str(first.get("image", "")).strip()
    accept_network = bool(first.get("accept_network"))
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[JsonDict] = asyncio.Queue()

    def on_progress(line: str) -> None:
        # Called from the install worker thread; hop back onto the event loop.
        loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "line": line})

    async def run() -> None:
        try:
            before = {
                str(s["name"]) for s in await asyncio.to_thread(settings.list_installed_stacks)
            }
            name = await asyncio.to_thread(
                partial(settings.install_stack_image, accept_network=accept_network),
                image,
                on_progress,
            )
            after = {
                str(s["name"]) for s in await asyncio.to_thread(settings.list_installed_stacks)
            }
            installed_deps = sorted(after - before - {name})
            changed = {name, *installed_deps}
            await asyncio.to_thread(_apply_stack_change)
            _audit.info(
                "stack installed: %s (%s)%s",
                name,
                image,
                f" [deps: {', '.join(installed_deps)}]" if installed_deps else "",
            )
            await _restart_vibe(changed)
            await _apply_pool_changes(changed, changed)  # drop a backend on the old image
            done_frame: JsonDict = {"type": "done", "name": name}
            if installed_deps:
                done_frame["installed_dependencies"] = installed_deps
            await queue.put(done_frame)
        except settings.NetworkConsentRequiredError as exc:
            await queue.put({"type": "needs_network_consent", "name": exc.name, "image": exc.image})
        except Exception as exc:  # relayed to the client as an error frame
            await queue.put({"type": "error", "message": str(exc)})

    task = asyncio.create_task(run())
    try:
        while True:
            frame = await queue.get()
            await ws.send_json(frame)
            if frame["type"] in ("done", "error", "needs_network_consent"):
                break
    except WebSocketDisconnect:
        pass
    finally:
        await task
        with contextlib.suppress(Exception):
            await ws.close()


# ── Workflow API ───────────────────────────────────────────
#
# Drives the provenance→distill→replay pipeline (Tier 2/3) from the workspace
# UI: save the current chat as a workflow, rename/share it, and replay its
# recipe deterministically (no LLM) on new inputs.


def _requirement_statuses(recipe: workflow.Recipe, servers: list[JsonDict]) -> list[JsonDict]:
    """Each requirement enriched with its availability against the installed stacks.

    ``status`` is ``"missing"`` (the stack isn't installed), ``"mismatch"`` (it is,
    but the locally-present image digest differs from the pinned one — results may
    not reproduce), or ``"ok"``. Offline (reads already-present image digests) and
    best-effort: a digest it can't resolve is treated as ``"ok"`` rather than a
    false alarm.
    """
    by_name = {str(s.get("name")): s for s in servers}
    statuses: list[JsonDict] = []
    for req in recipe.requires:
        entry = req.to_dict()
        server = by_name.get(req.stack)
        if server is None:
            entry["status"] = "missing"
        else:
            image = provenance.docker_image_ref(server)
            local = settings.resolve_image_digest(image) if image else None
            if local:
                entry["installed_digest"] = local
            entry["status"] = "mismatch" if req.digest and local and req.digest != local else "ok"
        statuses.append(entry)
    return statuses


def _workflow_detail(name: str) -> JsonDict:
    """Load a workflow's recipe and replayability state (blocking; run in a thread)."""
    recipe = workflow.load_workflow(name)
    examples = {i.name: i.example for i in recipe.inputs}
    servers = settings.active_servers()
    replay_error = replay.validate(recipe, examples, servers)
    return {
        "name": recipe.name,
        "description": recipe.description,
        "inputs": [i.to_dict() for i in recipe.inputs],
        "steps": [
            {"server": s.server, "tool": s.tool, "arguments": s.arguments} for s in recipe.steps
        ],
        "requires": _requirement_statuses(recipe, servers),
        "manual_steps": list(recipe.manual_steps),
        "replayable": replay_error is None,
        "replay_error": replay_error,
    }


# ── External MCP servers (advanced) ──────────────────────────────────────────
# Every mutation here changes what the agent can reach, so all of them are
# audit-logged and all of them re-sync the vibe config and restart the agent —
# the same treatment a stack change gets, for the same reason.


class ExternalMcpEnabledPayload(BaseModel):
    """Request body for turning external MCP support on or off."""

    enabled: bool


class ExternalServerPayload(BaseModel):
    """Request body for registering an external MCP server."""

    name: str
    transport: str
    url: str
    # The token itself, stored by this process and handed to the agent. Mutually
    # exclusive with api_key_env, which names a variable the deployment sets.
    token: str = ""
    api_key_env: str = ""
    # Optional overrides for services that don't take a bearer token; empty means
    # vibe's `Authorization: Bearer {token}` default.
    api_key_header: str = ""
    api_key_format: str = ""


class ExternalServerPatchPayload(BaseModel):
    """Request body for changing one external server: its state, its token, or both."""

    active: bool | None = None
    token: str | None = None


async def _apply_external_change() -> None:
    """Re-discover servers, re-sync the vibe config, and restart the agent."""
    await asyncio.to_thread(_apply_stack_change)
    await _restart_vibe()


@app.get("/api/external-mcp")
async def get_external_mcp() -> JsonDict:
    """Return the external-MCP state: the toggle, the acknowledgement, the servers."""

    def _state() -> JsonDict:
        state = settings.load_external_mcp()
        # Where each credential comes from, and whether it is actually there —
        # never what it is. A stored token is held by this process and injected
        # into the agent, so it is present by definition; a named variable has to
        # exist in this environment, and when it does not the request goes out
        # unauthenticated with the remote service's 401 as the only symptom.
        secrets = settings.load_external_secrets()
        servers: list[JsonDict] = []
        for srv in cast("list[JsonDict]", state["servers"]):
            managed = bool(secrets.get(str(srv.get("name", ""))))
            servers.append(
                {
                    **srv,
                    "token_managed": managed,
                    "token_present": managed
                    or settings.external_token_present(str(srv.get("api_key_env", ""))),
                }
            )
        return {
            "enabled": bool(state["enabled"]),
            "acknowledged": bool(state["acknowledged_at"]),
            "acknowledged_at": state["acknowledged_at"],
            "transports": list(settings.EXTERNAL_MCP_TRANSPORTS),
            "servers": servers,
        }

    return await asyncio.to_thread(_state)


@app.post("/api/external-mcp/acknowledge")
async def post_external_mcp_acknowledge() -> JsonDict:
    """Record that the operator accepted responsibility for external services."""
    state = await asyncio.to_thread(settings.acknowledge_external_mcp)
    _audit.info("external MCP acknowledged at %s", state["acknowledged_at"])
    return {"ok": True, "acknowledged_at": state["acknowledged_at"]}


@app.put("/api/external-mcp")
async def put_external_mcp(payload: ExternalMcpEnabledPayload) -> JsonDict:
    """Enable or disable external MCP support (enabling requires the acknowledgement)."""
    try:
        await asyncio.to_thread(settings.set_external_mcp_enabled, payload.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit.info("external MCP %s", "enabled" if payload.enabled else "disabled")
    await _apply_external_change()
    return {"ok": True, "enabled": payload.enabled, "restarted": True}


@app.post("/api/external-mcp/servers")
async def post_external_server(payload: ExternalServerPayload) -> JsonDict:
    """Register an external MCP server."""
    try:
        entry = await asyncio.to_thread(
            settings.add_external_server,
            payload.name,
            payload.transport,
            payload.url,
            payload.api_key_env,
            True,
            payload.api_key_header,
            payload.api_key_format,
            payload.token,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit.info("external MCP server added: %s -> %s", entry["name"], entry["url"])
    await _apply_external_change()
    return {"ok": True, "server": entry, "restarted": True}


@app.patch("/api/external-mcp/servers/{name}")
async def patch_external_server(name: str, payload: ExternalServerPatchPayload) -> JsonDict:
    """Activate/deactivate one external server, replace its token, or both."""
    if payload.active is None and payload.token is None:
        raise HTTPException(status_code=400, detail="nothing to change")
    try:
        if payload.token is not None:
            await asyncio.to_thread(settings.replace_external_token, name, payload.token)
            # The value is deliberately absent from this line: the audit trail
            # records that a credential changed, never what it changed to.
            _audit.info("external MCP server token replaced: %s", name)
        if payload.active is not None:
            await asyncio.to_thread(settings.set_external_server_active, name, payload.active)
            _audit.info(
                "external MCP server %s: %s",
                "activated" if payload.active else "deactivated",
                name,
            )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    await _apply_external_change()
    return {"ok": True, "restarted": True}


@app.delete("/api/external-mcp/servers/{name}")
async def delete_external_server(name: str) -> JsonDict:
    """Remove an external MCP server."""
    try:
        await asyncio.to_thread(settings.remove_external_server, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit.info("external MCP server removed: %s", name)
    await _apply_external_change()
    return {"ok": True, "restarted": True}


# ── Local models ────────────────────────────────────────────────────────────
# Which model on this machine chats run on. A switch downloads the model if
# needed (the one outbound request here, made by the Ollama server and started
# by a person), re-syncs the vibe config and restarts the agent.


@app.get("/api/models")
async def get_models() -> JsonDict:
    """Return the local model catalog with each model's state."""
    return await localmodels.list_models()


@app.delete("/api/models/{model_id}")
async def delete_model(model_id: str) -> JsonDict:
    """Remove a downloaded model that is not in use."""
    try:
        await localmodels.delete(model_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except localmodels.ModelError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit.info("local model removed: %s", model_id)
    return {"ok": True}


@app.websocket("/ws/models/select")
async def ws_model_select(ws: WebSocket) -> None:
    """Switch the local model with streamed progress.

    First client message: ``{"id": "...", "accept_license": bool}``. Streams
    ``{"type":"progress","stage","text","completed"?,"total"?}`` frames, then a
    final ``{"type":"done","id","model"}`` or ``{"type":"error","message"}``.
    A model whose licence has to be accepted first ends the run with
    ``{"type":"needs_license","id","label","license"}`` instead, before anything
    is downloaded, so the client can ask and re-issue with consent.

    Closing the socket (or sending anything further) cancels the switch. That
    is safe at every point: the choice is recorded last, and Ollama resumes a
    partial download the next time.
    """
    await ws.accept()
    try:
        first = cast("JsonDict", await ws.receive_json())
    except WebSocketDisconnect:
        return
    model_id = str(first.get("id", "")).strip()
    accept_license = bool(first.get("accept_license"))
    queue: asyncio.Queue[JsonDict] = asyncio.Queue()

    def on_progress(frame: JsonDict) -> None:
        queue.put_nowait({"type": "progress", **frame})

    async def run() -> None:
        try:
            entry = await localmodels.select(
                model_id, accept_license=accept_license, on_progress=on_progress
            )
            await asyncio.to_thread(_apply_stack_change)
            _audit.info("local model selected: %s (%s)", entry["id"], entry["model"])
            await _restart_vibe()
            # Load it now so the first prompt after the switch is not a cold start.
            _spawn_background(localmodels.preload(str(entry["model"])))
            await queue.put({"type": "done", "id": entry["id"], "model": entry["model"]})
        except localmodels.LicenseConsentRequiredError as exc:
            await queue.put(
                {
                    "type": "needs_license",
                    "id": exc.model.id,
                    "label": exc.model.label,
                    "license": exc.model.license,
                }
            )
        except FileNotFoundError as exc:
            await queue.put({"type": "error", "message": str(exc)})
        except localmodels.ModelError as exc:
            await queue.put({"type": "error", "message": str(exc)})
        except Exception as exc:  # relayed to the client as an error frame
            log.exception("model switch failed")
            await queue.put({"type": "error", "message": str(exc)})

    async def watch() -> None:
        # Any further message, or the socket closing, means "stop".
        with contextlib.suppress(Exception):
            await ws.receive_text()

    task = asyncio.create_task(run())
    watcher = asyncio.create_task(watch())
    try:
        while True:
            getter = asyncio.create_task(queue.get())
            done, _ = await asyncio.wait({getter, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                getter.cancel()
                task.cancel()
                break
            frame = getter.result()
            await ws.send_json(frame)
            if frame["type"] in ("done", "error", "needs_license"):
                break
    except WebSocketDisconnect:
        task.cancel()
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        with contextlib.suppress(Exception):
            await ws.close()


# ── Cloud model (advanced) ──────────────────────────────────────────────────
# Same treatment as external MCP, for a wider exit: with a cloud model in force
# the whole conversation leaves the machine, not one tool call's arguments.


class CloudModelEnabledPayload(BaseModel):
    """Request body for switching chats to the cloud model or back."""

    enabled: bool


class CloudModelConfigPayload(BaseModel):
    """Request body for choosing which cloud model to use."""

    provider: str
    model: str
    # Only read for a provider without a fixed endpoint.
    api_base: str = ""
    # The key itself, stored by this process and handed to the agent. Mutually
    # exclusive with api_key_env, which names a variable the deployment sets.
    # Both empty keeps the current key, as long as the endpoint is unchanged.
    api_key: str = ""
    api_key_env: str = ""
    compact_threshold: int | None = None


def _cloud_model_state() -> JsonDict:
    """What ``GET /api/cloud-model`` returns. Never carries the key."""
    state = settings.load_cloud_model()
    stored = cast("JsonDict | None", state["model"])
    model: JsonDict | None = None
    if stored is not None:
        env_var = str(stored.get("api_key_env") or "")
        model = {
            **stored,
            "key_managed": env_var == settings.CLOUD_MODEL_KEY_ENV,
            "key_present": settings.cloud_model_key_present(stored),
        }
    return {
        "enabled": bool(state["enabled"]),
        "acknowledged": bool(state["acknowledged_at"]),
        "acknowledged_at": state["acknowledged_at"],
        # Whether chats are on the cloud model right now. Differs from `enabled`
        # when the key is missing: the workspace then stays on the local model.
        "active": settings.active_cloud_model() is not None,
        "local_model": settings.local_model_name(),
        "model": model,
        "providers": [
            {
                "id": provider_id,
                "label": preset.label,
                "api_base": preset.api_base,
                "models": list(preset.models),
                "compact_threshold": preset.compact_threshold,
                "key_required": preset.key_required,
            }
            for provider_id, preset in settings.CLOUD_PROVIDERS.items()
        ],
    }


def _cloud_active() -> bool:
    return settings.active_cloud_model() is not None


async def _apply_cloud_change(was_active: bool) -> bool:
    """Re-sync and restart the agent if the model in force may have changed.

    Saving a configuration while the feature is off changes nothing the agent
    reads, so open chats are left alone then. Returns whether it restarted.
    """
    if not (was_active or await asyncio.to_thread(_cloud_active)):
        return False
    await asyncio.to_thread(_apply_stack_change)
    await _restart_vibe()
    return True


class ChatAutoApprovePayload(BaseModel):
    """Request body for switching "Allow everything in this chat" on or off."""

    enabled: bool


def _chat_auto_approve_state() -> JsonDict:
    state = settings.load_chat_auto_approve()
    return {
        "enabled": _chat_auto_approve_enabled(),
        "acknowledged": bool(state["acknowledged_at"]),
        "available": _chat_auto_approve_allowed(),
    }


@app.get("/api/chat-auto-approve")
async def get_chat_auto_approve() -> JsonDict:
    """Whether approval dialogs offer "Allow everything in this chat"."""
    return await asyncio.to_thread(_chat_auto_approve_state)


@app.post("/api/chat-auto-approve/acknowledge")
async def post_chat_auto_approve_acknowledge() -> JsonDict:
    """Record that the operator accepted that steps may run without a dialog."""
    if not _chat_auto_approve_allowed():
        raise HTTPException(status_code=400, detail=f"forbidden by {CHAT_AUTO_APPROVE_ENV_VAR}=0")
    state = await asyncio.to_thread(settings.acknowledge_chat_auto_approve)
    _audit.info("allow everything in this chat acknowledged at %s", state["acknowledged_at"])
    return {"ok": True}


@app.put("/api/chat-auto-approve")
async def put_chat_auto_approve(payload: ChatAutoApprovePayload) -> JsonDict:
    """Switch the option on (needs the acknowledgement) or off (ends it in every chat)."""
    if payload.enabled and not _chat_auto_approve_allowed():
        raise HTTPException(status_code=400, detail=f"forbidden by {CHAT_AUTO_APPROVE_ENV_VAR}=0")
    try:
        await asyncio.to_thread(settings.set_chat_auto_approve_enabled, payload.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit.info(
        "allow everything in this chat %s in settings", "enabled" if payload.enabled else "disabled"
    )
    if not payload.enabled:
        for conn in list(_connections):
            with contextlib.suppress(Exception):
                await conn._set_auto_approve(False)  # pyright: ignore[reportPrivateUsage]
    return await asyncio.to_thread(_chat_auto_approve_state)


@app.get("/api/cloud-model")
async def get_cloud_model() -> JsonDict:
    """Return the cloud-model state: toggle, acknowledgement, configuration, presets."""
    return await asyncio.to_thread(_cloud_model_state)


@app.post("/api/cloud-model/acknowledge")
async def post_cloud_model_acknowledge() -> JsonDict:
    """Record that the operator accepted that conversations leave the machine."""
    state = await asyncio.to_thread(settings.acknowledge_cloud_model)
    _audit.info("cloud model acknowledged at %s", state["acknowledged_at"])
    return {"ok": True, "acknowledged_at": state["acknowledged_at"]}


@app.put("/api/cloud-model")
async def put_cloud_model(payload: CloudModelEnabledPayload) -> JsonDict:
    """Switch chats to the cloud model or back (enabling requires the acknowledgement)."""
    was_active = await asyncio.to_thread(_cloud_active)
    try:
        state = await asyncio.to_thread(settings.set_cloud_model_enabled, payload.enabled)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    target = cast("JsonDict", state["model"] or {})
    _audit.info(
        "cloud model %s: %s at %s",
        "enabled" if payload.enabled else "disabled",
        target.get("model", "-"),
        target.get("api_base", "-"),
    )
    restarted = await _apply_cloud_change(was_active)
    return {"ok": True, "enabled": payload.enabled, "restarted": restarted}


@app.put("/api/cloud-model/config")
async def put_cloud_model_config(payload: CloudModelConfigPayload) -> JsonDict:
    """Choose the cloud model: provider, model id, endpoint, key."""
    was_active = await asyncio.to_thread(_cloud_active)
    try:
        entry = await asyncio.to_thread(
            settings.configure_cloud_model,
            payload.provider,
            payload.model,
            payload.api_base,
            payload.api_key,
            payload.api_key_env,
            payload.compact_threshold,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # The key is deliberately absent from this line: the trail records where
    # conversations may go and that a credential changed, never the credential.
    _audit.info(
        "cloud model configured: %s (%s) at %s%s",
        entry["model"],
        entry["provider"],
        entry["api_base"],
        ", key replaced" if payload.api_key.strip() else "",
    )
    restarted = await _apply_cloud_change(was_active)
    return {"ok": True, "model": entry, "restarted": restarted}


@app.delete("/api/cloud-model/config")
async def delete_cloud_model_config() -> JsonDict:
    """Forget the cloud model and its key; chats return to the local model."""
    was_active = await asyncio.to_thread(_cloud_active)
    try:
        await asyncio.to_thread(settings.remove_cloud_model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit.info("cloud model removed")
    restarted = await _apply_cloud_change(was_active)
    return {"ok": True, "restarted": restarted}


@app.get("/api/workflows")
async def get_workflows() -> JsonDict:
    """List the personal workflows available to the replay engine."""
    return {"workflows": await asyncio.to_thread(settings.discover_workflows)}


class DistillPayload(BaseModel):
    """Request body for distilling a chat session into a workflow."""

    session_id: str


async def _chat_title_for_distill(sid: str) -> str:
    """The name the person gave the chat, or "" — only that names the workflow.

    A generated title describes the conversation's opening, not the pipeline;
    distillation names the workflow after its steps instead.
    """
    return await asyncio.to_thread(sessions.manual_chat_title, sid) or ""


@app.post("/api/workflows/distill")
async def post_distill(payload: DistillPayload) -> JsonDict:
    """Distill a chat session into a workflow, named after the chat, and return its detail."""
    sid = payload.session_id
    name_hint = await _chat_title_for_distill(sid)
    try:
        target = await asyncio.to_thread(
            lambda: distill.distill_session(
                sid,
                name_hint=name_hint,
                chain_stop_ids=_chain_stop_ids(sid),
            )
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit.info("workflow distilled: %s", target.name)
    return await asyncio.to_thread(_workflow_detail, target.name)


@app.get("/api/workflows/{name}")
async def get_workflow(name: str) -> JsonDict:
    """Return one workflow's recipe detail (inputs, steps, replayability)."""
    try:
        return await asyncio.to_thread(_workflow_detail, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


class WorkflowRenamePayload(BaseModel):
    """Request body for renaming a workflow."""

    new_name: str


@app.post("/api/workflows/{name}/rename")
async def post_rename_workflow(name: str, payload: WorkflowRenamePayload) -> JsonDict:
    """Rename a workflow; returns the new (slugified) name. 409 if that name is taken."""
    try:
        new_dir = await asyncio.to_thread(workflow.rename_workflow, name, payload.new_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True, "name": new_dir.name}


@app.delete("/api/workflows/{name}")
async def delete_workflow(name: str) -> JsonDict:
    """Delete a personal workflow. The UI confirms first."""
    try:
        await asyncio.to_thread(workflow.delete_workflow, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit.info("workflow deleted: %s", name)
    return {"ok": True}


@app.get("/api/workflows/{name}/export")
async def get_workflow_export(name: str) -> Response:
    """Export a workflow as a single self-contained ``.workflow.yaml`` download."""
    try:
        text = await asyncio.to_thread(share.export_workflow, name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    filename = f"{name}{share.EXPORT_SUFFIX}"
    return Response(
        content=text,
        media_type="application/x-yaml",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


class WorkflowImportPayload(BaseModel):
    """Request body for importing a shared workflow file (its YAML text)."""

    content: str


@app.post("/api/workflows/import")
async def post_import_workflow(payload: WorkflowImportPayload) -> JsonDict:
    """Import a shared workflow envelope as a new workflow; return its detail."""
    try:
        target = await asyncio.to_thread(share.import_workflow, payload.content)
    except share.WorkflowShareError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _audit.info("workflow imported: %s", target.name)
    return await asyncio.to_thread(_workflow_detail, target.name)


def _resolve_input_path(value: str) -> str:
    """Rewrite a workspace-relative replay input to its absolute on-disk path.

    Workflow inputs reach the server as workspace-relative paths — the explorer
    tree ids and the drag payloads that populate the Run form are all relative to
    ``WORKSPACE_ROOT``. Replay, however, calls the stack tools directly and they
    resolve paths on disk, where the workspace is bind-mounted at the identical
    absolute path (path parity). A relative value naming an existing file or
    directory under the workspace is rewritten to that absolute path; an
    already-absolute path, a non-path argument (e.g. ``"cuda"``), or a value that
    doesn't exist on disk is returned unchanged — so non-path inputs pass through
    and a genuinely missing scan still surfaces as a clear tool error.
    """
    if not value or Path(value).is_absolute():
        return value
    candidate = (WORKSPACE_ROOT / value).resolve()
    if candidate.is_relative_to(WORKSPACE_ROOT) and candidate.exists():
        return str(candidate)
    return value


def _confined_input_path(value: str) -> str:
    """Resolve a replay input, refusing anything that leaves the workspace.

    Replay calls stack tools directly, with no permission prompt between the
    binding and the call, so an input naming a path outside the workspace is
    either a mistake or an attempt to have a tool read something it should not.
    The container deployment already limits the damage — only the workspace is
    mounted into a stack — but a host-native stack runs as the operator and can
    read anything they can, so the confinement belongs here rather than in the
    deployment.

    Symlinks resolve before the check, so a link inside the workspace pointing
    out of it is refused too. Values that are not paths at all (``"cuda"``,
    ``"fast"``) pass through untouched, as does a path that does not exist yet —
    an output directory, or a genuinely missing scan that should surface as the
    tool's own error.

    Raises:
        ValueError: the value resolves outside :data:`WORKSPACE_ROOT`.
    """
    if not value:
        return value
    if Path(value).is_absolute():
        resolved = Path(value).resolve()
        if not resolved.is_relative_to(WORKSPACE_ROOT):
            raise ValueError(f"input path is outside the workspace: {value!r}")
        return str(resolved)
    candidate = (WORKSPACE_ROOT / value).resolve()
    if not candidate.is_relative_to(WORKSPACE_ROOT):
        raise ValueError(f"input path escapes the workspace: {value!r}")
    return str(candidate) if candidate.exists() else value


def _confined_input_paths(inputs: dict[str, str]) -> dict[str, str]:
    """Apply :func:`_confined_input_path` to every value of a replay binding."""
    return {key: _confined_input_path(value) for key, value in inputs.items()}


# What each preview showed, so that a run starts only from one (see
# medmcp.previewgrant): replay-preview issues a token, /ws/replay redeems it.
_preview_grants = previewgrant.PreviewGrants()


class ReplayPreviewPayload(BaseModel):
    """Request body for previewing a replay's resolved steps.

    ``runs`` carries every item's input binding (the batch).
    """

    runs: list[dict[str, str]]


def _preflight_item(
    recipe: workflow.Recipe,
    inputs: dict[str, str],
    servers: list[JsonDict],
    arg_names: dict[str, str],
) -> JsonDict:
    """Everything the run screen wants to say about one item before it runs.

    ``error`` is the engine's own validation (a missing input, an uninstalled
    stack, an output that would overwrite an input). ``findings`` are the path
    checks on the *bound inputs* — the files the person just pointed at —
    reported with the role the tool gives them, so a missing scan is an error
    and an output folder that already holds results is a warning about
    overwriting, not a false alarm. An output whose folder does not exist yet
    is not an error here: the run creates it.
    """
    error = replay.validate(recipe, inputs, servers, base=WORKSPACE_ROOT)
    if error is not None:
        return {"ok": False, "error": error, "findings": []}
    bound = replay.apply_input_defaults(recipe, inputs)
    checked = {arg_names.get(name, name): value for name, value in bound.items()}
    findings = pathcheck.check_tool_call_paths(checked, WORKSPACE_ROOT, containerized=True)
    for finding in findings:
        if finding["role"] == "output" and finding["status"] == "parent_missing":
            finding["status"] = "ok"
            finding["severity"] = "info"
            finding["note"] = "the folder will be created"
            finding["nearest"], finding["entries"], finding["entry_total"] = "", [], 0
    blocking = any(f["severity"] == "error" for f in findings)
    return {
        "ok": not blocking,
        "error": next((f["note"] for f in findings if f["severity"] == "error"), None),
        "findings": findings,
    }


@app.post("/api/workflows/{name}/replay-preview")
async def post_replay_preview(name: str, payload: ReplayPreviewPayload) -> JsonDict:
    """Validate a replay and return its resolved steps for user confirmation.

    Inputs are bound now; cross-step refs (``{{stepM.*}}``) resolve at runtime,
    so they intentionally still show as placeholders in the preview. Every item
    is pre-flighted (see :func:`_preflight_item`) so a typo in one of forty rows
    is caught here rather than by the tool, after the stacks were spawned. An
    item whose output would land on one of its inputs, or on another item's
    output, is refused with the reason — never offered with a warning.

    When something can run, the answer carries a ``token``: the only way to
    start this run on ``/ws/replay``, valid for ``expires_in`` seconds, once,
    for this recipe and exactly the rows that passed (see
    :mod:`medmcp.previewgrant`).
    """

    def _preview() -> JsonDict:
        recipe, recipe_sha256 = workflow.load_workflow_with_digest(name)
        bindings_list = [_confined_input_paths(dict(r)) for r in payload.runs]
        servers = settings.active_servers()
        arg_names = workflow.input_argument_names(recipe)
        items = [
            {"index": i, **_preflight_item(recipe, b, servers, arg_names)}
            for i, b in enumerate(bindings_list)
        ]
        # Two rows that would write to the same place: neither runs until they
        # are told apart (the engine refuses them too, see replay.run_batch).
        clashes = replay.batch_output_collisions(recipe, bindings_list, base=WORKSPACE_ROOT)
        for index, reason in clashes.items():
            if items[index]["error"] is None:
                items[index].update(ok=False, error=reason)
        first_ok = next((i for i, item in enumerate(items) if item["error"] is None), None)
        no_token: JsonDict = {"token": None, "expires_in": None}
        if first_ok is None and items:
            return {
                "ok": False,
                "error": items[0]["error"],
                "steps": [],
                "items": items,
                **no_token,
            }
        # Same defaults the run will use, so the preview shows what will actually
        # be sent rather than an unresolved placeholder the user never filled in.
        first = bindings_list[first_ok] if first_ok is not None else {}
        bindings: dict[str, Any] = replay.apply_input_defaults(recipe, first)
        steps = [
            {
                "index": i,
                "server": s.server,
                "tool": s.tool,
                "arguments": replay.resolve_arguments(s.arguments, bindings),
            }
            for i, s in enumerate(recipe.steps, start=1)
        ]
        # The run refuses these too (replay.paths_outside); saying so here keeps
        # an imported recipe that writes outside the workspace from looking runnable.
        for step in steps:
            outside = replay.paths_outside(step["arguments"], WORKSPACE_ROOT)
            if outside:
                error = f"step {step['index']} names a path outside the workspace: " + ", ".join(
                    outside
                )
                return {"ok": False, "error": error, "steps": steps, "items": items, **no_token}
        runnable = [b for b, item in zip(bindings_list, items, strict=True) if item["ok"]]
        # What the Run button sends is the rows that passed, so that is what the
        # token admits.
        token = _preview_grants.issue(name, recipe_sha256, runnable) if runnable else None
        return {
            "ok": bool(runnable),
            "error": None if runnable else "no item can run",
            "steps": steps,
            "items": items,
            "token": token,
            "expires_in": _preview_grants.ttl_s if token else None,
        }

    try:
        return await asyncio.to_thread(_preview)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:  # an input pointing outside the workspace
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class BatchFromPlanPayload(BaseModel):
    """Request body: a workspace-relative batch plan or selection CSV.

    ``column_map`` names the manifest column for a recipe input the automatic
    matching could not place; ``output_root`` is the folder results go under
    (one sub-folder per subject). Left empty, the manifest's own ``output_dir``
    column decides, and failing that ``results/<workflow>`` in the workspace.
    """

    plan_csv: str
    column_map: dict[str, str] = Field(default_factory=dict[str, str])
    role_map: dict[str, str] = Field(default_factory=dict[str, str])
    """For a selection manifest: which series feeds which input, e.g.
    ``{"in_1": "FLAIR", "in_2": "T1+contrast"}``."""
    output_root: str = ""


def _default_output_root(recipe: workflow.Recipe) -> Path:
    """Where a roll-out writes when nobody said: ``results/<workflow>`` in the workspace."""
    return WORKSPACE_ROOT / "results" / recipe.name


def _confined_output_root(value: str) -> Path:
    """An output root given by the client, as an absolute path inside the workspace.

    Raises:
        ValueError: the folder resolves outside :data:`WORKSPACE_ROOT`.
    """
    path = Path(value)
    resolved = (path if path.is_absolute() else WORKSPACE_ROOT / path).resolve()
    if not resolved.is_relative_to(WORKSPACE_ROOT):
        raise ValueError(f"output folder is outside the workspace: {value!r}")
    return resolved


def _bind_selection(
    recipe: workflow.Recipe,
    rows: list[dict[str, str]],
    payload: BatchFromPlanPayload,
    confirmation: batchplan.Confirmation | None,
) -> JsonDict:
    """Bind a selection manifest: one run per series, or per subject-session.

    When the workflow reads several files and the roles are not all known, the
    answer carries the roles the selection offers (``roles``) and the inputs
    still to assign (``unmapped``), so the editor can ask instead of guessing.
    A confirmed selection (already checked against its record) offers its
    ``role`` labels and carries the record's summary as ``confirmation``; a
    multi-input workflow over a plain selection is refused (``refused``).
    """
    root: Path | None = None
    if payload.output_root.strip():
        root = _confined_output_root(payload.output_root.strip())
    elif batchplan.output_inputs(recipe):
        root = _default_output_root(recipe)
    offered = batchplan.selection_roles(rows)
    plan_path = Path(_confined_input_path(payload.plan_csv))
    confirmed = confirmation.summary() if confirmation is not None else None
    try:
        binding = batchplan.runs_from_selection(
            recipe,
            rows,
            role_map=payload.role_map or None,
            output_root=root,
            base_dir=batchplan.dataset_dir(plan_path),
        )
    except batchplan.NeedsConfirmationError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "refused": True,
            "kind": "selection",
            "runs": [],
            "skipped": [],
            "roles": offered,
        }
    except batchplan.NeedsRolesError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "kind": "selection",
            "runs": [],
            "skipped": [],
            "roles": offered,
            "unmapped": exc.unmapped,
            "role_map": exc.role_map,
            "confirmation": confirmed,
        }
    except batchplan.BatchPlanError as exc:
        return {
            "ok": False,
            "error": str(exc),
            "kind": "selection",
            "runs": [],
            "skipped": [],
            "roles": offered,
            "confirmation": confirmed,
        }
    return {
        "ok": True,
        "error": None,
        "kind": "selection",
        "confirmation": confirmed,
        "runs": [_confined_input_paths(r) for r in binding.runs],
        "labels": binding.labels,
        "skipped": binding.skipped,
        "roles": offered,
        "role_map": binding.role_map,
        "output_inputs": binding.output_inputs,
        "output_root": binding.output_root,
    }


@app.post("/api/workflows/{name}/batch-from-plan")
async def post_batch_from_plan(name: str, payload: BatchFromPlanPayload) -> JsonDict:
    """Turn a batch plan into ready-to-run batch bindings for a workflow.

    Reads the manifest CSV a stack wrote for a cohort roll-out,
    maps each ``ok`` row's resolved files onto the recipe inputs a tool reads, and
    returns the per-subject runs that pre-fill the batch editor — so the user
    reviews the binding list instead of hand-entering one row per subject. Flagged
    rows (missing/ambiguous) are returned separately to be resolved, never run.

    Inputs a tool *writes* are not read from the manifest's file columns: each
    item gets its own folder under the output root (see
    :mod:`medmcp.batchplan`). When an input cannot be matched, the answer names
    the columns to choose from (``columns``/``unmapped``) so the editor can ask.

    A selection manifest (one row per selected series) is accepted on the
    same route and bound by :func:`_bind_selection`; a confirmed one
    only while it matches its record, else it is refused with the reason.
    """

    def _build() -> JsonDict:
        recipe = workflow.load_workflow(name)
        try:
            rows, confirmation = batchplan.load_manifest(_confined_input_path(payload.plan_csv))
        except (OSError, UnicodeDecodeError) as exc:
            return {"ok": False, "error": f"cannot read plan: {exc}", "runs": [], "skipped": []}
        except batchplan.ConfirmationError as exc:
            return {
                "ok": False,
                "error": str(exc),
                "refused": True,
                "kind": "selection",
                "runs": [],
                "skipped": [],
            }
        if batchplan.is_selection(rows):
            return _bind_selection(recipe, rows, payload, confirmation)
        columns = batchplan.role_columns(rows)
        has_plan_dirs = bool(rows) and "output_dir" in rows[0]
        root: Path | None = None
        if payload.output_root.strip():
            root = _confined_output_root(payload.output_root.strip())
        elif not has_plan_dirs and batchplan.output_inputs(recipe):
            root = _default_output_root(recipe)
        try:
            binding = batchplan.runs_from_manifest(
                recipe, rows, column_map=payload.column_map or None, output_root=root
            )
        except batchplan.BatchPlanError as exc:
            readable = [
                i.name for i in recipe.inputs if i.name not in batchplan.output_inputs(recipe)
            ]
            guessed = batchplan.infer_column_map(recipe, rows)
            return {
                "ok": False,
                "error": str(exc),
                "kind": "plan",
                "runs": [],
                "skipped": [],
                "columns": columns,
                "unmapped": [n for n in readable if n not in {**guessed, **payload.column_map}],
                "column_map": {**guessed, **payload.column_map},
            }
        return {
            "ok": True,
            "error": None,
            "kind": "plan",
            "runs": [_confined_input_paths(r) for r in binding.runs],
            "labels": binding.labels,
            "skipped": binding.skipped,
            "column_map": binding.column_map,
            "columns": columns,
            "output_inputs": binding.output_inputs,
            "output_root": binding.output_root,
        }

    try:
        return await asyncio.to_thread(_build)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:  # a plan or binding pointing outside the workspace
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class ReplayStartRequest(BaseModel):
    """The first client message on ``/ws/replay``: start a run, or attach to one."""

    name: str = ""
    runs: list[dict[str, str]] = Field(default_factory=list[dict[str, str]])
    attach: str = ""
    labels: list[str] = Field(default_factory=list[str])
    """Who each item is (``subject[/session]``), aligned with ``runs``."""
    manifest: str = ""
    """The workspace path of the plan or selection the rows came from, if any."""
    output_root: str = ""
    preview_token: str = ""
    """The ``token`` the preview of exactly these rows returned; required to start."""


@app.websocket("/ws/replay")
async def ws_replay(ws: WebSocket) -> None:
    """Start a replay run — or attach to one — and stream its progress.

    First client message, one of:

    - ``{"name": str, "runs": [{in_N: value}, ...], "preview_token": str}``
      starts a new run;

      each entry is one full input binding and the recipe runs once per
      entry, sequentially. A failed item does not stop the remaining items.
    - ``{"attach": run_id}`` replays everything the run has done so far and then
      streams the rest (a finished run streams its record and closes).

    Frames: ``started`` (carries the ``run_id``), ``step_started``, ``step``,
    ``item_result`` and a final ``result``. **Closing the socket does not stop
    the run** — a reload or a dropped connection merely detaches, and the page
    reattaches by id. Stopping is an explicit ``{"type": "cancel"}`` message,
    which kills the in-flight tool call together with its stack.

    SECURITY: the replay engine calls MCP tools directly, bypassing the
    vibe-acp permission flow — the client must show the resolved-steps preview
    (``/replay-preview``) and get an explicit confirmation before starting. A
    start must carry that preview's token, for this workflow, this version of
    its recipe and exactly these rows; anything else is refused and audit-logged
    before a step runs (see :mod:`medmcp.previewgrant`).
    Inputs are confined to the workspace here regardless (see
    :func:`_confined_input_path`), since a binding arriving on this socket has
    had no permission prompt between it and the tool call.
    """
    await ws.accept()
    run_id = ""
    queue: asyncio.Queue[runs.Frame] | None = None
    try:
        try:
            first = ReplayStartRequest.model_validate(await ws.receive_json())
        except ValueError as exc:
            await ws.send_json({"type": "result", "ok": False, "error": f"bad request: {exc}"})
            return

        if first.attach:
            attached = _runs.attach(first.attach)
            if attached is None:
                await ws.send_json(
                    {"type": "result", "ok": False, "error": f"no run {first.attach!r}"}
                )
                return
            run_id = first.attach
            past, queue = attached
        else:
            try:
                bindings = [_confined_input_paths(dict(r)) for r in first.runs]
            except ValueError as exc:
                _audit.warning("replay refused: %s", exc)
                await ws.send_json({"type": "result", "ok": False, "error": str(exc)})
                return
            if not bindings:
                await ws.send_json({"type": "result", "ok": False, "error": "no inputs to run"})
                return
            try:
                recipe, recipe_sha256 = await asyncio.to_thread(
                    workflow.load_workflow_with_digest, first.name
                )
            except FileNotFoundError as exc:
                await ws.send_json({"type": "result", "ok": False, "error": str(exc)})
                return
            # The recipe just read, these rows: exactly what a preview showed, or
            # nothing runs.
            try:
                grant = _preview_grants.redeem(
                    first.preview_token, first.name, recipe_sha256, bindings
                )
            except previewgrant.GrantRefusedError as exc:
                _audit.warning("replay refused: %s: %s", first.name, exc)
                await ws.send_json({"type": "result", "ok": False, "error": str(exc)})
                return
            servers = await asyncio.to_thread(settings.active_servers)
            manifest_path: Path | None = None
            if first.manifest.strip():
                with contextlib.suppress(ValueError):
                    manifest_path = Path(_confined_input_path(first.manifest.strip()))
            # The rows were bound earlier; the manifest they came from is checked
            # again now, so a confirmed selection edited since (or a plain one
            # under a multi-input workflow) cannot start a run.
            selection: batchplan.Confirmation | None = None
            if manifest_path is not None:
                try:
                    selection = await asyncio.to_thread(
                        batchplan.check_run_manifest, manifest_path, recipe, bindings
                    )
                except batchplan.BatchPlanError as exc:
                    _audit.warning("replay refused: %s", exc)
                    await ws.send_json({"type": "result", "ok": False, "error": str(exc)})
                    return
            record = _runs.start(
                recipe=recipe,
                runs=bindings,
                servers=servers,
                cwd=str(WORKSPACE_ROOT),
                confine_to=WORKSPACE_ROOT,
                labels=first.labels,
                manifest_path=manifest_path,
                confirmed_selection=selection.summary() if selection is not None else None,
                output_root=first.output_root,
                image_identity=settings.image_identity,
                confirmation={
                    # One person owns a workspace; there is no account to name.
                    # What can be said is how the start reached the server and
                    # that these exact rows were shown in the preview (a start
                    # without its token never gets here).
                    "by": "workspace user",
                    "authenticated": access.required(),
                    "client": ws.client.host if ws.client is not None else None,
                    "previewed": True,
                    "previewed_at": grant.issued_at,
                    "confirmed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
                on_finished=lambda r: _audit.info(
                    "replay finished: %s run=%s status=%s", r.workflow, r.id, r.status
                ),
            )
            _audit.info(
                "replay started: %s run=%s (%d item(s) x %d steps)",
                recipe.name,
                record.id,
                len(bindings),
                len(recipe.steps),
            )
            run_id = record.id
            attached = _runs.attach(run_id)
            past, queue = attached if attached is not None else ([], None)

        for frame in past:
            await ws.send_json(frame)
        if queue is None:
            return  # a finished run: its record was the whole story

        # Two concurrent loops: frames out, control messages in. A disconnect
        # ends both and leaves the run alone; only an explicit cancel stops it.
        async def _pump() -> None:
            assert queue is not None
            while True:
                frame = await queue.get()
                if runs.is_end(frame):
                    return
                await ws.send_json(frame)

        async def _control() -> None:
            while True:
                msg = cast("JsonDict", await ws.receive_json())
                if msg.get("type") == "cancel":
                    _audit.info("replay cancel requested: run=%s", run_id)
                    await _runs.cancel(run_id)

        pump_task = asyncio.create_task(_pump())
        control_task = asyncio.create_task(_control())
        try:
            done, _pending = await asyncio.wait(
                {pump_task, control_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in (pump_task, control_task):
                if task not in done:
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect):
                        await task
            for task in done:
                task.result()  # surface a send failure / disconnect
        except asyncio.CancelledError:
            pump_task.cancel()
            control_task.cancel()
            raise
    except WebSocketDisconnect:
        _audit.info("replay socket closed by client; run=%s keeps running", run_id or "-")
    finally:
        if queue is not None and run_id:
            _runs.detach(run_id, queue)
        with contextlib.suppress(Exception):
            await ws.close()


@app.get("/api/runs")
async def get_runs(
    workflow_name: Annotated[str | None, Query(alias="workflow")] = None, limit: int = 20
) -> JsonDict:
    """Recent replay runs (newest first), optionally for one workflow.

    ``live`` lists the ids in flight in this process, so a page can reattach to
    a run it started before a reload.
    """
    records = await asyncio.to_thread(runs.list_runs, workflow=workflow_name, limit=max(1, limit))
    return {"runs": [r.summary() for r in records], "live": _runs.live_ids()}


@app.get("/api/runs/{run_id}")
async def get_run(run_id: str) -> JsonDict:
    """One run's full record: every item, every step, what each produced."""
    record = await asyncio.to_thread(_runs.full, run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    return {**record.to_dict(full=True), "live": _runs.is_live(run_id)}


def _run_record_json(run_id: str, payload: JsonDict) -> str:
    """The run's full record as JSON: ``run.json`` with the manifest's text inlined."""
    copy = runs.run_folder(run_id) / runs.MANIFEST_FILE
    if payload.get("manifest") and copy.is_file():
        with contextlib.suppress(OSError, UnicodeDecodeError):
            payload = {
                **payload,
                "manifest": {**payload["manifest"], "text": copy.read_text("utf-8")},
            }
    record_copy = runs.run_folder(run_id) / runs.CONFIRMATION_FILE
    manifest = cast("JsonDict", payload.get("manifest") or {})
    selection = cast("JsonDict", manifest.get("confirmed_selection") or {})
    if selection and record_copy.is_file():
        with contextlib.suppress(OSError, ValueError):
            selection = {**selection, "record": json.loads(record_copy.read_text("utf-8"))}
            payload = {**payload, "manifest": {**manifest, "confirmed_selection": selection}}
    return json.dumps(payload, indent=1)


@app.get("/api/runs/{run_id}/export")
async def export_run(run_id: str, format: Literal["json", "md", "zip"] = "json") -> Response:
    """One run as a download: the full record as JSON, a Markdown report, or both.

    The JSON is the run folder's ``run.json`` with the manifest's text inlined,
    so the one file carries the recipe, the environment, every item's steps,
    results and checksums, and the plan or selection the items came from. The
    report is the same run laid out for reading. ``zip`` (what the run card's
    "Get documentation" button fetches) holds both, as
    ``run-<id>-documentation/report.md`` and ``…/record.json``, so nobody has to
    choose between them.
    """

    def _export() -> tuple[bytes, str] | None:
        record = _runs.full(run_id)
        if record is None:
            return None
        payload = record.to_dict(full=True)
        if format == "md":
            return runrecord.render_report(payload).encode(), "text/markdown; charset=utf-8"
        if format == "json":
            return _run_record_json(run_id, payload).encode(), "application/json"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            folder = f"run-{run_id}-documentation"
            archive.writestr(f"{folder}/report.md", runrecord.render_report(payload))
            archive.writestr(f"{folder}/record.json", _run_record_json(run_id, payload))
        return buffer.getvalue(), "application/zip"

    result = await asyncio.to_thread(_export)
    if result is None:
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    body, media_type = result
    filename = f"run-{run_id}-documentation.zip" if format == "zip" else f"run-{run_id}.{format}"
    return Response(
        content=body,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/runs/{run_id}/cancel")
async def post_cancel_run(run_id: str) -> JsonDict:
    """Stop a live run (the REST twin of the socket's ``cancel`` message)."""
    if not await _runs.cancel(run_id):
        raise HTTPException(status_code=404, detail=f"no live run {run_id!r}")
    _audit.info("replay cancelled: run=%s", run_id)
    return {"ok": True}


@app.delete("/api/runs/{run_id}")
async def delete_run(run_id: str) -> JsonDict:
    """Forget a finished run's record. A live run must be stopped first."""
    if _runs.is_live(run_id):
        raise HTTPException(status_code=409, detail="run is still in progress")
    if not await asyncio.to_thread(runs.delete_run, run_id):
        raise HTTPException(status_code=404, detail=f"no run {run_id!r}")
    return {"ok": True}


# ── Background jobs ────────────────────────────────────────


def _job_manager() -> jobs.JobManager:
    if _jobs is None:
        raise HTTPException(status_code=404, detail="background jobs are not enabled here")
    return _jobs


@app.get("/api/jobs")
async def get_jobs() -> JsonDict:
    """This workspace's background jobs, running and finished (newest first).

    Read off the job containers themselves, so jobs started before this core
    did are listed too. ``max`` is how many may run at once on this machine.
    """
    if _jobs is None:
        return {"enabled": False, "jobs": [], "max": 0}
    try:
        listed = await asyncio.to_thread(_jobs.list)
    except jobs.JobError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    out: list[JsonDict] = []
    for job in listed:
        entry = job.public()
        if job.running:
            entry["progress"] = await asyncio.to_thread(jobs.read_progress, _jobs.workspace, job.id)
        # The chat's name for the jobs list; ``session`` itself is an id.
        entry["session_title"] = (
            await asyncio.to_thread(sessions.chat_title, job.session) if job.session else None
        ) or ""
        out.append(entry)
    return {"enabled": True, "jobs": out, "max": settings.max_jobs()}


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str, tail: int = 200) -> JsonDict:
    """One job and the last lines its container wrote."""
    manager = _job_manager()
    try:
        job = await asyncio.to_thread(manager.get, job_id)
        logs = await asyncio.to_thread(manager.logs, job_id, tail)
    except jobs.JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {**job.public(), "logs": _clip_output(logs)}


@app.post("/api/jobs/{job_id}/stop")
async def post_stop_job(job_id: str) -> JsonDict:
    """Stop a running job (it gets a moment to save its state first)."""
    manager = _job_manager()
    try:
        job = await asyncio.to_thread(manager.stop, job_id)
    except jobs.JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _audit.info("job stopped from the UI: %s", job_id)
    return job.public()


@app.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str) -> JsonDict:
    """Forget a finished job (removes its container). A running one must be stopped first."""
    manager = _job_manager()
    try:
        job = await asyncio.to_thread(manager.get, job_id)
    except jobs.JobError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if job.running:
        raise HTTPException(status_code=409, detail="job is still running")
    try:
        await asyncio.to_thread(manager.remove, job_id)
    except jobs.JobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"ok": True}


# ── Tasks ──────────────────────────────────────────────────


@app.get("/api/tasks")
async def get_tasks() -> JsonDict:
    """Tasks of this workspace, working and finished (newest first; finished ones for an hour)."""
    if _tasks is None:
        return {"enabled": False, "tasks": []}
    out: list[JsonDict] = []
    for record in _tasks.list():
        entry = _tasks.public(record)
        entry["session_title"] = (
            await asyncio.to_thread(sessions.chat_title, record.session) if record.session else None
        ) or ""
        out.append(entry)
    return {"enabled": True, "tasks": out}


@app.post("/api/tasks/{task_id}/cancel")
async def post_cancel_task(task_id: str) -> JsonDict:
    """Stop a working task (the person's own Stop in the header; no further approval)."""
    if _tasks is None or _tasks.get(task_id) is None:
        raise HTTPException(status_code=404, detail=f"no task {task_id!r}")
    record = await _tasks.cancel(task_id)
    assert record is not None
    _audit.info("task stopped from the UI: %s (%s)", task_id, record.status)
    return _tasks.public(record)


# ── WebSocket chat ─────────────────────────────────────────
#
# Wire protocol (JSON messages):
#
#   server → client
#     {"type": "ready", "sessionId": str, "model": str, "cloud": bool, "title": str | None}
#     {"type": "chunk", "text": str}
#     {"type": "title", "title": str}            # a generated chat title landed
#     {"type": "retrying", "category": str, "detail": str}  # vibe is retrying the model
#     {"type": "notice", "text": str}            # non-error note, e.g. the turn limit
#     {"type": "tool_call", "toolCallId": str, "title": str, "status": str,
#      "kind": str | None, "rawInput": object}
#     {"type": "tool_call_update", "toolCallId": str, "status": str | None,
#      "output": str | None, "rawInput": object | None}
#     {"type": "usage", "used": int}
#     {"type": "permission_request", "requestId": int, "toolCall": {...},
#      "options": [{"optionId": str, "name": str, "kind": str}],
#      "explanation": str | None, "explaining": bool,
#      "risks": [{"key": str, "label": str, "severity": str}],
#      "paths": [{"param": str, "value": str, "role": str, "status": str,
#                 "severity": str, "note": str}]}
#     {"type": "permission_update", "requestId": int,
#      "explanation": str | None, "risks": [...]}
#     {"type": "task_notice", "text": str, "taskIds": [str], "live": bool}
#         # a turn the core started because a task finished (live), or its
#         # replayed trigger; shown as a system notice, never as a user bubble
#     {"type": "task_update", "taskId": str, "toolCallId": str, "status": str,
#      "statusMessage": str, "output": str | None}  # a task of this chat ended
#     (tool_call / tool_call_update carry "task": {...} when the call became one)
#     {"type": "done"} | {"type": "error", "message": str}
#
#   client → server
#     {"type": "prompt", "text": str, "viewedPath": str | null}
#     {"type": "permission", "requestId": int, "optionId": str | null}
#     {"type": "cancel"}


_OUTPUT_LIMIT = 2000


def _clip_output(text: str, limit: int = _OUTPUT_LIMIT) -> str:
    """Shorten a tool output for the browser without cutting a token in half.

    The browser offers the files a result names as chips; a path cut mid-way
    (``…/x_dseg.nii`` losing its ``.gz``) would make a chip for a file that does
    not exist, so the cut lands on the last whitespace before the limit.
    """
    if len(text) <= limit:
        return text
    cut = max(text.rfind(" ", 0, limit), text.rfind("\n", 0, limit))
    if cut < limit // 2:
        cut = limit
    return text[:cut].rstrip() + " …"


def _extract_text(content: object) -> str:
    """Pull plain text out of an ACP content-block list (best effort)."""
    parts: list[str] = []
    if isinstance(content, list):
        for block in cast("list[object]", content):
            if isinstance(block, dict):
                b = cast("JsonDict", block)
                inner = b.get("content")
                if isinstance(inner, dict):
                    inner_d = cast("JsonDict", inner)
                    if inner_d.get("type") == "text":
                        parts.append(str(inner_d.get("text") or ""))
                elif b.get("type") == "text":
                    parts.append(str(b.get("text") or ""))
    return "\n".join(p for p in parts if p)


# The viewer-context note sent with a prompt in _run_prompt. Its format and the
# pattern that strips it live in medmcp.workspace_note (shared with distill.py, the
# other consumer). Turns sent by vibe ≥2.23 replay with the note-free text in the
# frame's user_display_content meta; older transcripts (and titles derived from
# the stored text) still need _strip_workspace_note.
_strip_workspace_note = strip_workspace_note


def _replayed_user_text(update: JsonDict) -> str:
    """Extract the display text for a replayed ``user_message_chunk`` frame.

    Prefers the ``user_display_content`` meta (vibe ≥2.23 echoes back the
    note-free text we sent with the prompt); falls back to stripping the
    workspace note from the stored message text for older transcripts.
    """
    meta = update.get("_meta")
    if isinstance(meta, dict):
        display = cast("JsonDict", meta).get("user_display_content")
        if isinstance(display, dict):
            text = display_content_text(cast("JsonDict", display))
            if text:
                return text
    content = cast("JsonDict", update.get("content") or {})
    if content.get("type") != "text":
        return ""
    return _strip_workspace_note(str(content.get("text") or ""))


def _usage_window(
    update: JsonDict, cloud_budget: int | None = None, local_window: int | None = None
) -> int:
    """Pick the context-window size for a usage frame (no I/O).

    *cloud_budget* is set while a cloud model answers, *local_window* while a
    local model other than the default does (both captured per connection).

    Ollama's ``num_ctx`` is the deployment truth, so the fetched value wins
    (vibe's ``size`` comes from its model registry — e.g. 200k for a model
    served with a 131072 window). The frame's size only stands in before the
    first successful fetch, ahead of the static default. Never an inline
    fetch here: it would stall the relay of every queued frame behind an
    Ollama round-trip; the cache is warmed at connect time in ws_chat.
    """
    size_raw = update.get("size")
    size = size_raw if isinstance(size_raw, int) and size_raw > 0 else None
    if cloud_budget is not None:
        # Ollama's number describes the local model, which is not the one
        # answering. vibe's size is the configured budget; so is the fallback.
        return size or cloud_budget
    if local_window is not None:
        # The context the selected model was prepared with; the fetched value
        # below describes the default model.
        return local_window
    fetched = settings.fetched_context_window()
    if fetched is not None:
        return fetched
    return size or settings.cached_context_window()


def _tool_name(update: JsonDict) -> str:
    """Underlying tool name for a tool-call frame, or "" if not advertised.

    ACP's ``title`` is prose written for a human ("Reading todos"), so it cannot
    identify a tool. vibe puts the real name in the frame's ``_meta``, which is
    what the browser needs to special-case a tool's rendering. Both spellings are
    accepted because the meta block is passed through as received rather than
    normalised like the aliased fields around it.
    """
    raw = update.get("_meta") or update.get("meta")
    if not isinstance(raw, dict):
        return ""
    meta = cast("JsonDict", raw)
    return str(meta.get("tool_name") or meta.get("toolName") or "")


def _display_title(title: object, route: str, tool_name: str) -> str:
    """The card's title: vibe's prose where it wrote some, else the tool's own name.

    Under the harness an MCP call's title *is* its route (``mcp_medmcp_neuro.x``),
    which is not a name anyone asked for; the canonical name takes its place.
    A title that says more than the route ("bash: ls -la") is kept.
    """
    text = str(title or "")
    if text and text != route:
        return text
    return tool_name or text or "tool"


def _tool_output(update: JsonDict) -> tuple[str, object]:
    """A tool-call update's output as text, and its structured value if any.

    The text is what the browser shows and the transcript keeps; the value is
    what provenance records. Under the harness both hide inside a result
    envelope (see :func:`harness.unwrap_result`); before it, the ACP content
    blocks carried the text and ``rawOutput`` the value.
    """
    text = _extract_text(update.get("content"))
    raw_output = update.get("rawOutput")
    if raw_output is None:
        return text, None
    unwrapped_text, value = harness.unwrap_result(raw_output)
    return text or unwrapped_text, value


def _is_pathguard_denial(output: str) -> bool:
    """True if *output* is the path guard turning a call back, not a real failure.

    vibe renders a hook denial into the tool result as "Tool 'x' was denied by hook
    '<name>': …", so the hook's own name is the marker. Matched on that rather than
    on the reason text, which is written for the model and free to change.
    """
    return (
        f"denied by hook '{settings.PATHGUARD_HOOK_NAME}'" in output
        or harness.PATHGUARD_MARKER in output
    )


# Permission options that approve more than the call being asked about:
# ``allow_always`` ("Allow for remainder of this session") auto-approves every
# later call of that tool in the session, and ``allow_always_permanent``
# ("Always allow") persists the approval into ``.vibe/config.toml`` so it
# outlives the session entirely. Both are auto-approval paths, which medmcp
# does not offer — every tool call is gated on its own — with one exception:
# see :data:`_SESSION_APPROVE_OPTION`.
_AUTO_APPROVE_OPTIONS = frozenset({"allow_always", "allow_always_permanent"})

# The session-scoped "always" option, offered back to the user only for read-only
# shell commands. vibe records it as a rule on the command pattern it derived
# (``ls *``), never on the bash tool as a whole, and the rule dies with the chat.
# The permanent variant stays hidden: nothing is ever written to config.toml.
_SESSION_APPROVE_OPTION = "allow_always"

# A stack tool approved "for the rest of this chat". The option is MedMCP's own,
# not one of vibe's: vibe is always answered ``allow_once`` for the call in hand,
# so nothing is recorded outside this connection and the grant dies with the chat.
# Each later call still passes the path guard, is still granted to the broker one
# call at a time, and still asks when it would overwrite a file or reach outside
# the workspace (see :func:`_call_needs_a_look`).
_STACK_TOOL_CHAT_OPTION = "medmcp_allow_tool_for_chat"

# Kill switch: ``MEDMCP_STACK_TOOL_APPROVAL=0`` restores strict per-call approval.
STACK_TOOL_APPROVAL_ENV_VAR = "MEDMCP_STACK_TOOL_APPROVAL"

# "Allow everything in this chat": once chosen in an approval dialog, the core
# answers this chat's later approval requests with ``allow_once`` itself. Like
# the chat-long stack-tool option it is MedMCP's own: never a vibe rule, never
# written to config.toml, gone when the chat closes or reconnects. It is offered
# only while Settings > Advanced has it switched on, which takes a consent dialog
# (``settings.chat_auto_approve_enabled``: toggle and acknowledgement). It covers
# only what :func:`_auto_approve_covers` allows: a call that needs a look, one
# that changes or deletes an existing file, uses the network or runs
# assistant-written code, an external server's tool and ``cancel_task`` still
# ask. The path guard still refuses what it refuses.
# ``MEDMCP_CHAT_AUTO_APPROVE=0`` forbids it outright, whatever the setting says.
_CHAT_AUTO_APPROVE_OPTION = "medmcp_allow_all_for_chat"
CHAT_AUTO_APPROVE_ENV_VAR = "MEDMCP_CHAT_AUTO_APPROVE"

# Kill switch: ``MEDMCP_READ_ONLY_APPROVAL=0`` restores strict per-call approval.
READ_ONLY_APPROVAL_ENV_VAR = "MEDMCP_READ_ONLY_APPROVAL"
# Code the assistant wrote itself (a Python heredoc, ``Rscript``, a ``.py`` it
# writes): ``ask`` (default) shows every such call on its own, never covered by a
# chat-long approval; ``deny`` refuses it without asking, so only tools run.
ASSISTANT_CODE_ENV_VAR = "MEDMCP_ASSISTANT_CODE"

# Session patterns (as vibe's bash tool builds them) for commands that only read.
# Each is ``<command> *``: vibe splits a compound command into its parts and asks
# for each part separately. An approved ``<command> *`` covers *every* later call
# of that command, whatever its flags, so a command belongs here only if no flag
# makes it write: ``find`` is out (``-delete``, and ``-fprint`` writes a file;
# vibe guards only the ``-exec`` family), as are ``tree`` (``-o`` writes a file)
# and ``file`` (``-C`` compiles a magic file). A redirect is folded into its command as a
# ``<redirect>`` token: a call with one is never offered this approval, and vibe
# ≥2.26 matches such a call only against a rule for exactly that command line,
# never against ``ls *`` (``ls > out.txt`` always asks).
# Interpreters and anything that can write (``sed -i``, ``tee``, ``cp``) are
# deliberately absent.
_READ_ONLY_SESSION_PATTERNS = frozenset(
    f"{cmd} *"
    for cmd in (
        "ls",
        "pwd",
        "cat",
        "head",
        "tail",
        "wc",
        "du",
        "df",
        "stat",
        "grep",
        "md5sum",
        "sha256sum",
    )
)
_READ_ONLY_COMMANDS = frozenset(p.removesuffix(" *") for p in _READ_ONLY_SESSION_PATTERNS)
# The shell commands "Allow everything in this chat" may answer: the read-only
# ones, and a few that only make folders or print. Anything else asks.
_AUTO_APPROVE_SHELL_COMMANDS = _READ_ONLY_COMMANDS | {"mkdir", "echo", "printf"}


def _read_only_approval_enabled() -> bool:
    """Whether read-only shell commands may be approved for the rest of a chat (default on)."""
    value = os.environ.get(READ_ONLY_APPROVAL_ENV_VAR, "").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _assistant_code_denied() -> bool:
    """Whether code the assistant wrote itself is refused outright (default: asked)."""
    return os.environ.get(ASSISTANT_CODE_ENV_VAR, "").strip().lower() in {"deny", "off", "0", "no"}


# Risk labels that keep a call out of "Allow everything in this chat".
_AUTO_APPROVE_NEVER_KEYS = frozenset(
    {"assistant_code", "file_delete", "system_config", "hidden_code", "data_exfil", "network"}
)


def _chat_auto_approve_allowed() -> bool:
    """Whether this deployment permits it at all (``MEDMCP_CHAT_AUTO_APPROVE=0`` forbids)."""
    value = os.environ.get(CHAT_AUTO_APPROVE_ENV_VAR, "").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _chat_auto_approve_enabled() -> bool:
    """Whether approval dialogs offer "Allow everything in this chat" (default off)."""
    return _chat_auto_approve_allowed() and settings.chat_auto_approve_enabled()


def _auto_approve_covers(
    tool: str,
    arguments: JsonDict,
    rule_keys: list[str],
    path_findings: list[Any],
    *,
    stack_tool: bool,
    external: bool,
    task_tool: str | None,
) -> bool:
    """Whether "Allow everything in this chat" may answer this call without a dialog.

    An allow-list, so a call the core does not recognise asks. Covered are:

    * an installed stack's tool (*stack_tool*), unless the call needs a look (a
      destructive tool, a background job, an overwrite, a path outside the
      workspace or one that does not resolve) or its stack has network access;
    * ``bash`` running only plain commands from :data:`_AUTO_APPROVE_SHELL_COMMANDS`
      inside the workspace, parsed rather than pattern-matched
      (:func:`_is_plain_command`);
    * ``write_file`` of a new file that is not code, inside the workspace once
      symlinks are followed.

    Everything else asks: ``edit``, ``web_fetch``, the shell's background
    processes, an external server's tool, the core's task tools, and any tool
    whose name could not be told.
    """
    if _call_needs_a_look(rule_keys, path_findings):
        return False
    if _AUTO_APPROVE_NEVER_KEYS & set(rule_keys) or external:
        return False
    if stack_tool:
        return True
    if tool == "bash":
        command = arguments.get("command")
        return isinstance(command, str) and _is_plain_command(
            command, WORKSPACE_ROOT, _AUTO_APPROVE_SHELL_COMMANDS
        )
    if tool == "write_file":
        return _is_new_file_in_workspace(arguments.get("path"))
    return False


def _is_new_file_in_workspace(value: object) -> bool:
    """Whether *value* names a file that does not exist yet, inside the workspace.

    Resolved with symlinks followed, so a link inside the workspace that points
    outside it does not count as inside.
    """
    if not isinstance(value, str) or not value.strip():
        return False
    path = Path(value)
    if not path.is_absolute():
        path = WORKSPACE_ROOT / path
    try:
        resolved = path.resolve()
        return resolved.is_relative_to(WORKSPACE_ROOT.resolve()) and not resolved.exists()
    except (OSError, RuntimeError):
        return False


_AUDIT_ARGUMENTS_LIMIT = 300


def _clip_arguments(raw_input: object) -> str:
    """A call's arguments for an audit line, as JSON, clipped.

    No person saw an auto-approved call's arguments, so the audit trail carries them.
    """
    try:
        text = json.dumps(pathcheck.coerce_arguments(raw_input), ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(raw_input)
    return _clip_output(text, _AUDIT_ARGUMENTS_LIMIT)


def _stack_tool_approval_enabled() -> bool:
    """Whether a stack tool may be approved for the rest of a chat (default on)."""
    value = os.environ.get(STACK_TOOL_APPROVAL_ENV_VAR, "").strip().lower()
    return value not in {"0", "false", "no", "off"}


def _call_needs_a_look(rule_keys: list[str], path_findings: list[Any]) -> bool:
    """Whether one stack call must be shown even though its tool is approved for the chat.

    The chat-long approval covers a tool doing its ordinary work inside the
    workspace. A call that would overwrite an existing file, touch a path outside
    the workspace, make a new folder at the top of the workspace (the shape of a
    typo), or whose paths could not be resolved is a different decision from the
    one the person made, so it is put to them again. So is a call that
    starts a background job: each one runs for hours with its own arguments. And
    so is every call of a tool its stack declares destructive — checked on each
    call against the declaration as it stands then, so a grant made while the
    tool said otherwise never covers it.
    """
    if {"outside_workspace", "background_job", "effect_destructive"} & set(rule_keys):
        return True
    for finding in path_findings:
        if finding.get("severity") == "error":
            return True
        if finding.get("status") in {"will_overwrite", "outside_workspace"}:
            return True
        if finding.get("status") == "parent_missing" and finding.get("severity") == "warning":
            return True
    return False


_REDIRECT_OPERATORS = frozenset({">&", "<&", ">", ">>", "<", "&>", "&>>", ">|"})


def _redirects_are_harmless(command: str) -> bool:
    """Whether every redirect in *command* merges streams or discards to /dev/null.

    vibe folds any redirect into one ``<redirect>`` token, so ``ls 2>&1 | head``
    and ``ls > scan.nii.gz`` reach us looking alike. The raw command still tells
    them apart: parsed with the bash grammar vibe itself uses, a redirect that
    duplicates a descriptor (``2>&1``, ``>&2``) or writes to ``/dev/null`` touches
    no file. Anything else — a file target, ``&>``, a heredoc — and the answer is
    no, as it is when the grammar is unavailable or the command does not parse.
    """
    try:
        tsbash: Any = importlib.import_module("tree_sitter_bash")
        parser = Parser(Language(cast("object", tsbash.language())))
        root = parser.parse(command.encode("utf-8")).root_node
    except Exception:
        return False

    def harmless(node: Node) -> bool:
        if node.type in {"heredoc_redirect", "herestring_redirect"}:
            return False
        if node.type == "file_redirect":
            kinds = [(child.type, (child.text or b"").decode("utf-8")) for child in node.children]
            operators = [k for k, _ in kinds if k in _REDIRECT_OPERATORS]
            targets = [(k, t) for k, t in kinds if k in {"number", "word"}]
            if len(operators) != 1 or len(targets) != 1:
                return False
            operator, (target_kind, target) = operators[0], targets[0]
            if operator in {">&", "<&"}:
                return target_kind == "number"
            return operator in {">", ">>"} and target == "/dev/null"
        return all(harmless(child) for child in node.children)

    return not root.has_error and harmless(root)


# Node types a granted read-only command may consist of. Anything else —
# command or process substitution, subshells, variable expansion, functions,
# heredocs — makes the core ask again.
_PLAIN_COMMAND_NODES = frozenset(
    {
        "program",
        "pipeline",
        "list",
        "redirected_statement",
        "command",
        "command_name",
        "word",
        "string",
        "string_content",
        "raw_string",
        "number",
        "concatenation",
        "file_redirect",
        "|",
        "&&",
        "||",
        ";",
        '"',
    }
)


def _is_read_only_command(command: str, workspace: Path) -> bool:
    """Whether *command* only reads files inside *workspace*.

    Every simple command in it must be one of :data:`_READ_ONLY_SESSION_PATTERNS`;
    see :func:`_is_plain_command` for the rest.
    """
    return _is_plain_command(command, workspace, _READ_ONLY_COMMANDS)


def _path_candidates(word: str) -> list[str]:
    """The absolute paths an argument word may name: itself, or inside a flag.

    ``/etc/x`` names itself; ``--file=/etc/x`` and ``-f/etc/x`` carry one after
    the ``=`` or from the first ``/``.
    """
    if word.startswith("/"):
        return [word]
    if word.startswith("-"):
        if "=" in word:
            value = word.split("=", 1)[1]
            return [value] if value.startswith("/") else []
        if "/" in word:
            return [word[word.index("/") :]]
    return []


def _is_plain_command(command: str, workspace: Path, allowed: frozenset[str]) -> bool:
    """Whether *command* is plain shell made only of *allowed* commands, inside *workspace*.

    Every simple command in it (across pipes, ``;``, ``&&`` and ``||``) must be
    named, as a bare word, by one of *allowed*; every redirect harmless (see
    :func:`_redirects_are_harmless`); and every absolute path argument, also one
    inside a flag (``--file=/x``), inside the workspace. ``..``, ``~`` and anything
    but plain words disqualify it. Parsed with the same bash grammar vibe uses, so
    quoting (``r''m``), a directory in front of the name (``/bin/rm``), expansions
    and substitutions never match a name; a command that does not parse is not plain.
    """
    if not command.strip() or not _redirects_are_harmless(command):
        return False
    try:
        tsbash: Any = importlib.import_module("tree_sitter_bash")
        parser = Parser(Language(cast("object", tsbash.language())))
        root = parser.parse(command.encode("utf-8")).root_node
    except Exception:
        return False
    if root.has_error:
        return False
    root_dir = workspace.resolve()

    def ok(node: Node) -> bool:
        if node.type not in _PLAIN_COMMAND_NODES:
            return False
        if node.type == "file_redirect":
            return True  # already vetted by _redirects_are_harmless
        if node.type == "command":
            name = node.child_by_field_name("name")
            if name is None or (name.text or b"").decode("utf-8") not in allowed:
                return False
            for arg in node.children:
                if arg == name or arg.type == "file_redirect":
                    continue
                # Quotes only group; '/etc/"passwd"' is the path /etc/passwd.
                word = (arg.text or b"").decode("utf-8").replace('"', "").replace("'", "")
                if word.startswith("~") or "=~" in word or "../" in word or word.endswith(".."):
                    return False
                if any(
                    not Path(path).resolve().is_relative_to(root_dir)
                    for path in _path_candidates(word)
                ):
                    return False
        return all(ok(child) for child in node.children)

    return ok(root)


def _read_only_session_label(option: JsonDict, command: str | None = None) -> str | None:
    """Label for a session approval of *option*, or None if it is not read-only.

    vibe attaches the rules a session approval would add as
    ``_meta.required_permissions``. The option qualifies only when there is at
    least one rule and every rule is a command pattern from
    :data:`_READ_ONLY_SESSION_PATTERNS` — an outside-the-workspace rule, an exact
    pattern, or a tool-wide approval (no rules) all disqualify it. A redirect
    disqualifies too, unless *command* shows it only merges streams or goes to
    ``/dev/null`` (see :func:`_redirects_are_harmless`).
    """
    meta = option.get("_meta") or option.get("meta")
    if not isinstance(meta, dict):
        return None
    rules = cast("JsonDict", meta).get("required_permissions")
    if not isinstance(rules, list) or not rules:
        return None
    patterns: list[str] = []
    for rule in cast("list[Any]", rules):
        if not isinstance(rule, dict):
            return None
        rule_dict = cast("JsonDict", rule)
        pattern = rule_dict.get("session_pattern")
        if rule_dict.get("scope") != "command_pattern":
            return None
        # vibe folds a redirect into the command as a ``<redirect>`` token and still
        # derives ``ls *`` from it, so ``ls > scan.nii.gz`` would look read-only.
        if "<redirect>" in str(rule_dict.get("invocation_pattern", "")) and not (
            command is not None and _redirects_are_harmless(command)
        ):
            return None
        if pattern not in _READ_ONLY_SESSION_PATTERNS:
            return None
        patterns.append(str(pattern))
    # The grant covers every read-only command in the chat (see _handle_permission),
    # so the label names that, not the one command in hand.
    return "Allow reading files in this chat"


def _visible_permission_options(
    options: list[JsonDict], command: str | None = None
) -> list[JsonDict]:
    """Reduce vibe's permission options to allow/deny, plus a read-only session approval.

    Every option that would auto-approve anything beyond the call in hand is
    dropped (see :data:`_AUTO_APPROVE_OPTIONS`), leaving ``allow_once`` and
    ``reject_once``. The exception is the session-scoped option for read-only
    shell commands (see :func:`_read_only_session_label`), kept and relabelled
    with the commands it covers unless :data:`READ_ONLY_APPROVAL_ENV_VAR` turns
    it off. With no "always" variant to contrast against, "Allow once" is
    relabelled to plain **"Allow"** — the scope is no longer a choice the user
    makes, so naming it only invites the question.

    Renaming here rather than in the browser keeps one source for the label:
    the frontend renders whatever ``name`` the frame carries.
    """
    session_ok = _read_only_approval_enabled()
    visible: list[JsonDict] = []
    for option in options:
        option_id = option.get("optionId")
        kind = option.get("kind")
        if option_id == _SESSION_APPROVE_OPTION and session_ok:
            label = _read_only_session_label(option, command)
            if label is not None:
                visible.append({**option, "name": label})
            continue
        # vibe ≥2.26 adds session-scoped ids of its own (``allow_session_exact``);
        # the kind says what an option does, whatever it is called.
        if option_id in _AUTO_APPROVE_OPTIONS or kind in _AUTO_APPROVE_OPTIONS:
            continue
        if option_id == "allow_once":
            option = {**option, "name": "Allow"}
        visible.append(option)
    return visible


def _workspace_note(viewed_path: str) -> str:
    """Build the ``[workspace context: …]`` note for the file open in the viewer.

    The viewer reports a workspace-relative path, but the stack tools run in
    sibling containers and resolve paths on disk, where the workspace is
    bind-mounted at the identical absolute path (path parity). Handing the agent
    the **absolute** path lets its first tool call hit; a relative path misses and
    only recovers after the agent searches the filesystem. Resolution mirrors
    replay's :func:`_resolve_input_path` (an unknown/absolute value is unchanged);
    the note's text format comes from :func:`build_workspace_note`.
    """
    return build_workspace_note(_resolve_input_path(viewed_path))


# How long to wait for vibe-acp to end a cancelled turn before the next prompt
# goes out anyway, and for it to confirm a session/close.
TURN_CANCEL_TIMEOUT: float = 15.0
SESSION_CLOSE_TIMEOUT: float = 10.0
# How long to wait for vibe-acp to take in a ``cancelled`` approval before the
# turn is interrupted (see ``_settle_cancelled_permissions``).
PERMISSION_SETTLE_TIMEOUT: float = 5.0
# How long a resume waits for the socket that last held the chat to finish
# closing it: the cancelled turn's end, then the session/close.
SESSION_HANDOVER_TIMEOUT: float = TURN_CANCEL_TIMEOUT + SESSION_CLOSE_TIMEOUT + 5.0

# Sessions a closing socket is still releasing in vibe-acp, by vibe session id.
# A resume of one waits for the event: vibe 2.26 attaches a session that is
# still open a second time instead of refusing, and the close under way would
# then take the new socket's session and queue with it.
_closing_sessions: dict[str, asyncio.Event] = {}


def _is_permission_request(msg: JsonDict) -> bool:
    """Whether a vibe-acp frame asks for an approval (and so awaits an answer)."""
    return msg.get("method") == "session/request_permission"


class _ChatConnection:
    """State for one browser websocket: one vibe-acp session, one prompt at a time."""

    def __init__(
        self,
        ws: WebSocket,
        session_id: str,
        queue: asyncio.Queue[JsonDict],
        servers: list[JsonDict],
        *,
        resumed: bool = False,
        canonical_id: str | None = None,
        cloud: JsonDict | None = None,
        local: JsonDict | None = None,
    ) -> None:
        """Bind the websocket to its registered session queue.

        ``cloud`` is the cloud model in force at connect time and ``local`` the
        selected non-default local model, each ``None`` when not in play — like
        ``servers`` they cannot go stale, since changing either restarts every
        connection.

        ``servers`` is the active-server list captured at connect time; a
        stack change restarts vibe-acp and closes every connection, so it
        cannot go stale within a connection's lifetime. ``resumed`` marks a
        session reattached via ``session/load`` — it already has a transcript,
        so it must not be purged as an abandoned empty session on close.
        ``canonical_id`` is the chain-root id the browser and provenance key
        on; it differs from ``session_id`` (the vibe RPC target) when a resume
        was mapped onto a compaction continuation (see ``ws_chat``).
        """
        self.ws = ws
        self.session_id = session_id
        self.canonical_id = canonical_id or session_id
        self.queue = queue
        self.servers = servers
        # The answer text of the running turn, recorded to the transcript at its end.
        self._answer: list[str] = []
        chosen = cloud or local
        self.model_name: str = str(chosen["model"]) if chosen else settings.OLLAMA_MODEL
        self._cloud_budget: int | None = int(cloud["compact_threshold"]) if cloud else None
        self._local_window: int | None = int(local["num_ctx"]) if local and not cloud else None
        self._resumed = resumed
        # Relays unsolicited frames before the first prompt (see start_idle_pump).
        self._idle_pump: asyncio.Task[None] | None = None
        self._pending_perms: dict[int, asyncio.Future[str | None]] = {}
        # Set when a cancelled turn's open approval was answered ``cancelled``:
        # the interrupt must wait until vibe-acp has taken that answer in.
        self._permission_cancelled = False
        # Set once the user allows a read-only command for the rest of the chat:
        # from then on every read-only command (any of _READ_ONLY_SESSION_PATTERNS,
        # with the same redirect rules) is allowed without asking again.
        self._read_only_granted = False
        # Stack tools the person approved for the rest of this chat, as (stack, tool).
        self._granted_stack_tools: set[tuple[str, str]] = set()
        # "Allow everything in this chat": when and by whom it was turned on, or None.
        self._auto_approve: JsonDict | None = None
        self._prompt_task: asyncio.Task[None] | None = None
        # The session/prompt RPC of the current turn. It outlives a cancelled
        # prompt task: vibe-acp ends the turn only after it handles session/cancel,
        # and a prompt sent before then is refused ("A turn is already running").
        self._prompt_rpc: asyncio.Task[JsonDict] | None = None
        # Tool-call state accumulated across frames, keyed by toolCallId; feeds
        # the permission dialog backfill and the provenance run log.
        self._tool_calls: dict[str, JsonDict] = {}
        # Strips the local model's inline <thought>…</thought> reasoning out of the
        # streamed agent text before it reaches the browser (it isn't a separate
        # ACP thought channel, so without this it renders as normal chat content).
        self._thoughts = ThoughtStripper()
        # In-flight explanation tasks, kept so they aren't GC'd mid-run.
        self._explain_tasks: set[asyncio.Task[None]] = set()
        # Generated chat titles: when one is due (per completed turn) and the
        # background refresh in flight, if any (see _schedule_title).
        self._title_cadence = titles.TitleCadence()
        self._title_tasks: set[asyncio.Task[None]] = set()
        # Set once a user-chosen title is seen: generation never runs again on
        # this connection (a person's name for a chat is final).
        self._title_locked = False
        self._prompted: bool = False
        # Finished tasks (ids) this chat is still to be told about, and the
        # background task that starts that turn once the chat is idle.
        self._deliveries: list[str] = []
        self._delivery_task: asyncio.Task[None] | None = None
        # Held while a turn is being started, so a user prompt and a task's
        # automatic turn never start at once (see _deliver).
        self._turn_lock = asyncio.Lock()
        self._closed = False

    async def run(self) -> None:
        """Receive client messages until the socket closes."""
        while True:
            data = cast("JsonDict", await self.ws.receive_json())
            kind = data.get("type")
            if kind == "prompt":
                text = str(data.get("text") or "")
                if not text:
                    continue
                viewed = data.get("viewedPath")
                viewed_path = viewed if isinstance(viewed, str) and viewed else None
                async with self._turn_lock:
                    # The warm-up pump must not race the turn loop for the queue.
                    await self._stop_idle_pump()
                    # A new prompt while one is streaming cancels the old one.
                    await self._cancel_prompt()
                    self._start_turn(self._run_prompt(text, viewed_path))
            elif kind == "permission":
                req_id = data.get("requestId")
                if isinstance(req_id, int):
                    fut = self._pending_perms.pop(req_id, None)
                    if fut is not None and not fut.done():
                        option_id = data.get("optionId")
                        fut.set_result(option_id if isinstance(option_id, str) else None)
            elif kind == "auto_approve":
                # The browser may only turn it off; on is chosen in a dialog.
                if data.get("enabled") is False:
                    await self._set_auto_approve(False)
            elif kind == "cancel":
                await self._stop_idle_pump()
                await self._cancel_prompt()
                # A cancelled task no longer emits its own `done` (a stale one
                # would clobber a newer turn's state), so an intentional Stop
                # resets the client explicitly.
                await self._send({"type": "done"})
                self._kick_delivery()

    async def close(self) -> None:
        """Abort any in-flight prompt and drop the session queue.

        A fresh session that never received a prompt is purged (transcript +
        provenance) so abandoned tabs/refreshes don't leak session state. A
        resumed session is never purged on close — it already has history the
        user came back to view.
        """
        # Registered before the first await, so a socket resuming this chat (a
        # page reload) finds it and waits instead of loading a session that is
        # still being closed.
        released = asyncio.Event()
        _closing_sessions[self.session_id] = released
        self._closed = True
        try:
            delivery = self._delivery_task
            if delivery is not None and not delivery.done():
                delivery.cancel()
            await self._stop_idle_pump()
            await self._cancel_prompt()
            for task in [*self._explain_tasks, *self._title_tasks]:
                task.cancel()
            # Release vibe-acp's lease on the session. Without session/close it
            # stays "open" in vibe-acp until a restart, and vibe 2.26 attaches an
            # open session a second time on session/load — every frame twice.
            with contextlib.suppress(Exception):
                await asyncio.wait_for(
                    _client.request("session/close", {"sessionId": self.session_id}),
                    timeout=SESSION_CLOSE_TIMEOUT,
                )
            _client.unregister_session(self.session_id)
        finally:
            if _closing_sessions.get(self.session_id) is released:
                del _closing_sessions[self.session_id]
            released.set()
        if not self._prompted and not self._resumed:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(
                    lambda: provenance.purge_session(
                        self.canonical_id, stop_ids=_chain_stop_ids(self.canonical_id)
                    )
                )

    async def _cancel_prompt(self) -> None:
        """Cancel the running prompt task and tell vibe-acp to abort its loop."""
        task = self._prompt_task
        self._prompt_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await self._settle_cancelled_permissions()
            with contextlib.suppress(Exception):
                await _client.notify("session/cancel", {"session_id": self.session_id})
            await self._await_turn_end()
            await self._drain_stale_frames()

    async def _settle_cancelled_permissions(self) -> None:
        """Let vibe-acp take in a ``cancelled`` approval before the turn is interrupted.

        vibe 2.26 journals the answer to an approval and the interrupt of its
        turn independently. Sent back to back, the interrupt can drop the pending
        approval first and the answer is then recorded against nothing: the
        session store is invalid from there on — "A turn is already running" for
        every later prompt, and the chat can no longer be loaded or listed. So
        an approval open at cancel time (answered in ``_handle_permission``) or
        still queued is answered here, and the interrupt goes out only once
        vibe-acp has moved on: the next frame of the turn, or its end. Frames
        read while waiting belong to the cancelled turn and are discarded.
        """
        answered = self._permission_cancelled
        self._permission_cancelled = False
        rpc = self._prompt_rpc
        loop = asyncio.get_running_loop()
        deadline = loop.time() + PERMISSION_SETTLE_TIMEOUT
        while True:
            while not self.queue.empty():
                try:
                    msg = self.queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                answered = await self._cancel_stale_permission(msg)
            if not answered or rpc is None or rpc.done():
                return
            remaining = deadline - loop.time()
            if remaining <= 0:
                log.warning(
                    "vibe-acp did not take a cancelled approval within %ss",
                    PERMISSION_SETTLE_TIMEOUT,
                )
                return
            get_task = asyncio.create_task(self.queue.get())
            await asyncio.wait(
                {get_task, rpc}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED
            )
            if get_task.done():
                answered = await self._cancel_stale_permission(get_task.result())
            else:
                # Cancelling a parked Queue.get leaves the queue untouched.
                get_task.cancel()

    async def _cancel_stale_permission(self, msg: JsonDict) -> bool:
        """Answer *msg* ``cancelled`` if it asks for an approval; say whether it did."""
        if not _is_permission_request(msg):
            return False
        req_id = msg.get("id")
        if isinstance(req_id, int):
            with contextlib.suppress(Exception):
                await _client.respond(req_id, {"outcome": {"outcome": "cancelled"}})
        return True

    async def _await_turn_end(self) -> None:
        """Wait (bounded) for vibe-acp to answer the cancelled turn's session/prompt.

        session/cancel is a notification that vibe-acp handles asynchronously; the
        turn is over only when the original session/prompt returns. Sending the
        next prompt before that gets "A turn is already running", and the chat
        ends up with the UI and vibe-acp disagreeing about whether a turn is live.
        """
        rpc = self._prompt_rpc
        self._prompt_rpc = None
        if rpc is None or rpc.done():
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(asyncio.shield(rpc), timeout=TURN_CANCEL_TIMEOUT)
        if not rpc.done():
            log.warning("vibe-acp did not end a cancelled turn within %ss", TURN_CANCEL_TIMEOUT)
            rpc.cancel()

    async def _drain_stale_frames(self) -> None:
        """Discard queued frames left over from a cancelled turn.

        Without this, chunks (or even a permission request) from the old turn
        would be forwarded into the next prompt's stream. A drained permission
        request must still be answered, or vibe-acp's agent loop would hang
        awaiting the JSON-RPC response.
        """
        while not self.queue.empty():
            try:
                msg = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            await self._cancel_stale_permission(msg)

    async def _send(self, msg: JsonDict) -> None:
        """Send one frame to the browser, ignoring a just-closed socket."""
        with contextlib.suppress(Exception):
            await self.ws.send_json(msg)

    # ── finished tasks ───────────────────────────────────────────────────────

    def _start_turn(self, coro: Coroutine[Any, Any, None]) -> None:
        """Run *coro* as the chat's turn; the caller holds ``_turn_lock``."""
        task = asyncio.create_task(coro)
        self._prompt_task = task
        task.add_done_callback(self._turn_ended)

    def _turn_ended(self, task: asyncio.Task[None]) -> None:
        # A turn superseded by a newer prompt (or stopped) ends cancelled: the
        # newer turn's end, or the Stop handler, hands finished tasks over.
        if not task.cancelled() and not self._closed:
            self._kick_delivery()

    def _turn_running(self) -> bool:
        task = self._prompt_task
        return (task is not None and not task.done()) or bool(self._pending_perms)

    def offer_tasks(self, task_ids: Collection[str]) -> None:
        """Tell this chat about finished tasks as soon as it is idle (each once)."""
        for task_id in task_ids:
            if task_id not in self._deliveries:
                self._deliveries.append(task_id)
        self._kick_delivery()

    def _kick_delivery(self) -> None:
        if not self._deliveries or self._closed or _tasks is None:
            return
        running = self._delivery_task
        if running is not None and not running.done():
            return
        self._delivery_task = asyncio.create_task(self._deliver())

    async def _deliver(self) -> None:
        """Start a turn that hands finished tasks to the assistant, if the chat is idle.

        Never during a turn (a user prompt in flight, an approval open): that
        turn's end calls back here. A user prompt that arrives first takes the
        lock first and runs first. The tasks are marked told before the turn
        starts, so none is handed over twice.
        """
        async with self._turn_lock:
            if self._closed or _tasks is None or not self._deliveries or self._turn_running():
                return
            ids, self._deliveries = self._deliveries, []
            records = _tasks.claim_delivery(self.canonical_id, ids)
            if not records:
                return
            prompt, display = tasks.delivery_prompt(records)
            task_ids = [r.task_id for r in records]
            await self._stop_idle_pump()
            _audit.info("finished task(s) handed to the chat: %s", ", ".join(task_ids))
            # Recorded here, not from vibe's echo: the echo carries only the
            # notice lines, and the model read the results too.
            self._record(
                {"role": "user", "content": prompt, "injected": True, "medmcp_tasks": task_ids}
            )
            notices = [tasks.notice_text(r) for r in records]
            await self._send(
                {
                    "type": "task_notice",
                    "text": "\n".join(notices),
                    "taskIds": task_ids,
                    "live": True,
                }
            )
            self._start_turn(self._run_prompt(prompt, automatic=display))

    async def task_finished(self, record: tasks.TaskRecord) -> None:
        """A task of this chat ended: settle its card, then tell the assistant."""
        text, _value = _task_output(record)
        await self._send(
            {
                "type": "task_update",
                "taskId": record.task_id,
                "toolCallId": record.tool_call_id,
                "status": record.status,
                "statusMessage": record.status_message,
                "output": _clip_output(text) if text else None,
            }
        )
        self.offer_tasks([record.task_id])

    def _task_brief(self, output: str, raw_output: object) -> JsonDict | None:
        """What a tool card needs about the task a call's output is the handle of."""
        task_id = tasks.handle_task_id(raw_output) or tasks.handle_task_id(output)
        if task_id is None:
            return None
        record = _tasks.get(task_id) if _tasks is not None else None
        if record is None:
            return {"taskId": task_id, "status": "unknown", "statusMessage": ""}
        brief: JsonDict = {
            "taskId": task_id,
            "status": record.status,
            "statusMessage": record.status_message,
            "started": tasks.started_text(record),
        }
        if record.finished:
            text, _value = _task_output(record)
            brief["output"] = _clip_output(text) if text else None
        return brief

    def _bind_task_call(self, tc_id: str, info: JsonDict, task_id: str) -> None:
        """Link a call that got a task handle to its task; its run-log event waits for it.

        The event is written when the task ends, with the final result (see
        provenance.record_task_finished) — or now, if the task has already ended.
        """
        record = _tasks.get(task_id) if _tasks is not None else None
        if _tasks is None or record is None or record.session != self.canonical_id:
            return
        event: JsonDict | None = None
        if settings.load_provenance_enabled() and not info.get("_logged"):
            with contextlib.suppress(Exception):
                event = provenance.build_tool_event(tc_id, info, self._server_names)
        info["_logged"] = True  # the handle is never recorded as the call's result
        _tasks.bind_call(task_id, tc_id, event)
        late = _tasks.take_call_event(task_id) if record.finished else None
        if late is not None:
            _text, value = _task_output(record)
            with contextlib.suppress(Exception):
                provenance.append_run_event(
                    self.canonical_id,
                    provenance.task_call_event(
                        late,
                        task_id=task_id,
                        status=record.status,
                        duration_sec=record.elapsed_sec(time.time()),
                        output=value,
                    ),
                )

    async def replay_history(self) -> None:
        """Relay the transcript frames vibe re-emitted during ``session/load``.

        Those ``session/update`` notifications are written before the load
        response resolves, so by the time we get here they are already sitting
        in the session queue. Draining it non-blockingly yields exactly the
        historical conversation, which we forward through the normal translator
        in ``replay`` mode (no provenance re-writes, no permission prompts —
        replayed tool calls are already settled).
        """
        while True:
            try:
                msg = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            await self._forward_frame(msg, replay=True)

    def start_idle_pump(self) -> None:
        """Relay unsolicited frames until the first prompt arrives.

        vibe ≥2.21 pushes messages outside any turn — MCP discovery-failure and
        OAuth notices on session warm-up, plus (on resume) frames landing after
        ``replay_history``'s non-blocking drain. Without a pump they would sit
        in the queue until the first prompt, where ``_drain_stale_frames``
        discards them. The pump stops at the first prompt (or Stop) and never
        restarts: between turns the queue must stay drainable, because frames
        trickling in after a cancel belong to the dead turn and must not be
        relayed as fresh output.
        """
        self._idle_pump = asyncio.create_task(self._pump_frames())

    async def _pump_frames(self) -> None:
        while True:
            await self._forward_frame(await self.queue.get())

    async def _stop_idle_pump(self) -> None:
        task = self._idle_pump
        self._idle_pump = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run_prompt(
        self, text: str, viewed_path: str | None = None, *, automatic: str | None = None
    ) -> None:
        """Send one ``session/prompt`` and stream its frames to the browser.

        ``viewed_path`` is the workspace-relative file currently open in the
        viewer; it is resolved to its absolute on-disk path and sent as a
        context-note content block (see :func:`_workspace_note`) so the agent can
        resolve references like "this image" *and* pass the path the stack tools
        expect. The block's ``automatic`` meta keeps it out of vibe's auto-title
        derivation, and the prompt's ``user_display_content`` meta records the
        note-free text vibe echoes back on transcript replay.

        ``automatic`` makes this a turn the core started, not the person (a
        finished task, see :meth:`_deliver`): *text* goes as one block flagged
        ``automatic`` — kept out of titles, like the workspace note — carrying no
        notes, and ``automatic`` is what the chat shows of it.

        Race loop: wait for either the next inbound session frame or the
        prompt response, then drain whatever is left in the queue once the
        response lands.
        """
        if not self._prompted:
            self._prompted = True
            if settings.load_provenance_enabled():
                with contextlib.suppress(Exception):
                    await asyncio.to_thread(
                        lambda: provenance.write_manifest(
                            self.canonical_id,
                            servers=self.servers,
                            model_name=self.model_name,
                            image_identity=settings.image_identity,
                        )
                    )
        # Frames can still trickle in between a cancel and this prompt
        # (vibe-acp processes session/cancel asynchronously); drop them now so
        # the old turn can't bleed into this one.
        await self._drain_stale_frames()
        # Everything the browser receives from here on belongs to this turn: a
        # superseded answer's last pieces, still on their way, are dropped there.
        await self._send({"type": "turn_start"})
        params: JsonDict = {
            "session_id": self.session_id,
            "prompt": [{"type": "text", "text": text}],
        }
        # Notes ride as their own content blocks flagged `automatic`: vibe orders
        # them after the user's text and keeps them out of auto-title derivation.
        # lstrip() because vibe joins blocks with a blank line — the persisted text
        # stays byte-identical to the old appended format, so strip_workspace_note
        # keeps working on every transcript vintage. Every note starts with
        # "[workspace context:", so that one pattern removes them all.
        if automatic is not None:
            params["prompt"] = [{"type": "text", "text": text, "_meta": {"automatic": True}}]
        notes: list[str] = []
        if viewed_path is not None and automatic is None:
            notes.append(_workspace_note(viewed_path).lstrip())
        # What an active stack's index already says about a folder the prompt
        # names, or that none exists yet. Only for stacks that declare such an
        # index; reading it is a few stat calls and one small JSON file, off the
        # event loop like every other disk access.
        with contextlib.suppress(Exception):
            viewed_abs = _resolve_input_path(viewed_path) if viewed_path is not None else None
            # None on a turn the person did not write (no index: nothing is added).
            indexes = dataset_indexes(self.servers) if automatic is None else []
            dataset_notes = await asyncio.to_thread(
                build_dataset_notes, text, viewed_abs, WORKSPACE_ROOT, indexes
            )
            if dataset_notes:
                notes.append(dataset_notes)
        if notes:
            cast("list[JsonDict]", params["prompt"]).extend(
                {"type": "text", "text": note, "_meta": {"automatic": True}} for note in notes
            )
            # user_display_content is persisted with the turn and echoed back in
            # replayed user_message_chunk frames, so resumed transcripts show the
            # user's text without the notes (no stripping needed on that path).
            params["_meta"] = {
                "user_display_content": {
                    "version": "1",
                    "host": "medmcp",
                    "content": [{"type": "text", "text": text}],
                }
            }
        if automatic is not None:
            params["_meta"] = {
                "user_display_content": {
                    "version": "1",
                    "host": "medmcp",
                    "content": [{"type": "text", "text": automatic}],
                }
            }
        prompt_fut = asyncio.create_task(_client.request("session/prompt", params))
        self._prompt_rpc = prompt_fut
        self._thoughts.reset()  # start each turn with a clean reasoning-strip state
        self._answer = []
        turn_ok = False
        get_task: asyncio.Task[JsonDict] | None = None
        try:
            while True:
                get_task = asyncio.create_task(self.queue.get())
                done, _pending = await asyncio.wait(
                    {get_task, prompt_fut}, return_when=asyncio.FIRST_COMPLETED
                )
                if get_task in done:
                    await self._forward_frame(get_task.result())
                    continue
                get_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await get_task
                while not self.queue.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        await self._forward_frame(self.queue.get_nowait())
                resp = prompt_fut.result()
                if "error" in resp:
                    err = cast("JsonDict", resp["error"])
                    await self._send({"type": "error", "message": str(err.get("message", err))})
                else:
                    turn_ok = True
                    notice = _turn_limit_notice(resp)
                    if notice is not None:
                        await self._send({"type": "notice", "text": notice})
                break
            tail = self._thoughts.flush()  # emit any real text held back at a tag boundary
            if tail:
                self._answer.append(tail)
                await self._send({"type": "chunk", "text": tail})
            self._flush_answer()
            await self._send({"type": "done"})
            if turn_ok:
                self._schedule_title()
        except asyncio.CancelledError:
            # Deliberately no `done` frame: when a new prompt superseded this
            # one, a stale done would reset the client's busy/permission state
            # for the wrong turn. An intentional Stop gets its done from the
            # `cancel` branch in run(). The RPC itself is left running:
            # _cancel_prompt awaits it so the next prompt only goes out once
            # vibe-acp has really ended this turn. The partial answer is kept:
            # vibe keeps it too.
            self._flush_answer()
            raise
        except Exception as exc:  # surface engine errors instead of a silent hang
            self._flush_answer()
            if not prompt_fut.done():
                prompt_fut.cancel()
            with contextlib.suppress(Exception):
                await _client.notify("session/cancel", {"session_id": self.session_id})
            await self._send({"type": "error", "message": str(exc)})
            await self._send({"type": "done"})
        finally:
            # A cancelled turn leaves the queue reader parked on an empty queue;
            # unreferenced, it is collected mid-wait and asyncio logs "Task was
            # destroyed but it is pending" at every chat close or new prompt.
            if get_task is not None and not get_task.done():
                get_task.cancel()

    def _schedule_title(self) -> None:
        """Start a background title refresh when one is due; never blocks the turn.

        Called after each turn that ended normally. The cadence decides (first
        completed turn, then bounded periodic refreshes); everything that reads
        or writes state happens inside the task, off the frame path.
        """
        if not titles.enabled() or self._title_locked:
            return
        ticket = self._title_cadence.begin_if_due()
        if ticket is None:
            return
        task = asyncio.create_task(self._refresh_title(ticket))
        self._title_tasks.add(task)
        task.add_done_callback(self._title_tasks.discard)

    async def send_title(self, title: str) -> None:
        """Push a generated title to the browser.

        Deliberately not written through to vibe: its ``set_title`` stamps every
        title as manual, and a generated name recorded there would pass for a
        typed one at the next refresh and at distillation.
        """
        await self._send({"type": "title", "title": title})

    async def _refresh_title(self, ticket: titles.TitleTicket) -> None:
        """Generate a title from the transcript and push it if it changed.

        A name the user typed always wins — the refresh backs off for good once
        one exists. Two records are consulted: the UI session registry, and
        vibe's own session metadata, which every rename is written through to
        and which lives on a persisted volume in a container; if the registry
        was reset (container recreate) the name is re-seeded from vibe rather
        than overwritten (``sessions.manual_chat_title``). A refresh that
        yields nothing (model outage, transcript not flushed yet) hands its
        slot back so the next turn retries.
        """
        cid = self.canonical_id
        try:
            entry = await asyncio.to_thread(sessions.get_entry, cid)
            if sessions.has_manual_title(entry):
                self._title_locked = True
                return
            manual = await asyncio.to_thread(
                sessions.manual_chat_title, cid, vibe_id=self.session_id
            )
            if manual is not None:
                self._title_locked = True
                await asyncio.to_thread(sessions.set_title, cid, manual)
                await self._send({"type": "title", "title": manual})
                return
            previous = entry.get("title")
            messages = await asyncio.to_thread(
                lambda: titles.load_session_messages(cid, stop_ids=_chain_stop_ids(cid))
            )
            title = await titles.generate_title(
                messages, previous_title=previous if isinstance(previous, str) else None
            )
            if title is None:
                self._title_cadence.restore(ticket)
                return
            changed = await asyncio.to_thread(sessions.set_auto_title, cid, title)
            if not changed:
                return
            await self.send_title(title)
        except asyncio.CancelledError:
            raise
        except Exception:
            self._title_cadence.restore(ticket)
            _audit.warning("chat title refresh failed", exc_info=True)

    @property
    def _server_names(self) -> list[str]:
        return [str(s["name"]) for s in self.servers]

    def _record(self, record: JsonDict) -> None:
        """Append one message to the chat's own transcript (never raises)."""
        provenance.append_transcript(self.canonical_id, record)

    def _record_tool_call(self, tc_id: str, info: JsonDict, status: str) -> None:
        """Record a settled tool call as an assistant call plus its result.

        The answer text streamed so far goes first, so the transcript keeps the
        order the person saw: text, call, text, call, closing text.
        """
        self._flush_answer()
        output_text = info.get("outputText")
        raw_output = info.get("rawOutput")
        if isinstance(output_text, str) and output_text:
            output = output_text
        elif raw_output is not None:
            output = raw_output if isinstance(raw_output, str) else json.dumps(raw_output)
        else:
            output = ""
        name = info.get("toolName") or info.get("title") or tc_id
        call, result = provenance.transcript_tool_records(
            tc_id, str(name), info.get("rawInput"), output, status=status
        )
        self._record(call)
        self._record(result)

    def _flush_answer(self) -> None:
        """Record the turn's answer text, if any, and start the next turn clean."""
        text = "".join(self._answer).strip()
        self._answer = []
        if text:
            self._record({"role": "assistant", "content": text})

    async def _forward_frame(self, msg: JsonDict, *, replay: bool = False) -> None:
        """Translate one inbound vibe-acp frame into a browser message.

        ``replay`` is set while relaying the transcript vibe re-emits during
        ``session/load`` — those tool calls already ran, so their provenance was
        recorded the first time and must not be written again.
        """
        method = msg.get("method")
        if method == "session/update":
            params = cast("JsonDict", msg.get("params") or {})
            update = cast("JsonDict", params.get("update") or {})
            update_type = update.get("sessionUpdate")
            if update_type == "agent_message_chunk":
                content = cast("JsonDict", update.get("content") or {})
                if content.get("type") == "text":
                    visible = self._thoughts.feed(str(content.get("text") or ""))
                    if visible:
                        if not replay:
                            self._answer.append(visible)
                        await self._send({"type": "chunk", "text": visible})
            elif update_type == "user_message_chunk":
                # Replayed user turns (session/load) — and, since vibe 2.23, an
                # echo of the *live* prompt carrying its messageId; the browser
                # merges that echo into the locally-rendered bubble.
                text = _replayed_user_text(update)
                if text and tasks.parse_notice(text) is not None:
                    # A turn the core started because tasks finished: a notice,
                    # never a user bubble. Live, _deliver already showed and
                    # recorded it; replayed, it is shown again.
                    if replay:
                        lines = [ln for ln in text.splitlines() if tasks.parse_notice(ln)]
                        await self._send(
                            {
                                "type": "task_notice",
                                "text": "\n".join(tasks.notice_text(ln) for ln in lines),
                                "taskIds": [p[0] for ln in lines if (p := tasks.parse_notice(ln))],
                                "live": False,
                            }
                        )
                elif text:
                    frame: JsonDict = {"type": "user", "text": text}
                    # The message id anchors per-turn actions (rewind targets).
                    mid = update.get("messageId")
                    if isinstance(mid, str) and mid:
                        frame["messageId"] = mid
                    await self._send(frame)
                    if not replay:
                        record: JsonDict = {"role": "user", "content": text}
                        if isinstance(mid, str) and mid:
                            record["message_id"] = mid
                        self._record(record)
            elif update_type == "tool_call":
                tc_id = str(update.get("toolCallId") or "")
                status = str(update.get("status") or "pending")
                info = self._tool_calls.setdefault(tc_id, {"_started": time.monotonic()})
                route = _tool_name(update)
                tool_name = harness.canonical_tool_name(
                    route, [*self._server_names, tasks.TASK_SERVER]
                )
                title = _display_title(update.get("title"), route, tool_name)
                info["title"] = title
                info["status"] = status
                if tool_name:
                    info["toolName"] = tool_name
                if update.get("rawInput") is not None:
                    info["rawInput"] = update.get("rawInput")
                # A settled call replayed on resume arrives as this one frame,
                # output included (vibe's `_effect_start`); no update follows.
                output, raw_output = _tool_output(update)
                if raw_output is not None:
                    info["rawOutput"] = raw_output
                if output:
                    info["outputText"] = output
                call_frame: JsonDict = {
                    "type": "tool_call",
                    "toolCallId": tc_id,
                    "title": title,
                    "status": status,
                    "kind": update.get("kind"),
                    "toolName": tool_name,
                    "rawInput": update.get("rawInput"),
                    "output": _clip_output(output) if output else None,
                    "pathGuardRetry": _is_pathguard_denial(output),
                }
                # A replayed call that became a task: the card shows the task.
                brief = (
                    self._task_brief(output, raw_output)
                    if output and not tasks.is_task_tool(tool_name)
                    else None
                )
                if brief is not None:
                    call_frame["task"] = brief
                await self._send(call_frame)
            elif update_type == "tool_call_update":
                tc_id = str(update.get("toolCallId") or "")
                output, raw_output = _tool_output(update)
                status = update.get("status")
                # A tool call is announced before the model has finished streaming
                # its arguments, so the opening `tool_call` frame can carry an empty
                # or partial rawInput; vibe re-sends the completed arguments on the
                # first update whose detail changed. Overwrite (not set-if-absent)
                # or the placeholder sticks — which leaves the approval box with no
                # arguments to show and the provenance event with no `arguments`.
                raw_input = update.get("rawInput")
                info = self._tool_calls.get(tc_id)
                if info is not None:
                    if isinstance(status, str):
                        info["status"] = status
                    if raw_input is not None:
                        info["rawInput"] = raw_input
                    if raw_output is not None:
                        info["rawOutput"] = raw_output
                    if output:
                        info["outputText"] = output
                # A call the path guard turned back never ran, and the model
                # corrects and retries on its own, so rendering it as a failure
                # would be both untrue and alarming. Flagged here rather than left
                # to the browser to pattern-match vibe's denial wording.
                update_frame: JsonDict = {
                    "type": "tool_call_update",
                    "toolCallId": tc_id,
                    "status": status,
                    "output": _clip_output(output) if output else None,
                    "rawInput": raw_input,
                    "pathGuardRetry": _is_pathguard_denial(output),
                }
                # The call became a task: its card says so until the task ends,
                # and its run-log event waits for the task's real result.
                called = str((info or {}).get("toolName") or "")
                brief = (
                    self._task_brief(output, raw_output)
                    if status == "completed" and not tasks.is_task_tool(called)
                    else None
                )
                if brief is not None:
                    update_frame["task"] = brief
                    if info is not None and not replay:
                        self._bind_task_call(tc_id, info, str(brief["taskId"]))
                await self._send(update_frame)
                if status in ("completed", "failed") and info is not None:
                    if not replay:
                        self._record_tool_call(tc_id, info, status)
                    if not replay and settings.load_provenance_enabled():
                        event_info = info
                        names = [str(s["name"]) for s in self.servers]
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                lambda: provenance.record_tool_event(
                                    self.canonical_id, tc_id, event_info, names
                                )
                            )
                        # Code the assistant wrote and ran is kept as a file of its own.
                        with contextlib.suppress(Exception):
                            await asyncio.to_thread(
                                lambda: scriptcapture.capture(
                                    self.canonical_id, tc_id, event_info, names, WORKSPACE_ROOT
                                )
                            )
                    # A settled call's state (incl. its full rawOutput) is no
                    # longer needed — permission requests always precede
                    # completion — so drop it rather than letting it grow with
                    # the session.
                    self._tool_calls.pop(tc_id, None)
            elif update_type == "usage_update":
                used = update.get("used")
                if isinstance(used, int):
                    await self._send(
                        {
                            "type": "usage",
                            "used": used,
                            "size": _usage_window(update, self._cloud_budget, self._local_window),
                        }
                    )
        elif method == "session/request_permission":
            await self._handle_permission(msg)
        elif method == "_session/retrying":
            # vibe ≥2.24 announces a backend retry (rate limit, connection,
            # timeout) instead of going quiet; without this the chat looks
            # frozen for exactly as long as the retry backoff runs.
            await self._send(_retrying_frame(msg))

    async def _handle_permission(self, msg: JsonDict) -> None:
        """Forward a permission request to the browser and relay the decision.

        The request is backfilled with the cached ``tool_call`` metadata
        (``request_permission`` only ships the toolCallId) and, when the user
        enabled explanations, enriched with a plain-language explanation and
        risk tags from the local model. Every decision (or timeout) is written
        to the ``medmcp.audit`` log and mirrored to the provenance record. A
        closed socket or timeout resolves to ``cancelled`` — never approval.
        """
        req_id_raw = msg.get("id")
        if not isinstance(req_id_raw, int):
            return
        params = cast("JsonDict", msg.get("params") or {})
        tool_call: JsonDict = dict(cast("JsonDict", params.get("toolCall") or {}))
        tc_id = str(tool_call.get("toolCallId") or "")
        cached = self._tool_calls.get(tc_id, {})
        for key in ("title", "rawInput", "humanReadable", "risks", "toolName"):
            if tool_call.get(key) is None and cached.get(key) is not None:
                tool_call[key] = cached[key]
        title = tool_call.get("title") or tc_id or "<unknown>"
        command = pathcheck.coerce_arguments(tool_call.get("rawInput")).get("command")
        options = _visible_permission_options(
            cast("list[JsonDict]", params.get("options") or []),
            command if isinstance(command, str) else None,
        )

        if not options:
            _audit.warning("permission request had no options; cancelling: %s", title)
            await _client.respond(req_id_raw, {"outcome": {"outcome": "cancelled"}})
            return

        # THE ONE WRITTEN EXCEPTION TO "no auto-approval" (owner's decision): a
        # ``get_task`` call on the core's own ``medmcp-tasks`` server is allowed
        # without a dialog, and only when the task it reads was started in THIS
        # chat — the person approved that call here, and get_task only reads its
        # status and result back. Every such answer is audit-logged. Anything
        # else asks as usual: get_task for another chat's task or an unknown id,
        # cancel_task, any other tool. Do not widen this.
        task_tool = tasks.task_tool(str(tool_call.get("toolName") or title))
        if task_tool == tasks.GET_TASK and _tasks is not None:
            task_id = str(
                pathcheck.coerce_arguments(tool_call.get("rawInput")).get("task_id") or ""
            )
            offered_ids = {o.get("optionId") for o in options}
            if _tasks.belongs_to(task_id, self.canonical_id) and "allow_once" in offered_ids:
                _audit.info("task status read without dialog: %s", task_id)
                await self._resolve_permission(req_id_raw, title, cached, "allow_once")
                return

        # One "allow looking at files" covers every read-only command in this chat.
        # vibe offers its session option only for some of them (a file argument
        # gets path-scoped options, which are never shown), so the core reads the
        # command itself; the session option, when offered, is chosen so vibe
        # stops asking for that pattern too.
        # Only the shell: another tool's ``command`` argument is not a shell command.
        called_stack, _called_tool = provenance.split_tool_name(
            str(tool_call.get("toolName") or title), self._server_names
        )
        if (
            self._read_only_granted
            and called_stack == "builtin"
            and isinstance(command, str)
            and _is_read_only_command(command, WORKSPACE_ROOT)
            and not riskcheck.runs_assistant_code("bash", {"command": command})
        ):
            ids = {o.get("optionId") for o in options}
            choice = _SESSION_APPROVE_OPTION if _SESSION_APPROVE_OPTION in ids else "allow_once"
            if choice in ids:
                await self._resolve_permission(req_id_raw, title, cached, choice)
                return

        # Reuse a previously generated explanation (vibe-acp can re-request
        # permission for the same tool call); otherwise generate one
        # concurrently after showing the dialog — the approval box must never
        # wait on the Ollama round-trip, which can take seconds while the
        # model is still busy with the agent's own generation.
        explanation = cast("str | None", tool_call.get("humanReadable"))
        explaining = explanation is None and settings.load_explain_enabled()

        # Existence check on the call's path arguments. Deterministic and local, so
        # unlike the explanation above it ships *with* the dialog rather than being
        # pushed in later, and it cannot itself be wrong about what is on disk.
        # Advisory only — it annotates the decision, it never makes one.
        #
        # Off the event loop for the same reason /api/tree is: these are stat calls,
        # and on a network-mounted workspace a single slow one would stall every
        # chat socket, not just this turn. Best-effort — a failure here must leave
        # the approval box exactly as it would have been without the check.
        try:
            containerized = pathguard.is_containerized_tool(str(tool_call.get("title") or ""))
            path_findings = await asyncio.to_thread(
                partial(
                    pathcheck.check_tool_call_paths,
                    tool_call.get("rawInput"),
                    WORKSPACE_ROOT,
                    containerized=containerized,
                )
            )
        except Exception:
            log.warning("path check failed for %s", title, exc_info=True)
            path_findings = []
        if any(f["severity"] == "error" for f in path_findings):
            _audit.info(
                "permission request has unresolvable paths: %s — %s",
                title,
                ", ".join(f"{f['param']}={f['value']!r} ({f['status']})" for f in path_findings),
            )

        stack, tool = provenance.split_tool_name(
            str(tool_call.get("toolName") or title), self._server_names
        )
        # An external server's tool is not an installed stack's: it declares no
        # effect, and is never offered the chat-long option below (each call sends
        # data off the premises, and its arguments carry no paths that would bring
        # the dialog back).
        external = any(s.get("name") == stack and s.get("url") for s in self.servers)
        # The core's task tools are not a stack's: no declared effect, and no
        # chat-long option (cancel_task asks every time).
        stack_tool = stack != "builtin" and not external and stack != tasks.TASK_SERVER
        # Rule-based labels from the call itself: shown whatever the model says,
        # and the model's own labels can only add to them (see medmcp.riskcheck).
        # A stack tool is labelled by the effect its stack declares, first.
        rule_keys = riskcheck.signals(
            str(tool_call.get("toolName") or title),
            pathcheck.coerce_arguments(tool_call.get("rawInput")),
            path_findings,
            stack_tool=stack_tool,
            effect=tool_effect(stack, tool) if stack_tool else None,
        )
        # A stack installed with network access can send what it reads.
        if stack_tool and any(
            s.get("name") == stack and _server_has_network(s) for s in self.servers
        ):
            rule_keys = _merge_keys(rule_keys, ["network"])
        # Code the assistant wrote itself is never run on a standing approval: with
        # MEDMCP_ASSISTANT_CODE=deny it is refused here, otherwise it is put to the
        # user on its own, labelled as such.
        if "assistant_code" in rule_keys and _assistant_code_denied():
            _audit.warning(
                "assistant-written code refused (%s=deny): %s", ASSISTANT_CODE_ENV_VAR, title
            )
            offered = {o.get("optionId") for o in options}
            await self._resolve_permission(
                req_id_raw, title, cached, "reject_once" if "reject_once" in offered else None
            )
            return
        # A call that starts a background job says so, whatever the model says.
        if _jobs is not None and _jobs.declares(stack, tool):
            rule_keys = _merge_keys(rule_keys, ["background_job"])

        offered_ids = {o.get("optionId") for o in options}
        gate_on = _chat_auto_approve_enabled()
        if not gate_on and self._auto_approve is not None:
            # Switched off in Settings since this chat turned it on.
            await self._set_auto_approve(False)
        auto_ok = (
            gate_on
            and "allow_once" in offered_ids
            and _auto_approve_covers(
                str(tool_call.get("toolName") or title),
                pathcheck.coerce_arguments(tool_call.get("rawInput")),
                rule_keys,
                path_findings,
                stack_tool=stack_tool,
                external=external,
                task_tool=task_tool,
            )
        )
        # "Allow everything in this chat" is on and covers this call: no dialog.
        if auto_ok and self._auto_approve is not None:
            _audit.info(
                "auto-approved (allow everything in this chat, on since %s by %s): %s %s",
                self._auto_approve["since"],
                self._auto_approve["by"],
                title,
                _clip_arguments(tool_call.get("rawInput")),
            )
            await self._resolve_permission(req_id_raw, title, cached, "allow_once", auto=True)
            return

        # A stack tool can be approved once for the rest of the chat. Calls it then
        # covers are answered here; anything that needs a look (a destructive tool
        # always does) is still shown, and is shown without the chat-long option.
        if stack_tool and _stack_tool_approval_enabled():
            needs_look = _call_needs_a_look(rule_keys, path_findings)
            offered = {o.get("optionId") for o in options}
            if (stack, tool) in self._granted_stack_tools and not needs_look:
                if "allow_once" in offered:
                    _audit.info(
                        "permission covered by this chat's approval of %s/%s: %s",
                        stack,
                        tool,
                        title,
                    )
                    await self._resolve_permission(req_id_raw, title, cached, "allow_once")
                    return
            elif not needs_look and "allow_once" in offered:
                options = [
                    *options,
                    {
                        "optionId": _STACK_TOOL_CHAT_OPTION,
                        "name": f"Allow {tool} in this chat",
                        "kind": "allow_always",
                    },
                ]

        if auto_ok:
            options = [
                *options,
                {
                    "optionId": _CHAT_AUTO_APPROVE_OPTION,
                    "name": "Allow everything in this chat",
                    "kind": "allow_always",
                },
            ]

        _audit.info("permission requested: %s", title)
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[str | None] = loop.create_future()
        self._pending_perms[req_id_raw] = fut
        await self._send(
            {
                "type": "permission_request",
                "requestId": req_id_raw,
                "toolCall": tool_call,
                "options": options,
                "explanation": explanation,
                "explaining": explaining,
                # Only the labels the fixed rules give: one that rests on the model's
                # reading of the call alone is not shown.
                "risks": explain.resolve_risks(rule_keys),
                "paths": path_findings,
            }
        )
        if explaining:
            task = asyncio.create_task(
                self._explain_permission(req_id_raw, tool_call, cached, rule_keys)
            )
            self._explain_tasks.add(task)
            task.add_done_callback(self._explain_tasks.discard)
        try:
            option_id = await asyncio.wait_for(fut, timeout=300)
        except TimeoutError:
            option_id = None
        except asyncio.CancelledError:
            # Stop / disconnect / a new prompt cancelled the prompt task while
            # the approval box was open. vibe-acp is still blocked awaiting
            # this JSON-RPC response; answer "cancelled" before propagating or
            # its agent loop hangs and rejects every later prompt. The shield
            # keeps a second cancel from abandoning the write mid-flight.
            # The interrupt that follows waits for vibe-acp to take this answer
            # in (_settle_cancelled_permissions).
            self._permission_cancelled = True
            with contextlib.suppress(Exception):
                await asyncio.shield(self._resolve_permission(req_id_raw, title, cached, None))
            raise
        finally:
            self._pending_perms.pop(req_id_raw, None)

        # Only an option that was actually shown can be chosen: a client sending
        # "allow_always_permanent" (or a session approval withheld above) is
        # treated as no decision, never relayed to vibe.
        if option_id is not None and option_id not in {o.get("optionId") for o in options}:
            _audit.warning(
                "permission decision %r was not offered; cancelling: %s", option_id, title
            )
            option_id = None
        if option_id == _SESSION_APPROVE_OPTION:
            self._read_only_granted = True
        if option_id == _STACK_TOOL_CHAT_OPTION:
            # vibe never sees MedMCP's own option: it is answered for this call only.
            self._granted_stack_tools.add((stack, tool))
            _audit.info("stack tool approved for the rest of this chat: %s/%s", stack, tool)
            option_id = "allow_once"
        if option_id == _CHAT_AUTO_APPROVE_OPTION:
            # MedMCP's own option: vibe gets allow_once for this call only. The
            # setting is read again: it may have been switched off meanwhile.
            if _chat_auto_approve_enabled():
                await self._set_auto_approve(True)
            option_id = "allow_once"
        await self._resolve_permission(req_id_raw, title, cached, option_id)

    async def _set_auto_approve(self, enabled: bool) -> None:
        """Turn "Allow everything in this chat" on or off; audit it and tell the browser."""
        client = getattr(self.ws, "client", None)
        by = f"browser {client.host}" if client is not None else "browser"
        if enabled:
            self._auto_approve = {"since": provenance._utc_now_iso(), "by": by}  # pyright: ignore[reportPrivateUsage]
            event = f"auto_approve_on (by {by})"
        else:
            if self._auto_approve is None:
                return
            self._auto_approve = None
            event = f"auto_approve_off (by {by})"
        _audit.info("allow everything in this chat: %s (chat %s)", event, self.canonical_id)

        def _mirror() -> None:
            if settings.load_provenance_enabled():
                provenance.log_permission(
                    self.canonical_id, title="allow everything in this chat", decision=event
                )

        with contextlib.suppress(Exception):
            await asyncio.to_thread(_mirror)
        await self._send(
            {
                "type": "auto_approve",
                "enabled": enabled,
                "since": (self._auto_approve or {}).get("since"),
            }
        )

    def _grant_stack_call(self, tool_call: JsonDict) -> None:
        """Let the broker run the stack call just approved, once, as approved."""
        name = str(tool_call.get("toolName") or tool_call.get("title") or "")
        stack, tool = provenance.split_tool_name(name, self._server_names)
        # get_task runs nothing and the broker never asks for its approval.
        if stack == "builtin" or (stack == tasks.TASK_SERVER and tool == tasks.GET_TASK):
            return
        _approvals.grant(
            stack,
            tool,
            pathcheck.coerce_arguments(tool_call.get("rawInput")),
            session=self.canonical_id,
        )

    async def _explain_permission(
        self, req_id: int, tool_call: JsonDict, cached: JsonDict, rule_keys: list[str]
    ) -> None:
        """Generate the LLM explanation for an already-shown permission dialog.

        Runs concurrently with the open approval box; the result is pushed as
        a ``permission_update`` frame while the request is still pending. On
        failure the frame carries a null explanation so the client clears its
        pending hint. The result is also persisted into the accumulated
        tool-call state so the provenance run log carries the explanation and
        risks alongside the decision (best effort — a fast decision can land
        before the explanation does).
        """
        explanation: str | None = None
        risk_keys: list[str] = []
        with contextlib.suppress(Exception):
            result = await explain.generate_explanation(tool_call)
            if result is not None:
                explanation, risk_keys = result
        if explanation is not None and cached:
            cached["humanReadable"] = explanation
            cached["risks"] = risk_keys
        if req_id in self._pending_perms:
            await self._send(
                {
                    "type": "permission_update",
                    "requestId": req_id,
                    "explanation": explanation,
                    "risks": explain.resolve_risks(rule_keys),
                }
            )

    async def _resolve_permission(
        self,
        req_id: int,
        title: object,
        cached: JsonDict,
        option_id: str | None,
        *,
        auto: bool = False,
    ) -> None:
        """Audit, mirror to provenance, and answer one permission request.

        *auto*: answered by "Allow everything in this chat", recorded as such.
        """
        if option_id is None:
            _audit.warning("permission cancelled/timed out: %s", title)
            decision = "cancelled"
            outcome: JsonDict = {"outcome": "cancelled"}
        else:
            _audit.info("permission decision: %s -> %s", title, option_id)
            decision = option_id
            if auto and self._auto_approve is not None:
                decision = (
                    f"{option_id} (auto-approved: allow everything in this chat, on since "
                    f"{self._auto_approve['since']} by {self._auto_approve['by']})"
                )
            outcome = {"outcome": "selected", "optionId": option_id}
            if option_id.startswith("allow"):
                self._grant_stack_call(cached)
        if cached:
            cached["decision"] = decision

        def _mirror() -> None:
            if settings.load_provenance_enabled():
                provenance.log_permission(self.canonical_id, title=str(title), decision=decision)

        with contextlib.suppress(Exception):
            await asyncio.to_thread(_mirror)
        await _client.respond(req_id, {"outcome": outcome})


# ── Sessions API ───────────────────────────────────────────


def _merge_keys(rules: list[str], model: list[str]) -> list[str]:
    """Rule-based risk keys first, then any the model adds; the model removes none."""
    return [*rules, *(k for k in model if k not in rules)]


def _retrying_frame(msg: JsonDict) -> JsonDict:
    """Browser frame for vibe's ``_session/retrying`` notification.

    vibe ≥2.24 sends ``{sessionId, category, detail}`` while it backs off and
    retries the model backend; ``category`` is one of rate_limited,
    server_error, timed_out, connection, unknown.
    """
    params = msg.get("params")
    params = cast("JsonDict", params) if isinstance(params, dict) else {}
    return {
        "type": "retrying",
        "category": str(params.get("category") or "unknown"),
        "detail": str(params.get("detail") or ""),
    }


def _turn_limit_notice(resp: JsonDict) -> str | None:
    """A user-facing note when a turn ended on vibe's step limit, else ``None``.

    Since vibe 2.24 hitting the per-turn limit is a normal ``session/prompt``
    response with ``stopReason: max_turn_requests`` rather than an error, so a
    turn that simply stopped mid-task would otherwise look finished.
    """
    result = resp.get("result")
    result = cast("JsonDict", result) if isinstance(result, dict) else {}
    if result.get("stopReason") == "max_turn_requests":
        return (
            "The agent stopped at the per-turn step limit before finishing. "
            "Send a follow-up (for example “continue”) to pick up where it left off."
        )
    return None


def _chain_stop_ids(session_id: str) -> set[str]:
    """Registry ids that end a chain walk from *session_id* (reads a file).

    A fork carries the same ``parent_session_id`` backlink as a compaction
    continuation; its registry entry (created at fork time) marks it as its
    own chat, so the resume tip-mapping, purge, and distillation must not
    walk into it. The walked session's own entry (e.g. a renamed root) never
    stops its own chain. File I/O — call via ``asyncio.to_thread``.
    """
    return set(sessions.load_registry()) - {session_id}


def _chain_root(sid: str, parents: dict[str, str], listed: set[str]) -> str:
    """Walk ``parent_session_id`` backlinks up to the topmost *listed* ancestor."""
    seen: set[str] = set()
    cur = sid
    while cur in parents and cur not in seen:
        seen.add(cur)
        parent = parents[cur]
        if parent not in listed:
            break
        cur = parent
    return cur


def _merge_session_registry(raw: list[JsonDict]) -> list[JsonDict]:
    """Overlay UI metadata (title override, archived, provenance) onto vibe's list.

    Compaction rolls a chat over to a fresh session dir, so vibe lists one chat
    as several sessions. Continuations — entries whose ``parent_session_id``
    chain reaches another listed session — are folded into their root: hidden
    from the list, with the root carrying the newest ``updatedAt`` of the chain.
    An entry with a UI-registry record is never folded (registry entries mean
    the user sees that chat as its own — e.g. a deliberate fork — while pure
    continuations never acquire one).

    Runs off the event loop: it reads the registry file, scans session metas,
    and stats a provenance directory per session.
    """
    registry = sessions.load_registry()
    parents = provenance.vibe_session_parents()
    ids = {
        sid
        for s in raw
        if isinstance(sid := (s.get("sessionId") or s.get("session_id")), str) and sid
    }
    # First pass: fold continuations into their roots, keeping the newest stamp.
    newest_updated: dict[str, str] = {}
    hidden: set[str] = set()
    for s in raw:
        sid = s.get("sessionId") or s.get("session_id")
        if not (isinstance(sid, str) and sid) or sid in registry:
            continue
        root = _chain_root(sid, parents, ids)
        if root == sid:
            continue
        hidden.add(sid)
        updated = s.get("updatedAt") or s.get("updated_at")
        if isinstance(updated, str) and updated > newest_updated.get(root, ""):
            newest_updated[root] = updated
    out: list[JsonDict] = []
    for s in raw:
        sid = s.get("sessionId") or s.get("session_id")
        if not (isinstance(sid, str) and sid) or sid in hidden:
            continue
        entry = registry.get(sid, {})
        override = entry.get("title")
        if isinstance(override, str) and override:
            title = override
        else:
            raw_title = s.get("title")
            title = _strip_workspace_note(str(raw_title)) if raw_title else ""
        updated = s.get("updatedAt") or s.get("updated_at")
        folded = newest_updated.get(sid)
        if folded is not None and (not isinstance(updated, str) or folded > updated):
            updated = folded
        out.append(
            {
                "id": sid,
                "title": title or None,
                "updatedAt": updated,
                "archived": bool(entry.get("archived")),
                "hasProvenance": (provenance.provenance_dir(sid) / "run.jsonl").exists(),
            }
        )
    return out


@app.get("/api/sessions")
async def get_sessions() -> JsonDict:
    """List prior chat sessions for this workspace (vibe-acp ``session/list``).

    vibe-acp persists every session's transcript and can reload it; this surfaces
    the ones whose cwd is the current workspace, overlaid with the UI registry
    (custom title, archived flag) so the Chats drawer can manage them.
    """
    await _client.ensure_started()
    resp = await _client.request("session/list", {"cwd": str(WORKSPACE_ROOT)})
    if "error" in resp:
        raise HTTPException(status_code=502, detail=str(resp["error"]))
    result = cast("JsonDict", resp.get("result") or {})
    raw = cast("list[JsonDict]", result.get("sessions") or [])
    merged = await asyncio.to_thread(_merge_session_registry, raw)
    return {"sessions": merged}


class RenameSessionPayload(BaseModel):
    """Request body for setting a session's display title."""

    title: str


@app.post("/api/sessions/{session_id}/rename")
async def rename_session(session_id: str, payload: RenameSessionPayload) -> JsonDict:
    """Set (or clear, when blank) the user title override for a session."""
    await asyncio.to_thread(sessions.set_title, session_id, payload.title)
    # Write the title through to vibe's own session metadata (ext method, vibe
    # ≥2.23; ACP extension methods are underscore-prefixed on the wire) so it
    # also shows up wherever vibe surfaces the session. Targets the chain tip —
    # that is the session vibe has live/attached after a compaction. Best-effort:
    # the registry override above is what the UI reads, and vibe may not be
    # running (it starts lazily with the first chat socket).
    title = payload.title.strip()
    if title:
        with contextlib.suppress(Exception):
            tip = await asyncio.to_thread(
                lambda: provenance.vibe_chain_tip(session_id, stop_ids=_chain_stop_ids(session_id))
            )
            await _client.request("_session/set_title", {"sessionId": tip, "title": title})
    return {"ok": True}


@app.post("/api/sessions/{session_id}/fork")
async def fork_session(session_id: str) -> JsonDict:
    """Branch the live chat: fork its whole history into a new session.

    Uses vibe's ``session/fork`` (vibe ≥2.23), which copies the transcript into
    a fresh session; the browser then opens the fork via the normal resume
    flow. vibe 2.26 leaves the fork attached, and the ``session/load`` of that
    resume would attach it a second time — every live frame relayed twice — so
    the fork is closed here first. The fork is registered in the UI session registry
    immediately — the entry names it *and* keeps the chain-collapse folding
    from hiding it (forks carry the same ``parent_session_id`` backlink as
    compaction continuations). Requires the chat to be open (vibe only forks
    live sessions); targets the chain tip, the id vibe holds live.
    """
    await _client.ensure_started()
    tip = await asyncio.to_thread(
        lambda: provenance.vibe_chain_tip(session_id, stop_ids=_chain_stop_ids(session_id))
    )
    resp = await _client.request(
        "session/fork", {"sessionId": tip, "cwd": str(WORKSPACE_ROOT), "mcpServers": []}
    )
    if "error" in resp:
        err = cast("JsonDict", resp["error"])
        raise HTTPException(status_code=409, detail=str(err.get("message", err)))
    result = cast("JsonDict", resp.get("result") or {})
    new_id = str(result.get("sessionId") or "")
    if not new_id:
        raise HTTPException(status_code=502, detail="fork returned no session id")
    _audit.info("chat branched: %s -> %s", session_id, new_id)
    with contextlib.suppress(Exception):
        await asyncio.wait_for(
            _client.request("session/close", {"sessionId": new_id}),
            timeout=SESSION_CLOSE_TIMEOUT,
        )

    def _register() -> None:
        entry = sessions.get_entry(session_id)
        src_title = entry.get("title")
        typed = sessions.has_manual_title(entry)
        if not (isinstance(src_title, str) and src_title):
            # No registry title — inherit vibe's auto-title (note-stripped: old
            # transcripts derived titles from the raw prompt text).
            auto = provenance.vibe_session_title(tip)
            src_title = _strip_workspace_note(auto) if auto else None
        title = f"{src_title} (branch)" if src_title else "Branch"
        # A name derived from a generated one is still generated: it must not
        # pin the branch as user-named, nor name a workflow distilled from it.
        if typed:
            sessions.set_title(new_id, title)
        else:
            sessions.set_auto_title(new_id, title)
        provenance.copy_transcript(session_id, new_id)

    await asyncio.to_thread(_register)
    return {"id": new_id}


class RewindPayload(BaseModel):
    """Request body for previewing/performing a chat rewind."""

    message_id: str = Field(alias="messageId")
    preview: bool = False
    restore_files: bool = Field(default=True, alias="restoreFiles")


@app.post("/api/sessions/{session_id}/rewind")
async def rewind_session(session_id: str, payload: RewindPayload) -> JsonDict:
    """Preview or perform an in-place rewind of a live chat (vibe ≥2.23 ext method).

    ``preview`` returns the workspace files a rewind would restore; without it
    the conversation is truncated to before ``messageId`` (and, with
    ``restoreFiles``, the files are restored). Requires the chat to be open —
    vibe only rewinds live sessions — and targets the chain tip (the id vibe
    holds live). The UI must confirm with the user before the non-preview call:
    it truncates conversation history and rewrites workspace files.
    """
    await _client.ensure_started()
    tip = await asyncio.to_thread(
        lambda: provenance.vibe_chain_tip(session_id, stop_ids=_chain_stop_ids(session_id))
    )
    if payload.preview:
        method = "_rewind/preview"
        params: JsonDict = {"sessionId": tip, "messageId": payload.message_id}
    else:
        _audit.info("rewind requested: %s -> message %s", session_id, payload.message_id)
        method = "_rewind/to"
        params = {
            "sessionId": tip,
            "messageId": payload.message_id,
            "restoreFiles": payload.restore_files,
        }
    resp = await _client.request(method, params)
    if "error" in resp:
        err = cast("JsonDict", resp["error"])
        raise HTTPException(status_code=409, detail=str(err.get("message", err)))
    if not payload.preview:
        _audit.info("rewind performed: %s -> message %s", session_id, payload.message_id)
        # The workspace's own transcript follows vibe's history back.
        found = await asyncio.to_thread(
            provenance.truncate_transcript, session_id, payload.message_id
        )
        if not found:
            _audit.warning(
                "rewind: transcript of %s carries no turn %s", session_id, payload.message_id
            )
    return cast("JsonDict", resp.get("result") or {})


class ArchiveSessionPayload(BaseModel):
    """Request body for archiving/restoring a session."""

    archived: bool


@app.post("/api/sessions/{session_id}/archive")
async def archive_session(session_id: str, payload: ArchiveSessionPayload) -> JsonDict:
    """Archive a session (hide it from the default list) or restore it."""
    await asyncio.to_thread(sessions.set_archived, session_id, payload.archived)
    return {"ok": True}


@app.get("/api/sessions/{session_id}/export", response_class=HTMLResponse)
async def export_session(session_id: str) -> HTMLResponse:
    """A chat as a standalone printable page (the browser saves it as PDF)."""
    if not chat_export.is_session_id(session_id):
        raise HTTPException(status_code=404, detail="chat not found")

    def _render() -> str | None:
        return chat_export.render_chat_html(
            session_id,
            title=sessions.chat_title(session_id),
            stop_ids=_chain_stop_ids(session_id),
        )

    page = await asyncio.to_thread(_render)
    if page is None:
        raise HTTPException(status_code=404, detail="chat not found")
    return HTMLResponse(page)


@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str) -> JsonDict:
    """Delete a session for good: its transcript, provenance, and UI metadata."""
    # Let vibe drop the session first (ext method, vibe ≥2.23: closes a live
    # attachment and deletes its stored copy). Targets the chain tip — after a
    # compaction that is the id vibe holds live. Best-effort — the purge below
    # sweeps whatever remains on disk (provenance plus the whole transcript
    # chain) either way.
    with contextlib.suppress(Exception):
        tip = await asyncio.to_thread(
            lambda: provenance.vibe_chain_tip(session_id, stop_ids=_chain_stop_ids(session_id))
        )
        await _client.request("_session/delete", {"sessionId": tip})

    def _delete() -> None:
        provenance.purge_session(session_id, stop_ids=_chain_stop_ids(session_id))
        sessions.remove(session_id)

    await asyncio.to_thread(_delete)
    return {"ok": True}


# ── WebSocket chat ─────────────────────────────────────────


# vibe 2.26.1 validates a new session's callbacks by asking every session its
# host still holds for its runtime identity, and a session just released by
# ``session/close`` answers that with "The child Runtime access method is not
# implemented yet" until its teardown completes — so opening a chat right after
# closing one fails for a moment. In 38 new chats it struck 19, which cleared
# after 0.5 s (3), 1 s (11) and only at the fourth and last try, 1.5 s (5). The
# first retries keep that 0.5 s pace; later ones back off to 1 s, 8 attempts and
# 5.25 s in all, so a window three times the longest seen still opens the chat.
_SESSION_RACE_MARKER = "child Runtime access"
_SESSION_RACE_DELAYS: tuple[float, ...] = (0.5, 0.5, 0.5, 0.75, 1.0, 1.0, 1.0)


def _is_session_race(resp: JsonDict) -> bool:
    """Whether *resp* is vibe's post-close race error."""
    error = resp.get("error")
    message = str(cast("JsonDict", error).get("message", "")) if isinstance(error, dict) else ""
    return _SESSION_RACE_MARKER in message


async def _session_request(method: str, params: JsonDict) -> JsonDict:
    """A ``session/new`` or ``session/load`` that waits out vibe's post-close race."""
    resp = await _client.request(method, params)
    for attempt, delay in enumerate(_SESSION_RACE_DELAYS, start=1):
        if not _is_session_race(resp):
            return resp
        log.warning("%s hit vibe's post-close race (attempt %d); retrying", method, attempt)
        await asyncio.sleep(delay)
        resp = await _client.request(method, params)
    if _is_session_race(resp):
        attempts = len(_SESSION_RACE_DELAYS) + 1
        log.error("%s: vibe's post-close race outlasted %d attempts", method, attempts)
    return resp


async def _new_session() -> str:
    """Open a fresh vibe-acp session and return its id (``""`` on failure)."""
    resp = await _session_request("session/new", {"cwd": str(WORKSPACE_ROOT), "mcpServers": []})
    if "error" in resp:
        return ""
    result = cast("JsonDict", resp.get("result") or {})
    return str(result.get("sessionId") or "")


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket, resume: str | None = None) -> None:
    """Create or resume a vibe-acp session for this socket and run the chat loop.

    With ``?resume=<id>`` the socket reattaches to an existing session via
    ``session/load`` (which restores the agent's context and re-emits the
    transcript); otherwise it opens a fresh one. The config sync before either
    call is mandatory: vibe-acp reads its MCP server list and skill paths from
    ``.vibe/config.toml``, not from the JSON-RPC call.
    """
    await ws.accept()
    conn: _ChatConnection | None = None
    try:
        # Evaluate active_servers() inside the thread too: the first call runs
        # uv-tool stack discovery (one subprocess per stack) and must not
        # block the event loop. The list is captured for the connection so
        # per-frame provenance writes don't re-derive it.
        def _sync_config() -> tuple[list[JsonDict], JsonDict | None, JsonDict | None]:
            servers = settings.active_servers()
            settings.sync_servers_to_vibe_config(servers)
            return servers, settings.active_cloud_model(), settings.load_local_model()

        servers, cloud, local = await asyncio.to_thread(_sync_config)
        if local is not None:
            # Something else may have loaded the default model since the switch
            # (the compose warm-up does on every start); keep one in memory.
            _spawn_background(localmodels.unload_others(str(local["model"])))
        # Warm the context-window cache off the frame path; usage frames read
        # the cached value only (the badge corrects itself once this lands).
        _spawn_background(settings.fetch_context_window())
        await _client.ensure_started()

        # Resume: register the queue under the known id *before* session/load so
        # the transcript frames it re-emits are captured, not lost. Fall back to
        # a fresh session if the id is gone/unloadable.
        replayed = False
        session_id = ""
        canonical_id: str | None = None
        queue: asyncio.Queue[JsonDict] | None = None
        if resume:
            # Resume the chain *tip*, not the requested root: after a compaction
            # the root dir only holds the pre-compaction prefix, while the tip
            # carries the summary plus everything since. The browser keeps the
            # root id (canonical) — ready reports it, provenance keys on it —
            # and only the vibe RPC target is the tip.
            tip = await asyncio.to_thread(
                lambda: provenance.vibe_chain_tip(resume, stop_ids=_chain_stop_ids(resume))
            )
            # A socket that held this chat a moment ago (a page reload) may still
            # be ending its turn and closing the session: let it finish first.
            closing = _closing_sessions.get(tip)
            if closing is not None:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(closing.wait(), timeout=SESSION_HANDOVER_TIMEOUT)
            load_params: JsonDict = {"cwd": str(WORKSPACE_ROOT), "mcpServers": [], "sessionId": tip}
            if any(c.session_id == tip for c in _connections):
                # Another socket is using this chat (a second tab): it is not
                # stolen. vibe 2.26 would load it a second time rather than
                # refuse, and this socket would take the other one's frames.
                load: JsonDict = {"error": {"message": "session is open in another socket"}}
            else:
                queue = _client.register_session(tip)
                load = await _session_request("session/load", load_params)
            if "error" in load and not any(c.session_id == tip for c in _connections):
                # vibe-acp still holds the session though no socket uses it (a
                # disconnect that predates session/close on close, or one cut
                # short): close it and load again rather than open a new chat.
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        _client.request("session/close", {"sessionId": tip}),
                        timeout=SESSION_CLOSE_TIMEOUT,
                    )
                load = await _session_request("session/load", load_params)
            if "error" in load:
                if queue is not None:
                    _client.unregister_session(tip)
                queue = None
            else:
                session_id = tip
                canonical_id = resume
                replayed = True
        if not session_id:
            session_id = await _new_session()
            if not session_id:
                await ws.send_json({"type": "error", "message": "could not open a chat session"})
                await ws.close()
                return
            queue = _client.register_session(session_id)

        assert queue is not None
        conn = _ChatConnection(
            ws,
            session_id,
            queue,
            servers,
            resumed=replayed,
            canonical_id=canonical_id,
            cloud=cloud,
            local=local,
        )
        _connections.add(conn)
        # The chat's current title (user-set or generated), so a resumed chat
        # shows its name before the next refresh lands.
        current_title = await asyncio.to_thread(
            lambda: sessions.get_entry(conn.canonical_id).get("title")
        )
        await ws.send_json(
            {
                "type": "ready",
                "sessionId": conn.canonical_id,
                "model": conn.model_name,
                "cloud": cloud is not None,
                "title": current_title if isinstance(current_title, str) else None,
            }
        )
        if replayed:
            await conn.replay_history()
        conn.start_idle_pump()
        if _tasks is not None:
            # Tasks that finished while no socket held this chat (or before a
            # restart): the assistant is told now that it is open again.
            conn.offer_tasks([r.task_id for r in _tasks.undelivered(conn.canonical_id)])
        await conn.run()
    except WebSocketDisconnect:
        pass
    finally:
        if conn is not None:
            _connections.discard(conn)
            await conn.close()


# ── Static frontend ────────────────────────────────────────


class _FrontendFiles(StaticFiles):
    """The built frontend; its page is revalidated on every load.

    The page names the current hashed assets, so a browser that reuses a stale
    copy after an update (no cache header lets it guess a lifetime from the file's
    age) keeps showing the previous UI until a hard reload. The hashed assets
    themselves never change under one name and are left to normal caching.
    """

    async def get_response(self, path: str, scope: Scope) -> Response:
        """The file at *path*, with ``Cache-Control: no-cache`` on HTML."""
        response = await super().get_response(path, scope)
        if response.media_type == "text/html":
            response.headers["Cache-Control"] = "no-cache"
        return response


if FRONTEND_DIST.is_dir():
    app.mount("/", _FrontendFiles(directory=FRONTEND_DIST, html=True), name="frontend")
else:

    @app.get("/")
    async def missing_frontend() -> JSONResponse:
        """Tell the developer the frontend hasn't been built yet."""
        return JSONResponse(
            {"error": "frontend not built", "hint": "run: just workspace-build"},
            status_code=503,
        )


def main() -> None:
    """Run the workspace server on localhost (token-gated — do not expose).

    Binds 127.0.0.1 by default. In a container set ``MEDMCP_WORKSPACE_HOST=0.0.0.0``
    so the published port is reachable — publish it only to the host's loopback
    (``127.0.0.1:8100:8100``); the password is not a reason to widen that.
    """
    # The medmcp.* loggers (title and explanation outcomes, settings warnings)
    # are otherwise dropped at the root logger's default WARNING level; uvicorn
    # keeps its own handlers, and the audit logger does not propagate.
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", force=True
    )
    WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
    # Chat transcripts, provenance and workflows live here and are written with
    # the default umask; on a shared host the directory keeps other users out.
    with contextlib.suppress(OSError):
        provenance.VIBE_HOME.chmod(0o700)
    host = os.environ.get("MEDMCP_WORKSPACE_HOST", "127.0.0.1")
    port = int(os.environ.get("MEDMCP_WORKSPACE_PORT", str(DEFAULT_PORT)))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
