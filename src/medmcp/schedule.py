"""Batch replay as fast as the machine allows, with the results of a sequential one.

What may be reordered
=====================
A batch is rows (one input binding each) times the recipe's steps. Step *s* of a
row may read what step *s-1* of the same row produced, so a row's steps run in
order; rows need nothing from each other, and :func:`medmcp.replay.run_batch`
refuses a batch in which two rows would write the same place
(:func:`medmcp.replay.batch_output_collisions`). So any order that keeps each row's
own steps in order computes the same thing, and this module picks the order that
keeps the machine busy. Every step still goes through
:func:`medmcp.replay.prepare_step` and :func:`medmcp.replay.finish_step`, the
functions the sequential path uses: the same arguments, the same folders made, the
same failures, the same bindings handed to the next step.

How the machine is kept busy
============================
- **Resources.** A tool runs on the GPU or on the CPU, as its stack declares in
  the tool's ``_meta["org.medmcp/device"]``. A tool that says nothing counts as a
  GPU tool when its stack is started with a GPU and as a CPU tool otherwise: the
  safe guess, since GPU work is the scarce kind. At most ``gpu_slots`` GPU steps run
  at once (default one: the stacks share the one card the workspace gives them,
  next to the language model) and at most ``cpu_slots`` CPU steps.
- **Lanes.** A stack server runs one call at a time (its tools are plain functions
  on its event loop), so each step running at once has its own server process, a
  *lane*: a stack's GPU tools share its GPU lane, where its model stays loaded, and
  its CPU tools get CPU lanes, opened as they are needed.
- **Warm models.** Lanes are started with ``MEDMCP_WARM_WORKERS=1`` (and HD-BET's
  ``MEDMCP_HDBET_PERSIST=1``), which a stack reads as leave to keep its inference
  worker, with the model loaded, from one call to the next. A stack that offers a
  ``warmup`` tool has it called on its GPU lane at the start, while other steps
  already run. Measured on the workspace's GPU: a skull strip takes 33-43 s in a
  fresh process and 19-20 s warm, a TotalSegmentator call about 55 s and 30 s.
- **Order.** Rows enter in their order, at most ``window`` at a time, so finished
  rows arrive early and a stopped run leaves whole rows behind. A free GPU slot takes
  the waiting GPU step of the tool it ran last (its model is the one in memory),
  else the earliest row's; a free CPU slot takes the earliest row's.

``MEDMCP_REPLAY_SCHEDULER=0`` turns all of this off (the sequential path, one row
after the other, one process per stack). ``MEDMCP_REPLAY_GPU_SLOTS``,
``MEDMCP_REPLAY_CPU_SLOTS`` and ``MEDMCP_REPLAY_WINDOW`` set the limits.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections import deque
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import mcp.types as mcp_types

from medmcp import replay
from medmcp.backend_pool import Backend, BackendSpec
from medmcp.workflow import Recipe, RecipeStep

log: logging.Logger = logging.getLogger(__name__)

JsonDict = dict[str, Any]
Device = Literal["gpu", "cpu"]

# Where a stack says on which device a tool runs: ``"gpu"`` or ``"cpu"``.
DEVICE_META_KEY: str = "org.medmcp/device"
# The optional tool a stack offers to load its model before the first real call.
WARMUP_TOOL: str = "warmup"
# What a lane's server is started with: leave to keep its model loaded.
WARM_ENV: dict[str, str] = {"MEDMCP_WARM_WORKERS": "1", "MEDMCP_HDBET_PERSIST": "1"}
# How long a stack server may take to answer ``initialize`` (a cold container).
DEFAULT_STARTUP_TIMEOUT_SEC: float = 120.0

_OFF = {"0", "false", "no", "off"}


def enabled() -> bool:
    """Whether batch replays are scheduled (``MEDMCP_REPLAY_SCHEDULER``, default on)."""
    return os.environ.get("MEDMCP_REPLAY_SCHEDULER", "").strip().lower() not in _OFF


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(os.environ.get(name, "") or default))
    except ValueError:
        log.warning("%s is not a number; using %d", name, default)
        return default


@dataclass(frozen=True)
class Limits:
    """How much may run at once."""

    gpu_slots: int = 1
    cpu_slots: int = 2
    # Rows in flight at once; 0 picks twice the number of slots.
    window: int = 0

    @property
    def rows_in_flight(self) -> int:
        """The window, or twice the slots when none is set."""
        return self.window if self.window > 0 else 2 * (self.gpu_slots + self.cpu_slots)

    @classmethod
    def from_env(cls) -> Limits:
        """The limits the environment sets, else the defaults."""
        return cls(
            gpu_slots=_env_int("MEDMCP_REPLAY_GPU_SLOTS", 1, 1),
            cpu_slots=_env_int("MEDMCP_REPLAY_CPU_SLOTS", 2, 1),
            window=_env_int("MEDMCP_REPLAY_WINDOW", 0, 0),
        )


def stack_has_gpu(cfg: JsonDict) -> bool:
    """Whether a stack's server is started with a GPU (its manifest, or its docker args)."""
    if cfg.get("gpu"):
        return True
    args = [str(a) for a in cast("list[Any]", cfg.get("args") or [])]
    return any("nvidia.com/gpu" in a for a in args) or "--gpus" in args


def tool_device(tool: mcp_types.Tool | None, *, gpu_stack: bool) -> Device:
    """The device *tool* runs on: its declaration, else the safe guess for its stack."""
    meta = tool.meta if tool is not None else None
    value = meta.get(DEVICE_META_KEY) if isinstance(meta, dict) else None
    if value == "gpu" or value == "cpu":
        return value
    return "gpu" if gpu_stack else "cpu"


class LaneCaller(Protocol):
    """What the scheduler needs from the stacks: their tools, and calls on a lane."""

    def has_gpu(self, server: str) -> bool:
        """Whether *server* is started with a GPU."""
        ...

    async def tools(self, server: str) -> list[mcp_types.Tool]:
        """The tools *server* offers."""
        ...

    async def warm(self, server: str, lane: str) -> None:
        """Start *lane* of *server* and have it load its model, if it can."""
        ...

    async def call(
        self, server: str, lane: str, tool: str, args: JsonDict
    ) -> tuple[bool, JsonDict, str | None]:
        """Run *tool* on *lane* of *server*: ``(ok, structured_output, error_text)``."""
        ...


class Lanes:
    """Stack server processes, one per ``(stack, lane)``, kept for the whole batch.

    Each lane is a :class:`~medmcp.backend_pool.Backend`: a task of its own owns the
    MCP session, so lanes can be called from any task and closed while a call runs
    (Stop). A lane whose process dies is dropped and started again on its next call;
    its model then loads again.
    """

    def __init__(
        self,
        servers: Sequence[JsonDict],
        *,
        cwd: str | None = None,
        tool_timeout_sec: float = replay.DEFAULT_TOOL_TIMEOUT_SEC,
        warm: bool = True,
    ) -> None:
        """Lanes over the discovered *servers*; *warm* starts them with leave to keep models."""
        self._cfg = {str(s["name"]): s for s in servers}
        self._cwd = cwd
        self._timeout = tool_timeout_sec
        self._warm = warm
        self._backends: dict[tuple[str, str], Backend] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._ready: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._tools: dict[str, list[mcp_types.Tool]] = {}

    def has_gpu(self, server: str) -> bool:
        """Whether *server* is started with a GPU."""
        cfg = self._cfg.get(server)
        return cfg is not None and stack_has_gpu(cfg)

    def spec(self, server: str) -> BackendSpec:
        """How *server* is started on a lane."""
        cfg = self._cfg.get(server)
        if cfg is None:
            raise replay.ReplayError(f"stack {server!r} is not installed")
        command = str(cfg["command"])
        args = [str(a) for a in cast("list[Any]", cfg.get("args") or [])]
        raw_env = cfg.get("env")
        env = (
            {str(k): str(v) for k, v in cast("JsonDict", raw_env).items()}
            if isinstance(raw_env, dict)
            else {}
        )
        if self._warm:
            env.update(WARM_ENV)
            if Path(command).name == "docker" and "run" in args:
                # A container sees only the variables its run names.
                at = args.index("run") + 1
                flags = [f for name, value in WARM_ENV.items() for f in ("-e", f"{name}={value}")]
                args = args[:at] + flags + args[at:]
        return BackendSpec(
            name=server,
            command=command,
            args=args,
            env=env,
            gpu=stack_has_gpu(cfg),
            idle_ttl_sec=0.0,
            startup_timeout_sec=float(
                cfg.get("startup_timeout_sec") or DEFAULT_STARTUP_TIMEOUT_SEC
            ),
            tool_timeout_sec=self._timeout,
        )

    async def _lane(self, server: str, lane: str) -> Backend:
        key = (server, lane)
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            backend = self._backends.get(key)
            if backend is not None and backend.alive:
                return backend
            if backend is not None:
                await self._drop(key)
            backend = Backend(self.spec(server), cwd=self._cwd)
            await backend.start()
            self._backends[key] = backend
            return backend

    async def _drop(self, key: tuple[str, str]) -> None:
        backend = self._backends.pop(key, None)
        if backend is not None:
            await backend.aclose()

    async def tools(self, server: str) -> list[mcp_types.Tool]:
        """The tools *server* offers, listed once on the lane it will use first."""
        if server not in self._tools:
            backend = await self._lane(server, "gpu0" if self.has_gpu(server) else "cpu0")
            self._tools[server] = await backend.list_tools()
        return self._tools[server]

    async def warm(self, server: str, lane: str) -> None:
        """Start *lane* and call the stack's ``warmup`` on it, when it has one.

        Best-effort: a stack without the tool, or whose warm-up fails, loads its
        model on the first real call instead. Calls on the lane wait for this.
        """
        key = (server, lane)
        if key not in self._ready:
            self._ready[key] = asyncio.create_task(self._warm_up(server, lane))
        await self._ready[key]

    async def _warm_up(self, server: str, lane: str) -> None:
        try:
            backend = await self._lane(server, lane)
            names = {t.name for t in await self.tools(server)}
            if WARMUP_TOOL in names:
                await backend.call(WARMUP_TOOL, {})
        except Exception as exc:  # the first real call will say what is wrong
            log.info("warm-up of %s/%s did not complete: %s", server, lane, exc)

    async def call(
        self, server: str, lane: str, tool: str, args: JsonDict
    ) -> tuple[bool, JsonDict, str | None]:
        """Run *tool* on *lane* of *server*; a transport failure drops the lane."""
        ready = self._ready.get((server, lane))
        if ready is not None:
            await ready
        backend = await self._lane(server, lane)
        try:
            result = await backend.call(tool, args)
        except Exception:
            await self._drop((server, lane))  # the next call starts a fresh process
            raise
        return replay.tool_outcome(result)

    async def aclose(self) -> None:
        """Stop every lane (also mid-call: the calls fail as stopped)."""
        for task in self._ready.values():
            task.cancel()
        backends = list(self._backends.values())
        self._backends.clear()
        await asyncio.gather(*(b.aclose() for b in backends), return_exceptions=True)


@asynccontextmanager
async def open_lanes(
    servers: Sequence[JsonDict],
    *,
    cwd: str | None = None,
    tool_timeout_sec: float = replay.DEFAULT_TOOL_TIMEOUT_SEC,
) -> AsyncGenerator[LaneCaller]:
    """The lanes a scheduled batch runs on, stopped when the batch is over."""
    lanes = Lanes(servers, cwd=cwd, tool_timeout_sec=tool_timeout_sec)
    try:
        yield lanes
    finally:
        await lanes.aclose()


class CallerLanes:
    """The scheduler's order and limits over one plain :data:`medmcp.replay.ToolCaller`.

    No processes of its own: every lane is the one caller, no tool declares a device
    (a stack's device is its manifest's), and nothing is warmed. What tests drive the
    scheduler with, through the same fake callers the sequential path takes.
    """

    def __init__(self, caller: replay.ToolCaller, servers: Sequence[JsonDict]) -> None:
        """Lanes that all call *caller*; *servers* say which stacks have a GPU."""
        self._caller = caller
        self._cfg = {str(s["name"]): s for s in servers}

    def has_gpu(self, server: str) -> bool:
        """Whether *server*'s manifest gives it a GPU."""
        cfg = self._cfg.get(server)
        return cfg is not None and stack_has_gpu(cfg)

    async def tools(self, server: str) -> list[mcp_types.Tool]:
        """No declarations: the stack's manifest decides every tool's device."""
        return []

    async def warm(self, server: str, lane: str) -> None:
        """Nothing to warm."""

    async def call(
        self, server: str, lane: str, tool: str, args: JsonDict
    ) -> tuple[bool, JsonDict, str | None]:
        """Run *tool* through the one caller, whatever the lane."""
        return await self._caller(server, tool, args)


@dataclass
class _Row:
    item: int
    bindings: dict[str, Any]
    result: replay.ReplayResult = field(default_factory=replay.ReplayResult)
    next: int = 0  # index into the recipe's steps
    busy: bool = False


@dataclass
class _Running:
    row: _Row
    index: int
    step: RecipeStep
    args: JsonDict
    device: Device
    lane: str


StepHook = Callable[[int, replay.StepResult], Awaitable[None]]
ItemHook = Callable[[int, replay.ReplayResult], Awaitable[None]]
StartHook = Callable[[int, int, str, str], Awaitable[None]]


async def run_rows(
    recipe: Recipe,
    runs: list[dict[str, Any]],
    pre: list[str | None],
    *,
    lanes: LaneCaller,
    limits: Limits,
    confine_to: Path | None = None,
    on_step: StepHook | None = None,
    on_item: ItemHook | None = None,
    on_step_start: StartHook | None = None,
) -> list[replay.ReplayResult]:
    """Replay *recipe* once per row of *runs*, in the order that keeps the machine busy.

    *pre* holds each row's validation error (``None`` for a row that may run); such
    rows are reported failed at once, without a step. The hooks get the row's index
    in *runs*, as :func:`medmcp.replay.run_batch`'s do; rows may finish out of
    order, a row's own steps never do. Returns one result per row, in row order.

    Raises:
        replay.ReplayError: A stack the recipe needs did not start.
    """
    steps = recipe.steps
    servers = sorted({s.server for s in steps})
    try:
        listed = await asyncio.gather(*(lanes.tools(s) for s in servers))
    except replay.ReplayError:
        raise
    except Exception as exc:
        raise replay.ReplayError(f"a stack this workflow needs did not start: {exc}") from exc
    by_server = {s: {t.name: t for t in tools} for s, tools in zip(servers, listed, strict=True)}
    devices: list[Device] = [
        tool_device(by_server[s.server].get(s.tool), gpu_stack=lanes.has_gpu(s.server))
        for s in steps
    ]

    results: dict[int, replay.ReplayResult] = {}

    async def finish(row: _Row) -> None:
        active.pop(row.item, None)
        results[row.item] = row.result
        if on_item is not None:
            await on_item(row.item, row.result)

    for item, err in enumerate(pre):
        if err is not None:
            results[item] = replay.ReplayResult(ok=False, error=err)
            if on_item is not None:
                await on_item(item, results[item])

    queue = deque(i for i, err in enumerate(pre) if err is None)
    active: dict[int, _Row] = {}
    running: dict[asyncio.Task[tuple[bool, JsonDict, str | None]], _Running] = {}
    gpu_free = limits.gpu_slots
    cpu_free = limits.cpu_slots
    # Per stack: which of its lanes are free, and the tool each GPU lane ran last.
    gpu_lanes = {s: [f"gpu{k}" for k in range(limits.gpu_slots)] for s in servers}
    cpu_lanes = {s: [f"cpu{k}" for k in range(limits.cpu_slots)] for s in servers}
    last_tool: dict[tuple[str, str], str] = {}

    # Load the GPU stacks' models while the first steps already run.
    warming = [
        asyncio.create_task(lanes.warm(server, lane))
        for server in servers
        if any(st.server == server and d == "gpu" for st, d in zip(steps, devices, strict=True))
        for lane in gpu_lanes[server]
    ]

    def waiting(device: Device) -> list[_Row]:
        return sorted(
            (r for r in active.values() if not r.busy and devices[r.next] == device),
            key=lambda r: r.item,
        )

    async def start(row: _Row, device: Device, lane: str) -> bool:
        """Dispatch *row*'s next step on *lane*; False when the step was refused instead."""
        nonlocal gpu_free, cpu_free
        step = steps[row.next]
        index = row.next + 1
        args, refused = replay.prepare_step(step, index, row.bindings, confine_to=confine_to)
        if refused is not None:
            row.result.steps.append(refused)
            row.result.ok = False
            row.result.error = refused.error
            if on_step is not None:
                await on_step(row.item, refused)
            await finish(row)
            return False
        row.busy = True
        if device == "gpu":
            gpu_free -= 1
            gpu_lanes[step.server].remove(lane)
            last_tool[(step.server, lane)] = step.tool
        else:
            cpu_free -= 1
            cpu_lanes[step.server].remove(lane)
        if on_step_start is not None:
            await on_step_start(row.item, index, step.server, step.tool)
        task = asyncio.create_task(lanes.call(step.server, lane, step.tool, args))
        running[task] = _Running(row, index, step, args, device, lane)
        return True

    async def dispatch() -> None:
        progressed = True
        while progressed:
            progressed = False
            while queue and len(active) < limits.rows_in_flight:
                item = queue.popleft()
                active[item] = _Row(item, replay.apply_input_defaults(recipe, runs[item]))
            if gpu_free > 0:
                choice: tuple[_Row, str] | None = None
                for row in waiting("gpu"):
                    free = gpu_lanes[steps[row.next].server]
                    if not free:
                        continue
                    step = steps[row.next]
                    warm_lane = next(
                        (ln for ln in free if last_tool.get((step.server, ln)) == step.tool), None
                    )
                    if warm_lane is not None:
                        choice = (row, warm_lane)  # its model is the one in memory
                        break
                    if choice is None:
                        choice = (row, free[0])
                if choice is not None:
                    await start(choice[0], "gpu", choice[1])
                    progressed = True
            if cpu_free > 0:
                for row in waiting("cpu"):
                    free = cpu_lanes[steps[row.next].server]
                    if free:
                        await start(row, "cpu", free[0])
                        progressed = True
                        break

    try:
        await dispatch()
        while running:
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
            # Several at once: settle them in row order, so the hooks see a stable order.
            for task in sorted(done, key=lambda t: (running[t].row.item, running[t].index)):
                job = running.pop(task)
                if job.device == "gpu":
                    gpu_free += 1
                    gpu_lanes[job.step.server].append(job.lane)
                else:
                    cpu_free += 1
                    cpu_lanes[job.step.server].append(job.lane)
                try:
                    ok, structured, error = task.result()
                except Exception as exc:  # a failed call is a failed step, as sequentially
                    ok, structured, error = False, {}, str(exc)
                row = job.row
                sr = replay.finish_step(
                    job.step, job.index, job.args, ok, structured, error, row.bindings
                )
                row.result.steps.append(sr)
                if on_step is not None:
                    await on_step(row.item, sr)
                row.busy = False
                row.next += 1
                if not ok:
                    row.result.ok = False
                    row.result.error = (
                        sr.error or f"step {job.index} ({job.step.server}:{job.step.tool}) failed"
                    )
                    await finish(row)
                elif row.next == len(steps):
                    await finish(row)
            await dispatch()
        if queue or active:  # nothing running yet work left: a scheduling bug, not a tool's
            raise RuntimeError(f"replay scheduler stalled with rows {sorted(active)} waiting")
    finally:
        for task in [*running, *warming]:
            task.cancel()
        await asyncio.gather(*running, *warming, return_exceptions=True)
    return [results[i] for i in range(len(runs))]
