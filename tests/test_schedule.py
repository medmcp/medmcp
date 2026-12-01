"""The batch scheduler: same results as a sequential replay, in less time.

Most tests drive :func:`medmcp.schedule.run_rows` through :class:`FakeLanes`, which
answers in memory, sleeps as long as each tool is told to take and records what ran
where and when; the last ones start real stack processes (``fake_stack_server.py``)
on :class:`medmcp.schedule.Lanes`.
"""

from __future__ import annotations

import asyncio
import itertools
import sys
import time
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mcp.types as mcp_types
import pytest

from medmcp import replay, schedule
from medmcp.workflow import Recipe, RecipeStep, WorkflowInput

from ._pool import FAKE_STACK_SERVER

JsonDict = dict[str, Any]


def _tool(name: str, device: str | None) -> mcp_types.Tool:
    meta = {schedule.DEVICE_META_KEY: device} if device else None
    return mcp_types.Tool(name=name, inputSchema={"type": "object"}, _meta=meta)


def pipeline(*steps: tuple[str, str]) -> Recipe:
    """A chain of ``(stack, tool)`` steps, each reading the previous step's ``out``."""
    recipe_steps: list[RecipeStep] = []
    for i, (server, tool) in enumerate(steps, start=1):
        source = "{{in_1}}" if i == 1 else f"{{{{step{i - 1}.out}}}}"
        recipe_steps.append(
            RecipeStep(
                server=server,
                tool=tool,
                arguments={"input_path": source},
                produces={"out": f"step{i}.out"},
            )
        )
    return Recipe(
        name="wf",
        description="d",
        inputs=[WorkflowInput(name="in_1", example="/x.nii")],
        steps=recipe_steps,
    )


@dataclass
class FakeLanes:
    """Stacks in memory: tools with declared devices, calls that take their time."""

    devices: Mapping[tuple[str, str], str | None]
    seconds: dict[str, float] = field(default_factory=dict[str, float])
    gpu_stacks: set[str] = field(default_factory=set[str])
    fail: set[str] = field(default_factory=set[str])
    # What happened: (row path, tool, lane, start, end).
    calls: list[tuple[str, str, str, float, float]] = field(
        default_factory=list[tuple[str, str, str, float, float]]
    )
    warmed: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    busy_lanes: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    running: dict[str, int] = field(default_factory=lambda: {"gpu": 0, "cpu": 0})
    peak: dict[str, int] = field(default_factory=lambda: {"gpu": 0, "cpu": 0})
    cancelled: int = 0

    def has_gpu(self, server: str) -> bool:
        """Whether *server* is one of the GPU stacks."""
        return server in self.gpu_stacks

    async def tools(self, server: str) -> list[mcp_types.Tool]:
        """The tools of *server*, with their declared devices."""
        return [_tool(t, d) for (s, t), d in self.devices.items() if s == server]

    async def warm(self, server: str, lane: str) -> None:
        """Remember that *lane* of *server* was warmed."""
        self.warmed.append((server, lane))

    def device(self, server: str, tool: str) -> str:
        """The device a call of *tool* counts against."""
        declared = self.devices.get((server, tool))
        return declared or ("gpu" if server in self.gpu_stacks else "cpu")

    async def call(
        self, server: str, lane: str, tool: str, args: JsonDict
    ) -> tuple[bool, JsonDict, str | None]:
        """Take the tool's time, record the call, answer from the path."""
        assert (server, lane) not in self.busy_lanes, f"two calls at once on {server}/{lane}"
        device = self.device(server, tool)
        self.busy_lanes.add((server, lane))
        self.running[device] += 1
        self.peak[device] = max(self.peak[device], self.running[device])
        start = time.monotonic()
        try:
            await asyncio.sleep(self.seconds.get(tool, 0.0))
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.busy_lanes.discard((server, lane))
            self.running[device] -= 1
        path = str(args["input_path"])
        self.calls.append((path, tool, lane, start, time.monotonic()))
        if any(f in path for f in self.fail):
            return False, {}, f"{tool} failed on {path}"
        return True, {"out": f"{path}>{tool}"}, None


def rows(n: int) -> list[dict[str, Any]]:
    """*n* rows, each naming its own scan."""
    return [{"in_1": f"/scan{i}"} for i in range(n)]


async def scheduled(
    recipe: Recipe,
    runs: list[dict[str, Any]],
    lanes: schedule.LaneCaller,
    limits: schedule.Limits | None = None,
    pre: list[str | None] | None = None,
) -> tuple[list[replay.ReplayResult], list[tuple[int, int]], list[int]]:
    """Run the rows; also return the step and item hooks' calls, in order."""
    steps: list[tuple[int, int]] = []
    items: list[int] = []

    async def on_step(item: int, sr: replay.StepResult) -> None:
        """Record a step."""
        steps.append((item, sr.index))

    async def on_item(item: int, res: replay.ReplayResult) -> None:
        """Record an item."""
        items.append(item)

    results = await schedule.run_rows(
        recipe,
        runs,
        pre if pre is not None else [None] * len(runs),
        lanes=lanes,
        limits=limits or schedule.Limits(),
        on_step=on_step,
        on_item=on_item,
    )
    return results, steps, items


NEURO: dict[tuple[str, str], str | None] = {
    ("neuro", "skull_strip"): "gpu",
    ("neuro", "register"): "cpu",
}


# ── Same results ─────────────────────────────────────────────────────────────


async def test_scheduled_results_equal_the_sequential_ones() -> None:
    """Every row's steps, arguments, outputs and bindings match a sequential replay."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"), ("neuro", "skull_strip"))
    lanes = FakeLanes(NEURO, seconds={"skull_strip": 0.01, "register": 0.02}, gpu_stacks={"neuro"})
    runs = rows(7)
    got, _, _ = await scheduled(recipe, runs, lanes)

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        """Answer as the fake lanes do."""
        return True, {"out": f"{args['input_path']}>{tool}"}, None

    for inputs, result in zip(runs, got, strict=True):
        want = await replay.replay_with_caller(recipe, inputs, caller=caller)
        assert result.ok and want.ok
        assert [(s.index, s.tool, s.arguments, s.output, s.produced) for s in result.steps] == [
            (s.index, s.tool, s.arguments, s.output, s.produced) for s in want.steps
        ]


async def test_a_rows_steps_run_in_order_and_each_reads_its_own_rows_output() -> None:
    """Each row's steps come in order, and step 2 reads step 1's output of the same row."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    lanes = FakeLanes(NEURO, seconds={"skull_strip": 0.01, "register": 0.03}, gpu_stacks={"neuro"})
    _, steps, _ = await scheduled(recipe, rows(6), lanes)

    for item in range(6):
        assert [i for it, i in steps if it == item] == [1, 2]
    registered = [p for p, tool, *_ in lanes.calls if tool == "register"]
    assert sorted(registered) == sorted(f"/scan{i}>skull_strip" for i in range(6))


# ── Limits ───────────────────────────────────────────────────────────────────


async def test_never_more_steps_at_once_than_the_slots_allow() -> None:
    """One GPU step at a time, at most the CPU slots' worth of CPU steps."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    lanes = FakeLanes(NEURO, seconds={"skull_strip": 0.02, "register": 0.05}, gpu_stacks={"neuro"})
    await scheduled(recipe, rows(10), lanes, schedule.Limits(gpu_slots=1, cpu_slots=3))

    assert lanes.peak == {"gpu": 1, "cpu": 3}


async def test_rows_enter_in_order_and_no_more_than_the_window() -> None:
    """Rows start in their order, and no more than the window are in flight."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    lanes = FakeLanes(NEURO, seconds={"skull_strip": 0.01, "register": 0.04}, gpu_stacks={"neuro"})
    limits = schedule.Limits(gpu_slots=1, cpu_slots=2, window=3)
    _, steps, items = await scheduled(recipe, rows(9), lanes, limits)

    firsts = [item for item, index in steps if index == 1]
    assert firsts == sorted(firsts)  # rows start in their order
    started: set[int] = set()
    done: set[int] = set()
    for item, index in steps:
        if index == 1:
            started.add(item)
        if index == 2:
            done.add(item)
        assert len(started - done) <= 3
    assert sorted(items) == list(range(9))


async def test_an_undeclared_tool_counts_as_gpu_on_a_gpu_stack() -> None:
    """A tool that declares nothing on a stack with a GPU is scheduled as GPU work."""
    recipe = pipeline(
        ("seg", "segment"),
    )
    lanes = FakeLanes({("seg", "segment"): None}, seconds={"segment": 0.02}, gpu_stacks={"seg"})
    await scheduled(recipe, rows(4), lanes, schedule.Limits(gpu_slots=1, cpu_slots=4))
    assert lanes.peak["gpu"] == 1 and lanes.peak["cpu"] == 0


async def test_an_undeclared_tool_counts_as_cpu_on_a_stack_without_gpu() -> None:
    """A tool that declares nothing on a stack without a GPU is CPU work."""
    recipe = pipeline(
        ("dicom", "convert"),
    )
    lanes = FakeLanes({("dicom", "convert"): None}, seconds={"convert": 0.02})
    await scheduled(recipe, rows(4), lanes, schedule.Limits(gpu_slots=1, cpu_slots=2))
    assert lanes.peak == {"gpu": 0, "cpu": 2}


# ── Speed ────────────────────────────────────────────────────────────────────


async def test_gpu_and_cpu_steps_of_different_rows_overlap() -> None:
    """Skull strip (GPU) of the next row runs while this row registers (CPU)."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    secs = {"skull_strip": 0.10, "register": 0.15}
    lanes = FakeLanes(NEURO, seconds=secs, gpu_stacks={"neuro"})
    began = time.monotonic()
    await scheduled(recipe, rows(8), lanes, schedule.Limits(gpu_slots=1, cpu_slots=2))
    took = time.monotonic() - began

    sequential = 8 * (0.10 + 0.15)  # 2.0 s
    assert took < 0.6 * sequential, f"{took:.2f}s scheduled vs {sequential:.2f}s sequential"


async def test_the_gpu_keeps_running_the_tool_whose_model_is_loaded() -> None:
    """Two GPU tools waiting: the free GPU takes the one it ran last."""
    recipe = pipeline(("neuro", "skull_strip"), ("seg", "segment"))
    lanes = FakeLanes(
        {**NEURO, ("seg", "segment"): "gpu"},
        seconds={"skull_strip": 0.01, "segment": 0.01},
        gpu_stacks={"neuro", "seg"},
    )
    await scheduled(recipe, rows(6), lanes, schedule.Limits(gpu_slots=1, cpu_slots=1, window=6))

    order = [tool for _, tool, *_ in sorted(lanes.calls, key=lambda c: c[3])]
    switches = sum(1 for a, b in itertools.pairwise(order) if a != b)
    assert switches == 1, order  # all skull strips, then all segmentations


async def test_gpu_lanes_are_warmed_once_each() -> None:
    """Every stack with a GPU step has its GPU lane warmed, once."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"), ("seg", "segment"))
    lanes = FakeLanes(
        {**NEURO, ("seg", "segment"): "gpu"},
        gpu_stacks={"neuro", "seg"},
    )
    await scheduled(recipe, rows(3), lanes)
    assert sorted(lanes.warmed) == [("neuro", "gpu0"), ("seg", "gpu0")]


# ── Failures and stopping ────────────────────────────────────────────────────


async def test_a_failed_step_ends_its_row_only() -> None:
    """A failed step ends its row; the other rows run to the end."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    lanes = FakeLanes(NEURO, gpu_stacks={"neuro"}, fail={"/scan2"})
    results, _, items = await scheduled(recipe, rows(5), lanes)

    assert [r.ok for r in results] == [True, True, False, True, True]
    assert len(results[2].steps) == 1 and "failed on /scan2" in (results[2].error or "")
    assert sorted(items) == list(range(5))
    assert not any(p.startswith("/scan2") and t == "register" for p, t, *_ in lanes.calls)


async def test_a_row_that_failed_validation_is_reported_without_a_step() -> None:
    """A row the batch refused is reported failed without running."""
    recipe = pipeline(
        ("neuro", "skull_strip"),
    )
    lanes = FakeLanes(NEURO, gpu_stacks={"neuro"})
    results, steps, items = await scheduled(
        recipe, rows(3), lanes, pre=[None, "missing values for inputs: in_1", None]
    )
    assert [r.ok for r in results] == [True, False, True]
    assert results[1].error == "missing values for inputs: in_1"
    assert all(item != 1 for item, _ in steps)
    assert sorted(items) == [0, 1, 2]


async def test_a_step_refused_before_its_call_takes_no_slot() -> None:
    """A placeholder nothing bound fails the step before it is called, as sequentially."""
    recipe = pipeline(
        ("neuro", "skull_strip"),
    )
    recipe.steps[0].arguments["extra"] = "{{step9.nothing}}"
    lanes = FakeLanes(NEURO, gpu_stacks={"neuro"})
    results, _, _ = await scheduled(recipe, rows(2), lanes)
    assert [r.ok for r in results] == [False, False]
    assert "unresolved placeholders: step9.nothing" in (results[0].error or "")
    assert lanes.calls == []


async def test_a_call_that_raises_is_a_failed_step() -> None:
    """A call that raises (a dead stack) fails that row's step, nothing else."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))

    class Raising(FakeLanes):
        async def call(
            self, server: str, lane: str, tool: str, args: JsonDict
        ) -> tuple[bool, JsonDict, str | None]:
            """Take the tool's time, record the call, answer from the path."""
            if tool == "register" and "/scan1" in str(args["input_path"]):
                raise RuntimeError("stack died")
            return await super().call(server, lane, tool, args)

    results, _, _ = await scheduled(recipe, rows(3), Raising(NEURO, gpu_stacks={"neuro"}))
    assert [r.ok for r in results] == [True, False, True]
    assert results[1].error == "stack died"


async def test_stopping_cancels_every_step_in_flight() -> None:
    """Cancelling the batch cancels every running call and frees every slot."""
    recipe = pipeline(("neuro", "skull_strip"), ("neuro", "register"))
    lanes = FakeLanes(NEURO, seconds={"skull_strip": 0.05, "register": 5.0}, gpu_stacks={"neuro"})
    task = asyncio.create_task(scheduled(recipe, rows(6), lanes, schedule.Limits(cpu_slots=2)))
    await asyncio.sleep(0.3)  # a few registrations are running by now
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert lanes.cancelled >= 2
    assert lanes.running == {"gpu": 0, "cpu": 0}


async def test_a_stack_that_does_not_start_fails_the_rows_through_run_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_batch fails every row with the reason when a stack does not start."""

    class Broken(FakeLanes):
        async def tools(self, server: str) -> list[mcp_types.Tool]:
            """The tools of *server*, with their declared devices."""
            raise RuntimeError("docker: image not found")

    @asynccontextmanager
    async def broken_lanes(*_a: object, **_k: object) -> AsyncGenerator[schedule.LaneCaller]:
        """Lanes whose stack never starts."""
        yield Broken({})

    monkeypatch.setattr(schedule, "open_lanes", broken_lanes)
    reported: list[int] = []

    async def on_item(item: int, res: replay.ReplayResult) -> None:
        """Record an item."""
        reported.append(item)

    results = await replay.run_batch(
        pipeline(
            ("neuro", "skull_strip"),
        ),
        rows(3),
        servers=[{"name": "neuro", "command": "neuro", "args": []}],
        on_item=on_item,
    )
    assert [r.ok for r in results] == [False, False, False]
    assert "did not start: docker: image not found" in (results[0].error or "")
    assert sorted(reported) == [0, 1, 2]


# ── Devices and launch ───────────────────────────────────────────────────────


def test_tool_device_reads_the_declaration_else_guesses_by_stack() -> None:
    """A declared device wins; else a GPU stack's tools are GPU work."""
    assert schedule.tool_device(_tool("a", "cpu"), gpu_stack=True) == "cpu"
    assert schedule.tool_device(_tool("a", "gpu"), gpu_stack=False) == "gpu"
    assert schedule.tool_device(_tool("a", "tpu"), gpu_stack=False) == "cpu"
    assert schedule.tool_device(_tool("a", None), gpu_stack=True) == "gpu"
    assert schedule.tool_device(None, gpu_stack=False) == "cpu"


def test_a_docker_lane_is_started_warm_and_a_gpu_stack_is_recognised() -> None:
    """A docker lane gets the warm variables as -e flags; its GPU is seen."""
    cfg = {
        "name": "neuro",
        "command": "/usr/bin/docker",
        "args": ["run", "--rm", "-i", "--device", "nvidia.com/gpu=1", "ghcr.io/medmcp/neuro:main"],
    }
    lanes = schedule.Lanes([cfg])
    spec = lanes.spec("neuro")
    assert spec.args[:5] == [
        "run",
        "-e",
        "MEDMCP_WARM_WORKERS=1",
        "-e",
        "MEDMCP_HDBET_PERSIST=1",
    ]
    assert spec.args[-1] == "ghcr.io/medmcp/neuro:main"
    assert spec.gpu and lanes.has_gpu("neuro")
    assert spec.env["MEDMCP_WARM_WORKERS"] == "1"


def test_limits_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limits follow the environment, with floors and defaults."""
    assert schedule.Limits.from_env() == schedule.Limits(gpu_slots=1, cpu_slots=2, window=0)
    assert schedule.Limits().rows_in_flight == 6
    monkeypatch.setenv("MEDMCP_REPLAY_GPU_SLOTS", "2")
    monkeypatch.setenv("MEDMCP_REPLAY_CPU_SLOTS", "0")  # floors at one
    monkeypatch.setenv("MEDMCP_REPLAY_WINDOW", "x")  # not a number: the default
    assert schedule.Limits.from_env() == schedule.Limits(gpu_slots=2, cpu_slots=1, window=0)
    monkeypatch.setenv("MEDMCP_REPLAY_SCHEDULER", "off")
    assert not schedule.enabled()


# ── Real stack processes ─────────────────────────────────────────────────────


def _real_servers() -> list[JsonDict]:
    return [
        {
            "name": "fake",
            "command": sys.executable,
            "args": [str(FAKE_STACK_SERVER)],
            "gpu": True,
        }
    ]


async def test_real_lanes_run_cpu_steps_side_by_side_and_keep_the_gpu_lane_warm(
    tmp_path: Path,
) -> None:
    """Over real stack processes: CPU tools run side by side, GPU steps in one warm process.

    The tools block like real ones, so the CPU steps overlap only because each runs
    on a lane of its own; every GPU step runs in the one GPU process, warmed once and
    started with the warm variable.
    """
    recipe = Recipe(
        name="wf",
        description="d",
        inputs=[WorkflowInput(name="in_1", example="/x")],
        steps=[
            RecipeStep(
                server="fake",
                tool="gpu_work",
                arguments={"path": "{{in_1}}", "seconds": 0.2},
                produces={"out": "step1.out"},
            ),
            RecipeStep(
                server="fake",
                tool="cpu_work",
                arguments={"path": "{{step1.out}}", "seconds": 0.8},
                produces={"out": "step2.out"},
            ),
        ],
    )
    runs = [{"in_1": str(tmp_path / f"s{i}")} for i in range(4)]
    async with schedule.open_lanes(_real_servers()) as lanes:
        began = time.monotonic()
        results = await schedule.run_rows(
            recipe, runs, [None] * 4, lanes=lanes, limits=schedule.Limits(cpu_slots=2)
        )
        took = time.monotonic() - began

    assert all(r.ok for r in results), [r.error for r in results]
    gpu_out = [r.steps[0].output or {} for r in results]
    cpu_out = [r.steps[1].output or {} for r in results]
    assert len({o["pid"] for o in gpu_out}) == 1  # one GPU process, its model kept
    assert {o["warm"] for o in gpu_out} == {"1"} and {o["warmups"] for o in gpu_out} == {1}
    assert len({o["pid"] for o in cpu_out}) == 2  # two CPU lanes
    assert [o["out"] for o in cpu_out] == [f"{r['in_1']}.gpu.cpu" for r in runs]
    # Sequentially 4 x (0.2 + 0.8) = 4 s of tool time; two CPU lanes beside the GPU
    # lane take about half (plus process start-up).
    assert took < 3.6, f"{took:.1f}s"


async def test_a_lane_whose_process_dies_is_started_again(tmp_path: Path) -> None:
    """A lane whose process died is started again on its next call."""
    async with schedule.open_lanes(_real_servers()) as lanes:
        with pytest.raises(Exception):  # noqa: B017 - the transport error, whichever it is
            await lanes.call("fake", "cpu0", "crash", {})
        ok, out, _ = await lanes.call("fake", "cpu0", "echo", {"text": "again"})
    assert ok and out == {"text": "again"}
