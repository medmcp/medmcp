"""Tests for the deterministic workflow replay engine."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import mcp.types as mcp_types
import pytest

from medmcp import replay
from medmcp.workflow import Recipe, RecipeStep, StackRequirement, WorkflowInput

from ._pool import FAKE_STACK_SERVER
from ._recipes import McpCallerFactory, neuro_servers, two_step_recipe

JsonDict = dict[str, Any]


# ── placeholder resolution ────────────────────────────────────────────────────


class TestResolveValue:
    """resolve_value substitutes {{ref}} placeholders, preserving types."""

    def test_exact_match_preserves_type(self) -> None:
        """A whole-string placeholder yields the bound value with its type."""
        assert replay.resolve_value("{{in_1}}", {"in_1": "/data/x.nii"}) == "/data/x.nii"
        assert replay.resolve_value("{{n}}", {"n": 5}) == 5
        assert replay.resolve_value("{{flag}}", {"flag": True}) is True

    def test_embedded_substitutes_as_text(self) -> None:
        """A placeholder inside a larger string is replaced as text."""
        assert replay.resolve_value("--out {{step1.path}}", {"step1.path": "/o"}) == "--out /o"

    def test_unknown_ref_left_verbatim(self) -> None:
        """An unbound ref is left untouched so callers can detect it."""
        assert replay.resolve_value("{{missing}}", {}) == "{{missing}}"

    def test_recurses_into_dict_and_list(self) -> None:
        """Nested structures are resolved element-by-element."""
        out = replay.resolve_value(
            {"a": "{{in_1}}", "b": ["{{in_2}}", "lit"]}, {"in_1": "X", "in_2": "Y"}
        )
        assert out == {"a": "X", "b": ["Y", "lit"]}

    def test_non_string_passthrough(self) -> None:
        """Non-placeholder scalars pass through unchanged."""
        assert replay.resolve_value(42, {}) == 42


def test_resolve_arguments() -> None:
    """resolve_arguments resolves each value against the bindings."""
    args = {"input_path": "{{in_1}}", "device": "cuda", "n": "{{k}}"}
    assert replay.resolve_arguments(args, {"in_1": "/p", "k": 3}) == {
        "input_path": "/p",
        "device": "cuda",
        "n": 3,
    }


def test_unresolved_refs() -> None:
    """unresolved_refs reports placeholders still present anywhere in a value."""
    assert replay.unresolved_refs({"a": "{{x}}", "b": ["lit", "{{y}}"]}) == {"x", "y"}
    assert replay.unresolved_refs({"a": "done"}) == set()


# ── tool-result interpretation ────────────────────────────────────────────────


def _result(
    *, text: str = "", structured: JsonDict | None = None, is_error: bool = False
) -> mcp_types.CallToolResult:
    content: list[mcp_types.ContentBlock] = []
    if text:
        content.append(mcp_types.TextContent(type="text", text=text))
    return mcp_types.CallToolResult(content=content, structuredContent=structured, isError=is_error)


class TestExtractStructured:
    """extract_structured prefers structuredContent, falls back to text parsing."""

    def test_prefers_structured_content(self) -> None:
        """A protocol structuredContent dict is returned directly."""
        res = _result(structured={"brain_path": "/b.nii"})
        assert replay.extract_structured(res) == {"brain_path": "/b.nii"}

    def test_parses_json_text(self) -> None:
        """A JSON dict text block (FastMCP's default) is parsed."""
        res = _result(text='{"brain_path": "/b.nii", "device": "cuda"}')
        assert replay.extract_structured(res) == {"brain_path": "/b.nii", "device": "cuda"}

    def test_unwraps_result_envelope(self) -> None:
        """A lone {'result': {...}} structuredContent envelope is unwrapped."""
        res = _result(structured={"result": {"brain_path": "/b.nii"}})
        assert replay.extract_structured(res) == {"brain_path": "/b.nii"}

    def test_falls_back_to_text_blob(self) -> None:
        """A 'structured: {...}' text blob is parsed when no JSON/structuredContent."""
        res = _result(text="ok: True\nstructured: {'brain_path': '/b.nii'}")
        assert replay.extract_structured(res) == {"brain_path": "/b.nii"}

    def test_empty_when_nothing_parseable(self) -> None:
        """Plain text with no structured blob yields an empty dict."""
        assert replay.extract_structured(_result(text="done")) == {}


class TestResultFailed:
    """_result_failed flags protocol errors and known failure markers."""

    def test_protocol_error_flag(self) -> None:
        """The MCP isError flag marks a failure."""
        assert replay._result_failed(_result(is_error=True)) is True

    def test_ok_false_marker(self) -> None:
        """An 'ok: False' marker in the text marks a failure."""
        assert replay._result_failed(_result(text="ok: False")) is True

    def test_returncode_marker(self) -> None:
        """A 'returncode: 1' marker in the text marks a failure."""
        assert replay._result_failed(_result(text="returncode: 1")) is True

    def test_success(self) -> None:
        """A clean 'ok: True' result is not a failure."""
        assert replay._result_failed(_result(text="ok: True")) is False


# ── validation ────────────────────────────────────────────────────────────────


def _recipe(steps: list[RecipeStep], inputs: list[WorkflowInput] | None = None) -> Recipe:
    return Recipe(name="wf", description="d", inputs=inputs or [], steps=steps)


class TestValidate:
    """validate catches anything that would make a replay impossible."""

    def test_ok(self) -> None:
        """A recipe with all inputs and an installed stack validates clean."""
        recipe = _recipe(
            [RecipeStep(server="medmcp-neuro", tool="skull_strip", arguments={"p": "{{in_1}}"})],
            inputs=[WorkflowInput(name="in_1", example="/x.nii")],
        )
        assert replay.validate(recipe, {"in_1": "/y.nii"}, neuro_servers()) is None

    def test_missing_input(self) -> None:
        """A declared input with no supplied value is reported."""
        recipe = _recipe(
            [RecipeStep(server="medmcp-neuro", tool="t", arguments={})],
            inputs=[WorkflowInput(name="in_1", example="/x")],
        )
        msg = replay.validate(recipe, {}, neuro_servers())
        assert msg is not None and "in_1" in msg

    def test_builtin_step_rejected(self) -> None:
        """A builtin (non-MCP) step makes the recipe non-replayable."""
        recipe = _recipe([RecipeStep(server="builtin", tool="bash", arguments={})])
        msg = replay.validate(recipe, {}, neuro_servers())
        assert msg is not None and "built-in" in msg

    def test_missing_stack(self) -> None:
        """A step needing an uninstalled stack is reported."""
        recipe = _recipe([RecipeStep(server="medmcp-cardiac", tool="t", arguments={})])
        msg = replay.validate(recipe, {}, neuro_servers())
        assert msg is not None and "medmcp-cardiac" in msg

    def test_missing_stack_message_names_the_pin(self) -> None:
        """The missing-stack message names the image/version from requires."""
        recipe = Recipe(
            name="wf",
            description="d",
            inputs=[],
            steps=[RecipeStep(server="medmcp-cardiac", tool="t", arguments={})],
            requires=[
                StackRequirement(stack="medmcp-cardiac", image="ghcr.io/medmcp/cardiac:main")
            ],
        )
        msg = replay.validate(recipe, {}, neuro_servers())
        assert msg is not None
        assert "medmcp-cardiac" in msg and "ghcr.io/medmcp/cardiac:main" in msg

    def test_no_steps(self) -> None:
        """A recipe with no steps has nothing to replay."""
        msg = replay.validate(_recipe([]), {}, neuro_servers())
        assert msg is not None and "no replayable steps" in msg


# ── execution / chaining ──────────────────────────────────────────────────────
async def test_replay_chains_outputs_to_later_steps() -> None:
    """A produced output is bound and substituted into a later step's argument."""
    calls: list[tuple[str, str, JsonDict]] = []

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        calls.append((server, tool, args))
        if tool == "skull_strip":
            return True, {"brain_path": "/new_brain.nii"}, None
        return True, {"registered_path": "/new_mni.nii"}, None

    result = await replay.replay_with_caller(two_step_recipe(), {"in_1": "/new.nii"}, caller=caller)

    assert result.ok is True
    assert calls[0][2]["input_path"] == "/new.nii"  # in_1 bound
    assert calls[1][2]["input_path"] == "/new_brain.nii"  # step1 output fed forward
    assert result.steps[1].produced == {"step2.registered_path": "/new_mni.nii"}


async def test_replay_aborts_on_failed_step() -> None:
    """A failed step stops the run; later steps never execute."""
    calls: list[str] = []

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        calls.append(tool)
        return False, {}, "boom"

    result = await replay.replay_with_caller(two_step_recipe(), {"in_1": "/new.nii"}, caller=caller)

    assert result.ok is False
    assert calls == ["skull_strip"]  # second step never ran
    assert result.steps[0].ok is False
    assert "boom" in (result.error or "")


async def test_replay_aborts_on_unresolved_placeholder() -> None:
    """A step whose output never arrived leaves a later ref unresolved → abort."""

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        # skull_strip succeeds but produces nothing, so {{step1.brain_path}} stays unbound.
        return True, {}, None

    result = await replay.replay_with_caller(two_step_recipe(), {"in_1": "/new.nii"}, caller=caller)

    assert result.ok is False
    assert result.steps[1].ok is False
    assert "unresolved" in (result.steps[1].error or "")


class TestPathsOutside:
    """paths_outside finds argument strings that leave the workspace."""

    def test_inside_relative_and_plain_values_pass(self, tmp_path: Path) -> None:
        """Workspace paths, relative paths and non-path values are left alone."""
        args = {"input_path": str(tmp_path / "a.nii"), "out": "sub/b.nii", "mode": "fast", "n": 3}
        assert replay.paths_outside(args, tmp_path) == []

    def test_absolute_dotdot_and_home_are_found(self, tmp_path: Path) -> None:
        """Absolute, ``..`` and ``~`` escapes are reported, nested ones too; URLs are not."""
        args = {
            "output_dir": "/etc",
            "nested": [{"p": f"{tmp_path}/../x"}],
            "home": "~/.ssh/id_rsa",
            "url": "https://example.org/a/../b",
        }
        found = replay.paths_outside(args, tmp_path)
        assert found == ["/etc", f"{tmp_path}/../x", "~/.ssh/id_rsa"]


async def test_replay_refuses_a_step_that_leaves_the_workspace(tmp_path: Path) -> None:
    """A recipe constant pointing outside fails the step before the tool is called."""
    called: list[str] = []

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        called.append(tool)
        return True, {"brain_path": str(tmp_path / "brain.nii")}, None

    recipe = two_step_recipe()
    recipe.steps[0].arguments["output_dir"] = "/home/someone/.ssh"
    result = await replay.replay_with_caller(
        recipe, {"in_1": str(tmp_path / "t1.nii")}, caller=caller, confine_to=tmp_path
    )
    assert result.ok is False
    assert called == []
    assert "outside the workspace: /home/someone/.ssh" in (result.error or "")


async def test_on_step_callback_invoked_per_step() -> None:
    """on_step fires once per executed step."""
    seen: list[int] = []

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        return True, {"brain_path": "/b", "registered_path": "/r"}, None

    async def on_step(sr: replay.StepResult) -> None:
        seen.append(sr.index)

    await replay.replay_with_caller(
        two_step_recipe(), {"in_1": "/x"}, caller=caller, on_step=on_step
    )
    assert seen == [1, 2]


# ── batch replay (run_batch) ──────────────────────────────────────────────────


def _fake_mcp_caller(caller: replay.ToolCaller, spawns: list[int]) -> McpCallerFactory:
    """A drop-in for ``replay.mcp_caller`` that counts spawns and yields *caller*."""

    @contextlib.asynccontextmanager
    async def _cm(*_args: object, **_kwargs: object) -> AsyncGenerator[replay.ToolCaller]:
        spawns[0] += 1
        yield caller

    return _cm


async def test_run_batch_spawns_stacks_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A batch reuses one mcp_caller — the stacks are spawned a single time."""
    spawns = [0]

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        return True, {"brain_path": "/b", "registered_path": "/r"}, None

    monkeypatch.setattr(replay, "mcp_caller", _fake_mcp_caller(caller, spawns))

    runs = [{"in_1": f"/scan{i}.nii"} for i in range(3)]
    results = await replay.run_batch(two_step_recipe(), runs, servers=neuro_servers())

    assert spawns[0] == 1
    assert [r.ok for r in results] == [True, True, True]


async def test_run_batch_failed_item_does_not_stop_others(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One item's failure is isolated; the rest still run on the shared stacks."""
    spawns = [0]

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        if "scan1" in str(args.get("input_path", "")):
            return False, {}, "boom"
        return True, {"brain_path": "/b", "registered_path": "/r"}, None

    monkeypatch.setattr(replay, "mcp_caller", _fake_mcp_caller(caller, spawns))

    runs = [{"in_1": "/scan0.nii"}, {"in_1": "/scan1.nii"}, {"in_1": "/scan2.nii"}]
    results = await replay.run_batch(two_step_recipe(), runs, servers=neuro_servers())

    assert spawns[0] == 1  # still one shared spawn despite the mid-batch failure
    assert [r.ok for r in results] == [True, False, True]
    assert "boom" in (results[1].error or "")


async def test_run_batch_isolates_validation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An item missing its inputs fails validation without running; others run."""
    spawns = [0]

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        return True, {"brain_path": "/b", "registered_path": "/r"}, None

    monkeypatch.setattr(replay, "mcp_caller", _fake_mcp_caller(caller, spawns))

    runs = [{"in_1": "/a.nii"}, {}, {"in_1": "/c.nii"}]
    results = await replay.run_batch(two_step_recipe(), runs, servers=neuro_servers())

    assert [r.ok for r in results] == [True, False, True]
    assert "missing" in (results[1].error or "")
    assert results[1].steps == []  # never ran a step


@pytest.mark.parametrize("scheduled", [True, False])
async def test_run_batch_streams_item_indexed_callbacks(
    monkeypatch: pytest.MonkeyPatch, scheduled: bool
) -> None:
    """on_step / on_item fire tagged with the item's index in runs; a row's steps in order.

    Sequentially the rows also come one after the other; scheduled they may interleave.
    """
    if not scheduled:
        monkeypatch.setenv("MEDMCP_REPLAY_SCHEDULER", "0")
    spawns = [0]

    async def caller(server: str, tool: str, args: JsonDict) -> tuple[bool, JsonDict, str | None]:
        return True, {"brain_path": "/b", "registered_path": "/r"}, None

    monkeypatch.setattr(replay, "mcp_caller", _fake_mcp_caller(caller, spawns))

    steps: list[tuple[int, int]] = []
    items: list[int] = []

    async def on_step(item: int, sr: replay.StepResult) -> None:
        steps.append((item, sr.index))

    async def on_item(item: int, res: replay.ReplayResult) -> None:
        items.append(item)

    runs = [{"in_1": "/a.nii"}, {"in_1": "/b.nii"}]
    await replay.run_batch(
        two_step_recipe(), runs, servers=neuro_servers(), on_step=on_step, on_item=on_item
    )

    assert sorted(steps) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    for item in (0, 1):
        assert [i for it, i in steps if it == item] == [1, 2]
    assert sorted(items) == [0, 1]
    if not scheduled:
        assert steps == [(0, 1), (0, 2), (1, 1), (1, 2)]
        assert items == [0, 1]


async def test_mcp_caller_respawns_after_transport_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transport error evicts the dead session; the next call spawns a fresh one."""
    spawns = [0]
    calls = [0]

    @contextlib.asynccontextmanager
    async def fake_stdio_client(_params: object) -> AsyncGenerator[tuple[None, None]]:
        spawns[0] += 1
        yield (None, None)

    class FakeSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None: ...

        async def __aenter__(self) -> FakeSession:
            return self

        async def __aexit__(self, *_args: object) -> None: ...

        async def initialize(self) -> None: ...

        async def call_tool(
            self, tool: str, args: JsonDict, read_timeout_seconds: object = None
        ) -> mcp_types.CallToolResult:
            calls[0] += 1
            if calls[0] == 1:
                raise ConnectionError("server died")
            return _result(structured={"brain_path": "/b"})

    monkeypatch.setattr(replay, "stdio_client", fake_stdio_client)
    monkeypatch.setattr(replay, "ClientSession", FakeSession)

    async with replay.mcp_caller(neuro_servers()) as call:
        with pytest.raises(ConnectionError):
            await call("medmcp-neuro", "skull_strip", {})  # crash → session evicted
        outcome = await call("medmcp-neuro", "skull_strip", {})  # fresh server, succeeds

    assert spawns[0] == 2  # the dead server was re-spawned, not reused
    assert outcome == (True, {"brain_path": "/b"}, None)


async def test_mcp_caller_shuts_down_two_live_servers() -> None:
    """Two real stdio servers in one run close without a stray CancelledError."""
    servers: list[JsonDict] = [
        {"name": name, "command": sys.executable, "args": [str(FAKE_STACK_SERVER)]}
        for name in ("first", "second")
    ]
    async with replay.mcp_caller(servers) as call:
        for name in ("first", "second"):
            ok, _, error = await call(name, "echo", {"text": name})
            assert ok, error


# ── derived {{dir(...)}} references ──────────────────────────────────────────


def test_resolves_a_derived_directory() -> None:
    """`{{dir(ref)}}` is the folder holding whatever `ref` resolves to."""
    bindings = {"in_1": "/data/subj_09/t1.nii.gz"}
    args = {"input_path": "{{in_1}}", "output_dir": "{{dir(in_1)}}"}
    assert replay.resolve_arguments(args, bindings) == {
        "input_path": "/data/subj_09/t1.nii.gz",
        "output_dir": "/data/subj_09",
    }


def test_derived_directory_follows_the_new_input() -> None:
    """The point of deriving it: outputs land beside the file being replayed on."""
    args = {"output_dir": "{{dir(in_1)}}"}
    assert replay.resolve_arguments(args, {"in_1": "/other/subj_42/scan.nii.gz"}) == {
        "output_dir": "/other/subj_42"
    }


def test_derived_directory_substitutes_inside_a_larger_string() -> None:
    """A derived ref works embedded in text, not just as a whole value."""
    args = {"note": "writing to {{dir(in_1)}}/derivatives"}
    assert replay.resolve_arguments(args, {"in_1": "/data/s/t1.nii.gz"}) == {
        "note": "writing to /data/s/derivatives"
    }


def test_unresolvable_derived_ref_is_left_verbatim() -> None:
    """Left intact so unresolved_refs still reports it rather than silently emptying."""
    args = {"output_dir": "{{dir(nope)}}"}
    assert replay.resolve_arguments(args, {"in_1": "/data/x.nii.gz"}) == args
    assert "dir(nope)" in replay.unresolved_refs(args)


def test_default_fills_an_unbound_input() -> None:
    """An input left blank takes its derived default."""
    recipe = Recipe(
        name="w",
        description="",
        inputs=[
            WorkflowInput(name="in_1", example="/a/t1.nii.gz"),
            WorkflowInput(name="in_2", example="/a", default="{{dir(in_1)}}"),
        ],
    )
    assert replay.apply_input_defaults(recipe, {"in_1": "/b/scan.nii.gz"}) == {
        "in_1": "/b/scan.nii.gz",
        "in_2": "/b",
    }


def test_explicit_value_beats_the_default() -> None:
    """The default saves typing; it must never override a stated destination."""
    recipe = Recipe(
        name="w",
        description="",
        inputs=[
            WorkflowInput(name="in_1", example="/a/t1.nii.gz"),
            WorkflowInput(name="in_2", example="/a", default="{{dir(in_1)}}"),
        ],
    )
    bound = replay.apply_input_defaults(recipe, {"in_1": "/b/scan.nii.gz", "in_2": "/exports"})
    assert bound["in_2"] == "/exports"


def test_default_with_an_unbound_anchor_stays_missing() -> None:
    """Half-resolved is worse than absent: validate must still report it."""
    recipe = Recipe(
        name="w",
        description="",
        inputs=[
            WorkflowInput(name="in_1", example="/a/t1.nii.gz"),
            WorkflowInput(name="in_2", example="/a", default="{{dir(in_1)}}"),
        ],
    )
    assert replay.apply_input_defaults(recipe, {}) == {}
    error = replay.validate(recipe, {}, [])
    assert error is not None and "in_1" in error and "in_2" in error


def test_validate_accepts_an_input_covered_by_its_default() -> None:
    """A defaulted input must not be reported as missing."""
    recipe = Recipe(
        name="w",
        description="",
        inputs=[
            WorkflowInput(name="in_1", example="/a/t1.nii.gz"),
            WorkflowInput(name="in_2", example="/a", default="{{dir(in_1)}}"),
        ],
        steps=[RecipeStep(server="s", tool="t", arguments={"p": "{{in_2}}"})],
    )
    assert replay.validate(recipe, {"in_1": "/b/scan.nii.gz"}, [{"name": "s"}]) is None


def test_blank_optional_input_still_takes_its_default() -> None:
    """The regression that made replays write nowhere.

    The run form posts every field it rendered, so an input deliberately left
    empty arrives as "". Treating that as bound skipped the default and sent an
    empty output_dir to the tool, which wrote relative to its own working
    directory — outside the workspace. The run reported success and no files
    appeared.
    """
    recipe = Recipe(
        name="w",
        description="",
        inputs=[
            WorkflowInput(name="in_1", example="/a/t1.nii.gz"),
            WorkflowInput(name="in_2", example="/a", default="{{dir(in_1)}}"),
        ],
        steps=[
            RecipeStep(
                server="s",
                tool="t",
                arguments={"input_path": "{{in_1}}", "output_dir": "{{in_2}}"},
            )
        ],
    )
    posted = {"in_1": "/data/subj_42/scan.nii.gz", "in_2": ""}
    bound = replay.apply_input_defaults(recipe, posted)

    assert bound["in_2"] == "/data/subj_42"
    assert replay.resolve_arguments(recipe.steps[0].arguments, bound)["output_dir"] == (
        "/data/subj_42"
    )


def test_blank_required_input_is_reported_missing() -> None:
    """A blank with no default must fail loudly, not run with an empty argument."""
    recipe = Recipe(
        name="w",
        description="",
        inputs=[WorkflowInput(name="in_1", example="/a/t1.nii.gz")],
        steps=[RecipeStep(server="s", tool="t", arguments={"p": "{{in_1}}"})],
    )
    error = replay.validate(recipe, {"in_1": "   "}, [{"name": "s"}])
    assert error is not None and "in_1" in error


# ── an output can never be an input ──────────────────────────────────────────

CallerResult = tuple[bool, dict[str, Any], str | None]


def _reorient_recipe() -> Recipe:
    """One tool that reads ``in_1`` and writes the file ``in_2``."""
    return Recipe(
        name="reorient",
        description="d",
        inputs=[
            WorkflowInput(name="in_1", example="/ws/a/scan.nii.gz"),
            WorkflowInput(name="in_2", example="/ws/out/scan_RAS.nii.gz"),
        ],
        steps=[
            RecipeStep(
                server="medmcp-neuro",
                tool="reorient",
                arguments={"input_path": "{{in_1}}", "output_path": "{{in_2}}"},
                produces={"output_path": "step1.output_path"},
            )
        ],
    )


def _folder_recipe() -> Recipe:
    """One tool that reads ``in_1`` and writes into the folder ``in_2``."""
    return Recipe(
        name="seg",
        description="d",
        inputs=[
            WorkflowInput(name="in_1", example="/ws/a/scan.nii.gz"),
            WorkflowInput(name="in_2", example="/ws/a", default="{{dir(in_1)}}"),
        ],
        steps=[
            RecipeStep(
                server="medmcp-neuro",
                tool="segment",
                arguments={"input_path": "{{in_1}}", "output_dir": "{{in_2}}"},
            )
        ],
    )


class TestOutputCollision:
    """A binding that would write over what it reads is refused, not warned about."""

    def test_output_file_equal_to_the_input_is_refused(self) -> None:
        """The binding that prompted the check: output_path bound to the scan."""
        same = {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a/scan.nii.gz"}
        reason = replay.output_collision(_reorient_recipe(), same)
        assert reason is not None and "overwrite its own input" in reason
        assert replay.validate(_reorient_recipe(), same, neuro_servers()) == reason

    def test_spelling_differences_do_not_hide_the_collision(self, tmp_path: Path) -> None:
        """A relative path and ``..`` name the same file as the absolute one."""
        binding = {"in_1": "a/scan.nii.gz", "in_2": str(tmp_path / "b" / ".." / "a/scan.nii.gz")}
        assert replay.output_collision(_reorient_recipe(), binding, base=tmp_path) is not None

    def test_parent_and_child_file_collisions_are_refused(self) -> None:
        """An output beneath an input file, or an output file that holds the input."""
        beneath = {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a/scan.nii.gz/out.nii.gz"}
        assert "beneath the input file" in (
            replay.output_collision(_reorient_recipe(), beneath) or ""
        )
        holder = {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a"}
        assert "folder" in (replay.output_collision(_reorient_recipe(), holder) or "")

    def test_a_distinct_output_file_is_fine(self) -> None:
        """Next to the input under another name is the normal case."""
        ok = {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a/scan_RAS.nii.gz"}
        assert replay.output_collision(_reorient_recipe(), ok) is None

    def test_an_output_folder_may_hold_the_input(self) -> None:
        """``output_dir`` defaulting to the scan's folder stays allowed."""
        assert replay.output_collision(_folder_recipe(), {"in_1": "/ws/a/scan.nii.gz"}) is None
        on_file = {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a/scan.nii.gz"}
        assert replay.output_collision(_folder_recipe(), on_file) is not None

    def test_two_items_writing_one_file_are_both_refused(self) -> None:
        """Neither item of a pair that shares an output file may run."""
        runs = [
            {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/out/r.nii.gz"},
            {"in_1": "/ws/b/scan.nii.gz", "in_2": "/ws/out/r.nii.gz"},
            {"in_1": "/ws/c/scan.nii.gz", "in_2": "/ws/out/c.nii.gz"},
        ]
        clashes = replay.batch_output_collisions(_reorient_recipe(), runs)
        assert sorted(clashes) == [0, 1]
        assert "item 2" in clashes[0] and "item 1" in clashes[1]

    def test_a_shared_folder_collides_only_for_equally_named_inputs(self) -> None:
        """Same folder and same file name: one result would replace the other."""
        same_names = [
            {"in_1": "/ws/p1/FLAIR.nii.gz", "in_2": "/ws/out"},
            {"in_1": "/ws/p2/FLAIR.nii.gz", "in_2": "/ws/out"},
        ]
        assert sorted(replay.batch_output_collisions(_folder_recipe(), same_names)) == [0, 1]
        flat = [{"in_1": "/ws/scans/s1.nii.gz"}, {"in_1": "/ws/scans/s2.nii.gz"}]
        assert replay.batch_output_collisions(_folder_recipe(), flat) == {}

    async def test_run_batch_refuses_colliding_items_and_runs_the_rest(self) -> None:
        """The engine itself refuses, whatever the caller previewed."""
        called: list[JsonDict] = []

        async def caller(server: str, tool: str, args: JsonDict) -> CallerResult:
            called.append(args)
            return True, {"output_path": args["output_path"]}, None

        @contextlib.asynccontextmanager
        async def factory(*_a: object, **_k: object) -> AsyncGenerator[replay.ToolCaller]:
            yield caller

        runs = [
            {"in_1": "/ws/a/scan.nii.gz", "in_2": "/ws/a/scan.nii.gz"},
            {"in_1": "/ws/b/scan.nii.gz", "in_2": "/nonexistent-root/out/b.nii.gz"},
        ]
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(replay, "mcp_caller", factory)
            results = await replay.run_batch(_reorient_recipe(), runs, servers=neuro_servers())
        assert [r.ok for r in results] == [False, True]
        assert "overwrite its own input" in (results[0].error or "")
        assert [c["input_path"] for c in called] == ["/ws/b/scan.nii.gz"]


class TestOutputFolders:
    """The run makes the folders its outputs need."""

    async def test_missing_output_folders_are_created(self, tmp_path: Path) -> None:
        """A file output gets its parent, a folder output is made itself."""
        recipe = Recipe(
            name="w",
            description="d",
            inputs=[],
            steps=[
                RecipeStep(
                    server="medmcp-neuro",
                    tool="t",
                    arguments={
                        "output_path": str(tmp_path / "out" / "7" / "x.nii.gz"),
                        "output_dir": "results/7",
                    },
                )
            ],
        )

        async def caller(server: str, tool: str, args: JsonDict) -> CallerResult:
            assert (tmp_path / "out" / "7").is_dir()
            assert (tmp_path / "results" / "7").is_dir()
            return True, {}, None

        result = await replay.replay_with_caller(recipe, {}, caller=caller, confine_to=tmp_path)
        assert result.ok

    def test_nothing_is_created_outside_the_workspace(self, tmp_path: Path) -> None:
        """A path that leaves the confinement is left alone (the step is refused anyway)."""
        outside = tmp_path / "elsewhere" / "x.nii.gz"
        workspace = tmp_path / "ws"
        workspace.mkdir()
        replay.ensure_output_folders(
            {"output_path": "{{in_1}}"}, {"output_path": str(outside)}, confine_to=workspace
        )
        assert not outside.parent.exists()
