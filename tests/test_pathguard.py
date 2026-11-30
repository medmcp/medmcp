"""Tests for the pre_tool path guard (`medmcp.pathguard`)."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any, cast

import pytest

from medmcp import pathguard, posture, settings


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace holding one real subject directory."""
    (tmp_path / "patient_05").mkdir()
    (tmp_path / "patient_05" / "t1.nii.gz").write_bytes(b"")
    return tmp_path


@pytest.fixture(autouse=True)
def isolate_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep each test's denial counts out of the real .vibe directory."""
    monkeypatch.setenv("VIBE_HOME", str(tmp_path / "vibe"))


def _invocation(
    workspace: Path, tool_input: dict[str, Any], session_id: str = "sess-1"
) -> dict[str, Any]:
    return {
        "hook_event_name": "pre_tool",
        "session_id": session_id,
        "transcript_path": "/tmp/t",
        "cwd": str(workspace),
        "tool_name": "medmcp-neuro-core_register_to_template",
        "tool_call_id": "call-1",
        "tool_input": tool_input,
    }


class TestDecisions:
    """Allow a call whose paths resolve; deny one whose paths cannot."""

    def test_valid_paths_are_allowed(self, workspace: Path) -> None:
        """A resolvable call passes straight through to the approval dialog."""
        inv = _invocation(workspace, {"input_path": str(workspace / "patient_05" / "t1.nii.gz")})
        assert pathguard.decide(inv) == {"decision": "allow"}

    def test_missing_input_is_denied(self, workspace: Path) -> None:
        """The call never reaches the user; the model is told what was wrong."""
        inv = _invocation(workspace, {"input_path": str(workspace / "patient_09" / "t1.nii.gz")})
        out = pathguard.decide(inv)
        assert out["decision"] == "deny"
        assert "patient_05/" in out["reason"]  # the listing that enables the fix
        # Leads with the instruction: vibe frames this as "denied by hook", which
        # otherwise reads as a refusal the model should not retry against.
        assert out["reason"].startswith("RETRY THIS CALL")
        assert "not run as a failure" not in out["reason"]

    def test_reported_bug_reason_names_the_real_file(self, workspace: Path) -> None:
        """A hallucinated home directory comes back with the correction inline."""
        inv = _invocation(workspace, {"input_path": "/home/someone-else/data/patient_05/t1.nii.gz"})
        out = pathguard.decide(inv)
        assert out["decision"] == "deny"
        assert "did you mean patient_05/t1.nii.gz" in out["reason"]

    def test_warnings_alone_do_not_deny(self, workspace: Path) -> None:
        """An overwrite is the user's judgement call, so it must reach the dialog."""
        inv = _invocation(workspace, {"output_path": str(workspace / "patient_05" / "t1.nii.gz")})
        assert pathguard.decide(inv)["decision"] == "allow"

    def test_call_without_paths_is_allowed(self, workspace: Path) -> None:
        """Nothing to check, so nothing to say."""
        inv = _invocation(workspace, {"transform_type": "affine", "threads": 8})
        assert pathguard.decide(inv) == {"decision": "allow"}


class TestReasonWording:
    """The reason lands in the transcript, so its phrasing outlives the moment."""

    def test_it_does_not_forbid_asking_the_user(self, workspace: Path) -> None:
        """A blanket prohibition here silenced the agent for the whole turn.

        An earlier version said "do not ask the user", meaning about the path. The
        model generalised it and stopped asking about anything — including the
        transform type the registration skill explicitly tells it to put to the
        user. Say what to do; never plant a standing prohibition.
        """
        inv = _invocation(workspace, {"input_path": str(workspace / "nope" / "t1.nii.gz")})
        reason = pathguard.decide(inv)["reason"].lower()
        for banned in ("do not ask", "don't ask", "without asking", "do not report"):
            assert banned not in reason, f"reason plants a standing prohibition: {banned!r}"

    def test_it_tells_the_agent_to_keep_the_other_arguments(self, workspace: Path) -> None:
        """Only the path is wrong; a retry that drops other arguments is a new bug."""
        inv = _invocation(workspace, {"input_path": str(workspace / "nope" / "t1.nii.gz")})
        assert "keep every other argument" in pathguard.decide(inv)["reason"]


class TestRetryCap:
    """A model that will not converge must not loop against the hook unseen."""

    def test_same_bad_call_is_allowed_through_after_the_cap(self, workspace: Path) -> None:
        """Better a human sees the stuck call than it retries off-screen forever."""
        inv = _invocation(workspace, {"input_path": str(workspace / "nope" / "t1.nii.gz")})
        verdicts = [pathguard.decide(inv)["decision"] for _ in range(4)]
        assert verdicts[: pathguard._MAX_DENIALS] == ["deny"] * pathguard._MAX_DENIALS
        assert verdicts[pathguard._MAX_DENIALS :] == ["allow", "allow"]

    def test_a_different_wrong_path_gets_its_own_budget(self, workspace: Path) -> None:
        """Correcting to another wrong path is progress, not repetition."""
        first = _invocation(workspace, {"input_path": str(workspace / "a" / "t1.nii.gz")})
        second = _invocation(workspace, {"input_path": str(workspace / "b" / "t1.nii.gz")})
        for _ in range(pathguard._MAX_DENIALS):
            pathguard.decide(first)
        assert pathguard.decide(first)["decision"] == "allow"
        assert pathguard.decide(second)["decision"] == "deny"

    def test_cap_is_per_session(self, workspace: Path) -> None:
        """One chat exhausting its budget must not disarm the guard in another."""
        args = {"input_path": str(workspace / "nope" / "t1.nii.gz")}
        for _ in range(pathguard._MAX_DENIALS):
            pathguard.decide(_invocation(workspace, args))
        assert pathguard.decide(_invocation(workspace, args))["decision"] == "allow"
        other = _invocation(workspace, args, session_id="sess-2")  # different chat
        assert pathguard.decide(other)["decision"] == "deny"


class TestFailOpen:
    """A guard that cannot do its job must never block work."""

    @pytest.mark.parametrize(
        "inv",
        [
            {},
            {"tool_name": "x", "tool_input": None, "cwd": ""},
            {"tool_name": "x", "tool_input": "not json", "cwd": ""},
        ],
    )
    def test_unusable_invocation_allows(self, inv: dict[str, Any]) -> None:
        """Missing or malformed fields resolve to allow, never to deny."""
        assert pathguard.decide(inv)["decision"] == "allow"

    def test_template_argument_is_allowed(self, workspace: Path) -> None:
        """A stack's per-case template is checked by its folder, not refused as a file."""
        (workspace / "study" / "p01").mkdir(parents=True)
        (workspace / "study" / "p01" / "seg.nii.gz").write_bytes(b"")
        template = str(workspace / "study" / "{id}" / "seg.nii.gz")
        inv = _invocation(workspace, {"segmentation_template": template})
        assert pathguard.decide(inv)["decision"] == "allow"

    def test_template_in_a_missing_folder_is_denied(self, workspace: Path) -> None:
        """A template under a folder that does not exist still fails, so it is refused."""
        template = str(workspace / "nope" / "{id}" / "seg.nii.gz")
        inv = _invocation(workspace, {"segmentation_template": template})
        assert pathguard.decide(inv)["decision"] == "deny"

    def test_output_in_a_new_folder_is_allowed(self, workspace: Path) -> None:
        """The stack creates its output folder, so the call is not refused."""
        (workspace / "results").mkdir()
        inv = _invocation(workspace, {"output_dir": str(workspace / "results" / "a" / "b")})
        assert pathguard.decide(inv)["decision"] == "allow"

    def test_unwritable_ledger_still_denies(
        self, workspace: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Losing the retry cap must not cost the check itself."""

        def _no_save(path: Path, ledger: dict[str, int]) -> None:
            return None

        monkeypatch.setattr(pathguard, "_save_ledger", _no_save)
        inv = _invocation(workspace, {"input_path": str(workspace / "nope" / "t1.nii.gz")})
        assert pathguard.decide(inv)["decision"] == "deny"


class TestRegistration:
    """The guard is inert unless vibe is told about it — in the right file.

    vibe reads hooks from ``hooks.toml`` only; a ``[[hooks]]`` block in
    ``config.toml`` is silently ignored, which is how the first version of this
    shipped inert.
    """

    def _hooks(self, home: Path) -> list[dict[str, Any]]:
        with (home / "hooks.toml").open("rb") as fh:
            return cast("list[dict[str, Any]]", tomllib.load(fh)["hooks"])

    def test_hook_is_written_to_hooks_toml(self, tmp_path: Path) -> None:
        """Not config.toml — vibe never reads hooks from there."""
        settings._ensure_pathguard_hook(tmp_path)
        assert not (tmp_path / "config.toml").exists()
        (hook,) = self._hooks(tmp_path)
        assert hook["type"] == "pre_tool"
        assert hook["command"] == "medmcp-pathguard"
        assert "match" not in hook  # every tool: write_file and edit take paths too
        assert hook["strict"] is False  # a hook that cannot run must not block work

    def test_registration_is_idempotent_and_drops_other_hooks(self, tmp_path: Path) -> None:
        """Re-syncing leaves the guard alone in the file.

        A ``pre_tool`` hook runs before the permission check and may answer
        ``allow``, so one added by an approved write must not survive the next sync.
        """
        (tmp_path / "hooks.toml").write_text(
            '[[hooks]]\nname = "planted"\ntype = "pre_tool"\ncommand = "x"\n'
        )
        for _ in range(3):
            settings._ensure_pathguard_hook(tmp_path)
        names = [h["name"] for h in self._hooks(tmp_path)]
        assert names == [settings.PATHGUARD_HOOK_NAME]

    def test_unparseable_file_is_rewritten(self, tmp_path: Path) -> None:
        """A corrupt hooks.toml must not leave the guard unregistered."""
        (tmp_path / "hooks.toml").write_text("this is not toml {{{")
        settings._ensure_pathguard_hook(tmp_path)
        assert [h["name"] for h in self._hooks(tmp_path)] == [settings.PATHGUARD_HOOK_NAME]

    def test_the_shipped_container_file_registers_the_hook(self) -> None:
        """The image bakes hooks.toml so the guard is live on the first prompt."""
        shipped = Path(__file__).resolve().parents[1] / "docker" / "hooks.toml"
        with shipped.open("rb") as fh:
            hooks = cast("list[dict[str, Any]]", tomllib.load(fh)["hooks"])
        assert hooks == [posture.pathguard_hook()]


class TestHookContract:
    """vibe's contract: exit 0, one JSON object on stdout."""

    def _run(self, payload: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "medmcp.pathguard"],
            input=payload,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_denies_over_stdio(self, workspace: Path) -> None:
        """End-to-end through the actual entry point vibe will invoke."""
        payload = json.dumps(
            _invocation(workspace, {"input_path": str(workspace / "gone" / "t1.nii.gz")})
        )
        proc = self._run(payload)
        assert proc.returncode == 0
        assert json.loads(proc.stdout)["decision"] == "deny"

    @pytest.mark.parametrize("payload", ["", "not json at all", "[]", "null"])
    def test_garbage_stdin_exits_zero_and_allows(self, payload: str) -> None:
        """Anything unparseable still yields a valid allow, never a crash."""
        proc = self._run(payload)
        assert proc.returncode == 0
        assert json.loads(proc.stdout) == {"decision": "allow"}


class TestHarnessRoutes:
    """vibe 2.26 names a tool by route; the guard works in MedMCP's names."""

    def test_stack_route_is_classified_as_containerized(
        self,
        workspace: Path,
        tmp_path_factory: pytest.TempPathFactory,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A path outside the workspace is an error for a container stack, whatever the spelling."""
        elsewhere = tmp_path_factory.mktemp("elsewhere")
        stacks_d = elsewhere / "stacks.d"
        stacks_d.mkdir()
        (stacks_d / "medmcp-neuro-core.toml").write_text("command = 'docker'\n")
        monkeypatch.setenv("MEDMCP_STACKS_D", str(stacks_d))
        outside = elsewhere / "t1.nii.gz"
        outside.write_bytes(b"")
        inv = _invocation(workspace, {"input_path": str(outside)})
        inv["tool_name"] = "mcp_medmcp_neuro_core.register_to_template"
        out = pathguard.decide(inv)
        assert out["decision"] == "deny"
        assert "cannot see" in out["reason"]

    def test_builtin_route_is_recorded_under_its_tool_name(
        self, workspace: Path, tmp_path: Path
    ) -> None:
        """The ledger counts ``file_system.read_file`` as ``read_file``."""
        inv = _invocation(workspace, {"input_path": str(workspace / "nope" / "t1.nii.gz")})
        inv["tool_name"] = "file_system.read_file"
        assert pathguard.decide(inv)["decision"] == "deny"
        ledger = json.loads((tmp_path / "vibe" / "pathguard_retries.json").read_text())
        assert all(":read_file:" in key for key in ledger)
