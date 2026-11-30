"""Tests for the tool-call path existence check (`medmcp.pathcheck`)."""

import json
import os
from pathlib import Path

import pytest

from medmcp import pathcheck


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A workspace with one existing file and one existing directory."""
    (tmp_path / "sub-01").mkdir()
    (tmp_path / "sub-01" / "t1.nii.gz").write_bytes(b"")
    (tmp_path / "derivatives").mkdir()
    return tmp_path


class TestClassifyRole:
    """Parameter-name classification."""

    @pytest.mark.parametrize(
        "param",
        ["input_path", "inputPath", "src_file", "moving_path", "fixed_path", "template_path"],
    )
    def test_input_names(self, param: str) -> None:
        """Names carrying an unambiguous input token classify as inputs."""
        assert pathcheck.classify_role(param) == "input"

    @pytest.mark.parametrize("param", ["output_dir", "outputPath", "out_file", "dest_dir"])
    def test_output_names(self, param: str) -> None:
        """Names carrying an unambiguous output token classify as outputs."""
        assert pathcheck.classify_role(param) == "output"

    @pytest.mark.parametrize("param", ["path", "bids_dir", "mask", "target_dir", "whatever"])
    def test_ambiguous_names_are_unknown(self, param: str) -> None:
        """Names that are an input in one tool and an output in another stay unknown.

        Guessing here would put a confident wrong flag on a legitimate argument.
        """
        assert pathcheck.classify_role(param) == "unknown"

    def test_contradictory_name_is_unknown(self) -> None:
        """A name claiming both roles resolves to neither rather than picking one."""
        assert pathcheck.classify_role("input_output_dir") == "unknown"


class TestLooksLikePath:
    """The value-shape heuristic."""

    @pytest.mark.parametrize("value", ["/abs/x.nii.gz", "sub-01/t1.nii", "report.pdf"])
    def test_accepts_paths(self, value: str) -> None:
        """A separator or a file suffix marks a value as a path."""
        assert pathcheck.looks_like_path(value)

    @pytest.mark.parametrize("value", ["", "ls -R data/x", "affine", "true"])
    def test_rejects_non_paths(self, value: str) -> None:
        """Notably a shell command, which contains a path but is not one."""
        assert not pathcheck.looks_like_path(value)


class TestInputPaths:
    """An input must already exist — this is the hallucination case."""

    def test_existing_input_is_ok(self, workspace: Path) -> None:
        """An input that is on disk reports ok, at info severity."""
        args = {"input_path": str(workspace / "sub-01" / "t1.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert (finding["status"], finding["severity"]) == ("ok", "info")

    def test_missing_input_is_an_error(self, workspace: Path) -> None:
        """An invented input path is the one case that must show as an error."""
        args = {"input_path": str(workspace / "sub-99" / "invented.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "missing"
        assert finding["severity"] == "error"
        assert finding["role"] == "input"

    def test_relative_input_resolves_against_the_workspace(self, workspace: Path) -> None:
        """A relative value is judged relative to the workspace root."""
        (finding,) = pathcheck.check_tool_call_paths({"input_path": "sub-01/t1.nii.gz"}, workspace)
        assert finding["status"] == "ok"


class TestOutputPaths:
    """An output is *supposed* not to exist yet; only its parent must."""

    def test_absent_output_is_not_flagged(self, workspace: Path) -> None:
        """The regression that would make this feature cry wolf on every call."""
        args = {"output_dir": str(workspace / "derivatives" / "run-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["severity"] == "info"
        assert finding["status"] == "ok"

    def test_output_in_a_new_subfolder_is_fine(self, workspace: Path) -> None:
        """The tool creates its output folders: no refusal, no extra mkdir turn."""
        args = {"output_dir": str(workspace / "derivatives" / "new" / "run-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "parent_missing"
        assert finding["severity"] == "info"
        assert "derivatives/new" in finding["note"]

    def test_output_in_a_new_top_level_folder_is_shown(self, workspace: Path) -> None:
        """A new folder at the top of the workspace looks like a typo: a warning, not a refusal."""
        args = {"output_dir": str(workspace / "nope" / "run-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "parent_missing"
        assert finding["severity"] == "warning"
        assert "top of the workspace" in finding["note"]

    def test_output_under_a_file_is_an_error(self, workspace: Path) -> None:
        """A folder cannot be made where a file already is: the call would fail."""
        args = {"output_path": str(workspace / "sub-01" / "t1.nii.gz" / "out.csv")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["severity"] == "error"

    def test_new_output_folder_outside_the_workspace_is_still_refused(
        self, workspace: Path
    ) -> None:
        """Creating folders is allowed only inside the workspace."""
        args = {"output_dir": str(Path(str(workspace) + "-x") / "new" / "run-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace, containerized=True)
        assert finding["status"] == "outside_workspace"
        assert finding["severity"] == "error"

    def test_existing_output_warns_about_overwrite(self, workspace: Path) -> None:
        """An output that already exists would be overwritten — worth surfacing."""
        args = {"output_path": str(workspace / "sub-01" / "t1.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "will_overwrite"
        assert finding["severity"] == "warning"

    def test_existing_output_folder_is_not_an_overwrite(self, workspace: Path) -> None:
        """Results written into a folder that exists replace nothing."""
        args = {"output_dir": str(workspace / "sub-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "ok"
        assert finding["severity"] == "info"


class TestAncestorListing:
    """A missing path carries a look at the nearest folder that does exist."""

    def test_missing_input_lists_its_would_be_folder(self, workspace: Path) -> None:
        """The sibling that was probably meant shows up next to the error."""
        args = {"input_path": str(workspace / "sub-01" / "t1_typo.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["nearest"] == "sub-01"
        assert finding["entries"] == ["t1.nii.gz"]
        assert finding["entry_total"] == 1

    def test_walks_up_past_several_missing_levels(self, workspace: Path) -> None:
        """An invented subject id resolves to the closest real ancestor."""
        args = {"input_path": str(workspace / "sub-99" / "ses-01" / "t1.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["nearest"] == "."
        assert "sub-01/" in finding["entries"]

    def test_same_suffix_entries_are_listed_first(self, workspace: Path) -> None:
        """Alphabetical order alone would truncate away the file that was meant."""
        target = workspace / "many"
        target.mkdir()
        for i in range(20):
            (target / f"aaa_{i:02d}.txt").write_text("")
        (target / "zzz_scan.nii.gz").write_bytes(b"")
        args = {"input_path": str(target / "missing.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["entries"][0] == "zzz_scan.nii.gz"
        assert len(finding["entries"]) <= 12
        assert finding["entry_total"] == 21

    def test_output_with_missing_parent_lists_too(self, workspace: Path) -> None:
        """The same help applies when a destination folder is wrong."""
        args = {"output_dir": str(workspace / "derivs" / "run-01")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["nearest"] == "."
        assert "derivatives/" in finding["entries"]

    def test_present_paths_carry_no_listing(self, workspace: Path) -> None:
        """Nothing to help with, so no noise."""
        args = {"input_path": str(workspace / "sub-01" / "t1.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["entries"] == []
        assert finding["nearest"] == ""

    def test_outside_workspace_never_lists(self, workspace: Path) -> None:
        """The workspace boundary holds: no peeking at directories it does not own."""
        (finding,) = pathcheck.check_tool_call_paths({"input_path": "/etc/nope.conf"}, workspace)
        assert finding["entries"] == []
        assert finding["nearest"] == ""


class TestUnknownRole:
    """An unclassifiable parameter is reported, never judged."""

    def test_missing_unknown_is_never_an_error(self, workspace: Path) -> None:
        """A missing path under an ambiguous name is shown but not flagged red."""
        args = {"path": str(workspace / "maybe.csv")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "missing"
        assert finding["severity"] == "info"


class TestWorkspaceBoundary:
    """Paths outside the workspace are flagged whatever their role."""

    def test_outside_workspace_warns_even_when_it_exists(
        self, workspace: Path, tmp_path: Path
    ) -> None:
        """A stack container cannot see it, so existing on the host is not enough."""
        outside = tmp_path.parent / "elsewhere.nii.gz"
        outside.write_bytes(b"")
        (finding,) = pathcheck.check_tool_call_paths({"input_path": str(outside)}, workspace)
        assert finding["status"] == "outside_workspace"
        assert finding["severity"] == "warning"

    def test_traversal_escape_is_caught(self, workspace: Path) -> None:
        """A ``..`` segment that leaves the workspace is normalised and caught."""
        args = {"input_path": str(workspace / ".." / "escaped.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "outside_workspace"

    def test_wrong_prefix_suggests_the_real_file(self, workspace: Path) -> None:
        """The reported bug: a hallucinated home directory on an otherwise right path.

        ``/home/<wrong-user>/…/sub-01/t1.nii.gz`` lands outside the workspace, so the
        check used to shrug at it with a bland warning. The tail still matches a real
        file, which is both proof it was invented and the fix.
        """
        args = {"input_path": "/home/someone-else/data/sub-01/t1.nii.gz"}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "outside_workspace"
        assert finding["severity"] == "error"
        assert "did you mean sub-01/t1.nii.gz" in finding["note"]

    def test_longest_matching_tail_wins(self, workspace: Path) -> None:
        """More agreeing components means less chance the match is coincidence."""
        (workspace / "t1.nii.gz").write_bytes(b"")  # also matches the 1-component tail
        args = {"input_path": "/elsewhere/sub-01/t1.nii.gz"}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert "did you mean sub-01/t1.nii.gz" in finding["note"]

    def test_nonexistent_neighbour_of_the_workspace_is_an_error(self, workspace: Path) -> None:
        """Reported from live use: a wrong path with no matching tail still got through.

        ``/home/<wrong-user>/nothing.nii.gz`` has nothing behind it and no tail
        matching the workspace, so it fell into the unverifiable bucket and was only
        a warning — which the guard does not act on. Sharing the workspace's
        top-level directory is what marks it as aiming at the workspace and missing.
        """
        # Built from the workspace's own top-level dir so the test does not depend
        # on where pytest puts tmp_path.
        neighbour = Path(*workspace.parts[:2]) / "not-a-real-dir" / "nothing_at_all.nii.gz"
        (finding,) = pathcheck.check_tool_call_paths({"input_path": str(neighbour)}, workspace)
        assert finding["severity"] == "error"

    def test_existing_host_path_is_fatal_only_for_a_container(self, workspace: Path) -> None:
        """A stack mounts the workspace and nothing else, so it provably cannot read it.

        A builtin runs on this filesystem and can, so there it is the person's call.
        """
        args = {"input_path": "/etc/hostname"}
        (stack,) = pathcheck.check_tool_call_paths(args, workspace, containerized=True)
        assert stack["severity"] == "error"
        assert "cannot see it" in stack["note"]
        (builtin,) = pathcheck.check_tool_call_paths(args, workspace, containerized=False)
        assert builtin["severity"] == "warning"

    def test_far_away_missing_path_is_fatal_only_for_a_builtin(self, workspace: Path) -> None:
        """The one case nothing can settle: image data, which only a container has.

        A builtin reads this filesystem, so "not here" is the whole answer. A stack
        may carry the path inside its own image — the MNI template baked into the
        neuro image is exactly that — and the core has no view of it.
        """
        args = {"template_path": "/root/.medmcp_neuro_core/templates/MNI152.nii.gz"}
        (stack,) = pathcheck.check_tool_call_paths(args, workspace, containerized=True)
        assert stack["severity"] == "warning"
        assert "inside the tool's image" in stack["note"]
        (builtin,) = pathcheck.check_tool_call_paths(args, workspace, containerized=False)
        assert builtin["severity"] == "error"


class TestUnanswerableFilesystem:
    """A probe the filesystem refuses must not sink the whole check.

    ``Path.exists()`` swallows only ENOENT/ENOTDIR/ELOOP/EBADF. EACCES and
    ENAMETOOLONG propagate, and before this was handled a single such argument
    took down every other finding in the same call.
    """

    def test_unreadable_parent_is_reported_not_raised(self, workspace: Path) -> None:
        """A directory the server cannot read yields a warning, not an exception."""
        locked = workspace / "locked"
        locked.mkdir()
        (locked / "inner.nii.gz").write_bytes(b"")
        os.chmod(locked, 0o000)
        try:
            args = {"input_path": str(locked / "inner.nii.gz")}
            (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        finally:
            os.chmod(locked, 0o755)
        assert finding["status"] == "unreadable"
        assert finding["severity"] == "warning"

    def test_one_bad_path_does_not_lose_the_others(self, workspace: Path) -> None:
        """The valid arguments beside it are the ones most worth reporting on."""
        locked = workspace / "locked2"
        locked.mkdir()
        os.chmod(locked, 0o000)
        try:
            args = {
                "input_path": str(locked / "inner.nii.gz"),
                "template_path": str(workspace / "sub-01" / "t1.nii.gz"),
            }
            findings = pathcheck.check_tool_call_paths(args, workspace)
        finally:
            os.chmod(locked, 0o755)
        by_param = {f["param"]: f["status"] for f in findings}
        assert by_param["template_path"] == "ok"
        assert by_param["input_path"] == "unreadable"

    def test_absurdly_long_value_does_not_raise(self, workspace: Path) -> None:
        """ENAMETOOLONG is not in the set Path.exists() forgives."""
        args = {"input_path": "x" * 200_000 + ".nii.gz"}
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "unreadable"

    @pytest.mark.parametrize(
        "value", ["a\x00b.nii.gz", "////", "././../../..", "a\nb.nii.gz", "/", "🧠.nii.gz"]
    )
    def test_hostile_values_never_raise(self, value: str, workspace: Path) -> None:
        """Null bytes, newlines, bare separators and unicode all resolve to a verdict."""
        assert pathcheck.check_tool_call_paths({"input_path": value}, workspace) is not None


class TestArgumentShapes:
    """rawInput arrives in more than one shape."""

    def test_json_string_raw_input_is_parsed(self, workspace: Path) -> None:
        """vibe-acp ships some calls' rawInput as a JSON-encoded string."""
        args = json.dumps({"input_path": str(workspace / "sub-01" / "t1.nii.gz")})
        (finding,) = pathcheck.check_tool_call_paths(args, workspace)
        assert finding["status"] == "ok"

    def test_list_valued_argument_is_checked_element_wise(self, workspace: Path) -> None:
        """A parameter holding several paths yields one finding per element."""
        args = {"input_path": [str(workspace / "sub-01" / "t1.nii.gz"), "sub-01/missing.nii.gz"]}
        findings = pathcheck.check_tool_call_paths(args, workspace)
        assert [f["status"] for f in findings] == ["ok", "missing"]

    def test_non_path_arguments_are_skipped(self, workspace: Path) -> None:
        """Scalars and plain strings that name no path produce no findings."""
        args = {"transform_type": "affine", "skull_stripped": True, "threads": 8}
        assert pathcheck.check_tool_call_paths(args, workspace) == []

    def test_bare_name_output_dir_is_checked_despite_plain_value(self, workspace: Path) -> None:
        """The name says it is a path even though the value has no separator."""
        (finding,) = pathcheck.check_tool_call_paths({"output_dir": "derivatives"}, workspace)
        assert finding["param"] == "output_dir"

    @pytest.mark.parametrize("raw", [None, "not json", 42, [1, 2], ""])
    def test_uninterpretable_raw_input_yields_nothing(self, raw: object, workspace: Path) -> None:
        """Anything that is not an argument mapping is skipped, never raised on."""
        assert pathcheck.check_tool_call_paths(raw, workspace) == []

    def test_findings_are_capped(self, workspace: Path) -> None:
        """A pathological argument object cannot produce an unreadable dialog."""
        args = {f"input_{i}_path": f"/x/{i}.nii.gz" for i in range(60)}
        assert len(pathcheck.check_tool_call_paths(args, workspace)) <= 24


class TestPathPatterns:
    """A template or glob names many files: it is checked by its fixed folder."""

    @pytest.fixture
    def cases(self, workspace: Path) -> Path:
        """Two case folders, each with one segmentation."""
        for case in ("p01", "p02"):
            (workspace / "study" / case).mkdir(parents=True)
            (workspace / "study" / case / "seg.nii.gz").write_bytes(b"")
        return workspace

    @pytest.mark.parametrize(
        "value", ["study/{id}/seg.nii.gz", "study/<id>/seg.nii.gz", "study/*/seg.nii.gz"]
    )
    def test_template_with_existing_folder_is_not_refused(self, cases: Path, value: str) -> None:
        """The regression: "template" made it an input, and no such file exists."""
        args = {"segmentation_template": str(cases / value)}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["severity"] == "info"
        assert finding["status"] == "ok"
        assert finding["value"] == str(cases / value)
        assert "matches 2 paths" in finding["note"]

    def test_template_whose_folder_is_missing_is_an_error(self, cases: Path) -> None:
        """A fixed folder that does not exist still proves the call will fail."""
        args = {"segmentation_template": str(cases / "stdy" / "{id}" / "seg.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["severity"] == "error"
        assert finding["status"] == "missing"
        assert "stdy" in finding["note"]
        assert finding["nearest"] == "."

    def test_template_matching_nothing_is_only_a_warning(self, cases: Path) -> None:
        """The folder exists but no file fits: worth a look, never a refusal."""
        args = {"segmentation_template": str(cases / "study" / "{id}" / "mask.nii.gz")}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["severity"] == "warning"
        assert "nothing" in finding["note"]

    def test_template_outside_the_workspace_is_still_refused(self, cases: Path) -> None:
        """Only the fixed folder is checked, and it must be inside the workspace."""
        outside = Path(str(cases) + "-other") / "{id}" / "seg.nii.gz"
        args = {"segmentation_template": str(outside)}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["status"] == "outside_workspace"
        assert finding["severity"] == "error"

    def test_glob_in_a_list_of_paths(self, cases: Path) -> None:
        """Each list element that is a pattern is checked the same way."""
        args = {"segmentation_paths": [str(cases / "study" / "*" / "seg.nii.gz")]}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["status"] == "ok"

    def test_a_recursive_glob_is_not_walked(
        self, cases: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``**`` is checked by its folder only; counting would walk the whole tree."""

        def _walk(*_: object) -> tuple[int, bool]:
            raise AssertionError("a ** pattern must not be counted")

        monkeypatch.setattr(pathcheck, "_count_matches", _walk)
        args = {"segmentation_paths": [str(cases / "study" / "**" / "none.nii.gz")]}
        (finding,) = pathcheck.check_tool_call_paths(args, cases, containerized=True)
        assert finding["status"] == "ok"
        assert finding["note"] == "a pattern; its folder exists"

    def test_pattern_split(self) -> None:
        """The fixed folder ends before the first part that varies."""
        assert pathcheck.pattern_split("/data/{id}/seg.nii.gz") == ("/data", "{id}/seg.nii.gz")
        assert pathcheck.pattern_split("<id>/x.nii") == ("", "<id>/x.nii")
        assert pathcheck.pattern_split("/data/a.nii") == ("/data/a.nii", "")

    def test_literal_path_is_not_a_pattern(self) -> None:
        """Placeholders and wildcards make a pattern; a plain path is not one."""
        assert not pathcheck.is_pattern("/data/sub-01/t1.nii.gz")
        assert pathcheck.is_pattern("/data/{case}/t1.nii.gz")
