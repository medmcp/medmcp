"""Tests for container-stack install/uninstall (settings.install_stack_image, …).

Docker is mocked — `_run_docker` and `_extract_image_skills` are patched so no
real images or daemon are needed.
"""

from __future__ import annotations

import json
import subprocess
import tomllib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from medmcp import settings, signing

LABEL = (
    '{"name": "medmcp-foo", "gpu": false, "tool_timeout_sec": 1800, '
    '"skills_path": "/app/src/medmcp_foo/skills"}'
)

ROOT = Path(__file__).resolve().parents[1]


def _fake_docker(label: str | None) -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return a `_run_docker` stub: `image inspect --format` yields *label* (or <no value>)."""

    def fake(args: list[str], *, timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
        out = ""
        if args[:2] == ["image", "inspect"] and any(settings.STACK_LABEL in a for a in args):
            out = label if label is not None else "<no value>"
        elif args[0] == "create":
            out = "deadbeef"
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

    return fake


def _always_present(_image: str) -> bool:
    """Stub for `_image_present`: pretend the image is already pulled."""
    return True


def _fake_extract(image: str, in_image_path: str, into_dir: Path) -> None:
    """Stub extraction: create into_dir/<basename> like a real `docker cp` of a dir."""
    (into_dir / Path(in_image_path).name).mkdir(parents=True, exist_ok=True)


@pytest.fixture
def stacks_dir(tmp_path: Path) -> Iterator[Path]:
    """Point STACKS_D_PATH + ACTIVE_STACKS_PATH at a writable tmp location."""
    d = tmp_path / "stacks.d"
    with (
        patch("medmcp.settings.STACKS_D_PATH", d),
        patch("medmcp.settings.ACTIVE_STACKS_PATH", tmp_path / "active_stacks.json"),
    ):
        yield d


def _read_manifest(stacks_dir: Path, name: str) -> dict[str, Any]:
    """Parse the written stacks.d/<name>.toml manifest."""
    return tomllib.loads((stacks_dir / f"{name}.toml").read_text())


class TestReadStackLabel:
    """read_stack_label parses the org.medmcp.stack image label."""

    def test_parses_label(self) -> None:
        """A well-formed label is parsed into a dict."""
        with patch("medmcp.settings._run_docker", _fake_docker(LABEL)):
            meta = settings.read_stack_label("img:tag")
        assert meta["name"] == "medmcp-foo"
        assert meta["gpu"] is False

    def test_missing_label_raises(self) -> None:
        """An image without the label raises FileNotFoundError."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(None)),
            pytest.raises(FileNotFoundError),
        ):
            settings.read_stack_label("img:tag")

    def test_malformed_label_raises(self) -> None:
        """A label that isn't valid JSON raises ValueError."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker("{not json")),
            pytest.raises(ValueError),
        ):
            settings.read_stack_label("img:tag")

    def test_blank_image_raises(self) -> None:
        """A blank/whitespace image reference is rejected."""
        with pytest.raises(ValueError):
            settings.read_stack_label("  ")


class TestInstall:
    """install_stack_image writes a stacks.d manifest from the image label."""

    def test_writes_manifest_cpu(self, stacks_dir: Path) -> None:
        """A CPU stack manifest has docker run args, timeout, and extracted skills."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            name = settings.install_stack_image("ghcr.io/x/foo:dev")

        assert name == "medmcp-foo"
        m = _read_manifest(stacks_dir, "medmcp-foo")
        assert m["command"] == "docker"
        assert m["args"][-1] == "ghcr.io/x/foo:dev"
        assert "--device" not in m["args"]
        assert m["tool_timeout_sec"] == 1800.0
        assert m["skills_path"].endswith("/medmcp-foo/skills")
        assert Path(m["skills_path"]).is_dir()

    def test_gpu_adds_cdi_device(self, stacks_dir: Path) -> None:
        """A gpu=true label adds the CDI device to the docker run args."""
        gpu_label = (
            '{"name": "medmcp-foo", "gpu": true, "skills_path": "/app/src/medmcp_foo/skills"}'
        )
        with (
            patch("medmcp.settings._run_docker", _fake_docker(gpu_label)),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:dev")
        m = _read_manifest(stacks_dir, "medmcp-foo")
        assert "nvidia.com/gpu=${MEDMCP_GPU}" in m["args"]

    def test_invalid_name_in_label_raises(self, stacks_dir: Path) -> None:
        """A label name that isn't a safe identifier is rejected."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker('{"name": "../evil"}')),
            pytest.raises(ValueError),
        ):
            settings.install_stack_image("img:dev")

    def test_installed_stack_is_discovered(self, stacks_dir: Path) -> None:
        """After install, load_mcp_servers discovers the new stack."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:dev")
        settings.load_mcp_servers.cache_clear()
        try:
            with (
                patch("medmcp.settings.get_uv_tool_dir", return_value=None),
                patch("medmcp.settings.VIBE_HOME", stacks_dir.parent),  # no config.toml here
            ):
                servers = settings.load_mcp_servers()
            assert any(s["name"] == "medmcp-foo" for s in servers)
        finally:
            settings.load_mcp_servers.cache_clear()


INDEX_LABEL = (
    '{"name": "medmcp-foo", "dataset_index": {"summary": ".index/summary.json", '
    '"build": "build_index", "query": ["pick_scans"]}}'
)


class TestDatasetIndexDeclaration:
    """A stack's dataset index travels from the image label into discovery."""

    def test_install_records_the_declaration(self, stacks_dir: Path) -> None:
        """The declaration is written as given, and discovery carries it."""
        with patch("medmcp.settings._run_docker", _fake_docker(INDEX_LABEL)):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        expected = {
            "summary": ".index/summary.json",
            "build": "build_index",
            "query": ["pick_scans"],
        }
        assert _read_manifest(stacks_dir, "medmcp-foo")["dataset_index"] == expected
        (entry,) = settings._load_stack_manifests()  # pyright: ignore[reportPrivateUsage]
        assert entry["dataset_index"] == expected

    def test_a_malformed_declaration_is_dropped(self, stacks_dir: Path) -> None:
        """A summary path that leaves the folder is not a declaration."""
        label = '{"name": "medmcp-foo", "dataset_index": {"summary": "../x", "build": "b"}}'
        with patch("medmcp.settings._run_docker", _fake_docker(label)):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        assert "dataset_index" not in _read_manifest(stacks_dir, "medmcp-foo")


JOB_LABEL = (
    '{"name": "medmcp-foo", "gpu": true, "job": {"command": ["medmcp-foo-job", "call"], '
    '"tools": ["start_training"], "shm_size": "16g"}}'
)


class TestJobDeclaration:
    """A stack's job runner travels from the image label into the manifest."""

    def test_install_records_the_job_runner(self, stacks_dir: Path) -> None:
        """The declaration is written as given, and discovery carries it."""
        with patch("medmcp.settings._run_docker", _fake_docker(JOB_LABEL)):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        expected = {
            "command": ["medmcp-foo-job", "call"],
            "tools": ["start_training"],
            "shm_size": "16g",
        }
        assert _read_manifest(stacks_dir, "medmcp-foo")["job"] == expected
        (entry,) = settings._load_stack_manifests()  # pyright: ignore[reportPrivateUsage]
        assert entry["job"] == expected
        assert settings.list_installed_stacks()[0]["jobs"] == ["start_training"]

    def test_a_malformed_declaration_installs_without_jobs(self, stacks_dir: Path) -> None:
        """A command that is not plain words is dropped, not repaired."""
        label = '{"name": "medmcp-foo", "job": {"command": ["sh", "-c", "x; y"], "tools": ["t"]}}'
        with patch("medmcp.settings._run_docker", _fake_docker(label)):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        assert "job" not in _read_manifest(stacks_dir, "medmcp-foo")

    def test_a_hand_edited_declaration_is_not_carried(self, stacks_dir: Path) -> None:
        """What a manifest says about jobs only makes the offer; a bad one makes none."""
        with patch("medmcp.settings._run_docker", _fake_docker(LABEL)):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        path = stacks_dir / "medmcp-foo.toml"
        path.write_text(path.read_text() + '\n[job]\ncommand = ["--privileged"]\ntools = ["t"]\n')
        (entry,) = settings._load_stack_manifests()  # pyright: ignore[reportPrivateUsage]
        assert "job" not in entry

    def test_jobs_follow_the_pool_and_can_be_switched_off(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No pool, no jobs; ``MEDMCP_STACK_JOBS=0`` turns them off with the pool on."""
        monkeypatch.delenv("MEDMCP_AGENT_ISOLATION", raising=False)
        monkeypatch.delenv("MEDMCP_STACK_POOL", raising=False)
        assert settings.stack_jobs_enabled() is False
        monkeypatch.setenv("MEDMCP_STACK_POOL", "1")
        assert settings.stack_jobs_enabled() is True
        monkeypatch.setenv("MEDMCP_STACK_JOBS", "0")
        assert settings.stack_jobs_enabled() is False
        assert settings.max_jobs() == 1
        monkeypatch.setenv("MEDMCP_MAX_JOBS", "3")
        assert settings.max_jobs() == 3
        monkeypatch.setenv("MEDMCP_MAX_JOBS", "many")
        assert settings.max_jobs() == 1


class TestUninstall:
    """uninstall_stack removes the manifest and extracted skills."""

    def test_removes_manifest_and_skills(self, stacks_dir: Path) -> None:
        """Uninstall deletes both the .toml and the skills dir."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:dev")
        assert (stacks_dir / "medmcp-foo.toml").exists()
        settings.uninstall_stack("medmcp-foo")
        assert not (stacks_dir / "medmcp-foo.toml").exists()
        assert not (stacks_dir / "medmcp-foo").exists()

    def test_missing_raises(self, stacks_dir: Path) -> None:
        """Uninstalling a stack that isn't installed raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            settings.uninstall_stack("nope")

    def test_bad_name_raises(self, stacks_dir: Path) -> None:
        """A path-traversal-ish name is rejected."""
        with pytest.raises(ValueError):
            settings.uninstall_stack("../evil")


class TestListInstalled:
    """list_installed_stacks reports name/image/gpu from the manifests."""

    def test_lists_installed(self, stacks_dir: Path) -> None:
        """An installed stack appears with its image and gpu flag."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("ghcr.io/x/foo:dev")
        assert settings.list_installed_stacks() == [
            {
                "name": "medmcp-foo",
                "image": "ghcr.io/x/foo:dev",
                "gpu": False,
                "network": False,
                "jobs": [],
                "dependencies": [],
            }
        ]


class TestCatalog:
    """load_catalog reads the curated install catalog."""

    def test_reads_file(self, tmp_path: Path) -> None:
        """Valid entries are returned normalized; incomplete ones are dropped."""
        cat = tmp_path / "catalog.json"
        cat.write_text(
            '{"stacks": [{"name": "medmcp-foo", "image": "img:dev", '
            '"description": "d", "gpu": true}, {"name": "", "image": "x"}]}'
        )
        with (
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            entries = settings.load_catalog()
        assert entries == [
            {
                "name": "medmcp-foo",
                "image": "img:dev",
                "description": "d",
                "gpu": True,
                "network": False,
                "dependencies": [],
            }
        ]

    def test_missing_file_returns_empty(self, tmp_path: Path) -> None:
        """A missing catalog file yields an empty list (graceful)."""
        with (
            patch("medmcp.settings.CATALOG_PATH", tmp_path / "nope.json"),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            assert settings.load_catalog() == []


class TestCatalogParity:
    """The two shipped catalogs must describe the same stacks.

    ``catalog.json`` (bundled, ``:dev`` refs) is what a developer browses; the
    core image also ships ``catalog.ghcr.json``, which ``MEDMCP_CATALOG_URL``
    points at on deployments that pull from GHCR. Only the image ref may
    legitimately differ. Both are hand-maintained, so a stack added — or a
    description edited — in one file alone ships a deployed stack list that
    disagrees with the dev one, and nothing else compares them. Same guard as
    ``test_deploy_compose.py`` (the inlined Modelfile) and
    ``test_security_posture.py`` (the two shipped configs).
    """

    @staticmethod
    def _shipped(filename: str) -> list[dict[str, Any]]:
        """Load a shipped catalog through the real loader, as the UI receives it."""
        with (
            patch("medmcp.settings.CATALOG_PATH", ROOT / filename),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            return settings.load_catalog()

    def test_same_stacks_in_both(self) -> None:
        """Both files offer the same stacks, in the same order."""
        dev = self._shipped("catalog.json")
        published = self._shipped("catalog.ghcr.json")
        assert dev, "catalog.json parsed to no entries"
        assert [e["name"] for e in dev] == [e["name"] for e in published]

    def test_descriptions_and_gpu_match(self) -> None:
        """The text a user reads and the flag the installer acts on are identical."""
        published = {e["name"]: e for e in self._shipped("catalog.ghcr.json")}
        for entry in self._shipped("catalog.json"):
            other = published.get(entry["name"])
            assert other is not None, f"{entry['name']} is missing from catalog.ghcr.json"
            assert entry["description"] == other["description"], entry["name"]
            assert entry["gpu"] == other["gpu"], entry["name"]
            assert entry["dependencies"] == other["dependencies"], entry["name"]

    def test_image_refs_differ_only_by_registry(self) -> None:
        """The dev ref is ``<repo>:dev``; the published one is that repo on GHCR at ``:main``."""
        published = {e["name"]: e for e in self._shipped("catalog.ghcr.json")}
        for entry in self._shipped("catalog.json"):
            other = published.get(entry["name"])
            assert other is not None, f"{entry['name']} is missing from catalog.ghcr.json"
            dev_repo, _, dev_tag = str(entry["image"]).rpartition(":")
            pub_image = str(other["image"])
            pub_repo, _, pub_tag = pub_image.rpartition(":")
            assert dev_tag == "dev", entry["image"]
            assert pub_tag == "main", pub_image
            expected = f"ghcr.io/medmcp/{dev_repo.removeprefix('medmcp-')}"
            assert pub_repo == expected, entry["name"]

    def test_every_entry_has_a_description(self) -> None:
        """A misspelled or missing ``description`` key is not an error.

        ``load_catalog`` defaults it to ``""``, so the stack still installs but
        shows up in the marketplace with no text at all.
        """
        for filename in ("catalog.json", "catalog.ghcr.json"):
            for entry in self._shipped(filename):
                assert str(entry["description"]).strip(), f"{filename}: {entry['name']}"


class TestStackIsolation:
    """Container stacks launch with egress denied and privileges dropped.

    The safety model assumes the local model can be steered by prompt injection, so
    a tool call must not become a data-exfiltration path: stacks bake their weights
    at build time and get no network. These assertions are the enforcement point —
    if the launch contract regresses, this is what catches it.
    """

    def test_install_denies_egress_and_drops_privileges(self, stacks_dir: Path) -> None:
        """A freshly installed stack records the full isolation flag set."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:tag")
        args = _read_manifest(stacks_dir, "medmcp-foo")["args"]
        assert args[0] == "run"
        for flag, value in (
            ("--network", "none"),
            ("--cap-drop", "ALL"),
            # Kept so a future tightening cannot silently break every tool's ability
            # to write results into the host-owned workspace.
            ("--cap-add", "DAC_OVERRIDE"),
            ("--security-opt", "no-new-privileges"),
        ):
            assert args[args.index(flag) + 1] == value
        assert "--pids-limit" in args
        assert args[args.index("--shm-size") + 1] == settings._STACK_SHM_SIZE
        # Isolation must precede the image reference, or docker treats it as an
        # argument to the container rather than to `run`.
        assert args.index("--network") < args.index("img:tag")

    def test_network_opt_in_is_preserved(self, stacks_dir: Path) -> None:
        """A stack declaring "network": true keeps egress instead of being clamped."""
        label = '{"name": "medmcp-net", "gpu": false, "network": true}'
        with (
            patch("medmcp.settings._run_docker", _fake_docker(label)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:tag", accept_network=True)
        args = _read_manifest(stacks_dir, "medmcp-net")["args"]
        assert args[args.index("--network") + 1] == "bridge"
        assert "none" not in args
        # Opting into egress must not opt out of the rest.
        assert "--cap-drop" in args and "no-new-privileges" in args

    def test_egress_needs_consent(self, stacks_dir: Path) -> None:
        """A stack cannot arrive with network access unless someone accepted it.

        The workspace is mounted into every stack, so egress is the difference
        between "can read your data" and "can send it somewhere". The image
        declares it, which is why it must not install silently.
        """
        label = '{"name": "medmcp-net", "gpu": false, "network": true}'
        with (
            patch("medmcp.settings._run_docker", _fake_docker(label)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
            pytest.raises(settings.NetworkConsentRequiredError),
        ):
            settings.install_stack_image("img:tag")
        assert not (stacks_dir / "medmcp-net.toml").exists()

    def test_egress_is_disclosed_on_the_installed_list(self, stacks_dir: Path) -> None:
        """A stack with egress must not look like one without it."""
        label = '{"name": "medmcp-net", "gpu": false, "network": true}'
        with (
            patch("medmcp.settings._run_docker", _fake_docker(label)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:tag", accept_network=True)
        assert settings.list_installed_stacks()[0]["network"] is True

    def test_a_sandboxed_stack_reports_no_egress(self, stacks_dir: Path) -> None:
        """The default install is `--network none`, and says so."""
        with (
            patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            settings.install_stack_image("img:tag")
        assert settings.list_installed_stacks()[0]["network"] is False

    def test_legacy_manifest_is_hardened_on_load(self, stacks_dir: Path) -> None:
        """A manifest written before this existed is isolated without a reinstall.

        stacks.d manifests are written once at install, so without the load-time
        pass an upgrade would silently leave already-installed stacks unisolated.
        """
        stacks_dir.mkdir(parents=True, exist_ok=True)
        (stacks_dir / "medmcp-old.toml").write_text(
            'name = "medmcp-old"\n'
            'command = "docker"\n'
            'args = ["run", "--rm", "-i", "-v", "${MEDMCP_WORKSPACE}:${MEDMCP_WORKSPACE}", '
            '"img:tag"]\n'
        )
        entry = next(m for m in settings._load_stack_manifests() if m["name"] == "medmcp-old")
        args = entry["args"]
        assert args[args.index("--network") + 1] == "none"
        assert "--cap-drop" in args
        assert args[-1] == "img:tag"

    def test_pids_limit_scales_with_cpu_count(self) -> None:
        """The task limit tracks core count instead of being a fixed number.

        Peak task usage is roughly quadratic in cores (a pool of workers, each
        opening a pool of threads), so a value that fits a laptop throttles a
        many-core host: 512 killed LST-AI mid-run on a 20-core box at 629 tasks.
        """
        with patch("medmcp.settings.os.cpu_count", return_value=128):
            assert settings._stack_pids_limit() == 128 * 256
        # Floor applies where the host reports very few cores (small cpuset), which
        # does not make a full-resolution volume any less demanding.
        with patch("medmcp.settings.os.cpu_count", return_value=2):
            assert settings._stack_pids_limit() == 4096
        # cpu_count() returns None on hosts it cannot determine; must not crash.
        with patch("medmcp.settings.os.cpu_count", return_value=None):
            assert settings._stack_pids_limit() == 4096

    def test_stale_pids_limit_is_raised_on_load(self, stacks_dir: Path) -> None:
        """An already-installed manifest gets its too-low task limit raised.

        The presence check alone is not enough here: every stack installed before
        this fix carries `--pids-limit 512`, so without raising the value in place
        they would keep the limit that killed them until someone reinstalled.
        """
        stacks_dir.mkdir(parents=True, exist_ok=True)
        (stacks_dir / "medmcp-stale.toml").write_text(
            'name = "medmcp-stale"\n'
            'command = "docker"\n'
            'args = ["run", "--pids-limit", "512", "--rm", "-i", "img:tag"]\n'
        )
        loaded = settings._load_stack_manifests()
        entry = next(m for m in loaded if m["name"] == "medmcp-stale")
        args = entry["args"]
        assert int(args[args.index("--pids-limit") + 1]) == settings._stack_pids_limit()
        assert args.count("--pids-limit") == 1

    def test_higher_pids_limit_is_preserved(self) -> None:
        """A deliberately raised limit is a floor, not a target — it is not lowered."""
        raised = str(settings._stack_pids_limit() * 4)
        args = settings._harden_stack_run_args(["run", "--pids-limit", raised, "img:tag"])
        assert args[args.index("--pids-limit") + 1] == raised

    def test_malformed_pids_limit_is_left_alone(self) -> None:
        """A non-numeric value is passed through for docker to reject clearly."""
        args = settings._harden_stack_run_args(["run", "--pids-limit", "lots", "img:tag"])
        assert args[args.index("--pids-limit") + 1] == "lots"

    @pytest.mark.parametrize(
        ("current", "expected"),
        [
            ("64m", "8g"),  # docker's default, written by an older install
            ("67108864", "8g"),  # the same in bytes
            ("16g", "16g"),  # a deliberately larger value is a floor, not a target
            ("8G", "8G"),
            ("lots", "lots"),  # malformed: left for docker to reject clearly
        ],
    )
    def test_shm_size_floor(self, current: str, expected: str) -> None:
        """The nnUNet workers share volumes through /dev/shm; 64 MB kills a full-res CT."""
        args = settings._harden_stack_run_args(["run", "--shm-size", current, "img:tag"])
        assert args[args.index("--shm-size") + 1] == expected
        assert args.count("--shm-size") == 1

    def test_hardening_is_idempotent(self) -> None:
        """Re-applying the hardening does not duplicate flags."""
        once = settings._harden_stack_run_args(["run", "--rm", "-i"])
        assert settings._harden_stack_run_args(once) == once
        assert once.count("--network") == 1

    def test_non_run_args_untouched(self) -> None:
        """Only `docker run` argument lists are rewritten."""
        assert settings._harden_stack_run_args(["pull", "img:tag"]) == ["pull", "img:tag"]


class TestImageArchitecture:
    """A stack image built for another architecture is rejected at install.

    Docker pulls and creates containers from a foreign-arch image with only a
    warning, then fails at exec; under compose the stack reports as *up* while the
    container never starts. These tests pin the early, actionable failure.
    """

    def _fake_docker_arch(self, arch: str) -> Callable[..., subprocess.CompletedProcess[str]]:
        """`_run_docker` stub whose `inspect --format {{.Architecture}}` yields *arch*."""

        def fake(args: list[str], *, timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
            out = ""
            if "--format" in args and "{{.Architecture}}" in args:
                out = arch
            elif args[:2] == ["image", "inspect"] and any(settings.STACK_LABEL in a for a in args):
                out = LABEL
            elif args[0] == "create":
                out = "deadbeef"
            return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

        return fake

    def test_mismatched_arch_is_rejected(self, stacks_dir: Path) -> None:
        """An amd64 image on an arm64 host raises, and installs nothing."""
        with (
            patch("medmcp.settings.platform.machine", lambda: "aarch64"),
            patch("medmcp.settings._run_docker", self._fake_docker_arch("amd64")),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
            pytest.raises(RuntimeError, match=r"linux/amd64.*linux/arm64"),
        ):
            settings.install_stack_image("img:tag")
        assert not (stacks_dir.is_dir() and list(stacks_dir.glob("*.toml")))

    def test_matching_arch_installs(self, stacks_dir: Path) -> None:
        """A matching image installs normally."""
        with (
            patch("medmcp.settings.platform.machine", lambda: "aarch64"),
            patch("medmcp.settings._run_docker", self._fake_docker_arch("arm64")),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings._extract_image_skills", _fake_extract),
        ):
            assert settings.install_stack_image("img:tag") == "medmcp-foo"

    def test_uname_and_docker_spellings_agree(self) -> None:
        """Uname's x86_64/aarch64 normalise onto docker's amd64/arm64."""
        for uname, docker in (("x86_64", "amd64"), ("aarch64", "arm64")):
            with patch("medmcp.settings.platform.machine", lambda u=uname: u):
                assert settings.host_arch() == docker

    def test_unreadable_arch_does_not_block(self) -> None:
        """An architecture we cannot parse is not treated as a mismatch."""
        with (
            patch("medmcp.settings.platform.machine", lambda: "aarch64"),
            patch("medmcp.settings._run_docker", self._fake_docker_arch("")),
        ):
            settings.check_image_arch("img:tag")  # must not raise


def test_resolve_image_digest_matches_a_registry_with_a_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``localhost:5000/x`` has a port colon, not a tag colon; the repo must still match."""
    want = "sha256:" + "b" * 64
    digests = ["ghcr.io/other/x@sha256:" + "a" * 64, f"localhost:5000/medmcp-neuro@{want}"]

    def inspect(args: list[str], *, timeout: float = 0) -> subprocess.CompletedProcess[str]:
        assert args[:2] == ["image", "inspect"]  # the docker guard refuses a bare inspect
        return subprocess.CompletedProcess(args, 0, json.dumps(digests), "")

    def present(_image: str) -> bool:
        return True

    monkeypatch.setattr(settings, "_image_present", present)
    monkeypatch.setattr(settings, "_run_docker", inspect)
    assert settings.resolve_image_digest("localhost:5000/medmcp-neuro") == want


def test_an_unsigned_stack_is_refused_when_only_signed_ones_are_allowed(
    stacks_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MEDMCP_REQUIRE_SIGNED_STACKS turns the unverified-install warning into a refusal."""
    monkeypatch.setenv("MEDMCP_REQUIRE_SIGNED_STACKS", "1")
    with (
        patch("medmcp.settings._run_docker", _fake_docker(LABEL)),
        patch("medmcp.settings._image_present", _always_present),
        patch("medmcp.settings._extract_image_skills", _fake_extract),
        pytest.raises(signing.SignatureError, match="signed stacks only"),
    ):
        settings.install_stack_image("img:tag")
    assert not any(stacks_dir.glob("*.toml"))


class TestStackDependencies:
    """Automatic stack dependency resolution, cycle detection, and uninstall guardrails."""

    @staticmethod
    def _fake_docker_by_image(
        labels: dict[str, str],
    ) -> Callable[..., subprocess.CompletedProcess[str]]:
        """Return a `_run_docker` stub keyed by image reference."""

        def fake(args: list[str], *, timeout: float = 600.0) -> subprocess.CompletedProcess[str]:
            del timeout
            out = ""
            if args[:2] == ["image", "inspect"] and any(settings.STACK_LABEL in a for a in args):
                image = args[-1]
                out = labels.get(image, "<no value>")
            elif args[0] == "create":
                out = "deadbeef"
            return subprocess.CompletedProcess(args, 0, stdout=out, stderr="")

        return fake

    def test_installs_missing_dependency_from_catalog(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """Installing a child stack auto-installs its missing catalog dependency."""
        labels = {
            "medmcp-neuro-core:dev": json.dumps({"name": "medmcp-neuro-core", "gpu": True}),
            "medmcp-neuro-cancer:dev": json.dumps(
                {
                    "name": "medmcp-neuro-cancer",
                    "gpu": True,
                    "dependencies": ["medmcp-neuro-core"],
                }
            ),
        }
        cat = tmp_path / "catalog.json"
        cat.write_text(
            json.dumps(
                {
                    "stacks": [
                        {
                            "name": "medmcp-neuro-core",
                            "image": "medmcp-neuro-core:dev",
                            "description": "core",
                            "gpu": True,
                        },
                        {
                            "name": "medmcp-neuro-cancer",
                            "image": "medmcp-neuro-cancer:dev",
                            "description": "cancer",
                            "gpu": True,
                            "dependencies": ["medmcp-neuro-core"],
                        },
                    ]
                }
            )
        )
        progress: list[str] = []
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            name = settings.install_stack_image("medmcp-neuro-cancer:dev", progress.append)

        assert name == "medmcp-neuro-cancer"
        assert (stacks_dir / "medmcp-neuro-core.toml").exists()
        assert (stacks_dir / "medmcp-neuro-cancer.toml").exists()
        child = _read_manifest(stacks_dir, "medmcp-neuro-cancer")
        assert child["dependencies"] == ["medmcp-neuro-core"]
        assert any("medmcp-neuro-core" in line for line in progress)

    def test_falls_back_to_catalog_dependencies_when_label_omits_them(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """Images built without a label 'dependencies' field fall back to the catalog."""
        labels = {
            "medmcp-neuro-core:dev": json.dumps({"name": "medmcp-neuro-core", "gpu": True}),
            "medmcp-neuro-cancer:dev": json.dumps({"name": "medmcp-neuro-cancer", "gpu": True}),
        }
        cat = tmp_path / "catalog.json"
        cat.write_text(
            json.dumps(
                {
                    "stacks": [
                        {
                            "name": "medmcp-neuro-core",
                            "image": "medmcp-neuro-core:dev",
                            "description": "core",
                            "gpu": True,
                        },
                        {
                            "name": "medmcp-neuro-cancer",
                            "image": "medmcp-neuro-cancer:dev",
                            "description": "cancer",
                            "gpu": True,
                            "dependencies": ["medmcp-neuro-core"],
                        },
                    ]
                }
            )
        )
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            name = settings.install_stack_image("medmcp-neuro-cancer:dev")

        assert name == "medmcp-neuro-cancer"
        assert (stacks_dir / "medmcp-neuro-core.toml").exists()
        child = _read_manifest(stacks_dir, "medmcp-neuro-cancer")
        assert child["dependencies"] == ["medmcp-neuro-core"]

    def test_reactivates_disabled_installed_dependency(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """If a dependency is already installed but disabled, installing a child re-enables it."""
        labels = {
            "medmcp-neuro-core:dev": json.dumps({"name": "medmcp-neuro-core", "gpu": True}),
            "medmcp-neuro-cancer:dev": json.dumps(
                {
                    "name": "medmcp-neuro-cancer",
                    "gpu": True,
                    "dependencies": ["medmcp-neuro-core"],
                }
            ),
        }
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
        ):
            settings.install_stack_image("medmcp-neuro-core:dev")
            settings.save_active_server_names(set())  # disable core
            settings.install_stack_image("medmcp-neuro-cancer:dev")

        active = settings.load_active_server_names()
        assert {"medmcp-neuro-core", "medmcp-neuro-cancer"} <= active

    def test_missing_dependency_not_in_catalog_raises(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """An unresolvable dependency aborts before writing the child manifest."""
        labels = {
            "medmcp-neuro-cancer:dev": json.dumps(
                {"name": "medmcp-neuro-cancer", "dependencies": ["medmcp-missing"]}
            ),
        }
        cat = tmp_path / "catalog.json"
        cat.write_text('{"stacks": []}')
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
            pytest.raises(settings.StackDependencyError, match="medmcp-missing"),
        ):
            settings.install_stack_image("medmcp-neuro-cancer:dev")
        assert not (stacks_dir / "medmcp-neuro-cancer.toml").exists()

    def test_circular_dependency_raises(self, stacks_dir: Path, tmp_path: Path) -> None:
        """Circular dependencies are detected and rejected cleanly."""
        labels = {
            "a:dev": json.dumps({"name": "stack-a", "dependencies": ["stack-b"]}),
            "b:dev": json.dumps({"name": "stack-b", "dependencies": ["stack-a"]}),
        }
        cat = tmp_path / "catalog.json"
        cat.write_text(
            json.dumps(
                {
                    "stacks": [
                        {"name": "stack-a", "image": "a:dev"},
                        {"name": "stack-b", "image": "b:dev"},
                    ]
                }
            )
        )
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
            pytest.raises(settings.StackDependencyError, match="Circular stack dependency"),
        ):
            settings.install_stack_image("a:dev")
        assert not any(stacks_dir.glob("*.toml"))

    def test_uninstall_blocked_while_dependent_installed(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """Uninstalling a required dependency is refused until dependents are removed."""
        labels = {
            "medmcp-neuro-core:dev": json.dumps({"name": "medmcp-neuro-core"}),
            "medmcp-neuro-cancer:dev": json.dumps(
                {"name": "medmcp-neuro-cancer", "dependencies": ["medmcp-neuro-core"]}
            ),
        }
        cat = tmp_path / "catalog.json"
        cat.write_text(
            json.dumps(
                {
                    "stacks": [
                        {"name": "medmcp-neuro-core", "image": "medmcp-neuro-core:dev"},
                    ]
                }
            )
        )
        with (
            patch("medmcp.settings._run_docker", self._fake_docker_by_image(labels)),
            patch("medmcp.settings._image_present", _always_present),
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            settings.install_stack_image("medmcp-neuro-cancer:dev")

        with pytest.raises(
            settings.StackDependencyError,
            match="Cannot uninstall medmcp-neuro-core: required by medmcp-neuro-cancer",
        ):
            settings.uninstall_stack("medmcp-neuro-core")

        settings.uninstall_stack("medmcp-neuro-cancer")
        settings.uninstall_stack("medmcp-neuro-core")
        assert not any(stacks_dir.glob("*.toml"))

    def test_legacy_manifest_without_dependencies_falls_back_to_catalog(
        self, stacks_dir: Path, tmp_path: Path
    ) -> None:
        """An already-installed stack manifest lacking 'dependencies' uses catalog deps."""
        stacks_dir.mkdir(parents=True, exist_ok=True)
        (stacks_dir / "medmcp-neuro-core.toml").write_text(
            'name = "medmcp-neuro-core"\n'
            'command = "docker"\n'
            'args = ["run", "--rm", "-i", "medmcp-neuro-core:dev"]\n'
        )
        (stacks_dir / "medmcp-neuro-cancer.toml").write_text(
            'name = "medmcp-neuro-cancer"\n'
            'command = "docker"\n'
            'args = ["run", "--rm", "-i", "medmcp-neuro-cancer:dev"]\n'
        )
        cat = tmp_path / "catalog.json"
        cat.write_text(
            json.dumps(
                {
                    "stacks": [
                        {"name": "medmcp-neuro-core", "image": "medmcp-neuro-core:dev"},
                        {
                            "name": "medmcp-neuro-cancer",
                            "image": "medmcp-neuro-cancer:dev",
                            "dependencies": ["medmcp-neuro-core"],
                        },
                    ]
                }
            )
        )
        with (
            patch("medmcp.settings.CATALOG_PATH", cat),
            patch("medmcp.settings.CATALOG_URL", ""),
        ):
            installed = {s["name"]: s for s in settings.list_installed_stacks()}
            assert installed["medmcp-neuro-cancer"]["dependencies"] == ["medmcp-neuro-core"]
            with pytest.raises(
                settings.StackDependencyError,
                match="Cannot uninstall medmcp-neuro-core: required by medmcp-neuro-cancer",
            ):
                settings.uninstall_stack("medmcp-neuro-core")
