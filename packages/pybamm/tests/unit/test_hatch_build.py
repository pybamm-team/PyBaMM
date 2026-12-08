"""Unit tests for the Rust build hook, using synthetic wheels and sdists (no Rust toolchain)."""

from __future__ import annotations

import gc
import importlib.util
import io
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

HOOK_PATH = Path(__file__).resolve().parents[2] / "hatch_build.py"
MATURIN_PROJECT_PATH = (
    Path(__file__).resolve().parents[3] / "pybamm-rust" / "pyproject.toml"
)


def load_hook_module():
    spec = importlib.util.spec_from_file_location("pybamm_hatch_build", HOOK_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def make_hook(root, target_name="wheel"):
    module = load_hook_module()
    hook = module.RustBuildHook(
        root=str(root),
        config={},
        build_config=None,
        metadata=None,
        directory="",
        target_name=target_name,
    )
    return module, hook


def make_wheel(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name in members:
            archive.writestr(name, b"\x7fELF fake")
    return path


def make_sdist(path, members):
    with tarfile.open(path, "w:gz") as archive:
        for name in members:
            data = b"[package]\n"
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


class TestWheelTag:
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            (
                "pybamm_python-0.1.0-cp311-abi3-macosx_11_0_arm64.whl",
                "cp311-abi3-macosx_11_0_arm64",
            ),
            (
                "pybamm_python-0.1.0-cp314-cp314-linux_x86_64.whl",
                "cp314-cp314-linux_x86_64",
            ),
            ("pybamm-26.7.1.1-cp311-abi3-win_amd64.whl", "cp311-abi3-win_amd64"),
        ],
    )
    def test_returns_the_single_tag(self, name, expected):
        module = load_hook_module()
        assert module.wheel_tag(name) == expected

    def test_rejects_a_malformed_name(self):
        module = load_hook_module()
        with pytest.raises(RuntimeError, match=r"Cannot parse a wheel tag"):
            module.wheel_tag("not-a-wheel.whl")

    def test_rejects_a_compressed_tag_set(self):
        module = load_hook_module()
        name = "pybamm-1.0-cp311-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        with pytest.raises(RuntimeError, match=r"Expected one tag"):
            module.wheel_tag(name)


class TestExtractExtension:
    def test_copies_the_single_extension(self, tmp_path):
        module = load_hook_module()
        wheel = make_wheel(
            tmp_path / "w.whl", ["_core/_core.abi3.so", "_core/__init__.py"]
        )
        target = module.extract_extension(wheel, tmp_path / "dest")
        assert target.name == "_core.abi3.so"
        assert target.read_bytes() == b"\x7fELF fake"

    def test_removes_a_stale_version_specific_artifact(self, tmp_path):
        module = load_hook_module()
        destination = tmp_path / "dest"
        destination.mkdir()
        stale = destination / "_core.cpython-314-darwin.so"
        stale.write_bytes(b"old")
        (destination / "__init__.py").write_text("keep me\n")

        wheel = make_wheel(tmp_path / "w.whl", ["_core/_core.abi3.so"])
        module.extract_extension(wheel, destination)

        assert not stale.exists()
        assert sorted(p.name for p in destination.glob("_core*")) == ["_core.abi3.so"]
        assert (destination / "__init__.py").read_text() == "keep me\n"

    def test_keeps_the_checked_in_stub_file(self, tmp_path):
        module = load_hook_module()
        destination = tmp_path / "dest"
        destination.mkdir()
        stub = destination / "_core.pyi"
        stub.write_text("keep me\n")

        wheel = make_wheel(tmp_path / "w.whl", ["_core/_core.abi3.so"])
        module.extract_extension(wheel, destination)

        assert stub.read_text() == "keep me\n"

    def test_leaves_no_staging_file(self, tmp_path):
        module = load_hook_module()
        wheel = make_wheel(tmp_path / "w.whl", ["_core/_core.abi3.so"])
        destination = tmp_path / "dest"
        module.extract_extension(wheel, destination)
        assert list(destination.glob("*.tmp")) == []

    def test_rejects_a_wheel_with_no_extension(self, tmp_path):
        module = load_hook_module()
        wheel = make_wheel(tmp_path / "w.whl", ["_core/__init__.py"])
        with pytest.raises(RuntimeError, match=r"Expected exactly one _core extension"):
            module.extract_extension(wheel, tmp_path / "dest")

    def test_rejects_a_wheel_with_two_extensions(self, tmp_path):
        module = load_hook_module()
        wheel = make_wheel(
            tmp_path / "w.whl",
            ["_core/_core.abi3.so", "_core/_core.cpython-314-darwin.so"],
        )
        with pytest.raises(RuntimeError, match=r"Expected exactly one _core extension"):
            module.extract_extension(wheel, tmp_path / "dest")


class TestCrateRootResolution:
    def test_finds_crate_in_monorepo_layout(self, tmp_path):
        (tmp_path / "packages" / "pybamm-rust").mkdir(parents=True)
        (tmp_path / "packages" / "pybamm-rust" / "pyproject.toml").touch()
        package = tmp_path / "packages" / "pybamm"
        package.mkdir()
        _, hook = make_hook(package)
        assert hook._crate_root() == tmp_path / "packages" / "pybamm-rust"

    def test_finds_crate_in_sdist_layout(self, tmp_path):
        (tmp_path / "pybamm-rust").mkdir()
        (tmp_path / "pybamm-rust" / "pyproject.toml").touch()
        _, hook = make_hook(tmp_path)
        assert hook._crate_root() == tmp_path / "pybamm-rust"

    def test_raises_when_crate_is_absent(self, tmp_path):
        _, hook = make_hook(tmp_path)
        with pytest.raises(RuntimeError, match=r"Could not find"):
            hook._crate_root()


class TestBuildInvocation:
    def test_missing_cargo_raises_actionable_error(self, tmp_path, monkeypatch):
        module, hook = make_hook(tmp_path)
        monkeypatch.setattr(module.shutil, "which", lambda _: None)
        with pytest.raises(RuntimeError, match=r"requires a Rust toolchain"):
            hook._build_extension(tmp_path)

    def _build(self, tmp_path, monkeypatch, platform, wheel_names):
        module, hook = make_hook(tmp_path)
        monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/cargo")
        monkeypatch.setattr(
            module, "sys", SimpleNamespace(platform=platform, executable=sys.executable)
        )
        recorded = {}

        def fake_run(command, cwd, check):
            recorded["command"] = command
            recorded["cwd"] = cwd
            out = Path(command[command.index("--out") + 1])
            for name in wheel_names:
                make_wheel(out / name, ["_core/_core.abi3.so"])

        monkeypatch.setattr(module.subprocess, "run", fake_run)
        artifact, tag = hook._build_extension(tmp_path)
        return recorded, artifact, tag

    def test_runs_maturin_build_through_the_interpreter(self, tmp_path, monkeypatch):
        recorded, artifact, tag = self._build(
            tmp_path,
            monkeypatch,
            "linux",
            ["pybamm_python-0.1.0-cp311-abi3-linux_x86_64.whl"],
        )

        assert recorded["command"][:4] == [sys.executable, "-m", "maturin", "build"]
        assert recorded["cwd"] == tmp_path
        assert tag == "cp311-abi3-linux_x86_64"
        assert artifact.name == "_core.abi3.so"

    @pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
    def test_targets_the_interpreter_running_the_build(
        self, tmp_path, monkeypatch, platform
    ):
        recorded, _, _ = self._build(
            tmp_path,
            monkeypatch,
            platform,
            ["pybamm_python-0.1.0-cp314-cp314t-linux_x86_64.whl"],
        )
        command = recorded["command"]
        assert command[command.index("--interpreter") + 1] == sys.executable

    def test_linux_build_targets_plain_linux(self, tmp_path, monkeypatch):
        recorded, _, _ = self._build(
            tmp_path,
            monkeypatch,
            "linux",
            ["pybamm_python-0.1.0-cp311-abi3-linux_x86_64.whl"],
        )
        command = recorded["command"]
        assert command[command.index("--compatibility") + 1] == "linux"
        assert command[command.index("--auditwheel") + 1] == "skip"

    @pytest.mark.parametrize("platform", ["darwin", "win32"])
    def test_other_platforms_pass_no_linux_flags(self, tmp_path, monkeypatch, platform):
        recorded, _, _ = self._build(
            tmp_path,
            monkeypatch,
            platform,
            ["pybamm_python-0.1.0-cp311-abi3-macosx_11_0_arm64.whl"],
        )
        assert "--compatibility" not in recorded["command"]
        assert "--auditwheel" not in recorded["command"]

    @pytest.mark.parametrize(
        "wheel_names",
        [
            [],
            [
                "pybamm_python-0.1.0-cp311-abi3-linux_x86_64.whl",
                "pybamm_python-0.1.0-cp314-cp314-linux_x86_64.whl",
            ],
        ],
    )
    def test_rejects_anything_but_one_wheel(self, tmp_path, monkeypatch, wheel_names):
        with pytest.raises(RuntimeError, match=r"exactly one \.whl file"):
            self._build(tmp_path, monkeypatch, "linux", wheel_names)


class TestMaturinProject:
    def settings(self):
        return tomllib.loads(MATURIN_PROJECT_PATH.read_text())["tool"]["maturin"]

    def test_builds_abi3_py311_with_diffsol(self):
        settings = self.settings()
        assert settings["manifest-path"] == "pybamm-python/Cargo.toml"
        assert {"pyo3/abi3-py311", "diffsol"} <= set(settings["features"])

    def test_builds_a_locked_release(self):
        settings = self.settings()
        assert settings["profile"] == "release"
        assert settings["locked"] is True


class TestUnpackSources:
    def test_returns_the_project_without_its_pkg_info(self, tmp_path):
        module = load_hook_module()
        archive = make_sdist(
            tmp_path / "s.tar.gz",
            ["pybamm_python-0.1.0/PKG-INFO", "pybamm_python-0.1.0/Cargo.toml"],
        )
        project = module.unpack_sources(archive, tmp_path / "sources")
        assert project == tmp_path / "sources" / "pybamm_python-0.1.0"
        assert sorted(path.name for path in project.iterdir()) == ["Cargo.toml"]

    def test_rejects_more_than_one_top_level_entry(self, tmp_path):
        module = load_hook_module()
        archive = make_sdist(tmp_path / "s.tar.gz", ["a/Cargo.toml", "b/Cargo.toml"])
        with pytest.raises(RuntimeError, match=r"Expected one top-level directory"):
            module.unpack_sources(archive, tmp_path / "sources")

    def test_requires_tarfile_extraction_filters(self, tmp_path, monkeypatch):
        module = load_hook_module()
        archive = make_sdist(tmp_path / "s.tar.gz", ["a/Cargo.toml"])
        monkeypatch.delattr(module.tarfile, "data_filter")
        with pytest.raises(RuntimeError, match=r"requires Python 3\.11\.4"):
            module.unpack_sources(archive, tmp_path / "sources")
        assert not (tmp_path / "sources").exists()


class TestPackageSources:
    def _package(self, tmp_path, monkeypatch, lock_is_current=True):
        module, hook = make_hook(tmp_path, target_name="sdist")
        monkeypatch.setattr(module.shutil, "which", lambda _: "/usr/bin/cargo")
        calls = []

        def fake_run(command, cwd, check, **kwargs):
            calls.append((command, cwd))
            if command[0] == "cargo":
                if not lock_is_current:
                    raise module.subprocess.CalledProcessError(101, command)
                return
            out = Path(command[command.index("--out") + 1])
            make_sdist(
                out / "pybamm_python-0.1.0.tar.gz", ["pybamm_python-0.1.0/Cargo.toml"]
            )

        monkeypatch.setattr(module.subprocess, "run", fake_run)
        staging = tmp_path / "staging"
        staging.mkdir()
        return calls, lambda: hook._package_sources(tmp_path, staging)

    def test_checks_the_lockfile_then_runs_maturin_sdist(self, tmp_path, monkeypatch):
        calls, package = self._package(tmp_path, monkeypatch)
        sources = package()

        (lock_check, lock_cwd), (maturin, maturin_cwd) = calls
        assert lock_check[:3] == ["cargo", "metadata", "--locked"]
        assert maturin[:4] == [sys.executable, "-m", "maturin", "sdist"]
        assert lock_cwd == maturin_cwd == tmp_path
        assert (sources / "Cargo.toml").is_file()

    def test_a_stale_lockfile_stops_before_maturin(self, tmp_path, monkeypatch):
        calls, package = self._package(tmp_path, monkeypatch, lock_is_current=False)
        with pytest.raises(subprocess.CalledProcessError):
            package()
        assert [command[0] for command, _ in calls] == ["cargo"]

    def test_missing_cargo_raises_actionable_error(self, tmp_path, monkeypatch):
        module, hook = make_hook(tmp_path, target_name="sdist")
        monkeypatch.setattr(module.shutil, "which", lambda _: None)
        with pytest.raises(RuntimeError, match=r"requires a Rust toolchain"):
            hook._package_sources(tmp_path, tmp_path)


class TestBuildDataWiring:
    def _initialize(self, tmp_path, monkeypatch, version):
        _, hook = make_hook(tmp_path)
        monkeypatch.setattr(hook, "_crate_root", lambda: tmp_path)
        monkeypatch.setattr(
            hook,
            "_build_extension",
            lambda _: (Path("_core.abi3.so"), "cp311-abi3-linux_x86_64"),
        )
        build_data = {
            "artifacts": [],
            "force_include": {},
            "infer_tag": False,
            "pure_python": True,
        }
        hook.initialize(version, build_data)
        return build_data

    def test_standard_build_sets_the_tag_and_artifact(self, tmp_path, monkeypatch):
        build_data = self._initialize(tmp_path, monkeypatch, "standard")
        assert build_data["tag"] == "cp311-abi3-linux_x86_64"
        assert build_data["pure_python"] is False
        assert build_data["artifacts"] == ["/src/pybamm/rust/_core.abi3.so"]

    def test_editable_build_does_not_set_a_tag(self, tmp_path, monkeypatch):
        build_data = self._initialize(tmp_path, monkeypatch, "editable")
        assert "tag" not in build_data
        assert build_data["artifacts"] == ["/src/pybamm/rust/_core.abi3.so"]

    def _sdist_hook(self, tmp_path, package_sources):
        """Return an sdist hook and the list its packaging step appends its staging to."""
        _, hook = make_hook(tmp_path, target_name="sdist")
        staged = []

        def record(crate_root, staging):
            staged.append(staging)
            return package_sources(crate_root, staging)

        # Set on the instance, not by monkeypatch, which would keep the hook alive.
        hook._crate_root = lambda: tmp_path
        hook._package_sources = record
        return hook, staged

    def test_sdist_includes_the_sources_and_removes_them_after(self, tmp_path):
        hook, staged = self._sdist_hook(
            tmp_path, lambda _, staging: staging / "sources"
        )
        build_data = {"artifacts": [], "force_include": {}}
        hook.initialize("standard", build_data)
        (staging,) = staged
        assert staging.is_dir()
        assert build_data == {
            "artifacts": [],
            "force_include": {str(staging / "sources"): "pybamm-rust"},
        }

        hook.finalize("standard", build_data, "pybamm.tar.gz")
        assert not staging.exists()

    def test_failed_sdist_packaging_removes_the_staging_directory(self, tmp_path):
        def fail(_, staging):
            raise RuntimeError("maturin failed")

        hook, staged = self._sdist_hook(tmp_path, fail)
        with pytest.raises(RuntimeError, match=r"maturin failed"):
            hook.initialize("standard", {"artifacts": [], "force_include": {}})
        (staging,) = staged
        assert not staging.exists()

    def test_sdist_staging_is_removed_when_finalize_never_runs(self, tmp_path):
        # Hatchling skips `finalize` when writing the sdist archive fails.
        def initialize_then_drop():
            hook, staged = self._sdist_hook(
                tmp_path, lambda _, staging: staging / "sources"
            )
            hook.initialize("standard", {"artifacts": [], "force_include": {}})
            (staging,) = staged
            assert staging.is_dir()
            del hook
            gc.collect()
            return staging

        with pytest.warns(ResourceWarning, match=r"Implicitly cleaning up"):
            staging = initialize_then_drop()
        assert not staging.exists()
