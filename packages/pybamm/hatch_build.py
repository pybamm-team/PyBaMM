"""Hatchling build hook that puts the Rust extension in the pybamm wheel and its sources in the sdist."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from packaging.utils import InvalidWheelFilename, parse_wheel_filename

# maturin's settings for the extension, at the root of the Cargo workspace.
MATURIN_PROJECT = "pyproject.toml"
DESTINATION = Path("src") / "pybamm" / "rust"
SDIST_DESTINATION = "pybamm-rust"
EXTENSION_SUFFIXES = (".so", ".pyd")

CARGO_MISSING = """\
Building PyBaMM from source requires a Rust toolchain (cargo >= 1.89), which was
not found on PATH. Install it from https://rustup.rs, or install a prebuilt wheel
with `pip install --only-binary pybamm pybamm`.
"""


def wheel_tag(wheel_name: str) -> str:
    """Return the single ``<python>-<abi>-<platform>`` tag of a wheel filename."""
    try:
        _, _, _, tags = parse_wheel_filename(wheel_name)
    except InvalidWheelFilename as error:
        raise RuntimeError(f"Cannot parse a wheel tag from {wheel_name!r}") from error
    # hatchling pastes the tag into the filename, and a tag set would need re-compressing.
    if len(tags) != 1:
        raise RuntimeError(
            f"Expected one tag in {wheel_name!r}, found {sorted(map(str, tags))}"
        )
    return str(next(iter(tags)))


def extract_extension(wheel: Path, destination: Path) -> Path:
    """Copy the single ``_core`` extension out of ``wheel`` into ``destination``."""
    with zipfile.ZipFile(wheel) as archive:
        members = [
            name
            for name in archive.namelist()
            if Path(name).name.startswith("_core") and name.endswith(EXTENSION_SUFFIXES)
        ]
        if len(members) != 1:
            raise RuntimeError(
                f"Expected exactly one _core extension in {wheel.name}, found {members}"
            )

        destination.mkdir(parents=True, exist_ok=True)
        # A stale version-specific .so shadows a new abi3 one; keep the checked-in _core.pyi.
        for stale in destination.glob("_core*"):
            if stale.name.endswith(EXTENSION_SUFFIXES):
                stale.unlink()

        target = destination / Path(members[0]).name
        staged = target.with_name(f"{target.name}.tmp")
        with archive.open(members[0]) as source, staged.open("wb") as sink:
            shutil.copyfileobj(source, sink)
        staged.replace(target)

    return target


def unpack_sources(archive: Path, destination: Path) -> Path:
    """Unpack the sdist ``maturin sdist`` wrote and return its project directory.

    Parameters
    ----------
    archive : pathlib.Path
        The ``.tar.gz`` maturin wrote.
    destination : pathlib.Path
        The directory to unpack into, which must be empty or absent.

    Returns
    -------
    pathlib.Path
        The unpacked project directory, without the ``PKG-INFO`` that names the crate.

    Raises
    ------
    RuntimeError
        If Python predates tarfile's extraction filters, or the archive does not
        hold exactly one top-level directory.
    """
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError(
            "Building the pybamm sdist requires Python 3.11.4 or later, for "
            "tarfile's extraction filters."
        )
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as source:
        source.extractall(destination, filter="data")

    entries = sorted(destination.iterdir())
    if len(entries) != 1 or not entries[0].is_dir():
        raise RuntimeError(
            f"Expected one top-level directory in {archive.name}, found "
            f"{[entry.name for entry in entries]}"
        )
    project = entries[0]
    (project / "PKG-INFO").unlink(missing_ok=True)
    return project


class RustBuildHook(BuildHookInterface):
    """Build the Rust extension into the wheel, and add its Cargo workspace to the sdist."""

    _staging: tempfile.TemporaryDirectory | None = None

    def initialize(self, version: str, build_data: dict) -> None:
        """Add the Rust sources to an sdist, or build the extension into a wheel."""
        crate_root = self._crate_root()

        if self.target_name == "sdist":
            # Read by hatchling while it writes the sdist. Hatchling skips `finalize`
            # if that write fails, so the TemporaryDirectory's finalizer is the fallback.
            staging = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            try:
                sources = self._package_sources(crate_root, Path(staging.name))
            except BaseException:
                staging.cleanup()
                raise
            self._staging = staging
            build_data["force_include"][str(sources)] = SDIST_DESTINATION
            return

        artifact, tag = self._build_extension(crate_root)

        # Otherwise the wheel is pure-Python and .gitignore's `*.so` hides the artifact.
        build_data["pure_python"] = False
        build_data["artifacts"].append(f"/{DESTINATION.as_posix()}/{artifact.name}")

        if version != "editable":
            build_data["tag"] = tag

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        """Remove the Rust sources unpacked for an sdist."""
        if self._staging is not None:
            self._staging.cleanup()
            self._staging = None

    def _crate_root(self) -> Path:
        """Locate the Cargo workspace, which holds maturin's settings, in the monorepo or an sdist."""
        root = Path(self.root)
        for candidate in (root.parent / "pybamm-rust", root / "pybamm-rust"):
            if (candidate / MATURIN_PROJECT).is_file():
                return candidate
        raise RuntimeError(
            f"Could not find {MATURIN_PROJECT} under {root.parent / 'pybamm-rust'} "
            f"or {root / 'pybamm-rust'}"
        )

    def _run_maturin(
        self, crate_root: Path, arguments: list[str], out: Path, suffix: str
    ) -> Path:
        """Run maturin in the Cargo workspace and return the one file it writes.

        Parameters
        ----------
        crate_root : pathlib.Path
            The Cargo workspace holding maturin's ``pyproject.toml``.
        arguments : list[str]
            The maturin subcommand and its options.
        out : pathlib.Path
            The directory maturin writes to.
        suffix : str
            The suffix of the file maturin writes, such as ``.whl``.

        Returns
        -------
        pathlib.Path
            The file maturin wrote.

        Raises
        ------
        RuntimeError
            If cargo is not on PATH, or maturin does not write exactly one such file.
        subprocess.CalledProcessError
            If maturin fails.
        """
        if shutil.which("cargo") is None:
            raise RuntimeError(CARGO_MISSING)

        command = [sys.executable, "-m", "maturin", *arguments, "--out", str(out)]
        subprocess.run(command, cwd=crate_root, check=True)
        outputs = sorted(out.glob(f"*{suffix}"))
        if len(outputs) != 1:
            raise RuntimeError(
                f"Expected maturin to write exactly one {suffix} file, found "
                f"{[path.name for path in outputs]}"
            )
        return outputs[0]

    def _build_extension(self, crate_root: Path) -> tuple[Path, str]:
        """Compile the extension with maturin and copy it into ``pybamm/rust/``.

        Parameters
        ----------
        crate_root : pathlib.Path
            The Cargo workspace holding maturin's ``pyproject.toml``.

        Returns
        -------
        tuple[pathlib.Path, str]
            The copied extension and the tag of the wheel maturin built.

        Raises
        ------
        RuntimeError
            If cargo is not on PATH, or maturin does not build exactly one wheel
            holding one ``_core`` extension under a single tag.
        subprocess.CalledProcessError
            If maturin fails.
        """
        # Target the interpreter building pybamm: maturin then skips abi3 where it
        # can't load, as on free-threaded CPython.
        arguments = ["build", "--interpreter", sys.executable]
        if sys.platform.startswith("linux"):
            # Let auditwheel own manylinux compliance and retagging downstream.
            arguments += ["--compatibility", "linux", "--auditwheel", "skip"]

        with tempfile.TemporaryDirectory() as staging:
            wheel = self._run_maturin(crate_root, arguments, Path(staging), ".whl")
            return (
                extract_extension(wheel, Path(self.root) / DESTINATION),
                wheel_tag(wheel.name),
            )

    def _package_sources(self, crate_root: Path, staging: Path) -> Path:
        """Package the Cargo workspace with ``maturin sdist`` and unpack it.

        Parameters
        ----------
        crate_root : pathlib.Path
            The Cargo workspace holding maturin's ``pyproject.toml``.
        staging : pathlib.Path
            An empty directory to package and unpack into.

        Returns
        -------
        pathlib.Path
            The unpacked Cargo workspace.

        Raises
        ------
        RuntimeError
            If cargo is not on PATH, or maturin does not write exactly one sdist.
        subprocess.CalledProcessError
            If ``Cargo.lock`` is out of date, or maturin fails.
        """
        if shutil.which("cargo") is None:
            raise RuntimeError(CARGO_MISSING)
        # `maturin sdist` rewrites a stale Cargo.lock, in the sdist and in place, despite `locked`.
        subprocess.run(
            ["cargo", "metadata", "--locked", "--format-version", "1"],
            cwd=crate_root,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        archive = self._run_maturin(crate_root, ["sdist"], staging, ".tar.gz")
        return unpack_sources(archive, staging / "sources")
