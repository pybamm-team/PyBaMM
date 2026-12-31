#
# Tests for ahead-of-time (AOT) compilation of casadi functions
#
import errno
import logging
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import casadi
import numpy as np
import pytest

from pybamm.codegen import compilation as compilation_module
from pybamm.codegen.compilation import (
    _CACHE,
    _PER_ATTEMPT_TOKEN,
    _STALE_TMP_AGE_S,
    _bundle_lock,
    _default_cache_dir,
    _maybe_sweep_stale,
    _shared_ext,
    _swept_dirs,
    aot_compile,
)


def _has_compiler():
    return shutil.which("gcc") is not None or shutil.which("cc") is not None


pytestmark = pytest.mark.skipif(
    not _has_compiler(), reason="No C compiler available for AOT compilation"
)


@pytest.fixture
def cache_dir(tmp_path):
    d = tmp_path / "aot_cache"
    d.mkdir()
    return str(d)


@pytest.fixture(autouse=True)
def _clear_in_memory_cache():
    cache_snapshot = dict(_CACHE)
    swept_snapshot = set(_swept_dirs)
    _CACHE.clear()
    _swept_dirs.clear()
    try:
        yield
    finally:
        _CACHE.clear()
        _CACHE.update(cache_snapshot)
        _swept_dirs.clear()
        _swept_dirs.update(swept_snapshot)


def _make_simple_fn(name="test_aot_simple"):
    x = casadi.MX.sym("x", 3)
    y = casadi.MX.sym("y")
    expr = casadi.sin(x) + y * x
    return casadi.Function(name, [x, y], [expr])


def _raise_build_error(*args, **kwargs):
    raise RuntimeError("build failed")


def _lock_file_after_failed_build(f, cache_dir):
    """Fail one build of ``f`` in ``cache_dir`` and return the lock file it leaves."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(compilation_module, "_build", _raise_build_error)
        assert aot_compile(f, cache_dir=cache_dir) is f
    (lock,) = [p for p in os.listdir(cache_dir) if p.endswith(".lock")]
    return os.path.join(cache_dir, lock)


# msvcrt's locking modes, for the fake msvcrt the Windows lock tests run against.
_LK_UNLCK = 0
_LK_NBLCK = 2


def _pretend_windows(monkeypatch, locking):
    msvcrt = types.ModuleType("msvcrt")
    msvcrt.LK_UNLCK = _LK_UNLCK
    msvcrt.LK_NBLCK = _LK_NBLCK
    msvcrt.locking = locking
    monkeypatch.setitem(sys.modules, "msvcrt", msvcrt)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(compilation_module, "_LOCK_POLL_S", 0)


# Run in a fresh interpreter: holds the bundle lock at argv[1], then touches argv[2].
_HOLD_LOCK = """
import sys, time
from pybamm.codegen.compilation import _bundle_lock
with _bundle_lock(sys.argv[1]):
    open(sys.argv[2], "w").close()
    time.sleep(60)
"""

# Forks a child inside the lock block at argv[1], leaves it, and writes the pid to argv[2].
_FORK_WHILE_LOCKED = """
import os, sys, time
from pybamm.codegen.compilation import _bundle_lock
with _bundle_lock(sys.argv[1]):
    pid = os.fork()
    if pid == 0:
        time.sleep(60)
        os._exit(0)
with open(sys.argv[2], "w") as f:
    f.write(str(pid))
"""


class TestAotCompile:
    def test_compiles_to_external(self, cache_dir):
        f = _make_simple_fn("test_aot_compiles_to_external")
        assert f.class_name() != "External"

        g = aot_compile(f, cache_dir=cache_dir)

        assert g.class_name() == "External"
        produced = [p for p in os.listdir(cache_dir) if p.endswith(_shared_ext())]
        assert len(produced) == 1
        assert f.name() in produced[0]

    def test_outputs_match_original(self, cache_dir):
        f = _make_simple_fn("test_aot_outputs_match")
        g = aot_compile(f, cache_dir=cache_dir)

        rng = np.random.default_rng(0)
        for _ in range(5):
            xv = rng.standard_normal(3)
            yv = float(rng.standard_normal())
            np.testing.assert_allclose(
                np.array(g(xv, yv)).flatten(),
                np.array(f(xv, yv)).flatten(),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_in_memory_cache_hit(self, cache_dir):
        f = _make_simple_fn("test_aot_inmem_cache")
        g1 = aot_compile(f, cache_dir=cache_dir)
        g2 = aot_compile(f, cache_dir=cache_dir)
        assert g1 is g2

    def test_on_disk_cache_skips_recompile(self, cache_dir):
        f = _make_simple_fn("test_aot_disk_cache")
        _ = aot_compile(f, cache_dir=cache_dir)
        sofile = next(
            os.path.join(cache_dir, p)
            for p in os.listdir(cache_dir)
            if p.endswith(_shared_ext())
        )
        mtime_before = os.path.getmtime(sofile)

        _CACHE.clear()

        called = []
        original_run = compilation_module.subprocess.run

        def fake_run(*args, **kwargs):  # pragma: no cover - fail path
            called.append(args)
            return original_run(*args, **kwargs)

        compilation_module.subprocess.run = fake_run
        try:
            g2 = aot_compile(f, cache_dir=cache_dir)
        finally:
            compilation_module.subprocess.run = original_run

        assert called == [], "gcc was invoked despite an existing on-disk .dylib"
        assert g2.class_name() == "External"
        assert os.path.getmtime(sofile) == mtime_before
        np.testing.assert_allclose(
            np.array(g2(np.array([0.1, 0.2, 0.3]), 1.5)).flatten(),
            np.array(f(np.array([0.1, 0.2, 0.3]), 1.5)).flatten(),
        )

    def test_concurrent_calls_compile_a_bundle_once(self, cache_dir, monkeypatch):
        f = _make_simple_fn("test_aot_concurrent_once")
        n_callers = 4
        compiles = []
        original_run = compilation_module.subprocess.run

        def slow_run(*args, **kwargs):
            compiles.append(args)
            # Keeps the first build in progress until every caller has looked
            # for the shared library.
            time.sleep(0.5)
            return original_run(*args, **kwargs)

        monkeypatch.setattr(compilation_module.subprocess, "run", slow_run)
        barrier = threading.Barrier(n_callers)

        def call():
            barrier.wait()
            return aot_compile(f, cache_dir=cache_dir)

        with ThreadPoolExecutor(n_callers) as pool:
            results = list(pool.map(lambda _: call(), range(n_callers)))

        assert len(compiles) == 1
        for g in results:
            assert g.class_name() == "External"
            np.testing.assert_allclose(
                np.array(g(np.array([0.1, 0.2, 0.3]), 1.5)).flatten(),
                np.array(f(np.array([0.1, 0.2, 0.3]), 1.5)).flatten(),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_external_input_passes_through(self, cache_dir):
        f = _make_simple_fn("test_aot_external_passthrough")
        g = aot_compile(f, cache_dir=cache_dir)
        assert g.class_name() == "External"

        n_dylibs_before = sum(
            1 for p in os.listdir(cache_dir) if p.endswith(_shared_ext())
        )

        called = []
        original_run = compilation_module.subprocess.run

        def fake_run(*args, **kwargs):  # pragma: no cover - fail path
            called.append(args)
            return original_run(*args, **kwargs)

        compilation_module.subprocess.run = fake_run
        try:
            g2 = aot_compile(g, cache_dir=cache_dir)
        finally:
            compilation_module.subprocess.run = original_run

        assert g2 is g
        assert called == []
        n_dylibs_after = sum(
            1 for p in os.listdir(cache_dir) if p.endswith(_shared_ext())
        )
        assert n_dylibs_after == n_dylibs_before

    def test_compiler_failure_returns_original(self, cache_dir, caplog):
        f = _make_simple_fn("test_aot_compiler_failure")
        with caplog.at_level(logging.WARNING, logger="pybamm.logger"):
            g = aot_compile(f, cache_dir=cache_dir, compiler="nonexistent_compiler_x")
        assert g is f
        assert not any(p.endswith(_shared_ext()) for p in os.listdir(cache_dir))
        assert len(_CACHE) == 0
        assert any("Failed to compile" in r.getMessage() for r in caplog.records)

    def test_atomic_install_no_partial_dylib_on_failure(self, cache_dir):
        f = _make_simple_fn("test_aot_atomic_install")

        original_run = compilation_module.subprocess.run

        def failing_run(args, *a, **kw):
            output_path = args[args.index("-o") + 1]
            with open(output_path, "wb") as fh:
                fh.write(b"not a valid shared library")
            raise compilation_module.subprocess.CalledProcessError(1, args)

        compilation_module.subprocess.run = failing_run
        try:
            g = aot_compile(f, cache_dir=cache_dir)
        finally:
            compilation_module.subprocess.run = original_run

        assert g is f
        assert not any(p.endswith(_shared_ext()) for p in os.listdir(cache_dir))
        assert not any(p.endswith(".tmp") for p in os.listdir(cache_dir))

    def test_default_cache_dir_env_override(self, tmp_path, monkeypatch):
        target = tmp_path / "envcache" / "deep"
        monkeypatch.setenv("PYBAMM_CASADI_AOT_CACHE", str(target))
        d = _default_cache_dir()
        assert d == str(target)
        assert os.path.isdir(d)

    def test_different_functions_get_distinct_cache_entries(self, cache_dir):
        f1 = _make_simple_fn("test_aot_distinct_a")
        f2 = _make_simple_fn("test_aot_distinct_b")
        g1 = aot_compile(f1, cache_dir=cache_dir)
        g2 = aot_compile(f2, cache_dir=cache_dir)
        assert g1 is not g2
        assert len(_CACHE) == 2

    def test_bundle_compiles_to_single_dylib(self, cache_dir):
        x = casadi.MX.sym("x", 3)
        y = casadi.MX.sym("y")
        f1 = casadi.Function("test_bundle_f1", [x, y], [casadi.sin(x) + y])
        f2 = casadi.Function("test_bundle_f2", [x, y], [casadi.cos(x) * y])

        g1, g2 = aot_compile([f1, f2], cache_dir=cache_dir)

        assert g1.class_name() == "External"
        assert g2.class_name() == "External"
        produced = [p for p in os.listdir(cache_dir) if p.endswith(_shared_ext())]
        assert len(produced) == 1
        assert "bundle_" in produced[0]

        rng = np.random.default_rng(0)
        for _ in range(3):
            xv = rng.standard_normal(3)
            yv = float(rng.standard_normal())
            np.testing.assert_allclose(
                np.array(g1(xv, yv)).flatten(),
                np.array(f1(xv, yv)).flatten(),
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                np.array(g2(xv, yv)).flatten(),
                np.array(f2(xv, yv)).flatten(),
                rtol=1e-12,
                atol=1e-12,
            )

    def test_bundle_inlines_cross_fn_calls(self, cache_dir):
        # When one bundled fn calls another, CodeGenerator defines both in the
        # same TU so the linker never sees an unresolved extern.
        x = casadi.MX.sym("x")
        inner = casadi.Function("test_bundle_inner", [x], [x * x])
        outer = casadi.Function("test_bundle_outer", [x], [inner(x) + 1.0])

        _, g_outer = aot_compile([inner, outer], cache_dir=cache_dir)
        np.testing.assert_allclose(float(g_outer(3.0)), 10.0)

    def test_bundle_passthrough_externals(self, cache_dir):
        # Already-External inputs must be returned unchanged; only remaining
        # Functions get compiled.
        x = casadi.MX.sym("x")
        f = casadi.Function("test_bundle_pt_f", [x], [x + 1.0])
        ext_f = aot_compile(f, cache_dir=cache_dir)

        g = casadi.Function("test_bundle_pt_g", [x], [x * 2.0])
        out_ext_f, out_g = aot_compile([ext_f, g], cache_dir=cache_dir)
        assert out_ext_f is ext_f
        assert out_g.class_name() == "External"

    def test_composite_of_external_raises(self, cache_dir, caplog):
        # Building a Function on top of an already-AOT'd sub produces ``extern``
        # decls in the generated C that the linker can't resolve. aot_compile
        # is a boundary tool: it must refuse to compile this shape, and the
        # caller keeps intermediates as MX/SX.
        x = casadi.MX.sym("x")
        leaf = casadi.Function("test_aot_boundary_leaf", [x], [x * x])
        ext_leaf = aot_compile(leaf, cache_dir=cache_dir)
        assert ext_leaf.class_name() == "External"

        composite = casadi.Function(
            "test_aot_boundary_composite", [x], [ext_leaf(x) + 1.0]
        )
        with caplog.at_level(logging.WARNING, logger="pybamm"):
            result = aot_compile(composite, cache_dir=cache_dir)
        # aot_compile logs + returns the original fn on failure.
        assert result is composite
        assert any(
            "only be called on top-level Functions" in rec.message
            for rec in caplog.records
        )


class TestBundleLock:
    def test_a_later_call_rebuilds_after_a_failed_build(self, cache_dir, monkeypatch):
        f = _make_simple_fn("test_aot_failed_then_retried")
        original_run = compilation_module.subprocess.run

        def failing_run(args, *a, **kw):
            raise compilation_module.subprocess.CalledProcessError(1, args)

        monkeypatch.setattr(compilation_module.subprocess, "run", failing_run)
        assert aot_compile(f, cache_dir=cache_dir) is f
        assert any(p.endswith(".failed") for p in os.listdir(cache_dir))

        monkeypatch.setattr(compilation_module.subprocess, "run", original_run)
        assert aot_compile(f, cache_dir=cache_dir).class_name() == "External"
        assert not any(p.endswith(".failed") for p in os.listdir(cache_dir))

    def test_waiters_fall_back_when_the_build_they_waited_for_fails(
        self, cache_dir, monkeypatch, caplog
    ):
        f = _make_simple_fn("test_aot_waiter_skips_failed_build")
        building = threading.Event()
        fail_now = threading.Event()
        builds = []

        def failing_build(*args, **kwargs):
            builds.append(args)
            building.set()
            fail_now.wait(timeout=30)
            raise RuntimeError("compiler ran out of memory")

        monkeypatch.setattr(compilation_module, "_build", failing_build)
        monkeypatch.setattr(compilation_module, "_LOCK_POLL_S", 0.01)
        results = {}

        def call(role):
            results[role] = aot_compile(f, cache_dir=cache_dir)

        with caplog.at_level(logging.INFO, logger="pybamm.logger"):
            holder = threading.Thread(target=call, args=("holder",))
            holder.start()
            assert building.wait(timeout=30)
            waiter = threading.Thread(target=call, args=("waiter",))
            waiter.start()
            deadline = time.monotonic() + 30
            while "Waiting for the process holding" not in caplog.text:
                assert time.monotonic() < deadline, "the waiter never waited"
                time.sleep(0.01)
            fail_now.set()
            holder.join(timeout=30)
            waiter.join(timeout=30)

        assert len(builds) == 1
        assert results == {"holder": f, "waiter": f}
        assert (
            "Another process failed to build this bundle: RuntimeError: compiler ran out of memory"
            in caplog.text
        )

    def test_stops_waiting_for_a_lock_held_too_long(
        self, tmp_path, monkeypatch, caplog
    ):
        monkeypatch.setattr(compilation_module, "_LOCK_TIMEOUT_S", 0.2)
        monkeypatch.setattr(compilation_module, "_LOCK_POLL_S", 0.01)
        path = str(tmp_path / "bundle.lock")

        with _bundle_lock(path), caplog.at_level(logging.INFO, logger="pybamm.logger"):
            start = time.monotonic()
            with _bundle_lock(path):
                waited = time.monotonic() - start

        assert waited >= 0.2
        assert "Waiting for the process holding" in caplog.text
        assert "Building without waiting further" in caplog.text

    def test_waiter_builds_once_the_lock_holder_dies(self, cache_dir, tmp_path):
        f = _make_simple_fn("test_aot_takeover")
        lock = _lock_file_after_failed_build(f, cache_dir)
        holding = tmp_path / "holding"
        holder = subprocess.Popen(
            [sys.executable, "-c", _HOLD_LOCK, lock, str(holding)]
        )
        try:
            deadline = time.monotonic() + 60
            while not holding.exists():
                assert holder.poll() is None, "the lock holder exited early"
                assert time.monotonic() < deadline, "the holder never took the lock"
                time.sleep(0.05)

            results = []
            waiter = threading.Thread(
                target=lambda: results.append(aot_compile(f, cache_dir=cache_dir)),
                daemon=True,
            )
            waiter.start()
            waiter.join(timeout=1)
            assert waiter.is_alive(), (
                "aot_compile built while another process held the lock"
            )

            holder.kill()
            holder.wait(timeout=30)
            waiter.join(timeout=60)
            assert not waiter.is_alive(), "the lock outlived the process holding it"
        finally:
            holder.kill()
            holder.wait()

        assert results[0].class_name() == "External"

    @pytest.mark.skipif(sys.platform == "win32", reason="fork is POSIX-only")
    def test_leaving_the_block_unlocks_despite_a_forked_child(self, tmp_path):
        import fcntl

        lock = str(tmp_path / "bundle.lock")
        pid_file = tmp_path / "child.pid"
        subprocess.run(
            [sys.executable, "-c", _FORK_WHILE_LOCKED, lock, str(pid_file)],
            check=True,
            timeout=120,
        )
        child = int(pid_file.read_text())
        fd = os.open(lock, os.O_RDONLY)
        try:
            os.kill(child, 0)  # the forked child, and its copy of the lock, still live
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pytest.fail("a forked child kept the lock after the block exited")
        finally:
            os.close(fd)
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def test_compiles_with_a_read_only_lock_file(self, cache_dir):
        # As left by another user's failed build in a shared cache.
        f = _make_simple_fn("test_aot_read_only_lock")
        lock = _lock_file_after_failed_build(f, cache_dir)
        os.chmod(lock, 0o444)

        assert aot_compile(f, cache_dir=cache_dir).class_name() == "External"

    @pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX-only")
    def test_compiles_when_the_filesystem_cannot_lock(self, cache_dir, monkeypatch):
        import fcntl

        def flock(fd, operation):
            raise OSError(errno.ENOSYS, "Function not implemented")

        monkeypatch.setattr(fcntl, "flock", flock)
        f = _make_simple_fn("test_aot_no_flock")

        assert aot_compile(f, cache_dir=cache_dir).class_name() == "External"

    def test_opens_the_lock_file_for_writing_when_it_can(self, tmp_path):
        # flock over NFS takes an exclusive lock only on a file open for writing.
        path = str(tmp_path / "bundle.lock")
        real_open = os.open
        flags_used = []

        def recording_open(file, flags, *args, **kwargs):
            if file == path:
                flags_used.append(flags)
            return real_open(file, flags, *args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "open", recording_open)
            with _bundle_lock(path):
                pass

        assert len(flags_used) == 1
        assert flags_used[0] & os.O_RDWR

    @pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX-only")
    def test_a_failed_unlock_keeps_the_build(self, cache_dir, monkeypatch):
        import fcntl

        real_flock = fcntl.flock

        def flock(fd, operation):
            if operation == fcntl.LOCK_UN:
                raise OSError(errno.EIO, "Input/output error")
            return real_flock(fd, operation)

        monkeypatch.setattr(fcntl, "flock", flock)
        f = _make_simple_fn("test_aot_failed_unlock")

        assert aot_compile(f, cache_dir=cache_dir).class_name() == "External"

    def test_windows_waits_while_another_process_holds_the_lock(self, tmp_path):
        calls = []

        def locking(fd, mode, nbytes):
            # Another process holds the lock for the first two attempts.
            calls.append(mode)
            if mode == _LK_NBLCK and calls.count(_LK_NBLCK) <= 2:
                raise PermissionError(errno.EACCES, "Permission denied")

        with pytest.MonkeyPatch.context() as mp:
            _pretend_windows(mp, locking)
            with _bundle_lock(str(tmp_path / "bundle.lock")):
                calls.append("block")

        assert calls == [_LK_NBLCK, _LK_NBLCK, _LK_NBLCK, "block", _LK_UNLCK]

    def test_windows_runs_the_block_unlocked_when_locking_fails(self, tmp_path):
        calls = []

        def locking(fd, mode, nbytes):
            calls.append(mode)
            raise OSError(errno.EINVAL, "Invalid argument")

        with pytest.MonkeyPatch.context() as mp:
            _pretend_windows(mp, locking)
            with _bundle_lock(str(tmp_path / "bundle.lock")):
                calls.append("block")

        assert calls == [_LK_NBLCK, "block"]


class TestAotCleanup:
    def test_c_source_is_deleted_after_successful_compile(self, cache_dir):
        f = _make_simple_fn("test_aot_c_deleted")
        aot_compile(f, cache_dir=cache_dir)

        files = os.listdir(cache_dir)
        assert not any(p.endswith(".c") for p in files)
        assert not any(p.endswith(".tmp") for p in files)
        assert sum(1 for p in files if p.endswith(_shared_ext())) == 1

    def test_c_source_is_kept_when_env_var_is_set(self, cache_dir, monkeypatch):
        monkeypatch.setenv("PYBAMM_CASADI_AOT_KEEP_C", "1")
        f = _make_simple_fn("test_aot_c_kept")
        aot_compile(f, cache_dir=cache_dir)

        files = os.listdir(cache_dir)
        c_files = [p for p in files if p.endswith(".c")]
        assert len(c_files) == 1
        assert not _PER_ATTEMPT_TOKEN.search(c_files[0])
        assert sum(1 for p in files if p.endswith(_shared_ext())) == 1

    def test_per_attempt_paths_used_for_concurrency_safety(self, cache_dir):
        f = _make_simple_fn("test_aot_per_attempt_paths")

        captured = {}
        original_run = compilation_module.subprocess.run

        def spying_run(args, *a, **kw):
            captured["args"] = list(args)
            return original_run(args, *a, **kw)

        compilation_module.subprocess.run = spying_run
        try:
            aot_compile(f, cache_dir=cache_dir)
        finally:
            compilation_module.subprocess.run = original_run

        gcc_args = captured["args"]
        cfile = next(a for a in gcc_args if a.endswith(".c"))
        tmp_sofile = gcc_args[gcc_args.index("-o") + 1]

        assert _PER_ATTEMPT_TOKEN.search(os.path.basename(cfile))
        assert _PER_ATTEMPT_TOKEN.search(os.path.basename(tmp_sofile))
        assert tmp_sofile != os.path.join(
            cache_dir, "pybamm_test_aot_per_attempt_paths_*"
        )

    def test_sweep_removes_stale_tmp_files(self, cache_dir):
        old_tmp = os.path.join(
            cache_dir,
            f"pybamm_oldfn_0123456789abcdef.999.{'a' * 32}{_shared_ext()}.tmp",
        )
        with open(old_tmp, "wb") as fh:
            fh.write(b"junk from a killed build")
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(old_tmp, (old, old))

        _maybe_sweep_stale(cache_dir)

        assert not os.path.exists(old_tmp)

    def test_sweep_removes_stale_per_attempt_c_files(self, cache_dir):
        old_c = os.path.join(
            cache_dir,
            f"pybamm_oldfn_0123456789abcdef.999.{'b' * 32}.c",
        )
        with open(old_c, "w") as fh:
            fh.write("/* junk */")
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(old_c, (old, old))

        _maybe_sweep_stale(cache_dir)

        assert not os.path.exists(old_c)

    def test_sweep_removes_canonical_orphan_c_files(self, cache_dir):
        orphan_c = os.path.join(cache_dir, "pybamm_oldfn_0123456789abcdef.c")
        with open(orphan_c, "w") as fh:
            fh.write("/* orphan */")
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(orphan_c, (old, old))

        _maybe_sweep_stale(cache_dir)

        assert not os.path.exists(orphan_c)

    def test_sweep_keeps_canonical_c_when_dylib_exists(self, cache_dir):
        stem = "pybamm_oldfn_0123456789abcdef"
        c_path = os.path.join(cache_dir, stem + ".c")
        so_path = os.path.join(cache_dir, stem + _shared_ext())
        for p in (c_path, so_path):
            with open(p, "wb") as fh:
                fh.write(b"x")
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(c_path, (old, old))
        os.utime(so_path, (old, old))

        _maybe_sweep_stale(cache_dir)

        assert os.path.exists(c_path)
        assert os.path.exists(so_path)

    def test_sweep_keeps_recent_files(self, cache_dir):
        recent_tmp = os.path.join(
            cache_dir,
            f"pybamm_inflight_0123456789abcdef.111.{'c' * 32}{_shared_ext()}.tmp",
        )
        recent_c = os.path.join(
            cache_dir,
            f"pybamm_inflight_0123456789abcdef.111.{'d' * 32}.c",
        )
        for p in (recent_tmp, recent_c):
            with open(p, "wb") as fh:
                fh.write(b"in-flight build")

        _maybe_sweep_stale(cache_dir)

        assert os.path.exists(recent_tmp)
        assert os.path.exists(recent_c)

    def test_sweep_ignores_unrelated_files(self, cache_dir):
        unrelated = [
            os.path.join(cache_dir, "important_user_file.c"),
            os.path.join(cache_dir, "important_user_file.tmp"),
            os.path.join(cache_dir, "notes.txt"),
            os.path.join(cache_dir, "pybamm_no_extension"),
        ]
        for p in unrelated:
            with open(p, "wb") as fh:
                fh.write(b"keep me")
            old = time.time() - _STALE_TMP_AGE_S - 60
            os.utime(p, (old, old))

        _maybe_sweep_stale(cache_dir)

        for p in unrelated:
            assert os.path.exists(p)

    def test_sweep_keeps_lock_files(self, cache_dir):
        # Removing a lock file another process holds would let a third take
        # a fresh lock on a new file and compile alongside it.
        lock = os.path.join(cache_dir, "pybamm_oldfn_0123456789abcdef.lock")
        with open(lock, "wb"):
            pass
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(lock, (old, old))

        _maybe_sweep_stale(cache_dir)

        assert os.path.exists(lock)

    def test_sweep_runs_at_most_once_per_cdir(self, cache_dir, monkeypatch):
        calls = []
        original_listdir = os.listdir

        def spying_listdir(path):
            if path == cache_dir:
                calls.append(path)
            return original_listdir(path)

        monkeypatch.setattr(os, "listdir", spying_listdir)

        _maybe_sweep_stale(cache_dir)
        _maybe_sweep_stale(cache_dir)
        _maybe_sweep_stale(cache_dir)

        assert len(calls) == 1

    def test_aot_compile_triggers_sweep(self, cache_dir):
        old_tmp = os.path.join(
            cache_dir,
            f"pybamm_legacy_0123456789abcdef.999.{'e' * 32}{_shared_ext()}.tmp",
        )
        with open(old_tmp, "wb") as fh:
            fh.write(b"junk")
        old = time.time() - _STALE_TMP_AGE_S - 60
        os.utime(old_tmp, (old, old))

        aot_compile(_make_simple_fn("test_aot_sweep_trigger"), cache_dir=cache_dir)

        assert not os.path.exists(old_tmp)
