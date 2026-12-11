import contextlib
import hashlib
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterator

import casadi

from pybamm import logger

# Cache of bundle-hash -> list of ``casadi.external`` wrappers, one per
# non-External input to that bundle. A single-Function call is a bundle of
# size one; no separate code path.
_CACHE: dict[str, list[casadi.Function]] = {}

# Only remove build artifacts older than this to avoid racing with another
# process's in-flight compile.
_STALE_TMP_AGE_S = 3600

# Per-attempt temp filenames have the form ``<stem>.<pid>.<32-hex-uuid>.c``
# or ``...<ext>.tmp``.
_PER_ATTEMPT_TOKEN = re.compile(r"\.\d+\.[0-9a-f]{32}(?:\.|$)")

_TMP_FILE_PREFIX = "pybamm_"

# Seconds between attempts to take a bundle lock another process holds.
_LOCK_POLL_S = 0.1

# Seconds to wait for another process's build of a bundle before building it anyway.
_LOCK_TIMEOUT_S = 600.0

# ``int NAME(const casadi_real** arg, ...);`` at the top level of the
# generated C marks an External sub-Function named ``NAME``. Decls for names
# defined in the same TU are fine; decls for anything else mean the caller
# wrapped an inner Function as an External before feeding it to a composite.
_EXTERN_DECL = re.compile(
    r"^\s*int\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*const\s+casadi_real\s*\*\*",
    re.MULTILINE,
)

_swept_dirs: set[str] = set()

_ALLOWED_COMPILERS = frozenset({"gcc", "clang", "cc", "g++", "clang++"})


def _default_cache_dir() -> str:
    d = os.environ.get("PYBAMM_CASADI_AOT_CACHE")
    if d:
        os.makedirs(d, exist_ok=True)
        return d
    d = os.path.join(tempfile.gettempdir(), f"{_TMP_FILE_PREFIX}casadi_aot")
    os.makedirs(d, exist_ok=True)
    return d


def _shared_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    if sys.platform == "win32":
        return ".dll"
    return ".so"


def aot_compile(fn_or_fns, **kwargs):
    """Ahead-of-time compile one or more casadi ``Function`` objects to a
    single shared library and return ``casadi.external`` wrappers.

    Accepts either a single ``casadi.Function`` (returns a Function) or a
    list/tuple of Functions (returns a list, one per input, in order). In
    either case everything is lowered in one ``CodeGenerator`` / ``gcc``
    invocation -- a single fn is a bundle of size one.

    Intended for the *outermost* Functions a solver hands off (e.g.
    ``rhs_algebraic``, ``jac_times_cjmass``, ``rootfn``, output-variable
    evaluators). Intermediate Functions should stay as MX/SX so
    ``casadi.CodeGenerator`` can inline them into one translation unit.
    Wrapping inner Functions as Externals forces cross-dylib dispatch and
    produces unresolvable ``extern`` declarations.

    Results are cached in-process (by a hash of the serialised forms) and on
    disk under ``$PYBAMM_CASADI_AOT_CACHE`` (default
    ``$TMPDIR/pybamm_casadi_aot``). Inputs already of class ``External`` are
    returned unchanged. On any failure, the original Function(s) are returned
    and a warning is logged.

    Parameters
    ----------
    fn_or_fns : casadi.Function or list of casadi.Function
    **kwargs
        ``cache_dir``, ``compiler`` and ``flags`` overrides.
    """
    is_single = isinstance(fn_or_fns, casadi.Function)
    fns = [fn_or_fns] if is_single else list(fn_or_fns)
    try:
        out = _aot_compile(fns, **kwargs)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as e:
        names = ", ".join(fn.name() for fn in fns)
        logger.warning(f"Failed to compile [{names}] with error: {e}")
        out = list(fns)
    return out[0] if is_single else out


def _aot_compile(
    fns: list[casadi.Function],
    *,
    cache_dir: str | None = None,
    compiler: str | None = None,
    flags: tuple[str, ...] | None = None,
) -> list[casadi.Function]:
    # Pass-through Externals; compile the rest together in one TU.
    result: list[casadi.Function] = list(fns)
    indices_to_compile = [
        i for i, fn in enumerate(fns) if fn.class_name() != "External"
    ]
    if not indices_to_compile:
        return result

    # Cache key: ordered hash of each fn's name + serialized form.
    hasher = hashlib.sha1(usedforsecurity=False)
    for idx in indices_to_compile:
        fn = fns[idx]
        hasher.update(fn.name().encode())
        hasher.update(b"\0")
        hasher.update(fn.serialize().encode())
        hasher.update(b"\0")
    key = hasher.hexdigest()[:16]

    cached = _CACHE.get(key)
    if cached is not None:
        for idx, ext_fn in zip(indices_to_compile, cached, strict=True):
            result[idx] = ext_fn
        return result

    if compiler is None:
        compiler = "gcc"
    if os.path.basename(compiler) not in _ALLOWED_COMPILERS:
        raise ValueError(
            f"Compiler '{compiler}' not in allowed list: {sorted(_ALLOWED_COMPILERS)}"
        )
    if flags is None:
        flags = ("-O3", "-march=native", "-fPIC")

    cdir = cache_dir or _default_cache_dir()
    _maybe_sweep_stale(cdir)

    # Single-fn bundles get named after the fn for readability; multi-fn
    # bundles are hash-only since the member list isn't knowable from the
    # filename anyway.
    fns_to_compile = [fns[idx] for idx in indices_to_compile]
    label = fns_to_compile[0].name() if len(fns_to_compile) == 1 else "bundle"
    stem = f"{_TMP_FILE_PREFIX}{label}_{key}"
    ext = _shared_ext()
    sofile = os.path.join(cdir, stem + ext)

    if not os.path.exists(sofile):
        _build_once(fns_to_compile, sofile, compiler, flags)

    ext_fns: list[casadi.Function] = []
    for idx, fn in zip(indices_to_compile, fns_to_compile, strict=True):
        ext_fn = casadi.external(fn.name(), sofile)
        result[idx] = ext_fn
        ext_fns.append(ext_fn)
    _CACHE[key] = ext_fns
    return result


def _build_once(
    fns: list[casadi.Function],
    sofile: str,
    compiler: str,
    flags: tuple[str, ...],
) -> None:
    """Build ``sofile`` from ``fns`` unless another process builds it first.

    Parameters
    ----------
    fns : list of casadi.Function
        The Functions to compile into one shared library.
    sofile : str
        Where to install the library.
    compiler : str
        The C compiler to run.
    flags : tuple of str
        The compiler's flags.

    Raises
    ------
    RuntimeError
        If another process's build of ``sofile`` failed while this one waited for it.
    """
    stem = os.path.splitext(sofile)[0]
    failure_record = stem + ".failed"
    failure_before = _read_failure(failure_record)
    with _bundle_lock(stem + ".lock"):
        # Whoever held the lock before us may have built it meanwhile.
        if os.path.exists(sofile):
            return
        failure = _read_failure(failure_record)
        if failure is not None and failure != failure_before:
            message = failure.partition("\n")[2]
            raise RuntimeError(
                f"Another process failed to build this bundle: {message}"
            )
        try:
            _build(fns, sofile, compiler, flags)
        except Exception as e:
            # A crash records nothing, so a waiter takes over the build instead.
            _record_failure(failure_record, e)
            raise
        with contextlib.suppress(OSError):
            os.remove(failure_record)


def _read_failure(path: str) -> str | None:
    """Return the failed-build record at ``path``, or None if there is none."""
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _record_failure(path: str, error: Exception) -> None:
    """Write a failed-build record, unique to this failure, to ``path``."""
    try:
        with open(path, "w") as f:
            f.write(f"{uuid.uuid4().hex}\n{type(error).__name__}: {error}")
    except OSError as e:
        logger.debug(f"Failed to record a failed build in {path}: {e}")


def _build(
    fns: list[casadi.Function],
    sofile: str,
    compiler: str,
    flags: tuple[str, ...],
) -> None:
    """Compile ``fns`` into one shared library and install it at ``sofile``."""
    cdir = os.path.dirname(sofile)
    stem, ext = os.path.splitext(os.path.basename(sofile))
    gen = casadi.CodeGenerator(stem, {"with_header": False})
    for fn in fns:
        gen.add(fn)
    c_source = gen.dump()

    bundled = {fn.name() for fn in fns}
    externs = set(_EXTERN_DECL.findall(c_source)) - bundled
    if externs:
        raise RuntimeError(
            f"References to External sub-Function(s) {sorted(externs)} "
            "cannot be linked. aot_compile should only be called on "
            "top-level Functions; keep intermediate Functions as MX/SX."
        )

    # Per-attempt names, so builds never share temp files and a killed one is swept.
    suffix = f".{os.getpid()}.{uuid.uuid4().hex}"
    tmp_cfile = os.path.join(cdir, stem + suffix + ".c")
    tmp_sofile = os.path.join(cdir, stem + suffix + ext + ".tmp")
    try:
        with open(tmp_cfile, "w") as f:
            f.write(c_source)
        subprocess.run(
            [compiler, *flags, "-shared", tmp_cfile, "-o", tmp_sofile],
            check=True,
        )
        os.replace(tmp_sofile, sofile)
        if os.environ.get("PYBAMM_CASADI_AOT_KEEP_C"):
            os.replace(tmp_cfile, os.path.join(cdir, stem + ".c"))
    finally:
        for p in (tmp_cfile, tmp_sofile):
            try:
                os.remove(p)
            except OSError:
                pass


@contextlib.contextmanager
def _bundle_lock(path: str) -> Iterator[None]:
    """Hold an exclusive lock on a file, shared across processes, for the block.

    If the file cannot be opened or locked, or another process holds it for longer
    than ``_LOCK_TIMEOUT_S``, the block runs without the lock. A holder that dies
    inside the block frees the lock, unless a process it forked there is still running.

    Parameters
    ----------
    path : str
        The lock file, created if missing.
    """
    with contextlib.ExitStack() as held:
        try:
            fd = _open_lock_file(path)
            held.callback(os.close, fd)
            if _wait_for_lock(fd, path):
                held.callback(_unlock, fd)
            else:
                held.close()
        except OSError as e:
            # The lock only saves duplicate work: builds publish atomically without it.
            logger.debug(f"Building without the lock {path}: {e}")
            held.close()
        yield


def _open_lock_file(path: str) -> int:
    """Open ``path`` for locking, creating it if missing."""
    try:
        # flock over NFS takes an exclusive lock only on a file open for writing.
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
    except PermissionError:
        # Another user's lock file: a local flock needs only read access.
        return os.open(path, os.O_RDONLY)


def _wait_for_lock(fd: int, path: str) -> bool:
    """Take an exclusive lock on ``fd``, waiting at most ``_LOCK_TIMEOUT_S`` for it.

    Parameters
    ----------
    fd : int
        A descriptor of the lock file.
    path : str
        The lock file's path, for log messages.

    Returns
    -------
    bool
        Whether the lock was taken.
    """
    if _try_lock(fd):
        return True
    logger.info(f"Waiting for the process holding {path}")
    deadline = time.monotonic() + _LOCK_TIMEOUT_S
    while time.monotonic() < deadline:
        time.sleep(_LOCK_POLL_S)
        if _try_lock(fd):
            return True
    logger.warning(
        f"Building without waiting further: another process has held {path} "
        f"for {_LOCK_TIMEOUT_S:g} s"
    )
    return False


def _try_lock(fd: int) -> bool:
    """Try once to take an exclusive lock on ``fd``; return whether it was taken."""
    if sys.platform == "win32":
        import msvcrt

        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except PermissionError:
            # Held elsewhere. LK_LOCK can't tell this apart: it reports every
            # failure as EDEADLOCK.
            return False
        return True
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _unlock(fd: int) -> None:
    """Release the exclusive lock held on ``fd``."""
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            # Closing fd alone would leave the lock held by any forked copy of it.
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError as e:
        # Closing fd still frees the lock, so a finished build stands.
        logger.debug(f"Failed to release a bundle lock: {e}")


def _maybe_sweep_stale(cdir: str) -> None:
    # Remove leaked per-attempt artifacts and orphan .c files once per
    # process. Only touches files matching our naming, and only if older
    # than ``_STALE_TMP_AGE_S``.
    if cdir in _swept_dirs:
        return
    _swept_dirs.add(cdir)

    try:
        entries = os.listdir(cdir)
    except OSError:
        return

    cutoff = time.time() - _STALE_TMP_AGE_S
    ext = _shared_ext()
    have_so = {n for n in entries if n.endswith(ext) and n.startswith(_TMP_FILE_PREFIX)}

    for name in entries:
        if not name.startswith(_TMP_FILE_PREFIX):
            continue
        path = os.path.join(cdir, name)
        try:
            if os.path.getmtime(path) > cutoff:
                continue

            is_per_attempt = bool(_PER_ATTEMPT_TOKEN.search(name))
            if is_per_attempt and (name.endswith((".tmp", ".c"))):
                os.remove(path)
                continue

            if name.endswith(".c") and not is_per_attempt:
                stem = name[: -len(".c")]
                if (stem + ext) not in have_so:
                    os.remove(path)
        except OSError:
            pass
