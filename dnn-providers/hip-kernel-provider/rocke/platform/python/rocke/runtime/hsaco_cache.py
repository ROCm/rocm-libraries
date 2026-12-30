# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Opt-in on-disk cache of the code objects COMGR builds.

``ROCKE_HSACO_CACHE=<dir>`` turns it on for this process and every process it
starts (the variable is inherited); unset or empty, it is off and
:func:`rocke.runtime.comgr.build_hsaco_from_llvm_ir` and
:func:`~rocke.runtime.comgr.build_hsaco_from_llvm_modules` compile exactly as
they would without this module, which they do not even import. It is a
developer tool for repeated local runs (tests, sweeps); CI leaves it off.
There is no in-process layer: repeats of a request inside one process are
already served by COMGR's own cache (``AMD_COMGR_CACHE``, on by default).

What it covers: every compile through those two functions, in this process,
in a worker process started by a pool, and with ``fresh_process=True`` (the
parent looks the object up; on a miss the fresh child compiles with the disk
cache off, so its result is stored once, under the fresh-process key). Hence
:func:`rocke.helpers.compile.compile_kernel`, ``compile_module``,
``compile_comgr_input`` and every other caller of the two functions. What it
does not cover: code objects not built by COMGR in this package (HIP C++
through ``amdclang++``: ``compile_kernel_via_hip``; ``llc``/``ld.lld`` runs of
the test tools) and caches of their own (``ROCKE_BWD_HSACO_CACHE`` of the
attention backward lane and the conv ``KernelCache``, which sit above this one
and keep working unchanged; they may name the same directory: their files and
this cache's ``hsaco-v1`` and ``sessions`` subdirectories do not collide).

The key (:func:`entry_key`) is a SHA-256 over every input that decides the
bytes COMGR returns:

* the LLVM IR text of each module, in order, and whether several modules are
  linked (``build_hsaco_from_llvm_modules``) -- the IR is what was emitted,
  so a change of emitter, spec, ``ROCKE_LLVM_FLAVOR`` or ``ROCKE_DEBUG_LOC``
  changes the key by itself, and a test that patches an emitter cannot be
  served the unpatched kernel;
* the target ISA name and the COMGR option list actually passed (the
  ``["-O3"]`` default made explicit), and the options COMGR itself adds from
  the environment (``AMD_COMGR_DRIVER_OPTIONS_APPEND``, read by the COMGR of
  ``tools/setup_dev_env.py``: an ``-O0`` there changes the object);
* ``fresh_process``: in-process code generation of ``iglp_opt(1)`` IR depends
  on earlier compiles of the process, so a fresh-process object and an
  in-process one are never interchanged. An in-process compile of IR that calls
  ``llvm.amdgcn.iglp.opt`` (any level, linked modules included) is not cached
  at all: its object depends on a history the key cannot name, and whichever
  process stored it first would fix that history for every later run sharing
  the folder. Such a request is neither looked up nor stored nor counted;
  ``fresh_process=True`` (what ``compile_kernel`` uses for these kernels) is
  cached as usual;
* the identity of the loaded compiler (:func:`compiler_identity`): the LLVM
  version and llvm-project commit COMGR reports, COMGR's own version, and the
  resolved path, size, modification time, inode and status-change time of the
  library file that is mapped (and of the library answering the LLVM version
  query when that is another file); a copy that keeps the modification time
  (``cp -p``, ``rsync -a``) still gets a new status-change time. An object
  written by one compiler is never served to another.

Nothing else that ``comgr.py`` consults changes the output: the IR-flavor gate
(``_assert_ir_flavor_matches_lib``) and the ``-mllvm`` acceptance check run
before every lookup exactly as before a compile, so a request that would fail
still fails, and COMGR's own cache (``AMD_COMGR_CACHE``) is transparent.

Entries are ``<dir>/hsaco-v1/<key[:2]>/<key>.hsaco``: a version line, a JSON
header (key, size, SHA-256 of the payload) and the code object bytes. They
are written to a temporary file and moved into place with :func:`os.replace`,
so concurrent writers (all writing the same bytes) and readers are safe. A
missing, half-written or otherwise unreadable entry, or a deleted directory, is
a miss; a write that fails is ignored. A hit returns zero
:class:`~rocke.runtime.comgr.ComgrTimings` (nothing was compiled), and only an
ELF object is ever stored, so a stand-in build of a test is never served.

Counters (:func:`stats`) count this process. To count a run across processes,
set ``ROCKE_HSACO_CACHE_SESSION`` to an id: with the disk cache on, each
process then appends one line per request to ``<dir>/sessions/<id>.log`` (a single ``O_APPEND`` write each)
and :func:`session_stats` sums them. The ``rocke.tests.hsaco_cache_report``
pytest plugin does this for one session and prints the sum.

Command line: ``python -m rocke.runtime.hsaco_cache stats|clear [--dir DIR]``.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from . import comgr
from .comgr import HSACO_CACHE_ENV, ComgrTimings

__all__ = [
    "ENTRY_DIR",
    "HSACO_CACHE_ENV",
    "SESSION_ENV",
    "CacheStats",
    "cache_dir",
    "cached_build",
    "clear",
    "compiler_identity",
    "entries",
    "entry_key",
    "entry_path",
    "read_entry",
    "reset_stats",
    "session_log",
    "session_stats",
    "stats",
    "write_entry",
]

#: Names a run whose processes log their requests to ``sessions/<id>.log``.
SESSION_ENV = "ROCKE_HSACO_CACHE_SESSION"
#: The subdirectory holding the entries of this format version.
ENTRY_DIR = "hsaco-v1"
_SESSION_DIR = "sessions"
_MAGIC = b"rocke-hsaco-cache/1"
_KEY_SCHEMA = b"rocke-hsaco-cache-key/1"
_ELF_MAGIC = b"\x7fELF"
#: Environment variables COMGR reads that change the code object it returns.
_KEYED_ENVIRONMENT = ("AMD_COMGR_DRIVER_OPTIONS_APPEND",)
#: What IR that calls the IGroupLP scheduling intrinsic contains.
_IGLP_OPT = "llvm.amdgcn.iglp.opt"


@dataclass
class CacheStats:
    """Requests seen by the cache, in one process or summed over a session.

    ``compile_seconds`` is the wall time of the compiles done on misses;
    ``corrupt`` counts entries that existed but could not be used;
    ``store_errors`` counts entries that could not be written.
    """

    requests: int = 0
    hits: int = 0
    misses: int = 0
    compile_seconds: float = 0.0
    corrupt: int = 0
    store_errors: int = 0
    processes: int = 1


_stats = CacheStats()
_stats_lock = threading.Lock()


def stats() -> CacheStats:
    """A copy of this process's counters."""
    with _stats_lock:
        return CacheStats(**asdict(_stats))


def reset_stats() -> None:
    """Zero this process's counters."""
    global _stats
    with _stats_lock:
        _stats = CacheStats()


def cache_dir() -> Path | None:
    """The directory ``ROCKE_HSACO_CACHE`` names, or None when the cache is off."""
    value = os.environ.get(HSACO_CACHE_ENV, "").strip()
    return Path(value) if value else None


# --------------------------------------------------------------------------- key
def _file_identity(path: str | None) -> list:
    """``[resolved path, size, mtime_ns, inode, ctime_ns]`` of a library file,
    as far as known."""
    if not path:
        return [None, None, None, None, None]
    real = os.path.realpath(path)
    try:
        st = os.stat(real)
    except OSError:
        return [real, None, None, None, None]
    return [real, st.st_size, st.st_mtime_ns, st.st_ino, st.st_ctime_ns]


def _comgr_version(lib: ctypes.CDLL) -> list | None:
    """COMGR's own ``[major, minor]``, or None when it cannot be asked."""
    try:
        query = lib.amd_comgr_get_version
    except AttributeError:
        return None
    query.argtypes = [ctypes.POINTER(ctypes.c_size_t)] * 2
    query.restype = None
    major, minor = ctypes.c_size_t(), ctypes.c_size_t()
    query(ctypes.byref(major), ctypes.byref(minor))
    return [major.value, minor.value]


_identity: tuple[object, str] | None = None


def compiler_identity() -> str:
    """The loaded compiler, as the cache key names it (see the module text).

    Loads COMGR. Raises :class:`~rocke.runtime.comgr.ComgrError` when its LLVM
    version cannot be determined, like a compile would. Retained per loaded
    library handle, as :func:`~rocke.runtime.comgr.loaded_compiler_info` is.
    """
    global _identity
    lib = comgr._resolve_lib()
    if _identity is not None and _identity[0] is lib:
        return _identity[1]
    info = comgr._require_compiler_info()
    comgr_file = info.comgr_path or info.requested_comgr
    fields = {
        "llvm_version": list(info.llvm_version),
        "llvm_commit": comgr.loaded_compiler_commit(),
        "comgr_version": _comgr_version(lib),
        "comgr_file": _file_identity(comgr_file),
    }
    if info.query_library_path and info.query_library_path != comgr_file:
        fields["query_file"] = _file_identity(info.query_library_path)
    text = json.dumps(fields, sort_keys=True)
    _identity = (lib, text)
    return text


def entry_key(
    ir_texts: Sequence[str],
    *,
    isa: str,
    options: Sequence[str],
    fresh_process: bool,
    compiler: str,
    linked: bool = False,
) -> str:
    """The hex SHA-256 naming the code object of one compile request.

    Every field is length-prefixed, so no two different requests share an
    encoding. ``linked`` is True for ``build_hsaco_from_llvm_modules``. The
    COMGR options of :data:`_KEYED_ENVIRONMENT` are read from this process's
    environment, which a fresh compile child inherits.
    """
    h = hashlib.sha256()

    def field(value: str | bytes) -> None:
        data = value if isinstance(value, bytes) else value.encode("utf-8")
        h.update(len(data).to_bytes(8, "little"))
        h.update(data)

    field(_KEY_SCHEMA)
    field(compiler)
    field(isa)
    field(json.dumps(list(options)))
    field(json.dumps({name: os.environ.get(name) for name in _KEYED_ENVIRONMENT}))
    field(f"fresh_process={bool(fresh_process)} linked={bool(linked)}")
    field(str(len(ir_texts)))
    for text in ir_texts:
        field(text)
    return h.hexdigest()


# --------------------------------------------------------------------------- entries
def entry_path(root: Path, key: str) -> Path:
    """Where the entry of ``key`` lives under the cache directory ``root``."""
    return Path(root) / ENTRY_DIR / key[:2] / f"{key}.hsaco"


def read_entry(path: Path, key: str) -> tuple[bytes | None, bool]:
    """``(code object, False)`` for a valid entry of ``key`` at ``path``;
    ``(None, False)`` when there is none; ``(None, True)`` when one exists but
    is unusable (truncated, of another format or key, digest mismatch)."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None, False
    magic, _, rest = data.partition(b"\n")
    head, _, payload = rest.partition(b"\n")
    try:
        header = json.loads(head)
        valid = (
            magic == _MAGIC
            and header["key"] == key
            and header["size"] == len(payload)
            and header["sha256"] == hashlib.sha256(payload).hexdigest()
        )
    except (ValueError, KeyError, TypeError):
        valid = False
    return (payload, False) if valid else (None, True)


def write_entry(path: Path, key: str, hsaco: bytes) -> bool:
    """Store ``hsaco`` as the entry of ``key`` at ``path`` atomically; False
    when it could not be written (the directory vanished, the disk is full)."""
    path = Path(path)
    header = {
        "key": key,
        "size": len(hsaco),
        "sha256": hashlib.sha256(hsaco).hexdigest(),
    }
    blob = _MAGIC + b"\n" + json.dumps(header).encode("utf-8") + b"\n" + hsaco
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, path)
        return True
    except OSError:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        return False


# --------------------------------------------------------------------------- sessions
_KINDS = ("hit", "miss")


def _log_request(root: Path, kind: str, seconds: float) -> None:
    session = os.environ.get(SESSION_ENV, "").strip()
    if not session:
        return
    line = f"{kind} {seconds:.6f} {os.getpid()}\n"
    try:
        log_dir = root / _SESSION_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(
            log_dir / f"{session}.log", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644
        )
        try:
            os.write(fd, line.encode("ascii"))
        finally:
            os.close(fd)
    except OSError:
        pass


def session_log(root: Path, session: str) -> Path:
    """The request log of ``session`` under the cache directory ``root``."""
    return Path(root) / _SESSION_DIR / f"{session}.log"


def session_stats(root: Path, session: str) -> CacheStats:
    """The requests every process of ``session`` logged (see the module
    text); malformed lines (a write cut short) are skipped."""
    total = CacheStats(processes=0)
    pids = set()
    try:
        text = session_log(root, session).read_text(encoding="ascii", errors="replace")
    except OSError:
        return total
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[0] not in _KINDS:
            continue
        try:
            seconds = float(parts[1])
        except ValueError:
            continue
        pids.add(parts[2])
        total.requests += 1
        if parts[0] == "hit":
            total.hits += 1
        else:
            total.misses += 1
            total.compile_seconds += seconds
    total.processes = len(pids)
    return total


# --------------------------------------------------------------------------- lookup
def cached_build(
    ir_texts: Sequence[str],
    *,
    isa: str,
    options: Sequence[str],
    fresh_process: bool,
    linked: bool,
    build: Callable[[], tuple[bytes, ComgrTimings]],
    root: Path | None = None,
) -> tuple[bytes, ComgrTimings]:
    """The code object of a compile request, from the cache under ``root``
    (default: :func:`cache_dir`) or from ``build()``, whose ELF result is then
    stored. Without a directory it is ``build()``.

    The IR-flavor gate runs for every module first, as before a compile. An
    in-process compile of ``iglp_opt`` IR is not cached (see the module text).
    """
    root = cache_dir() if root is None else Path(root)
    if root is None:
        return build()
    if not fresh_process and any(_IGLP_OPT in text for text in ir_texts):
        return build()
    # COMGR is loaded first, as by a compile, so a load failure is reported
    # as the loader's error and not as an unknown compiler.
    comgr._resolve_lib()
    for text in ir_texts:
        comgr._assert_ir_flavor_matches_lib(text)
    key = entry_key(
        ir_texts,
        isa=isa,
        options=options,
        fresh_process=fresh_process,
        compiler=compiler_identity(),
        linked=linked,
    )
    path = entry_path(root, key)
    hsaco, corrupt = read_entry(path, key)
    if hsaco is not None:
        with _stats_lock:
            _stats.requests += 1
            _stats.hits += 1
        _log_request(root, "hit", 0.0)
        return hsaco, ComgrTimings()
    t0 = time.perf_counter()
    hsaco, timings = build()
    seconds = time.perf_counter() - t0
    store_error = False
    if isinstance(hsaco, bytes) and hsaco.startswith(_ELF_MAGIC):
        store_error = not write_entry(path, key, hsaco)
    with _stats_lock:
        _stats.requests += 1
        _stats.misses += 1
        _stats.compile_seconds += seconds
        _stats.corrupt += int(corrupt)
        _stats.store_errors += int(store_error)
    _log_request(root, "miss", seconds)
    return hsaco, timings


# --------------------------------------------------------------------------- CLI
def entries(root: Path) -> list[Path]:
    """Every entry file under the cache directory ``root``."""
    return sorted((Path(root) / ENTRY_DIR).glob("*/*.hsaco"))


def clear(root: Path) -> int:
    """Remove the entries and session logs under ``root`` (nothing else in it);
    returns how many entries there were."""
    count = len(entries(root))
    for name in (ENTRY_DIR, _SESSION_DIR):
        shutil.rmtree(Path(root) / name, ignore_errors=True)
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rocke.runtime.hsaco_cache",
        description="Inspect or empty the COMGR code-object cache.",
    )
    parser.add_argument("command", choices=("stats", "clear"))
    parser.add_argument(
        "--dir",
        type=Path,
        default=None,
        help=f"cache directory (default: ${HSACO_CACHE_ENV})",
    )
    args = parser.parse_args(argv)
    root = args.dir or cache_dir()
    if root is None:
        parser.error(f"no cache directory: pass --dir or set {HSACO_CACHE_ENV}")
    if args.command == "clear":
        print(f"removed {clear(root)} entries from {root}")
        return 0
    files = entries(root)
    size = sum(p.stat().st_size for p in files if p.exists())
    print(f"{root}: {len(files)} entries, {size / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
