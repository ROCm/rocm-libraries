# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build one zero-shot job as N independent shares, on any hosts, and merge them.

No host shares anything with another while it builds. ``driver --out JOB --share K/N`` is an
ordinary build on one host that plans the whole job, as any build does, and builds the K-th
of N shares of it. The libraries are dealt in start order (longest first), library i to
share ``i mod N + 1``. It writes into a directory of its own,
``JOB.shares/K-of-N/<nonce>/``, made by one exclusive step, and nothing beside it; its
libraries are staged under ``tree/<the job's own name>/``, so every check that reads the
names on the way up from a file sees the job's name where a plain build has it, and its
records name the paths the files will have in JOB (``driver._worker`` with a stage). When
everything of the share has ended it writes one file last, whole and exclusively,
``outcome.json``. It holds the digest of the plan, the libraries of the share by their numbers
in it, every file the share's directory holds then, with its sha256, and what the host is
(``fingerprint``). The outcome holds no record. Each library's record, as its worker
returned it, is a file of the share (``records/<number>.json``), so an outcome is a few
hundred bytes for each library. A share without that file is not complete.

``driver --out JOB --merge-shares N`` plans the job itself, takes for every share its first
complete attempt that it can take, and creates nothing before every share is checked whole.
It trusts no summary a share states of itself. The directory must hold exactly the files
the outcome lists, with those bytes. Every record, read from its file as it is hashed, must
be the record file its library wrote, be of the task the merge's own plan has there and,
of a library that was synthesized, state every setting that plan gave its worker. Every
audit is parsed from the bytes that were hashed, the session's too, must be the audit of a
guard with the roots the plan gives it, and what a record and the job say of an audit is
derived from it. It then makes JOB, in one exclusive step (a JOB that exists is refused,
because a job has one merge, ever), copies the trees of the shares, checking the bytes it
copies, and goes on as any build does after synthesis, with the late form libraries, the
gate, the job record and the freeze.

After a host that dies, an allocation that is cancelled or a share that is killed before its
outcome, that share is built again, into a new directory (the old one is never read), and
then the job is merged. Nothing waits for anything, so there is no lease, heartbeat or claim.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
from pathlib import Path

SCHEMA = "kintsugi.shares/1"
SUFFIX = ".shares"  # JOB.shares holds the shares of JOB
OUTCOME = "outcome.json"  # the last file of a share, without which the share is not complete
AUDIT = "library-free-audit.json"  # the session audit of the process that built a share
TREE = "tree"  # a share's files, under the job's own name and the names they have in it
RECORDS = "records"  # each library's record as its worker returned it, by its plan number
ATTEMPT = re.compile(r"[0-9a-f]{16}")  # the name ``Share.reserve`` gives an attempt
MOST = 1 << 28  # bytes of a file of a share
MOST_OUTCOME = 1 << 24  # bytes of an outcome, which lists files and holds none
ROOM = 1024  # bytes of path a library writes below the tree of its share, at most
# No link is followed, and what is not a regular file (a pipe) is opened without waiting.
_READ = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
_INTO = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
_NEW = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
# What the generator reads of the environment besides its own Tensile_* and TENSILE_*
# variables. They say where its toolchain is, which HIP version it builds for, and the
# switches of its own tools.
GENERATOR_ENV = (
    "ROCM_VERSION",
    "ROCM_PATH",
    "HIP_PATH",
    "HIP_DIR",
    "TENSILELITE_ROCM_ADAPTER",
    "THEROCK_PACKAGE_VERSION",
    "CMAKE_CXX_COMPILER",
    "CMAKE_C_COMPILER",
    "GPU_TARGET",
    "HSA_MODEL_MEMFILE",
    "TENSILELITE_SOURCE_REVISION",
    "TENSILELITE_LOGICALIR_TRIAL",
    "MAX_FREQ",
    "MAX_MT",
    "CU",
    "XCC",
    "DUCTILE_LOG_VALIDATION",
    "ST_DUMP_PEEL",
    "PyTestBuildArchNames",
)
# A launcher is a program of the host that runs in front of the compiler, and a fingerprint
# states the compiler, not it. No share and no merge is built with one.
LAUNCHERS = ("Tensile_ASM_COMPILER_LAUNCHER", "Tensile_CXX_COMPILER_LAUNCHER")
# With one of these set the generator writes its debug output into the working directory,
# which the hosts of a job may share. No share and no merge is built with one.
DEBUG_OUTPUT = ("ENABLE_DEBUG_STINKYTOFU_ASM", "ENABLE_DEBUG_STINKYTOFU_LOGICAL")
RESOURCES = (".yaml", ".yml", ".json", ".txt", ".toml", ".cfg", ".csv")  # beside its sources
GUARD_AUDIT = "kintsugi.file-read-audit/1"  # what a guard writes
# The keys of the record a worker returns for a library that raised (``driver._worker``);
# it may hold ``sizes`` too, and what says that it is of an MX plan.
FAILED = {"type", "layout", "outcome", "error", "timing", "file_read_audit", "log", "written"}
# What the build reads of a record as an object, after the libraries are there, for the job's
# rows, the gate and the freeze (``driver._summary``, ``freeze``).
OBJECTS = (
    "file_read_audit",
    "form",
    "kernel_family",
    "loader_check",
    "mx",
    "refusals",
    "required_settings",
    "search",
    "search_space",
    "selection_check",
    "sizes",
)


class ShareError(RuntimeError):
    """A share that cannot be built, or shares that cannot be merged."""


def parse(text):
    """``(K, N)`` of ``"K/N"``, share K of N; ValueError unless 1 <= K <= N."""
    found = re.fullmatch(r"([0-9]+)/([0-9]+)", str(text))
    share, shares = (int(part) for part in found.groups()) if found else (0, 0)
    if not 1 <= share <= shares:
        raise ValueError(f"a share is K/N with 1 <= K <= N, not {text!r}")
    return share, shares


def home(job):
    """The directory beside ``job`` that holds its shares. The job's path is resolved, as
    a build resolves it, because records name the job by that path."""
    job = Path(job).resolve()
    return job.with_name(job.name + SUFFIX)


# --- what a host is --------------------------------------------------------------------------


def cpu_model():
    """The CPU model of this host as its kernel names it; None if it names none."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as lines:
            for line in lines:
                name, _, value = line.partition(":")
                if name.strip() in ("model name", "cpu model", "Processor") and value.strip():
                    return " ".join(value.split())
    except OSError:
        pass
    return None


def _files_digest(root, wanted=lambda path: True, own=()):
    """sha256 over the name and content of every file under ``root`` that is ``wanted``.

    Tests and bytecode caches are left out at any depth, and so are the directories of
    ``root`` itself that ``own`` names. None of them is entered.
    """
    from .provenance import files_below, sha256_file

    digest = hashlib.sha256()
    for path in files_below(root, {"tests", "Tests", "__pycache__"}, own):
        if path.is_file() and wanted(path):
            relative = path.relative_to(root)
            digest.update(f"{relative.as_posix()}\0{sha256_file(path)}\0".encode())
    return digest.hexdigest()


def _package_digest():
    """sha256 over every file of the installed package, data files too.

    The package's own ``docs`` directory is left out. No share reads it, and a docs build
    writes into it.
    """
    from .provenance import DOCS, PACKAGE

    return _files_digest(PACKAGE, own=(DOCS,))


def _resources():
    """sha256 over what the generator bundles beside its Python sources (its known-bugs
    list among them). The generator digest covers the sources alone."""
    from tensilelite.Kintsugi.space import catalog

    return _files_digest(catalog.GENERATOR, lambda path: path.suffix in RESOURCES)


def _compiler():
    """The ROCm compiler TensileLite derives and assembles kernels with, as this host
    resolves it, by the name and the sha256 of the file it is, through any link. Two compilers
    can answer the capability probes alike and still take different kernels."""
    from tensilelite.Kintsugi import logic_loader

    from .provenance import sha256_file

    found = logic_loader.validateToolchain(logic_loader.ToolchainDefaults.CXX_COMPILER)
    path = os.path.realpath(found)
    return {"name": os.path.basename(path), "sha256": sha256_file(path)}


def _hip(arch):
    """The HIP build version the generator selects kernel settings by, as the assembler it
    builds the kernels of ``arch`` with states it."""
    from tensilelite.Kintsugi.logic_loader import _toolchain

    assembler, _ = _toolchain(arch)
    return ".".join(str(part) for part in assembler.rocm_version)


def _scorer_executable():
    """sha256 of the scorer executable the scorer module is found beside."""
    from .provenance import sha256_file

    found = shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score"))
    return sha256_file(os.path.realpath(found)) if found else None


def _yaml():
    """The YAML reader the logic files are read with, by its version and whether it is the
    compiled one."""
    import yaml

    return {"version": yaml.__version__, "libyaml": bool(yaml.__with_libyaml__)}


def staged(allowed, denied):
    """What a guard that allows the roots ``allowed`` and denies ``denied`` is in a share.
    That is ``(job, tree)`` if it allows the tree of an attempt of the job it denies (the
    guard of a library, or of a helper of one), ``(job, None)`` if it allows that attempt's
    whole directory (the guard of the share's session), and None if it is no guard of a
    share."""
    for root in allowed:
        parts = Path(root).parts
        for depth, tree in ((3, None), (5, root)):
            if len(parts) <= depth:
                continue
            attempt, share, held = parts[-depth + 2], parts[-depth + 1], parts[-depth]
            job = str(Path(*parts[:-depth], held[: -len(SUFFIX)]))
            if (
                held.endswith(SUFFIX)
                and re.fullmatch(r"[0-9]+-of-[0-9]+", share)
                and ATTEMPT.fullmatch(attempt)
                and (tree is None or parts[-2:] == (TREE, Path(job).name))
                and job in denied
            ):
                return job, tree
    return None


def final(value, tree, job):
    """``value`` with every path in the tree ``tree`` of a share named as it is in the job,
    as the record of a library of a share names its files."""
    if isinstance(value, str):
        inside = value == tree or value.startswith(tree + os.sep)
        return job + value[len(tree) :] if inside else value
    if isinstance(value, dict):
        return {key: final(item, tree, job) for key, item in value.items()}
    if isinstance(value, list):
        return [final(item, tree, job) for item in value]
    return value


def create(path, data):
    """Write ``data`` to the new file ``path``, never in place of anything there (a file, a
    pipe) and never through a link. OSError otherwise. Only its owner can read or write the
    file, whatever the umask, as with ``_created``. It is a file of a share, which a merge
    reads and copies into the job with the mode of any file it creates (``Merge.take``)."""
    descriptor = os.open(path, _NEW, 0o600)
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(descriptor, view) :]
    finally:
        os.close(descriptor)


def _scanned():
    """The directories a host reads whole to say what it is, which are the installed package,
    the generator and the rocisa module. One that cannot be found is left out, and a host
    without it states no fingerprint and builds no share."""
    import importlib.util

    from .provenance import PACKAGE

    roots = [PACKAGE]
    with contextlib.suppress(Exception):
        from tensilelite.Kintsugi.space import catalog

        roots.append(catalog.GENERATOR)
    with contextlib.suppress(Exception):
        roots.append(Path(importlib.util.find_spec("rocisa").origin).parent)
    return [Path(root).resolve() for root in roots]


def _denied():
    """What the guards of this host deny besides a build's own roots, as they resolve it
    (``guard.LibraryFree``, ``driver.main``), as the sha256 of each absolute path. A path that
    is not absolute names another directory on a host that runs elsewhere."""

    def digest(path):
        return hashlib.sha256(os.path.abspath(path).encode()).hexdigest()

    extra = os.environ.get("KINTSUGI_DENY_PATHS", "")
    logic = os.environ.get("KINTSUGI_LOGIC_ROOT")
    return {
        "deny_paths": sorted({digest(path) for path in extra.split(os.pathsep) if path}),
        "logic_root": digest(logic) if logic else None,
    }


def host_settings():
    """The ``KINTSUGI_*`` variables that only say what one host may use (its CPUs, its
    memory per worker, where its caches are). They change no library."""
    from . import budget, coverage, mx

    return (
        budget.LIMIT_VARIABLE,
        budget.WORKER_MEMORY_VARIABLE,
        coverage.CACHE_ENV,
        mx.WORKERS_ENV,
        "KINTSUGI_CACHE_DIR",
    )


def fingerprint(arch):
    """What a library's record depends on besides its task, as this host has it.

    ``{part: value}`` of the toolchain (``provenance.toolchain``), the compiler it is probed
    with and the HIP version the generator builds for; the generator's sources and what it
    bundles beside them; the Kintsugi sources and every other file of the package; the
    scorer module, which must be there and answer for ``arch``, its executable and what its
    probe says of ``arch``; the Python, NumPy, SciPy and YAML reader versions; the CPU
    model; the sha256 of every variable Kintsugi and the generator read of the environment
    (``KINTSUGI_*`` but ``host_settings``, ``Tensile_*``, ``TENSILE_*``, ``GENERATOR_ENV``);
    and the sha256 of what this host's guards deny. A part that cannot be read is None.
    """
    from importlib import metadata

    from . import coverage, provenance
    from .scoring import probe_native

    def part(function, *arguments):
        try:
            return function(*arguments)
        except Exception:  # noqa: BLE001 - a part without a value is reported as missing
            return None

    def version(name):
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    def read(name):
        return (
            name.startswith(("KINTSUGI_", "Tensile_", "TENSILE_")) or name in GENERATOR_ENV
        ) and name not in skipped

    toolchain = part(provenance.toolchain, arch) or {}
    scorer = part(coverage.scorer_digest, arch)
    answers = (part(lambda: probe_native(arch=arch)) or {}).get("available") is True
    skipped = host_settings()
    found = {
        "toolchain": toolchain if toolchain.get("status") == "ok" else None,
        "compiler": part(_compiler),
        "hip": part(_hip, arch),
        "generator": part(coverage.generator_digest),
        "resources": part(_resources),
        "sources": part(coverage.source_digest),
        "package": part(_package_digest),
        "scorer": scorer if answers and scorer != "unavailable" else None,
        "scorer_executable": part(_scorer_executable),
        "profile": part(coverage.profile_digest, arch),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "scipy": version("scipy"),
        "yaml": part(_yaml),
        "cpu": cpu_model(),
        "settings": {
            name: hashlib.sha256(value.encode()).hexdigest()
            for name, value in sorted(os.environ.items())
            if read(name)
        },
        "guard": _denied(),
    }
    return json.loads(json.dumps(found))


def differences(mine, theirs, mixed_cpus=False):
    """The parts in which two fingerprints differ, a part of a part by its name. With
    ``mixed_cpus`` two CPU models may differ, if each host names its own."""
    found = []
    for name in sorted(mine.keys() | theirs.keys()):
        first, second = mine.get(name), theirs.get(name)
        named = all(type(model) is str and model for model in (first, second))
        if first == second or (mixed_cpus and name == "cpu" and named):
            continue
        if isinstance(first, dict) and isinstance(second, dict) and name != "toolchain":
            found += [
                f"{name}: {key}"
                for key in sorted(first.keys() | second.keys())
                if first.get(key) != second.get(key)
            ]
        else:
            found.append(name)
    return found


# --- files -----------------------------------------------------------------------------------


def _canonical(value):
    """One text for one value, in the tagged encoding of the coverage cache (a tuple stays a
    tuple), with sorted keys."""
    from . import coverage

    return json.dumps(coverage._encode(value), sort_keys=True, separators=(",", ":"))


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _same(first, second):
    """Whether two values are one, by type and by value, but for what a record file cannot
    tell apart, a tuple and a list of the same items. True is not 1, and a mapping is not a
    list of pairs."""
    if isinstance(first, (list, tuple)) and isinstance(second, (list, tuple)):
        return len(first) == len(second) and all(map(_same, first, second))
    if isinstance(first, dict) and isinstance(second, dict):
        mine = {(type(key), key): value for key, value in first.items()}
        theirs = {(type(key), key): value for key, value in second.items()}
        return mine.keys() == theirs.keys() and all(_same(mine[k], theirs[k]) for k in mine)
    return type(first) is type(second) and first == second


def _object(pairs):
    found = dict(pairs)
    if len(found) != len(pairs):
        raise ValueError("a key is given twice")
    return found


def _opened(inside, name, path, flags):
    """A descriptor of the entry ``name`` of the open directory ``inside``. It is opened by
    its full ``path``, so that a guard of this process sees what is opened, never through a
    link, and must be that very entry, so what someone puts on the way meanwhile is not
    taken for it. OSError otherwise."""
    listed = os.stat(name, dir_fd=inside, follow_symlinks=False)
    descriptor = os.open(path, flags)
    try:
        status = os.fstat(descriptor)
        if (status.st_dev, status.st_ino) != (listed.st_dev, listed.st_ino):
            raise OSError(errno.ESTALE, "it was replaced while it was opened", str(path))
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _listed(inside, path):
    """The names in the open directory ``inside``, which is ``path``. They are listed through
    the descriptor, so that they are the names of the directory that was entered, after a
    guard of this process was told the path (a directory it denies is not listed)."""
    sys.audit("os.listdir", str(path))
    return sorted(os.listdir(inside))


class _Reached:
    """How the directories of a job's shares are reached. That is from the directory the job
    lies in, step by step, each step a real directory and never a link (``_opened``), and each
    the directory it was when it was first entered. One put in its place since then is not
    entered."""

    def __init__(self, anchor):
        self.anchor, self._seen = Path(anchor), {}

    def into(self, steps):
        """An open descriptor of the directory ``steps`` below the anchor; OSError if a step
        is not what it has to be."""
        path = self.anchor
        inside = os.open(path, _INTO)
        try:
            self._known(path, inside)
            for step in steps:
                path = path / step
                deeper = _opened(inside, step, path, _INTO)
                os.close(inside)
                inside = deeper
                self._known(path, inside)
        except BaseException:
            os.close(inside)
            raise
        return inside

    def _known(self, path, descriptor):
        status = os.fstat(descriptor)
        identity = (status.st_dev, status.st_ino)
        if self._seen.setdefault(str(path), identity) != identity:
            raise OSError(errno.ESTALE, "another directory is in its place", str(path))


def _longest():
    """The bytes a path has at most on this host, its end included."""
    try:
        return os.pathconf(os.sep, "PC_PATH_MAX")
    except (AttributeError, OSError, ValueError):
        return 4096


def _steps(name):
    """The steps of the name ``name`` of a file of a share. ShareError unless each is the
    name of an entry."""
    steps = name.split("/")
    if any(step in ("", ".", "..") for step in steps):
        raise ShareError(f"{name} is not under real directories of its share")
    return steps


def _staged(place, name, most=MOST, names=1):
    """The bytes of the regular file ``name`` under ``place``, ``(reached, steps)`` of a
    directory, ``most`` at most. ShareError unless every directory down to it is a real
    directory and it is a regular file (never a link; a pipe is not waited for) with no
    more than ``names`` names, because a file that is also a file of something else is not
    the share's alone."""
    steps = _steps(name)
    try:
        inside = place[0].into([*place[1], *steps[:-1]])
        try:
            path = Path(place[0].anchor, *place[1], *steps)
            descriptor = _opened(inside, steps[-1], path, _READ)
        finally:
            os.close(inside)
        try:
            status = os.fstat(descriptor)
            if not stat.S_ISREG(status.st_mode):
                raise ShareError(f"{name} is not a file")
            if status.st_nlink > names:
                raise ShareError(f"{name} has another name: it is not this share's alone")
            chunks, size = [], 0
            while chunk := os.read(descriptor, 1 << 20):
                size += len(chunk)
                if size > most:
                    raise ShareError(f"{name} holds more than {most} bytes")
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(descriptor)
    except OSError as error:
        raise ShareError(f"{name} cannot be read: {error}") from None


def _created(place, name, data):
    """Write ``data`` to the new file ``name`` under ``place``, never in place of anything
    and never through a link, by its full path (a guard of this process sees it). The file
    made must be that entry of the directory that was entered. OSError otherwise."""
    steps = _steps(name)
    inside = place[0].into([*place[1], *steps[:-1]])
    try:
        descriptor = os.open(Path(place[0].anchor, *place[1], *steps), _NEW, 0o600)
        try:
            made = os.fstat(descriptor)
            listed = os.stat(steps[-1], dir_fd=inside, follow_symlinks=False)
            if (made.st_dev, made.st_ino) != (listed.st_dev, listed.st_ino):
                raise OSError(errno.ESTALE, "it was made somewhere else", name)
            view = memoryview(data)
            while view:
                view = view[os.write(descriptor, view) :]
        finally:
            os.close(descriptor)
    finally:
        os.close(inside)


def _held(place):
    """``{name: (device, inode, names)}`` of everything below ``place`` but its real
    directories; a link to a directory is a name, and no directory is listed through one.
    A name that is gone by the time it is looked at (the name an outcome was written
    under) is not held."""
    found, left = {}, [""]
    while left:
        below = left.pop()
        steps = [*place[1], *(below.split("/") if below else [])]
        inside = place[0].into(steps)
        try:
            for entry in _listed(inside, Path(place[0].anchor, *steps)):
                name = f"{below}/{entry}" if below else entry
                try:
                    status = os.stat(entry, dir_fd=inside, follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if stat.S_ISDIR(status.st_mode):
                    left.append(name)
                else:
                    found[name] = (status.st_dev, status.st_ino, status.st_nlink)
        finally:
            os.close(inside)
    return found


def _audit(data, what):
    """The document of a guard's audit, from its bytes. ShareError unless it is what a
    guard writes (``guard.LibraryFree.write``). That is one object of that schema, of one
    process, with the reads it refused (those of the processes that reported to it among
    them), its own word of being clean as that list has it, and the roots it allowed and
    denied."""
    from . import names as names_module

    try:
        document = json.loads(data, object_pairs_hook=_object)
    except ValueError:
        document = None
    document = names_module.current("audit", document) if type(document) is dict else {}
    violations, children = document.get("violations"), document.get("child_processes", [])
    roots = [document.get("allowed_roots"), document.get("denied_roots")]
    if not (
        document.get("schema") == GUARD_AUDIT
        and type(document.get("pid")) is int
        and type(violations) is list
        and document.get("clean") is (not violations)
        and all(type(r) is list and all(type(root) is str for root in r) for r in roots)
        and type(children) is list
        and all(type(c) is dict and type(c.get("violations")) is int for c in children)
        and 0 <= sum(c["violations"] for c in children) <= len(violations)
    ):
        raise ShareError(f"{what} is no audit of a guard")
    return document


def _guarded(document, allowed, denied):
    """Whether the guard of the audit ``document`` allowed the directory ``allowed`` and
    denied every one of ``denied``."""
    return allowed in document["allowed_roots"] and set(denied) <= set(document["denied_roots"])


def _accounted(said, own, helpers):
    """Why ``said``, the ``file_read_audit`` of a record, is not what a worker derives
    from the audit of its own guard (``own``, its document) and of its helpers' guards
    (``helpers``, each one's document by its number), else None. A worker derives the
    process, what it opened, the reads refused, and whether the audit is clean
    (``driver._worker``, ``helpers.fold``). A record may say that its audit is not
    clean where the audits show nothing, because its pool knows more than they do (a helper
    that was not given all it needed). It may not say that it is clean where they show
    otherwise."""
    refused, clean = len(own["violations"]), not own["violations"]
    if "helpers" in said or "helpers_expected" in said:
        rows = said.get("helpers")
        if type(rows) is not list or type(said.get("helpers_expected")) is not int:
            return "its record does not list the helpers of its library"
        clean = clean and len(rows) == said["helpers_expected"]
        for row in rows:
            summary = row.get("audit") if type(row) is dict else None
            if not summary:
                clean = False  # a helper that left no audit
                continue
            document = helpers.get(row.get("helper"))
            if not (
                type(summary) is dict
                and document is not None
                and _same(row.get("pid"), document["pid"])
                and _same(summary.get("violations"), len(document["violations"]))
                and summary.get("clean") is (not document["violations"])
                and _same(summary.get("distinct_paths"), document.get("distinct_paths"))
            ):
                return (
                    f"the audit of its helper {row.get('helper')} is not the one its record is of"
                )
            refused += len(document["violations"])
            clean = clean and row.get("exit") == 0 and not document["violations"]
    stated = said.get("clean")
    if not (
        _same(said.get("pid"), own["pid"])
        and _same(said.get("violations"), refused)
        and type(stated) is bool
        and (clean or not stated)
        and _same(said.get("distinct_paths"), own.get("distinct_paths"))
    ):
        return "its audit is not the one its record is of"
    return None


_PROFILES = {}  # the sha256 of the profile a worker builds from a snapshot, by snapshot


def _profile(arch, snapshot):
    """The sha256 a record states of the scorer profile the plan gives its worker
    (``snapshot``, a ``scoring.Profile.snapshot``). It is the digest of the profile the
    scorer builds from it, as the worker builds it (``scoring.RuntimeScorer``), or of the
    snapshot itself where no scorer builds one."""
    from . import scoring

    text = json.dumps(snapshot, sort_keys=True)
    if (arch, text) not in _PROFILES:
        try:
            native = scoring.native_module()[0]
            built = scoring.profile(native, arch, snapshot.get("device"), snapshot.get("policy"))
            _PROFILES[arch, text] = built.digest()
        except Exception:  # noqa: BLE001 - no scorer here that builds it
            _PROFILES[arch, text] = _sha256(text.encode())
    return _PROFILES[arch, text]


def _readable(record):
    """TypeError unless what the build reads of ``record`` once the job is made has the
    kind it is read as, each of ``OBJECTS`` an object and the kernels a list of objects. A
    build must not find that out after it made the job."""
    for key in OBJECTS:
        if record.get(key) is not None and type(record[key]) is not dict:
            raise TypeError(f"{key} is no object")
    kernels = record.get("kernels")
    if kernels is not None and not (
        isinstance(kernels, (list, tuple)) and all(type(kernel) is dict for kernel in kernels)
    ):
        raise TypeError("kernels is no list of objects")


def _placed(record, plan):
    """Whether ``record`` says of being an MX library exactly what the plan does (``plan``
    is the MX plan of its task, or None). The plan decides which libraries are MX libraries."""
    if not plan:
        return "mx" not in record and "mx_library" not in record
    stated = record.get("mx")
    return (
        record.get("mx_library") is (not plan["base"])
        and type(stated) is dict
        and _same(stated.get("case"), plan["case"])
    )


def _dead(record, plan):
    """Whether ``record`` is exactly the row a build writes for a library whose worker
    died (``driver.build_all``), with its failure text and, of a library with an MX plan,
    the plan's case. Nothing else is taken without the files a worker reports."""
    error = record.get("error")
    more = {"mx": {"case": plan["case"]}, "mx_library": not plan["base"]} if plan else {}
    return (
        set(record) == {"type", "layout", "outcome", "error", *more}
        and record["outcome"] == "failed"
        and type(error) is str
        and error.startswith("worker: ")
        and all(_same(record[key], value) for key, value in more.items())
    )


def _failed(record, plan):
    """Whether ``record`` is exactly the record a worker returns for a library that raised
    (``driver._worker``), with the keys of ``FAILED``, the sizes its search had seen if it
    kept them and, of a library with an MX plan, the plan's case. It names no logic file."""
    more = {"mx", "mx_library"} if plan else set()
    return (
        FAILED | more <= set(record) <= FAILED | more | {"sizes"}
        and record["outcome"] == "failed"
        and type(record["error"]) is str
        and (not plan or _same(record["mx"], {"case": plan["case"]}))
    )


def _unplanned(record, spec, arch):
    """Why ``record``, of a library that was synthesized, was not built with what the plan
    gave its worker (``spec``), else None. Each setting must be stated by the record and be
    the plan's. The settings are the architecture, the search settings, the pins and
    attachments, the scorer profile if the plan gives one, and the form and the MX plan, each
    stated exactly when the plan gives one. A record that leaves one out states nothing to
    hold to the plan."""
    from . import always_on, driver

    missing = object()
    wanted = always_on.parse(spec.get("always_on")).as_dict()
    settings = record.get("required_settings", missing)
    if type(settings) is dict:  # it also holds what the library did with them
        settings = {key: settings.get(key) for key in wanted}
    form, plan = spec.get("form"), spec.get("mx")
    search = {name: spec.get(name) for name in driver.SEARCH_OPTIONS}
    checks = [
        ("its architecture", "another architecture", record.get("arch", missing), arch),
        ("its search settings", "other search settings", record.get("search", missing), search),
        ("its pins and attachments", "other pins or attachments", settings, wanted),
    ]
    if "profile" in spec:
        stated = record.get("scorer_profile_sha256", missing)
        digest = _profile(arch, spec["profile"])
        checks.append(("its scorer profile", "another scorer profile", stated, digest))
    if form:
        names = (("name", "name"), ("class", "cls"), ("fields", "fields"), ("pins", "pins"))
        planned = {theirs: form.get(mine) for theirs, mine in names}
        checks.append(("its form", "another form", record.get("form", missing), planned))
    elif "form" in record:
        return "states a form, and the plan gave its worker none"
    if plan:
        planned = {key: plan.get(key) for key in ("case", "problem", "pins", "lattice")}
        checks.append(("its MX plan", "another MX plan", record.get("mx", missing), planned))
    for left_out, other, stated, planned in checks:
        if stated is missing:
            return f"leaves out {left_out}"
        if not _same(stated, planned):
            return f"states {other} than the plan gave its worker"
    return None


# The end of a record as ``Share.finish`` writes it, which is what ``driver._worker`` adds
# last, the files its library wrote, each with its sha256.
_WROTE = re.compile(
    rb',"written":\{(?:"[^"\\]*":"[0-9a-f]{64}"(?:,"[^"\\]*":"[0-9a-f]{64}")*)?\}\}'
)


def _unstated(data):
    """The bytes ``data`` of a record of a share with its last member, the files its
    library wrote and the sha256 of each (``written``), left empty. That is what a check
    process is handed of a record (``_recorded``), so that the digest it is asked for is not
    in it. None for bytes that do not end as ``Share.finish`` writes a record. Nothing of
    such a record is handed out, and the check writes it down itself."""
    at = data.rfind(b',"written":{')
    if at < 0 or not _WROTE.fullmatch(data, at):
        return None
    return data[:at] + b',"written":{}}'


def _recorded(data):
    """The sha256 of the record file that the library of a record of a share writes, from
    the bytes ``data`` of that record (as ``_unstated`` leaves them). It is a function of
    those bytes alone, which a check process makes beside the check of a merge
    (``coverage.window``). The bytes are read as UTF-8 and as nothing else, so no codec is
    loaded for them and no file is opened. None where it cannot be made. The check then
    writes the record down itself, and says why, in the record's turn."""
    from . import coverage
    from . import names as names_module

    try:
        text = json.loads(data.decode("utf-8"), object_pairs_hook=_object)
        record = names_module.current("library", coverage._decode(text))
        body = {key: value for key, value in record.items() if key != "written"}
        return _sha256((json.dumps(body, indent=1, default=str) + "\n").encode())
    except Exception:  # noqa: BLE001 - raised where the check itself decodes the record
        return None


def _written(arch, job, record, stored=None):
    """``{name: sha256}`` of the files the library of ``record`` wrote, by their names in
    the job. ShareError unless they are exactly the files such a library writes (its
    record, its audit, its numbered helpers' audits and, if it has one, its logic file in
    its own directory), each with a sha256, the record is the record file, and the logic
    file and the helpers' audits are the ones the record itself states. ``stored`` is the
    sha256 of the record file as a check process made it (``_recorded``), or None."""
    from . import driver, freeze

    written = record.get("written")
    plan = record.get("mx") if record.get("mx_library") else None
    case = plan.get("case") if isinstance(plan, dict) else None
    folder = driver.slug(str(record.get("type")))
    tag = driver.mx_module.tag(str(record.get("layout")), case)
    audit = f"audit/{folder}_{tag}"
    names, stated = {f"{folder}/record_{tag}.json", f"{audit}.json"}, {}
    found = record.get("file_read_audit")
    if type(found) is not dict or found.get("file") != str(Path(job) / f"{audit}.json"):
        raise ShareError("its record does not name the audit of its library in the job")
    for helper in found.get("helpers") or []:
        if type(helper) is dict and helper.get("audit"):
            name = f"{audit}.helper-{helper.get('helper')}.json"
            if type(helper.get("helper")) is not int or helper["helper"] < 0 or name in names:
                raise ShareError("its record does not number the helpers of its library")
            summary = helper["audit"]
            if type(summary) is not dict or summary.get("file") != str(Path(job) / name):
                raise ShareError("its record does not name the audit of a helper in the job")
            names.add(name)
            stated[name] = summary.get("sha256")
    logic = record.get("logic_file")
    if logic:
        path, problem = Path(str(logic)), record.get("problem_type")
        if (
            path.parent != Path(job) / folder
            or path.suffix not in freeze.LOGIC
            or path.name.startswith("record_")
            or (problem is not None and path.name != f"{arch}_{problem}.yaml")
        ):
            raise ShareError(f"its record names {logic}, which is no logic file of its library")
        names.add(f"{folder}/{path.name}")
        loader = record.get("loader_check")
        stated[f"{folder}/{path.name}"] = loader.get("sha256") if type(loader) is dict else None
    if type(written) is not dict or set(written) != names:
        raise ShareError("its record does not name exactly the files of its library")
    if not all(type(v) is str and re.fullmatch(r"[0-9a-f]{64}", v) for v in written.values()):
        raise ShareError("its record states no sha256 for a file it names")
    for name, sha256 in stated.items():
        if written[name] != sha256:
            raise ShareError(f"{name} is not the file its record states")
    # A digest a check process made can only spare this process the writing down. A record is
    # refused on the digest made here, by the statements a merge without check processes runs,
    # in this frame.
    wrote = written[f"{folder}/record_{tag}.json"]
    if stored != wrote:
        text = {key: value for key, value in record.items() if key != "written"}
        data = (json.dumps(text, indent=1, default=str) + "\n").encode()
        if _sha256(data) != wrote:
            raise ShareError("its record is not the record file it wrote")
    return written


class _Plan:
    """What a share and the merge of a job have in common. That is the job, how many shares
    it has, and, once the build has planned it (``plan``), the libraries in the order they
    are dealt, what each worker is given, and the digest of all that. Making one changes
    nothing in the process; while its build runs (``alone``) the process uses no coverage
    cache, unless it is one the process only reads, a prepared cache."""

    def __init__(self, job, shares):
        if type(shares) is not int or shares < 1:
            raise ValueError("a job has one share or more")
        self.job, self.shares = Path(job).resolve(), shares
        self.arch = self.tasks = self.digest = self.fingerprint = None
        self.uncached, self.building = None, False
        self.prepared = None  # the prepared coverage cache its build reads, if it reads one
        self._reached = _Reached(self.job.parent)
        self._refuse()

    def _refuse(self):
        """ShareError if the job cannot be built as shares where it is, or not by a process
        set up as this one is."""
        for root in _scanned():
            if root in self.job.parents:
                raise ShareError(
                    f"{self.job} lies inside {root} (the installed package, the generator "
                    "or the rocisa module), which every host reads whole to say what it "
                    "is: build the job elsewhere"
                )
        self._apart()
        launchers = [name for name in LAUNCHERS if os.environ.get(name, "").strip()]
        if launchers:
            raise ShareError(
                f"{', '.join(launchers)} is set: a share and a merge are built without a "
                "compiler launcher, a program of the host that no host states of itself"
            )
        debug = [name for name in DEBUG_OUTPUT if name in os.environ]
        if debug:
            raise ShareError(
                f"{', '.join(debug)} is set: the generator then writes its debug output "
                "into the working directory, which the hosts of a job may share"
            )

    def _apart(self):
        """ShareError if the job or its shares and the coverage cache that is set lie where
        one would be written into the other. That is the cache inside either of them, or
        either of them inside a cache that the process only reads."""
        from . import coverage

        cache, only_read = coverage._settings()
        if cache is None:
            return
        cache = Path(cache).resolve()
        for root in (self.job, home(self.job)):
            if root == cache or root in cache.parents:
                raise ShareError(
                    f"the coverage cache {cache} lies inside {root}: a share writes into "
                    "its own directory only, and the job is its merge's to make"
                )
            if only_read and cache in root.parents:
                raise ShareError(
                    f"{root} lies inside the coverage cache {cache}, which this process "
                    "only reads: nothing is written there"
                )

    @contextlib.contextmanager
    def alone(self):
        """The time the build of a share or of a merge runs. The hosts of a job share
        nothing, so this process and the ones it starts use no coverage cache then
        (``uncached`` says which directory was configured), and the setting is put back
        when the build ends. One cache is not switched off, a prepared one, which the process
        only reads (``coverage.set_cache_dir(path, read_only=True)``; ``prepared`` says
        which). It plans from that cache or stops, and writes none; the processes it starts
        are given none either way. The settings are pinned for the build, and a call that
        would change them meanwhile is refused where it is made (``coverage.pinned``).
        ShareError as ``_refuse``."""
        from . import coverage

        self._refuse()
        named = os.environ.get(coverage.CACHE_ENV)
        with coverage.cache_settings(), contextlib.ExitStack() as held:
            # The directory and its mode are put back when the build ends.
            with coverage._CACHE_LOCK:  # read and pinned in one step
                cache, reads = coverage._settings()
                where = None if cache is None else str(Path(cache).resolve())
                if reads:
                    held.enter_context(
                        coverage.pinned(
                            f"a share or a merge reads the prepared coverage cache {where}, "
                            "and no other, until its build ends"
                        )
                    )
            self.prepared, self.uncached = (where, None) if reads else (None, where)
            if not reads:
                coverage.set_cache_dir(None)
            os.environ.pop(coverage.CACHE_ENV, None)
            self.building = True
            try:
                yield
            finally:
                self.building = False
                if named is not None:
                    os.environ[coverage.CACHE_ENV] = named

    def _uncached(self):
        """ShareError if a coverage cache is in use, because none was to be from the start
        of the build to this moment. A build that reads a prepared cache (``alone``) is to
        have that one, still read only, and no other."""
        from . import coverage

        cache, only_read = coverage._settings()
        if self.prepared is None:
            if cache is not None:
                raise ShareError(
                    "a coverage cache was switched on while the job was built: a share and a "
                    "merge use none"
                )
        elif cache is None or str(Path(cache).resolve()) != self.prepared or not only_read:
            raise ShareError(
                "the coverage cache was changed while the job was built: a share and a merge "
                f"read the prepared one ({self.prepared}) and no other, and write none"
            )

    def place(self, share):
        """The directory of the attempts of ``share``."""
        return home(self.job) / f"{share}-of-{self.shares}"

    def _steps(self, share, nonce=None):
        """``(reached, steps)`` of the directory of ``share``'s attempts, or of its attempt
        ``nonce``, entered from the job's own parent directory, step by step."""
        steps = [home(self.job).name, f"{share}-of-{self.shares}"]
        return self._reached, steps + ([nonce] if nonce else [])

    def plan(self, arch, scope, tasks, common=None):
        """Take the build's plan. ``tasks`` is ``[label, layout, options]`` of every library
        in start order, with all its worker is given but what only its host decides, and
        ``common`` what the build has beside its tasks (the settings every worker gets, the
        roots it denies, the effective request). ShareError if this host cannot say what it
        is (``fingerprint``) or the plan cannot be written down."""
        self.arch, self.tasks = arch, [(label, layout) for label, layout, _ in tasks]
        self._specs = [options for _, _, options in tasks]
        self._deny = list((common or {}).get("deny") or [])
        document = {
            "schema": SCHEMA,
            "arch": arch,
            "job": str(self.job),
            "shares": self.shares,
            "scope": scope,
            "common": common,
            "tasks": [[label, layout, options] for label, layout, options in tasks],
        }
        try:
            self.digest = _sha256(_canonical(document).encode())
        except (TypeError, ValueError) as error:
            raise ShareError(f"the plan of the job cannot be written down: {error}") from None
        self.fingerprint = fingerprint(arch)
        missing = sorted(name for name, value in self.fingerprint.items() if value is None)
        if missing:
            raise ShareError(
                f"this host cannot state its {', '.join(missing)}: without each, no other "
                "host can be shown to build the same libraries"
            )

    def dealt(self, share):
        """The numbers, in the plan, of the libraries of ``share``."""
        return [number for number in range(len(self.tasks)) if number % self.shares == share - 1]

    def _case(self, number):
        """The MX case of the library ``number`` if it is an MX library, else None."""
        plan = self._specs[number].get("mx")
        return plan["case"] if plan and not plan.get("base") else None


class Share(_Plan):
    """One share of a job, what ``driver.build_all(shares=...)`` builds of it and where."""

    def __init__(self, job, share, shares):
        super().__init__(job, shares)
        if type(share) is not int or not 1 <= share <= shares:
            raise ValueError(f"share {share!r} is not one of {shares}")
        self.share, self.nonce, self.root, self.records = share, None, None, None

    def reserve(self):
        """Make this attempt's directory, a new one, by one exclusive step, below real
        directories (``JOB.shares`` and ``K-of-N`` are made if they are not there, and are
        never links). Nothing of the share is written outside it. ShareError, and nothing
        made, if a library could not write below its tree for the length of the path, since
        on one host its path is shorter and it would be built. ShareError as well, before
        anything is made, if the directory would lie inside a coverage cache that the
        process only reads (``_apart``)."""
        self._apart()
        if os.path.lexists(self.job):
            raise ShareError(f"{self.job} exists: its shares were merged, or it is another build's")
        reached, steps = self._steps(self.share)
        tree = Path(self.place(self.share), "0" * 16, TREE, self.job.name)
        longest, most = len(os.fsencode(tree)) + ROOM, _longest()
        if longest >= most:
            raise ShareError(
                f"a library of this share is written below {tree.parent.parent.parent}, in a "
                f"directory of its own: {longest} bytes of path with the {ROOM} it needs "
                f"below it, and a path has less than {most} here; build the job under a "
                "shorter path"
            )
        try:
            os.makedirs(reached.anchor, exist_ok=True)
            for depth, step in enumerate(steps):
                inside = reached.into(steps[:depth])
                try:
                    os.mkdir(step, dir_fd=inside)
                except FileExistsError:
                    pass
                finally:
                    os.close(inside)
            inside = reached.into(steps)
            try:
                for _ in range(8):
                    self.nonce = os.urandom(8).hex()
                    try:
                        os.mkdir(self.nonce, dir_fd=inside)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise ShareError(f"no new directory could be made in {self.place(self.share)}")
            finally:
                os.close(inside)
        except OSError as error:
            raise ShareError(
                f"no directory of the share can be made in {self.place(self.share)}: {error}"
            ) from None
        self.root = self.place(self.share) / self.nonce
        return self.root

    @property
    def tree(self):
        """Where the libraries of this share write, under the job's own name, as in the
        job, and under the names they have there."""
        return self.root / TREE / self.job.name

    def mine(self, ordered):
        """Of the libraries ``ordered`` as the plan has them, those of this share."""
        return [ordered[number] for number in self.dealt(self.share)]

    def built(self, records):
        """Take the records of this share's libraries, as their workers returned them."""
        self._uncached()

        def number(record):
            case = (record.get("mx") or {}).get("case") if record.get("mx_library") else None
            for found in self.dealt(self.share):
                if (*self.tasks[found], self._case(found)) == (
                    record.get("type"),
                    record.get("layout"),
                    case,
                ):
                    return found
            raise ShareError(
                f"a record of {record.get('type')} {record.get('layout')}, "
                "which is no library of this share"
            )

        self.records = sorted(((number(record), record) for record in records), key=lambda r: r[0])
        if [found for found, _ in self.records] != self.dealt(self.share):
            raise ShareError("the records of the share are not one of each of its libraries")

    def finish(self, session=None):
        """Write the share's outcome, last and whole, and never in place of another. The
        share is complete with it. ``session`` is what the guard of this process recorded
        (the sha256 of its audit, its violation count), for whoever reads the outcome; a
        merge reads the audit itself. ShareError, and no outcome, if a file of a library is
        not what its worker reported, if the directory holds anything that is no regular
        file of its own (a link, a pipe, a file with a second name), a file of more than
        ``MOST`` bytes, records already (an attempt is finished once), or if the outcome
        itself would be larger than a merge reads (``MOST_OUTCOME``). A file no library
        reported (what a worker that died or failed left) is listed like the others and
        goes into the job with them, where the build's own rules meet it as on one host.
        Returns ``{share, shares, nonce, directory, outcome_sha256, libraries, failed}``."""
        from ...schema import atomic_write
        from . import coverage

        if self.records is None:
            raise ShareError("the share was not built")
        # Each record as its worker returned it (a tuple stays a tuple), in a new file of
        # its own in a new directory. The outcome names it, and a merge reads it from there.
        place, libraries = self._steps(self.share, self.nonce), []
        try:
            inside = place[0].into(place[1])
            try:
                os.mkdir(RECORDS, dir_fd=inside)
            finally:
                os.close(inside)
            for number, record in self.records:
                name = f"{RECORDS}/{number}.json"
                text = json.dumps(coverage._encode(record), separators=(",", ":"))
                _created(place, name, text.encode())
                libraries.append(
                    {
                        "task": number,
                        "type": record.get("type"),
                        "layout": record.get("layout"),
                        "record": name,
                    }
                )
        except (TypeError, ValueError) as error:
            raise ShareError(f"a record of the share cannot be written: {error}") from None
        except FileExistsError:
            raise ShareError(
                f"{self.root} holds records already: an attempt is finished once"
            ) from None
        except OSError as error:
            raise ShareError(f"the records of the share cannot be written: {error}") from None
        # Everything the directory holds, the libraries' own files marked. The merge takes
        # the share only as it is at this moment.
        inside = f"{TREE}/{self.job.name}/"
        published = {
            inside + name: sha256
            for _, record in self.records
            for name, sha256 in (record.get("written") or {}).items()
        }
        try:
            held = {name: _sha256(_staged(place, name)) for name in sorted(_held(place))}
        except OSError as error:
            raise ShareError(f"the share's directory cannot be read: {error}") from None
        for name, sha256 in sorted(published.items()):
            if held.get(name) != sha256:
                raise ShareError(f"{name} is not the file its library reported writing")
        document = {
            "schema": SCHEMA,
            "share": self.share,
            "shares": self.shares,
            "nonce": self.nonce,
            "job": str(self.job),
            "plan": self.digest,
            "host": platform.node() or None,
            "fingerprint": self.fingerprint,
            "libraries": libraries,
            "files": {
                name: {"sha256": sha256, "published": name in published}
                for name, sha256 in sorted(held.items())
            },
            "session": session,
        }
        data = (json.dumps(document, indent=1, default=str) + "\n").encode()
        if len(data) > MOST_OUTCOME:
            raise ShareError(
                f"the outcome of the share would hold {len(data)} bytes, more than the "
                f"{MOST_OUTCOME} a merge reads: build the job in more shares"
            )
        try:
            atomic_write(self.root / OUTCOME, data, overwrite=False)
        except OSError as error:
            # If it is there, it is whole, and a merge takes it. What failed came after.
            how = "was written, and" if os.path.lexists(self.root / OUTCOME) else "was not written:"
            raise ShareError(
                f"the outcome of the share {how} its writer failed ({error})"
            ) from None
        return {
            "share": self.share,
            "shares": self.shares,
            "nonce": self.nonce,
            "directory": str(self.root),
            "outcome_sha256": _sha256(data),
            "libraries": len(self.records),
            "failed": [
                f"{record.get('type')} {record.get('layout')}: {record.get('error') or record.get('outcome')}"
                for _, record in self.records
                if record.get("outcome") != "built"
            ],
        }


class Merge(_Plan):
    """The merge of a job's shares, which ``driver.build_all(shares=...)`` takes instead of
    building the libraries of its first pass. With ``mixed_cpus``, shares built on another CPU
    model are taken (recorded). ``owned`` is called once this merge has made the job.
    ``notes`` holds what ``check`` passed over and why, for the build's progress output.

    Where the build states check processes (``coverage.checking``), they make one part of
    ``check`` on the build's CPU slots (``coverage.window``). A check process writes a record
    down again and hashes it, from the bytes this process read and hashed, handed out without
    the digests the record states of its files (``_unstated``, ``_recorded``, which opens no
    file). This process still reads, hashes and decodes every file itself, takes every record
    in plan order, compares and decides. A check process is trusted for the digest it
    computes, as the gate and the freeze trust its parses. A digest that is the one the record
    states for its record file spares this process the writing down. With any other, or none,
    this process writes the record down itself and refuses it on its own digest alone
    (``_written``). Where the build's budget gives the check no slot, it runs without check
    processes. ``make`` and ``take`` are this process's alone."""

    def __init__(self, job, shares, mixed_cpus=False, owned=None):
        super().__init__(job, shares)
        self.mixed_cpus, self.owned, self._taken, self.notes = bool(mixed_cpus), owned, None, []
        self._ahead = None  # the window of its check processes, while the shares are checked
        if os.path.lexists(self.job):  # before anything is read
            raise ShareError(f"{self.job} exists: a job is made once, by one merge of its shares")

    def _beside(self, share, kept):
        """``(number, stored)`` of every library of ``share`` in plan order. ``stored`` is
        the sha256 of the record file its library writes, as a check process made it of
        the bytes of its record (``kept``, as they were hashed, without the digests the
        record states, ``_unstated``) beside this loop (``_recorded``; at most one record
        per process ahead of the one judged, ``coverage.window``). It is None otherwise, and
        ``_written`` makes it. Where the build's budget gives the check no slot, the loop goes
        on without check processes, as a merge that states none does; a job that is cancelled
        while it waits for a slot is cancelled. What else the window raises is the build's,
        whatever its type, and never a reason to pass this attempt over."""
        from ..jobs import Cancelled

        ahead = self._ahead
        if ahead is None:  # checked outside ``check``
            yield from ((number, None) for number in self.dealt(share))
            return

        def asked(call, *given):
            try:
                return call(*given)
            except Cancelled:
                raise
            except Exception as error:  # noqa: BLE001 - not of this attempt, of any type
                raise RuntimeError(
                    f"the check processes of this merge: {type(error).__name__}: {error}"
                ) from error

        def judged():
            number, made = asked(ahead.next)
            return number, made[0] if made else None

        while ahead:  # left from an attempt that was given up, of which nothing is taken
            asked(ahead.next)
        for number in self.dealt(share):
            data = kept.get(f"{RECORDS}/{number}.json")
            if data is not None:
                try:
                    ahead.reading(len(data))  # asks the budget for the slots, once
                except Cancelled:
                    raise
                except Exception:  # noqa: BLE001 - no slot: the check is made in place
                    pass
                data = _unstated(data)
            asked(ahead.add, number, data)
            while ahead.full():
                yield judged()
        while ahead:
            yield judged()

    def _attempt(self, share, nonce):
        """One complete attempt, checked whole against this merge's own plan. It must be of
        this job, plan and share, of a host like this one, and its directory a real one
        holding exactly the files its outcome lists, with those bytes. Every record must be
        of the library the plan has there, be the record file that library wrote, and be the
        row of a library whose worker died, the record of one that raised, or the record of
        a synthesized library, which states every setting the plan gave its worker. Every
        audit must be the audit of a guard with the roots the plan gives it, and what its
        record says of it must be derived from it. What the job will say of the share's
        session is read from the session audit itself. ShareError says what is not."""
        from . import coverage, driver, freeze
        from . import names as names_module

        place, root = self._steps(share, nonce), self.place(share) / nonce
        data = _staged(place, OUTCOME, MOST_OUTCOME, names=2)
        try:
            outcome = json.loads(data, object_pairs_hook=_object)
        except ValueError as error:
            raise ShareError(f"its outcome is not one JSON object: {error}") from None
        wanted = (SCHEMA, share, self.shares, nonce, self.digest)
        names = ("schema", "share", "shares", "nonce", "plan")
        if type(outcome) is not dict:
            raise ShareError("its outcome is of another plan, job or share")
        if outcome.get("job") != str(self.job):  # the records carry the path, and the plan
            raise ShareError(
                f"it was built for the job {str(outcome.get('job'))[:300]!r}: every host must "
                f"resolve the job to one path, and this one resolves it to {self.job}"
            )
        if not _same(tuple(outcome.get(name) for name in names), wanted):
            raise ShareError("its outcome is of another plan, job or share")
        theirs = outcome.get("fingerprint")
        differs = differences(
            self.fingerprint, theirs if type(theirs) is dict else {}, self.mixed_cpus
        )
        if differs:
            raise ShareError(f"it was built by a host that differs in {', '.join(differs)}")
        files = outcome.get("files")
        if type(files) is not dict or not all(
            type(entry) is dict
            and type(entry.get("published")) is bool
            and type(entry.get("sha256")) is str
            and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            for entry in files.values()
        ):
            raise ShareError("its outcome does not list the files of the share")
        dealt = [
            {
                "task": number,
                "type": self.tasks[number][0],
                "layout": self.tasks[number][1],
                "record": f"{RECORDS}/{number}.json",
            }
            for number in self.dealt(share)
        ]
        if not _same(outcome.get("libraries"), dealt):
            raise ShareError("its outcome does not hold exactly the libraries of its share")
        # The directory must hold exactly what the outcome lists, with those bytes, which is
        # what was there when the share ended and nothing that came, went or changed since. A
        # second name of the outcome itself (its writer was killed before it removed the
        # name it wrote under) is the outcome; one its writer is removing is looked for once
        # more. Records and audits are kept as they are hashed, so what is checked below is
        # what was read here.
        for once_more in (True, False):
            there = _held(place)
            itself = there.pop(OUTCOME, (None, None, 0))
            second = [name for name, inode in there.items() if inode[:2] == itself[:2]]
            if itself[2] == 1 + len(second):
                break
            if not once_more:
                raise ShareError("its outcome has a name outside the share")
        there = set(there) - set(second)
        inside, found, kept = f"{TREE}/{self.job.name}/", [], {}
        for name in sorted(there | files.keys()):
            if name not in files:
                raise ShareError(f"{name} is in the share, and its outcome does not list it")
            if name not in there:
                raise ShareError(f"{name} is listed in its outcome and is not in the share")
            content = _staged(place, name)
            if _sha256(content) != files[name]["sha256"]:
                raise ShareError(f"{name} is not the bytes its outcome states")
            if name == AUDIT or name.startswith((f"{RECORDS}/", f"{inside}audit/")):
                kept[name] = content
        # What the guards of this share had to deny, by the merge's own plan; the tree of
        # a share its libraries' guards allowed, and their audits name as the job.
        denied, stems = [str(self.job), *self._deny], []
        for number, stored in self._beside(share, kept):
            (label, layout), spec = self.tasks[number], self._specs[number]
            plan = spec.get("mx")
            try:
                text = json.loads(kept.pop(f"{RECORDS}/{number}.json"), object_pairs_hook=_object)
                record = names_module.current("library", coverage._decode(text))
            except (KeyError, ValueError):
                raise ShareError(f"the record of its library {number} cannot be read") from None
            # The plan says which library it is, and whether it is an MX library.
            if (
                type(record) is not dict
                or not _same((record.get("type"), record.get("layout")), (label, layout))
                or not _placed(record, plan)
            ):
                raise ShareError(f"its record of library {number} is of another library")
            stem = f"{driver.slug(label)}_{driver.mx_module.tag(layout, self._case(number))}"
            stems.append(stem)
            if "written" not in record:
                # Its worker died, so only the row a build writes then is taken, with nothing
                # to read.
                if not _dead(record, plan):
                    raise ShareError(
                        f"{label} {layout}: its record names no files and is not the row "
                        "of a library whose worker died"
                    )
                found.append((number, record, {}))
                continue
            try:
                written = _written(self.arch, self.job, record, stored)
                for name, sha256 in written.items():
                    entry = files.get(inside + name)
                    if entry is None or entry["sha256"] != sha256 or not entry["published"]:
                        raise ShareError(
                            f"{inside}{name} is not in the share as its record names it"
                        )
                if not _failed(record, plan):
                    unplanned = _unplanned(record, spec, self.arch)
                    if unplanned:
                        raise ShareError(f"its record {unplanned}")
                # Its audits must be of guards that allowed the share's tree and denied the job
                # (``staged``) and what the plan denies, and what the record says must be theirs.
                documents = {
                    name: _audit(kept[inside + name], inside + name)
                    for name in written
                    if name.startswith("audit/")
                }
                for name, document in sorted(documents.items()):
                    if not _guarded(document, str(self.job), denied):
                        raise ShareError(f"{inside}{name} is of no guard of this share's libraries")
                said = record["file_read_audit"]
                helpers = {
                    row["helper"]: documents[f"audit/{stem}.helper-{row['helper']}.json"]
                    for row in said.get("helpers") or []
                    if type(row) is dict and row.get("audit")
                }
                unaccounted = _accounted(said, documents[f"audit/{stem}.json"], helpers)
                if unaccounted:
                    raise ShareError(unaccounted)
                _readable(record)
                driver._summary(record)  # what the build reads of a record, read here first
            except ShareError as error:
                raise ShareError(f"{label} {layout}: {error}") from None
            except (LookupError, TypeError, AttributeError, ValueError) as error:
                raise ShareError(
                    f"{label} {layout}: its record is not one the build can read "
                    f"({type(error).__name__})"
                ) from None
            found.append((number, record, written))
        named = {
            inside + name: sha256 for _, _, written in found for name, sha256 in written.items()
        }
        if named != {name: entry["sha256"] for name, entry in files.items() if entry["published"]}:
            raise ShareError("its outcome does not mark exactly the files its records name")
        # What else the tree holds (a file a worker that died or failed left) goes into the
        # job with the libraries, and the build's own rules meet it there as on one host. It
        # must be a file at the top of the tree, in the directory of a library of this share
        # or an audit of one, and never where the build itself writes.
        left = {
            name[len(inside) :]: entry["sha256"]
            for name, entry in files.items()
            if name.startswith(inside) and name not in named
        }
        own = {
            "scope.json",
            AUDIT,
            freeze.JOB,
            freeze.FORMS,
            freeze.LIST,
            freeze.RECORD,
            freeze.MARK,
        }
        folders = {driver.slug(self.tasks[number][0]) for number in self.dealt(share)}
        for name in sorted(left):
            steps = name.split("/")
            if steps[0] in own or steps[0] in freeze.UNFROZEN:
                raise ShareError(
                    f"{inside}{name} has the name of what the build itself writes in the "
                    "job: no library leaves it"
                )
            if len(steps) == 1:
                fits = name != "audit" and Path(name).suffix not in freeze.LOGIC
            elif steps[0] == "audit":
                fits = len(steps) == 2 and any(
                    re.fullmatch(re.escape(stem) + r"(\.helper-[0-9]+)?\.json", steps[1])
                    for stem in stems
                )
            else:
                fits = steps[0] in folders
            if not fits:
                raise ShareError(
                    f"{inside}{name} is where no library of this share leaves a file: not "
                    "in the directory of one, and no audit of one"
                )
        # The session of the share, from its audit. What a share says of itself is only
        # held to it. Its guard allowed the attempt's whole directory, as no library's does.
        session = None
        if AUDIT in kept:
            document = _audit(kept[AUDIT], AUDIT)
            if not _guarded(document, str(root), denied):
                raise ShareError(f"{AUDIT} is not the audit of the guard of this share's session")
            session = {
                "sha256": files[AUDIT]["sha256"],
                "violations": len(document["violations"]),
                "clean": not document["violations"],
            }
        # ``names.current`` reads a session stated under the earlier key ``library_free``.
        stated = names_module.current("audit", outcome.get("session"))
        if stated is not None and not _same(stated, session):
            raise ShareError(
                "its outcome's word of its session is not what its session audit holds"
            )
        host, cpu = outcome.get("host"), theirs.get("cpu")
        return {
            "share": share,
            "host_sha256": _sha256(host.encode()) if type(host) is str and host else None,
            "nonce": nonce,
            "place": place,
            "outcome_sha256": _sha256(data),
            "libraries": found,
            "left": left,
            "session": session,
            "fingerprint_sha256": _sha256(_canonical(theirs).encode()),
            "cpu_sha256": _sha256(cpu.encode()) if type(cpu) is str else None,
        }

    def _attempts(self, share):
        """The names of the complete attempts of ``share``, sorted. They are the real
        directories that ``Share.reserve`` named and that hold an outcome. Whether it holds
        one is all that is asked of an attempt here, and nothing of one without is opened; no
        link is looked through, and what else lies there is noted."""
        place, found = self._steps(share), []
        try:
            inside = place[0].into(place[1])
        except OSError:
            return found  # no directory of this share's attempts, or a link in its place
        try:
            for name in _listed(inside, self.place(share)):
                try:
                    entry = os.stat(name, dir_fd=inside, follow_symlinks=False)
                    real = bool(ATTEMPT.fullmatch(name)) and stat.S_ISDIR(entry.st_mode)
                except OSError:
                    real = False
                if not real:
                    self.notes.append(
                        f"share {share}: {name[:80]!r} is no attempt of a share (a "
                        "directory of its own, named by 16 hex digits): not read"
                    )
                    continue
                try:
                    os.stat(f"{name}/{OUTCOME}", dir_fd=inside, follow_symlinks=False)
                    # Check that it is still that directory. One that a link was put in place
                    # of meanwhile was not asked, and is no attempt.
                    now = os.stat(name, dir_fd=inside, follow_symlinks=False)
                    if (now.st_dev, now.st_ino, now.st_mode) == (
                        entry.st_dev,
                        entry.st_ino,
                        entry.st_mode,
                    ):
                        found.append(name)
                except OSError:
                    pass  # no outcome, so nothing of it is read
        except OSError as error:
            self.notes.append(f"share {share}: its attempts cannot be listed ({error})")
        finally:
            os.close(inside)
        return found

    def check(self):
        """Choose, for every share, its first complete attempt (by the name of its
        directory) that is whole and of this plan, having read and hashed every file of
        it, and that brings no file into the job that a share chosen before it brings, or
        has as a directory. Nothing is created. ShareError names every share that has
        none, with the reason. Those are the shares to build again."""
        from . import coverage

        self._uncached()
        taken, again, self.notes = {}, [], []
        files, folders = {}, {}  # whose each is, of what the shares taken so far bring

        def clash(names):
            for name in sorted(names):
                steps = name.split("/")
                above = ["/".join(steps[:depth]) for depth in range(1, len(steps))]
                if name in files:
                    return f"{name} is also in share {files[name]}: no job holds both files"
                if name in folders:
                    return f"{name} is a file, and a directory in share {folders[name]}"
                for part in above:
                    if part in files:
                        return f"{name} lies in {part}, which is a file in share {files[part]}"
            return None

        # One window for all shares, so its check processes are started once. The loop stays
        # in this frame, so that a record is checked with the recursion depth it has in a
        # merge without check processes.
        with coverage.window(_recorded, len(self.tasks)) as self._ahead:
            try:
                for share in range(1, self.shares + 1):
                    passed, complete = [], self._attempts(share)
                    for name in complete:
                        try:
                            found = self._attempt(share, name)
                            names = {n for _, _, written in found["libraries"] for n in written}
                            names |= set(found["left"])
                            clashing = clash(names)
                            if clashing:
                                raise ShareError(clashing)
                            taken[share] = dict(found, names=names)
                            break
                        except (
                            ShareError,
                            OSError,
                            ValueError,
                            LookupError,
                            TypeError,
                            AttributeError,
                            RecursionError,
                        ) as error:
                            passed.append({"nonce": name, "reason": str(error)[:500]})
                    self.notes += [
                        f"share {share}: attempt {p['nonce']} is not taken: {p['reason']}"
                        for p in passed
                    ]
                    if share not in taken:
                        why = "; ".join(f"{p['nonce']}: {p['reason']}" for p in passed)
                        again.append(f"{share} ({why or 'no complete attempt'})")
                        continue
                    for name in taken[share]["names"]:
                        steps = name.split("/")
                        files[name] = share
                        for depth in range(1, len(steps)):
                            folders.setdefault("/".join(steps[:depth]), share)
                    taken[share].update(
                        complete=len(complete),
                        passed_over=[{"nonce": p["nonce"]} for p in passed],
                    )
            finally:
                self._ahead = None
        if again:
            raise ShareError(
                f"{self.job} cannot be merged; build again share {', '.join(again)} of {self.shares}"
            )
        self._taken = taken

    def make(self):
        """Make the job's directory, the one step only one merge can take."""
        if self._taken is None:
            raise ShareError("the shares were not checked")
        try:
            os.mkdir(self.job)
        except FileExistsError:
            raise ShareError(
                f"{self.job} exists: a job is made once, by one merge of its shares"
            ) from None
        if self.owned is not None:
            self.owned()

    def take(self):
        """Copy the trees of the shares into the job, the libraries in plan order and then
        what else the trees hold, and return the records in plan order. A file enters the
        job only with the bytes the share's outcome states. It is hashed as it is copied,
        and a share that changed since it was checked ends the merge (ShareError; the job
        directory then holds part of a job and is to be removed)."""
        inside = f"{TREE}/{self.job.name}/"

        def copy(share, place, name, sha256):
            try:
                data = _staged(place, inside + name)
            except ShareError:
                data = None
            if data is None or _sha256(data) != sha256:
                raise ShareError(
                    f"{name} of share {share} changed while the job was merged: remove "
                    f"{self.job} and merge again"
                )
            target = self.job / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "xb") as file:  # never in place of a file
                file.write(data)

        by_task = {
            number: (share, found["place"], record, written)
            for share, found in self._taken.items()
            for number, record, written in found["libraries"]
        }
        records = []
        for number in range(len(self.tasks)):
            share, place, record, written = by_task[number]
            for name, sha256 in sorted(written.items()):
                copy(share, place, name, sha256)
            records.append(record)
        for share, found in sorted(self._taken.items()):
            for name, sha256 in sorted(found["left"].items()):
                copy(share, found["place"], name, sha256)
        return records

    def section(self):
        """The ``shards`` section of the job record. It holds the sha256 of the fingerprint
        the merge held the shares to and, for each share, the attempt that was taken (the name
        of its directory, the sha256 of its outcome, of its host's name, of its fingerprint
        and of its CPU model, what its session's guard recorded as its audit holds it), how
        many complete attempts there were and which were passed over. It holds no host's
        name, no path and no text of a share, as an attempt's name is 16 hex digits."""
        return {
            "schema": SCHEMA,
            "shares": self.shares,
            "plan": self.digest,
            "mixed_cpus": self.mixed_cpus,
            "fingerprint_sha256": _sha256(_canonical(self.fingerprint).encode()),
            "parts": [
                {
                    key: found[key]
                    for key in (
                        "share",
                        "host_sha256",
                        "nonce",
                        "outcome_sha256",
                        "session",
                        "fingerprint_sha256",
                        "cpu_sha256",
                        "complete",
                        "passed_over",
                    )
                }
                | {"libraries": len(found["libraries"])}
                for _, found in sorted(self._taken.items())
            ],
        }
