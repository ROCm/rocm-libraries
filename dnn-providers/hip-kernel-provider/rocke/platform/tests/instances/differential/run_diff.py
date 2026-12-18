#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# run_diff.py -- differential harness spine for the dual-backend path.
#
# Drives EVERY tests/parity/<family>_emit.{c,py} pair through a differential
# layer and sha256-compares the C engine against the Python reference across all
# sampled configs of every family. Produces a full-surface parity dashboard
# (JSON + table) and a drift inventory (the families/configs that diverge).
#
#   L3  mode=ll      lower_kernel_to_llvm        (the existing .ll byte-identity)
#   L2  mode=ir      ck.dsl.ir/v1 serialization  (catches builder drift upstream
#                                                  of .ll; needs emitter mode arg)
#   L1  mode=verify  verifier diagnostics        (needs emitter mode arg)
#
# An emitter that refuses a mode arg is exercised in its default (.ll) mode for
# L3 and reported as MODE_UNSUPPORTED for L2/L1: a family whose output has no
# such form (conv_abi prints kernarg lists, which are not IR) has nothing to
# compare there. MODE_UNSUPPORTED is the one gate-passing status that means "not
# compared" (see GATE_PASS below). The run lists those families in a NOT
# COMPARED block, so a pass never hides them, and the ll lane cannot produce
# the status at all.
#
# Two levels, and the words are not interchangeable: a VERDICT classifies one
# (family, config); a STATUS rolls a family's verdicts up, and the gate rules on
# statuses. Hence DRIFT_VERDICTS below -- a set of verdicts, none of them named
# DRIFT, that force the family status DRIFT.
#
# Verdict per (family, config):
#   IDENTICAL          both non-empty, sha equal
#   MISMATCH           both non-empty, sha differ              (drift)
#   BOTH_REJECTED      both empty + positive rc, not end-of-range (parity-faithful)
#   REFUSAL_MISMATCH   both rejected, but with different messages, in a family
#                      whose refusals are compared (REFUSAL_COMPARED_FAMILIES)
#                                                              (drift)
#   REJECTION_MISMATCH a config the Python emitter lists in _EXPECTED_REJECTIONS
#                      that was not rejected by both engines with stderr
#                      matching the listed regex                (drift)
#   ASYMMETRIC         one empty / rc disagree                 (drift)
#   CRASH              either side died on a signal (rc < 0)   (drift)
#   END                both report "unknown config" (range end; stops the family)
#
# Per-family statuses, and which of them the gate lets exit zero, are the
# GATE_PASS / GATE_FAIL maps below; the rule over them is gate_verdict(), unit-
# tested host-only in test_gate_verdict.py next to this file; the golden
# routing (golden_file_for and the checks over it) in
# tests/instances/test_differential_golden_routing.py, which is installed.
#
# Build output goes to /tmp (repo tree is slow NFS). No git operations.

import argparse
import ast
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ROCKE = HERE.parents[2]  # rocKE root (differential -> instances -> tests -> rocKE)
CKC = ROCKE  # engine build root (cmake -S <ROCKE> produces librocke_core.a)


def _python_and_library_roots(root: Path) -> tuple[Path, Path]:
    """Where the rocke package and the library packages (kernels.*, builders.*,
    dispatch.*) live, for a source checkout or an installed test tree.

    Source: ``<root>/python/rocke`` and ``<root>/../library``. Installed (the
    CMake test install, where this directory ships for the Python-only golden
    check): the rocke package sits beside ``tests/`` (provider layout) or in
    ``<prefix>/lib/pythonX.Y/site-packages`` (standalone layout), and the
    library under ``tests/library``.
    """
    if (root / "python" / "rocke").is_dir():
        return root / "python", root.parent / "library"
    library = root / "tests" / "library"
    if (root / "rocke").is_dir():
        return root, library
    pyver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for lib in ("lib", "lib64"):
        site_packages = root.parent / lib / pyver / "site-packages"
        if (site_packages / "rocke").is_dir():
            return site_packages, library
    return root, library  # rocke must then come from PYTHONPATH


PYROOT, LIB_ROOT = _python_and_library_roots(ROCKE)
PARITY = ROCKE / "tests" / "instances" / "parity"
# The stdio setup every native emitter's main runs first (binary stdout, so the
# text's LF line ends reach the hash on every OS); a library emitter includes it
# from PARITY too.
PARITY_STDIO_HEADER = PARITY / "parity_stdio.h"
LIB_PARITY = LIB_ROOT / "tests" / "parity"
INCLUDE = ROCKE / "cpp" / "include"
# Library-owned C++ mirrors (library/cpp): a library family's emitter compiles
# against these headers plus the library archive, linked ahead of
# librocke_core.a. Platform-only copies of this tree have neither.
LIB_CPP = LIB_ROOT / "cpp"
LIB_INCLUDE = LIB_CPP / "include"
LIBRARY_ARCHIVE_NAME = "librocke_library.a"
# Set by main() from --library-archive; None when no library archive was built.
LIBRARY_ARCHIVE: Path | None = None
TMP = Path(tempfile.gettempdir()) / "rocke_diff"
TMP.mkdir(parents=True, exist_ok=True)
# A script launch gets HERE from Python automatically; import-by-path does not.
# Bootstrap these homes explicitly so this module has the same imports in focused
# pytest and in isolated xdist workers as it does at its command-line entry point.
# The rocke package (PYROOT) serves golden_store's golden_file import.
for module_root in (HERE, PYROOT):
    if module_root.is_dir() and str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from python_batch_worker import (  # noqa: E402 -- HERE bootstrap above
    FLAVOR_ENV,
    canonical_digest,
)
from golden_store import (  # noqa: E402 -- HERE bootstrap above
    IR_CANONICAL,
    LL,
    GoldenStore,
    compare,
)
from rocke.core.golden_file import rerecord_hint
from rocke.tests.ci_shard import (
    ACTIVATION_FLAG,
    Shard,
    ShardKeyListing,
    add_shard_argument,
    header_line,
    list_keys_path,
    shard_from_arguments,
)
from rocke.tests.host_cpus import available_cpus
from rocke.tests.staged_payload import point_locators_at_staged_payload

# The differential golden's name in the golden index, printed in its re-record
# command (which re-records both golden files, every mode and flavor).
GOLDEN_NAME = "differential"

# L5 golden anchor: committed per-(mode,family,config) reference shas. This is
# the absolute regression anchor -- any future change that alters an emitted
# .ll / canonical-ir for a blessed config fails --check-golden.
GOLDEN_DIR = HERE / "golden"
GOLDEN_FILE = GOLDEN_DIR / "llvm_gfx_all.json"
# Families discovered under library/tests/parity are blessed into a library-
# owned golden beside their emitters, so a library codegen change re-blesses a
# library file only. Each family is anchored in exactly one of the two files.
LIB_GOLDEN_DIR = LIB_PARITY / "golden"
LIB_GOLDEN_FILE = LIB_GOLDEN_DIR / "llvm_gfx_all.json"


def golden_file_for(src_dir: Path) -> Path:
    """The golden file that anchors families discovered in ``src_dir``."""
    return LIB_GOLDEN_FILE if Path(src_dir) == LIB_PARITY else GOLDEN_FILE


PYTHON_BATCH_WORKER = HERE / "python_batch_worker.py"


def golden_kind(mode, canonical):
    """The golden section a run records or checks: LLVM IR or canonical IR."""
    if mode == "ll":
        return LL
    if mode == "ir" and canonical:
        return IR_CANONICAL
    raise SystemExit(
        f"--record-golden / --check-golden need --mode ll or --mode ir --canonical "
        f"(got --mode {mode}{' --canonical' if canonical else ''})"
    )


# Emitters that build no kernel: they print host tables, so they have no
# hip-case output (test_hip_source_identity.py) and print the same text at
# every LLVM flavor. A golden run emits them at its first flavor only
# (emission_flavors) and holds that output to every flavor's golden.
NO_KERNEL_FAMILIES = {
    "attention_bwd_layout": "prints the backward host decision tables, not a kernel",
    "attention_bwd_sched": "prints the backward stage tables, not a kernel",
    "attention_bwd_sched_params": "prints the backward stage tables, not a kernel",
    "attention_bwd_spec": "prints the backward spec decisions, not a kernel",
    "attention_bwd_spec_extra": "prints the backward spec decisions, not a kernel",
    "conv_abi": "prints kernel argument lists, not a kernel",
}


def emission_flavors(family: str, flavors: Sequence[str]) -> list[str]:
    """The flavors of a run's ``flavors`` that ``family`` is emitted at: the
    first only for a family that builds no kernel (``NO_KERNEL_FAMILIES``),
    whose output the flavor does not change; every one for any other."""
    return list(flavors[:1]) if family in NO_KERNEL_FAMILIES else list(flavors)


def _llvm_flavors() -> tuple[str, ...]:
    if str(PY_REF_ROOT) not in sys.path:
        sys.path.insert(0, str(PY_REF_ROOT))
    from rocke.core.lower_llvm import LLVM_FLAVORS

    return tuple(LLVM_FLAVORS)


def selected_llvm_flavor(requested: str) -> str:
    """The LLVM flavor a run emits for.

    `requested` (``--flavor``) wins; otherwise ROCKE_LLVM_FLAVOR, otherwise the
    flavor rocke resolves for this host. The run hands it to every emitter it
    starts (``emitter_env``), so each one writes IR for the flavor the golden
    records or checks; this process's environment is left as it is.
    """
    flavors = _llvm_flavors()
    flavor = (requested or os.environ.get(FLAVOR_ENV, "")).strip().lower()
    if not flavor:
        from rocke.core.lower_llvm import _resolve_llvm_flavor

        flavor = _resolve_llvm_flavor()
    if flavor not in flavors:
        raise SystemExit(
            f"unknown LLVM flavor {flavor!r}, expected one of {list(flavors)}"
        )
    return flavor


def emitter_env(flavor: str | None) -> dict[str, str]:
    """The environment an emitter process starts with: this process's, with
    ``flavor`` as its LLVM flavor. ``None`` leaves the emitter to resolve its
    own, as a plain parity run without ``--flavor`` does."""
    env = dict(os.environ)
    if flavor is not None:
        env[FLAVOR_ENV] = flavor
    return env


def collect_ref_shas(results):
    """{family: {str(idx): ref_sha}} for every config that produced output."""
    out = {}
    for r in results:
        fam = {}
        for c in r.get("configs", []):
            if c.get("ref_sha"):
                fam[str(c["idx"])] = c["ref_sha"]
        if fam:
            out[r["family"]] = fam
    return out


MAX_CFG = 256  # default cap on config enumeration per family
# conv_direct_grouped's fp32 / tf32 configs start at index 201 and run past 256;
# its flex helper configs (527..) run past 512.
# A family past its cap fails check_native_golden.py (it asks for one more
# config), so raise the cap here rather than dropping configs.
FAMILY_MAX_CFG = {
    "attention_bwd_body": 512,
    "attention_bwd_spec": 512,
    "attention_bwd_unified_main": 512,
    "conv_direct_grouped": 1024,
    "gfx1250_lowering": 512,
    "gfx950_gdn_decode": 512,
}
TIMEOUT = 120  # seconds per emitter invocation


def config_limit(family: str) -> int:
    """Share enumeration caps so every differential path covers the same configs."""
    return FAMILY_MAX_CFG.get(family, MAX_CFG)


# About how many configs one emitter process runs when a run splits a family's
# configs over processes (config_chunks). A check runs its processes in a pool
# of at most MAX_FAMILY_WORKERS, so splitting lets a family of a few hundred
# configs use several CPUs instead of holding one after the rest of the check
# has finished; 48 keeps a process's start (importing rocke and the family's
# builders) small against its run.
CONFIGS_PER_PROCESS = 48


def anchored_golden_files(
    families: Iterable[tuple[str, Path]],
) -> dict[Path, set[str]]:
    """Each golden file that anchors some of ``families`` (``golden_file_for``,
    beside their emitters), with the families it anchors."""
    files: dict[Path, set[str]] = {}
    for name, src_dir in families:
        files.setdefault(golden_file_for(src_dir), set()).add(name)
    return files


def blessed_config_ends(golden_files: Mapping[Path, Iterable[str]]) -> dict[str, int]:
    """Each family's ``GoldenStore.config_end`` in the golden file that holds it,
    from ``{golden file: its families}`` (``anchored_golden_files``, or a run's
    --golden-file for every family), reading each file once."""
    config_ends: dict[str, int] = {}
    for golden_file, names in golden_files.items():
        store = GoldenStore.load(golden_file)
        for name in names:
            config_ends[name] = store.config_end(name)
    return config_ends


def config_chunks(family: str, blessed_end: int) -> list[range]:
    """The configs a run emits for ``family``, split over one emitter process
    per range: enough processes that each runs about CONFIGS_PER_PROCESS of the
    configs below ``blessed_end`` (``blessed_config_ends``), and process ``k``
    of ``n`` runs every ``n``-th config from config ``k``, so configs that
    neighbour each other in the list, which are often alike in cost, spread
    over the processes. Each range runs on to ``config_limit(family)``, where
    its process stops at the end of the emitter's list, so configs past the
    blessed ones still run. A family with no blessed config is one range."""
    limit = config_limit(family)
    blessed = min(blessed_end, limit)
    processes = max(1, math.ceil(blessed / CONFIGS_PER_PROCESS))
    return [range(start, limit, processes) for start in range(processes)]


class BlessedDuplicates(str, Enum):
    """What a golden check does with a blessed config whose LLVM IR, at every
    flavor the check covers, is the IR of a lower config of its family (its
    ``--blessed-duplicates``)."""

    CHECK = "check"  # check it like any other config
    SKIP = "skip"  # leave it out: the pull-request entry
    ONLY = "only"  # check those configs alone: the scheduled entry


def blessed_duplicate_configs(
    golden_files: Mapping[Path, Iterable[str]], flavors: Sequence[str]
) -> dict[str, frozenset[str]]:
    """Each family's blessed configs whose LLVM IR hash at every one of
    ``flavors`` is that of a lower config of the family, from ``{golden file:
    its families}`` (``anchored_golden_files``); a family without one is left
    out. A config not blessed at one of ``flavors`` is no duplicate: a check
    that left it out could not see it start to emit there."""
    duplicates: dict[str, frozenset[str]] = {}
    for golden_file, names in golden_files.items():
        store = GoldenStore.load(golden_file)
        sections = [store.section(LL, flavor) for flavor in flavors]
        for name in names:
            blessed = [section.get(name, {}) for section in sections]
            configs = sorted({config for shas in blessed for config in shas}, key=int)
            seen: set[tuple[str | None, ...]] = set()
            repeated = set()
            for config in configs:
                hashes = tuple(shas.get(config) for shas in blessed)
                if hashes in seen and None not in hashes:
                    repeated.add(config)
                seen.add(hashes)
            if repeated:
                duplicates[name] = frozenset(repeated)
    return duplicates


@dataclass(frozen=True)
class ConfigSelection:
    """Which configs of each family a golden check emits and compares, by its
    ``policy``: every one, every one but its blessed duplicates, or its blessed
    duplicates alone; ``duplicates`` is ``blessed_duplicate_configs``, config
    ids as the golden spells them."""

    policy: BlessedDuplicates = BlessedDuplicates.CHECK
    duplicates: Mapping[str, frozenset[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.policy, BlessedDuplicates):
            raise TypeError(
                f"ConfigSelection failed - policy={self.policy!r}, expected a "
                "BlessedDuplicates"
            )

    def runs(self, family: str, config: str) -> bool:
        """True when the check emits and compares ``config`` (a golden config
        id) of ``family``."""
        if self.policy is BlessedDuplicates.CHECK:
            return True
        duplicate = config in self.duplicates.get(family, ())
        return duplicate if self.policy is BlessedDuplicates.ONLY else not duplicate

    def chunks(self, family: str, blessed_end: int) -> list[Sequence[int]]:
        """The config indices the check emits for ``family``, split over
        emitter processes as ``config_chunks`` splits them, none empty; the
        duplicates alone are one process, and a family without any is none."""
        if self.policy is BlessedDuplicates.ONLY:
            configs = sorted(int(c) for c in self.duplicates.get(family, ()))
            return [configs] if configs else []
        chunks = config_chunks(family, blessed_end)
        if self.policy is BlessedDuplicates.CHECK:
            return list(chunks)
        kept = [[i for i in chunk if self.runs(family, str(i))] for chunk in chunks]
        return [chunk for chunk in kept if chunk]


EVERY_CONFIG = ConfigSelection()


def golden_emitter_tasks(
    families: Iterable[tuple[str, Path]],
    flavors: Sequence[str],
    config_ends: Mapping[str, int],
    selection: ConfigSelection = EVERY_CONFIG,
) -> list[tuple[str, Path, tuple[str, ...], Sequence[int]]]:
    """The emitter processes a golden run of ``families`` at ``flavors`` starts:
    ``(family, emitter directory, flavors it emits, configs)``, one per chunk
    of the configs ``selection`` runs (``ConfigSelection.chunks``), with each
    family's blessed config end from ``config_ends`` (0 when absent). One
    process emits a config at every flavor of the family's
    ``emission_flavors``, so it builds the config's kernel once
    (python_batch_worker.py --flavor)."""
    return [
        (name, src_dir, tuple(emission_flavors(name, flavors)), configs)
        for name, src_dir in families
        for configs in selection.chunks(name, config_ends.get(name, 0))
    ]


def _reference_python_on_path() -> None:
    """Make the reference rocke importable in this process (canonical hashing)."""
    if str(PY_REF_ROOT) not in sys.path:
        sys.path.insert(0, str(PY_REF_ROOT))


def sh(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def archive_build_id(archive: Path) -> str:
    """Build-id stamped into the engine archive (link a 2-line probe that calls
    rocke_build_id). Returns '<unavailable: ...>' if the probe cannot be built so
    this stays purely informational and never fails the run."""
    probe_c = TMP / "_build_id_probe.cpp"
    probe_bin = TMP / "_build_id_probe"
    probe_c.write_text(
        'extern "C" const char* rocke_build_id(void);\n'
        'extern "C" const char* rocke_engine_version(void);\n'
        "#include <cstdio>\n"
        'int main(){printf("%s %s\\n", rocke_build_id(), rocke_engine_version());'
        "return 0;}\n"
    )
    try:
        cc = subprocess.run(
            [
                "c++",
                "-std=c++20",
                str(probe_c),
                str(archive),
                "-lm",
                "-o",
                str(probe_bin),
            ],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
        if cc.returncode != 0:
            return "<unavailable: link failed>"
        run = subprocess.run(
            [str(probe_bin)], capture_output=True, text=True, timeout=30
        )
        return run.stdout.strip() or "<unavailable: empty>"
    except Exception as e:  # noqa: BLE001
        return f"<unavailable: {e}>"


def find_families(python_only=False):
    """Every parity family: a `<name>_emit.c` / `<name>_emit.py` pair. A
    Python-only run needs just the Python emitter (an installed test tree
    ships no C sources)."""
    fams = []
    for src_dir in (PARITY, LIB_PARITY):
        if not src_dir.exists():
            continue
        for py in sorted(src_dir.glob("*_emit.py")):
            name = py.name[: -len("_emit.py")]
            if python_only or (src_dir / f"{name}_emit.c").exists():
                fams.append((name, src_dir))
    return fams


_BUILD_INPUT_DIGESTS: dict[Path, str] = {}
_BUILD_INPUT_DIGESTS_LOCK = threading.Lock()


def _library_link_inputs(src_dir: Path) -> tuple[list[str], list[str]]:
    """Extra ``-I`` flags and archives for an emitter in ``src_dir``.

    Only library emitters see the library headers and archive; platform
    emitters keep compiling against the platform engine alone, which is what
    keeps platform free of any library dependency.
    """
    if Path(src_dir) != LIB_PARITY:
        return [], []
    includes = ["-I", str(LIB_INCLUDE)] if LIB_INCLUDE.is_dir() else []
    archives = [str(LIBRARY_ARCHIVE)] if LIBRARY_ARCHIVE is not None else []
    return includes, archives


def library_sources_present() -> bool:
    """True when library/cpp carries C++ that a library emitter may link."""
    return any((LIB_CPP / "instances").rglob("*.cpp"))


def _shared_build_input_digest(archive: Path, extra_archives=()) -> str:
    """Hash immutable shared build inputs once per differential process."""
    archive = archive.resolve()
    extra = tuple(Path(a).resolve() for a in extra_archives)
    key = (archive, extra)
    with _BUILD_INPUT_DIGESTS_LOCK:
        cached = _BUILD_INPUT_DIGESTS.get(key)
        if cached is not None:
            return cached
        digest = hashlib.sha256()
        for linked in (archive, *extra):
            digest.update(linked.read_bytes())
        include_roots = [INCLUDE]
        if extra and LIB_INCLUDE.is_dir():
            include_roots.append(LIB_INCLUDE)
        for root in include_roots:
            for header in sorted(root.rglob("*")):
                if header.is_file():
                    digest.update(root.name.encode("utf-8"))
                    digest.update(header.relative_to(root).as_posix().encode("utf-8"))
                    digest.update(header.read_bytes())
        digest.update(PARITY_STDIO_HEADER.read_bytes())
        compiler = shutil.which("c++")
        if compiler:
            compiler_path = Path(compiler)
            digest.update(str(compiler_path.resolve()).encode("utf-8"))
            digest.update(compiler_path.read_bytes())
        result = digest.hexdigest()
        _BUILD_INPUT_DIGESTS[key] = result
        return result


def _native_emitter_fingerprint(
    source: Path, archive: Path, command: list[str], extra_archives=()
) -> str:
    digest = hashlib.sha256()
    digest.update(_shared_build_input_digest(archive, extra_archives).encode("ascii"))
    digest.update(source.read_bytes())
    digest.update(json.dumps(command, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def compile_c(name, archive, src_dir=None):
    if src_dir is None:
        src_dir = PARITY
    archive = archive.resolve()
    src = src_dir / f"{name}_emit.c"
    # Keep reusable emitters inside the selected build root so deleting that
    # root also removes every content-addressed generation.
    cache_dir = archive.parent / "rocke_diff_emitters"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_stem = cache_dir / f"{name}_emit_c"
    lib_includes, lib_archives = _library_link_inputs(src_dir)
    # The engine archive is C++20; emitters are compiled as C++20 against it.
    # A content fingerprint safely reuses the executable across invocations;
    # all public headers are included conservatively because each emitter's
    # transitive include graph is cheap compared with compiling it again.
    cmd = [
        "c++",
        "-std=c++20",
        "-I",
        str(INCLUDE),
        "-I",
        str(PARITY_STDIO_HEADER.parent),
        *lib_includes,
        str(src),
        # Library archive first: its objects reference rocke_core symbols, and
        # a static link resolves left to right.
        *lib_archives,
        str(archive),
        "-lm",
        *(["-ldl", "-pthread"] if sys.platform == "linux" else []),
        "-o",
        str(output_stem),
    ]
    fingerprint = _native_emitter_fingerprint(src, archive, cmd, lib_archives)
    out = cache_dir / f"{name}_emit_c_{fingerprint[:16]}"
    if out.is_file():
        return out, ""

    # Atomic publication requires the temporary and final paths to be on the
    # same filesystem. The selected build root may not share one with TMP.
    temporary = cache_dir / f"{out.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    compile_cmd = [*cmd[:-1], str(temporary)]
    try:
        p = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        temporary.unlink(missing_ok=True)
        return None, "native emitter compilation TIMEOUT"
    if p.returncode != 0:
        temporary.unlink(missing_ok=True)
        return None, p.stderr
    try:
        temporary.replace(out)
    except OSError:
        # Another gate may have published the same content-addressed executable
        # while this compiler was running. Its output is equivalent by key.
        temporary.unlink(missing_ok=True)
        if not out.is_file():
            raise
    return out, ""


class Emission(NamedTuple):
    """Reduced emitter result; raw IR is unnecessary after hashing."""

    returncode: int
    has_output: bool
    output_sha: str | None
    error: str
    canonical_sha: str | None = None
    canonical_error: str | None = None


class BatchResult(NamedTuple):
    """Actual per-config emissions plus any producer/protocol failure."""

    emissions: list[Emission]
    error: str | None = None


def _emission(
    returncode: int, output: bytes, error: str, *, canonical: bool = False
) -> Emission:
    output_sha = sh(output) if output else None
    canonical_sha = None
    canonical_error = None
    if canonical and output:
        _reference_python_on_path()
        canonical_sha, canonical_error = canonical_digest(output)
    return Emission(
        returncode,
        bool(output),
        output_sha,
        error,
        canonical_sha,
        canonical_error,
    )


def _timeout_error(stream, default: str = "TIMEOUT") -> str:
    if not stream:
        return default
    if isinstance(stream, bytes):
        stream = stream.decode("utf-8", "replace")
    lines = stream.strip().splitlines()
    return f"{default} ({lines[-1]})" if lines else default


def _run_native_configs(
    binpath: Path,
    indices: Iterable[int],
    mode: str = "ll",
    canonical: bool = False,
    flavor: str | None = None,
) -> BatchResult:
    """Stream native configs through short-lived, pipe-backed emitters."""
    emissions = []
    env = emitter_env(flavor)
    for index in indices:
        args = [str(binpath), str(index)]
        if mode != "ll":
            args.append(mode)
        try:
            process = subprocess.run(
                args, capture_output=True, timeout=TIMEOUT, env=env
            )
            emission = _emission(
                process.returncode,
                process.stdout,
                process.stderr.decode("utf-8", "replace"),
                canonical=canonical,
            )
        except subprocess.TimeoutExpired:
            emission = Emission(124, False, None, f"TIMEOUT in native config {index}")
        emissions.append(emission)
        if (
            is_end_emission(emission)
            or emission.returncode < 0
            or emission.returncode == 124
        ):
            break
    return BatchResult(emissions)


# Reference-side Python root: defaults to this branch's tree, but --pyroot can
# point it at another tree (e.g. the merge-target rocke-prototype) to measure
# C++(this branch) vs Python(target) drift. SHIM_DIR (optional) is
# prepended so modules the target lacks (ir_serialize/verify) import as stubs.
PY_REF_ROOT = PYROOT
SHIM_DIR = None


def python_emitter_env(src_dir: Path, flavor: str | None = None) -> dict[str, str]:
    """The environment a Python emitter in ``src_dir`` runs in: ``emitter_env``
    for ``flavor``, plus the reference rocke package, the library and the
    parity directories on ``PYTHONPATH``, and no debug-location capture."""
    env = emitter_env(flavor)
    # The C emitters build their IR natively and so have no Python authoring
    # stack to record; letting location capture through here would give the
    # reference side debug metadata the other side cannot have, and report drift
    # for two kernels that lowered identically. The engines' debug emission is
    # compared where the comparison is meaningful -- one kernel, both lowerers --
    # by tests/core/test_debug_info.py under ROCKE_BACKEND=both.
    env.pop("ROCKE_DEBUG_LOC", None)  # ir.LOC_CAPTURE_ENV
    # A library emitter locates the platform parity driver through
    # ROCKE_PLATFORM_PARITY_DIR when it is set. This runner has no conftest to
    # set it, so it points the locators at ROCKE's tests/ the way the conftests
    # do; that names PARITY, the driver's home in a checkout and in an installed
    # test tree alike.
    point_locators_at_staged_payload(ROCKE / "tests", env)
    roots = [str(PY_REF_ROOT), str(LIB_ROOT), str(src_dir), str(PARITY)]
    if SHIM_DIR:
        roots.insert(0, str(SHIM_DIR))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(roots)) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    return env


def _run_python_batch(
    name: str,
    indices: Iterable[int],
    mode: str = "ll",
    src_dir: Path | None = None,
    canonical: bool = False,
    digest_in_worker: bool = False,
    flavor: str | None = None,
) -> BatchResult:
    """Emit one family's configurations with a deadline for each invocation.

    With `canonical`, the canonical hash is computed here from the worker's
    output files, or, with `digest_in_worker`, by the worker itself (in
    parallel across families; nothing is written to disk). `flavor` is the
    LLVM flavor the emitter writes IR for (``emitter_env``)."""
    return _run_python_batch_at_flavors(
        name, indices, mode, src_dir, canonical, digest_in_worker, [flavor]
    )[flavor]


def _run_python_batch_at_flavors(
    name: str,
    indices: Iterable[int],
    mode: str,
    src_dir: Path | None,
    canonical: bool,
    digest_in_worker: bool,
    flavors: Sequence[str | None],
) -> dict[str | None, BatchResult]:
    """``_run_python_batch`` at each of ``flavors``, from one emitter process:
    {flavor: its BatchResult}. With several flavors (mode ll only), the worker
    builds each config's kernel once and reports it at every flavor, in order
    (python_batch_worker.py --flavor); a producer or protocol failure fails
    every flavor alike."""
    if src_dir is None:
        src_dir = PARITY
    indices = list(indices)
    flavors = list(flavors)
    emissions: dict[str | None, list[Emission]] = {flavor: [] for flavor in flavors}

    def results_at_every_flavor(error: str | None, last: Emission | None = None):
        return {
            flavor: BatchResult([*done, *([last] if last else [])], error)
            for flavor, done in emissions.items()
        }

    with tempfile.TemporaryDirectory(prefix="rocke-python-batch-") as directory:
        output_dir = Path(directory)
        args = [sys.executable, str(PYTHON_BATCH_WORKER)]
        if len(flavors) > 1:
            args += [option for flavor in flavors for option in ("--flavor", flavor)]
        if canonical and digest_in_worker:
            args += ["--canonical"]
        elif canonical:
            args += ["--output-dir", str(output_dir)]
        args += [
            str(src_dir / f"{name}_emit.py"),
            mode,
            *(str(index) for index in indices),
        ]
        # stderr is file-backed so a noisy worker cannot block while the parent
        # waits for its next stdout protocol record.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
            process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=errors,
                text=True,
                env=python_emitter_env(src_dir, flavors[0]),
            )
            assert process.stdout is not None
            records: queue.Queue[str | None] = queue.Queue()

            def read_records() -> None:
                for line in process.stdout:
                    records.put(line)
                records.put(None)

            reader = threading.Thread(target=read_records, daemon=True)
            reader.start()
            try:
                for expected_index in indices:
                    config_emissions = []
                    for flavor in flavors:
                        try:
                            line = records.get(timeout=TIMEOUT)
                        except queue.Empty:
                            process.kill()
                            process.wait()
                            errors.seek(0)
                            timeout = Emission(
                                124,
                                False,
                                None,
                                _timeout_error(
                                    errors.read(),
                                    f"TIMEOUT in Python config {expected_index}",
                                ),
                            )
                            return results_at_every_flavor(None, timeout)
                        if line is None:
                            break
                        try:
                            record = json.loads(line)
                            if record["idx"] != expected_index:
                                raise ValueError(
                                    "batch worker returned different config index"
                                )
                            if len(flavors) > 1 and record["flavor"] != flavor:
                                raise ValueError(
                                    "batch worker returned different LLVM flavor"
                                )
                            if canonical and not digest_in_worker:
                                output = (
                                    output_dir / f"{record['idx']}.out"
                                ).read_bytes()
                                emission = _emission(
                                    record["returncode"],
                                    output,
                                    record["stderr"],
                                    canonical=True,
                                )
                                if emission.output_sha != record["sha256"]:
                                    raise ValueError(
                                        "batch worker output hash changed in transit"
                                    )
                            else:
                                emission = emission_from_record(
                                    record, canonical=canonical
                                )
                        except (
                            KeyError,
                            OSError,
                            TypeError,
                            ValueError,
                            json.JSONDecodeError,
                        ) as exc:
                            process.kill()
                            process.wait()
                            return results_at_every_flavor(
                                f"invalid batch worker response: {exc}"
                            )
                        emissions[flavor].append(emission)
                        config_emissions.append(emission)
                    if len(config_emissions) < len(flavors) or all(
                        is_end_emission(emission) for emission in config_emissions
                    ):
                        break

                try:
                    returncode = process.wait(timeout=TIMEOUT)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    errors.seek(0)
                    return results_at_every_flavor(
                        _timeout_error(errors.read(), "TIMEOUT exiting Python batch")
                    )
                if returncode != 0:
                    errors.seek(0)
                    error = errors.read() or f"batch worker exited {returncode}"
                    return results_at_every_flavor(
                        f"batch worker exited {returncode}: {error}"
                    )
                return results_at_every_flavor(None)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdout.close()
                reader.join(timeout=1)


# How an emitter that does not implement a mode rejects it: the same way it
# rejects any bad argv -- exit status 2, no output, and its own one-line
# message as the last line on stderr. Only that line is read. A failing config
# exits 1 with a traceback whose source lines and file paths can contain any
# text (a traceback can print an emitter's `usage="usage: ..."` argument), so
# searching the whole stderr would let one rejected config drop its family.
_MODE_REJECTION_PREFIXES = ("unknown mode", "usage:")


def last_error_line(emission: Emission) -> str:
    """The last non-blank line `emission` wrote to stderr, stripped, or "".

    For a failing config that is the exception line of its traceback; for an
    emitter rejecting its argv, its one-line message."""
    lines = [line.strip() for line in emission.error.splitlines() if line.strip()]
    return lines[-1] if lines else ""


# The native emitters report a builder refusal on stderr behind this prefix; a
# Python emitter's refusal is its exception line, ``<Type>Error: <message>``.
NATIVE_REFUSAL_PREFIX = "builder error: "

# The families whose BOTH_REJECTED configs must also carry the same refusal
# message in both engines. A family joins once its native emitter reports every
# refusal as ``builder error: <message>`` (the others print a bare "build
# failed:" or a status code today, so their refusals cannot be compared yet).
REFUSAL_COMPARED_FAMILIES = frozenset(
    {
        "buffer_atomic_fadd",
        "buffer_load_vN",
        "buffer_store_vN",
        "coalesced_loader_async",
        "gfx942_kda_chunkwise",
        "gfx950_gdn_decode",
        "gfx950_kda_chunkwise",
        "img2col",
        "tensor_view_buffer",
    }
)


def native_refusal_message(emission: Emission) -> str | None:
    """The message of a native builder refusal, or None when the native
    emitter failed some other way."""
    line = last_error_line(emission)
    if not line.startswith(NATIVE_REFUSAL_PREFIX):
        return None
    return line.removeprefix(NATIVE_REFUSAL_PREFIX)


def python_refusal_message(emission: Emission) -> str | None:
    """The message of a Python refusal (its exception line), or None when the
    Python emitter failed some other way."""
    exception_type, _, message = last_error_line(emission).partition(": ")
    if not message or not exception_type.endswith("Error"):
        return None
    return message


def mode_unsupported(emission: Emission) -> bool:
    """True when `emission` is the emitter refusing the mode itself."""
    if emission.returncode != 2 or emission.has_output:
        return False
    return last_error_line(emission).lower().startswith(_MODE_REJECTION_PREFIXES)


def emission_from_record(record: dict, *, canonical: bool = False) -> Emission:
    """The emission one ``python_batch_worker.py`` record reports; with
    ``canonical``, also the canonical hash the worker computed (``--canonical``),
    which the record must carry."""
    return Emission(
        record["returncode"],
        record["has_output"],
        record["sha256"],
        record["stderr"],
        record["canonical_sha"] if canonical else None,
        record["canonical_error"] if canonical else None,
    )


def is_end_emission(emission: Emission) -> bool:
    """True when `emission` is the emitter reporting that its config list has
    ended (the index is past the last config), not a config failing."""
    return (
        emission.returncode != 0
        and not emission.has_output
        and "unknown config" in emission.error.lower()
    )


def classify_emissions(
    c_emission: Emission, p_emission: Emission, compare_refusals: bool = False
) -> tuple[str, tuple[str | None, str | None] | None]:
    """Classify two reduced results without retaining their raw IR. With
    ``compare_refusals``, a config both engines reject is REFUSAL_MISMATCH
    unless both report the same refusal message."""
    # A timed-out emitter is a harness failure, never a clean spec rejection.
    # Fail the family immediately rather than paying the timeout again for every
    # remaining config and making the gate look hung.
    if c_emission.returncode == 124 or p_emission.returncode == 124:
        return "TIMEOUT", None
    if is_end_emission(c_emission) and is_end_emission(p_emission):
        return "END", None
    if c_emission.returncode < 0 or p_emission.returncode < 0:
        return "CRASH", None
    if c_emission.has_output and p_emission.has_output:
        shas = (c_emission.output_sha, p_emission.output_sha)
        verdict = (
            "IDENTICAL"
            if c_emission.output_sha == p_emission.output_sha
            else "MISMATCH"
        )
        return verdict, shas
    if not c_emission.has_output and not p_emission.has_output:
        if c_emission.returncode == 0 and p_emission.returncode == 0:
            return "IDENTICAL", None
        if c_emission.returncode > 0 and p_emission.returncode > 0:
            if compare_refusals and not _same_refusal(c_emission, p_emission):
                return "REFUSAL_MISMATCH", None
            return "BOTH_REJECTED", None
        return "ASYMMETRIC", None
    return "ASYMMETRIC", (c_emission.output_sha, p_emission.output_sha)


def _same_refusal(c_emission: Emission, p_emission: Emission) -> bool:
    native = native_refusal_message(c_emission)
    return native is not None and native == python_refusal_message(p_emission)


def expected_rejections(py_emitter: Path) -> dict[int, str]:
    """``_EXPECTED_REJECTIONS`` ({config index: regex}) from a Python emitter.

    Read with ``ast`` rather than imported: importing an emitter pulls in the
    whole engine. A missing table means no config has a pinned reason."""
    tree = ast.parse(py_emitter.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_EXPECTED_REJECTIONS"
            for t in node.targets
        ):
            return {int(k): str(v) for k, v in ast.literal_eval(node.value).items()}
    return {}


def check_expected_rejection(
    verdict: str, c_emission: Emission, p_emission: Emission, pattern: str
) -> str:
    """Hold a config with a pinned rejection to that reason.

    BOTH_REJECTED only says both engines exited non-zero; it stays green for any
    reason, including a typo. A listed config must be rejected by both engines
    with stderr matching ``pattern``; otherwise it is REJECTION_MISMATCH.
    Verdicts that are already drift are kept as they are."""
    if verdict == "BOTH_REJECTED":
        rx = re.compile(pattern)
        if rx.search(c_emission.error) and rx.search(p_emission.error):
            return verdict
        return "REJECTION_MISMATCH"
    if verdict == "IDENTICAL":
        return "REJECTION_MISMATCH"
    return verdict


# Per-config verdicts that force the family to DRIFT: the engines disagreed, or
# one of them misbehaved outright (CRASH is either side dying, CANON_ERROR is the
# canonicalizer refusing the text). STRUCT_DRIFT/CANON_ERROR/CANON_EQUAL come
# from the canonical re-triage in the hashed family comparison.
DRIFT_VERDICTS = (
    "MISMATCH",
    "REJECTION_MISMATCH",
    "ASYMMETRIC",
    "REFUSAL_MISMATCH",
    "STRUCT_DRIFT",
    "CANON_ERROR",
    "CRASH",
    "TIMEOUT",
)
TERMINAL_VERDICTS = ("CRASH", "TIMEOUT")
# Verdicts whose config record keeps both engines' stderr as evidence.
_ERROR_RECORDING_VERDICTS = (*TERMINAL_VERDICTS, "REFUSAL_MISMATCH")


class FamilyStatus(NamedTuple):
    """A family's rolled-up status plus the counts that justify it."""

    status: str
    nbad: int
    ncanon: int


def family_status(configs, range_drift):
    """Roll a family's per-config verdicts up into one status.

    Most-specific first. RANGE_DRIFT outranks the two benign statuses because a
    family whose engines disagree about how many configs exist has not been
    fully compared, however clean the configs it did compare were. The last two
    are the vacuous passes: ALL_REJECTED sampled configs but byte-compared none
    of them, and NO_CONFIGS sampled nothing at all. Neither may read as GREEN.
    """
    nbad = sum(1 for c in configs if c["verdict"] in DRIFT_VERDICTS)
    ncanon = sum(1 for c in configs if c["verdict"] == "CANON_EQUAL")
    nrejected = sum(1 for c in configs if c["verdict"] == "BOTH_REJECTED")
    if nbad:
        status = "DRIFT"
    elif range_drift is not None:
        status = "RANGE_DRIFT"
    elif ncanon:
        status = "CANON_ONLY"  # benign: differs only in SSA-id numbering
    elif not configs:
        status = "NO_CONFIGS"
    elif nrejected == len(configs):
        status = "ALL_REJECTED"
    else:
        status = "GREEN"
    return FamilyStatus(status, nbad, ncanon)


def _config_record(
    idx, verdict, shas, ref_sha, c_emission: Emission, p_emission: Emission
):
    record = {
        "idx": idx,
        "verdict": verdict,
        "shas": shas,
        "ref_sha": ref_sha,
        "c_rc": c_emission.returncode,
        "p_rc": p_emission.returncode,
    }
    if verdict in _ERROR_RECORDING_VERDICTS and c_emission.error:
        record["c_error"] = c_emission.error
    if verdict in _ERROR_RECORDING_VERDICTS and p_emission.error:
        record["p_error"] = p_emission.error
    return record


def _batch_complete(emissions: list[Emission], mode: str, limit: int = MAX_CFG) -> bool:
    """Require a hard cap or an explicit terminal record from each producer."""
    if not emissions:
        return False
    tail = emissions[-1]
    if len(emissions) == limit:
        return True
    return (
        is_end_emission(tail)
        or tail.returncode < 0
        or tail.returncode == 124
        or (mode != "ll" and mode_unsupported(tail))
    )


def _run_family_hashed(name, binpath, mode, canonical, src_dir, flavor=None):
    """Run both emitters once when comparison needs hashes, not raw text."""
    limit = config_limit(name)
    rejections = expected_rejections(src_dir / f"{name}_emit.py")
    emitter_workers = min(2, available_cpus())
    with ThreadPoolExecutor(max_workers=emitter_workers) as emitters:
        c_future = emitters.submit(
            _run_native_configs, binpath, range(limit), mode, canonical, flavor=flavor
        )
        p_future = emitters.submit(
            _run_python_batch,
            name,
            range(limit),
            mode,
            src_dir=src_dir,
            canonical=canonical,
            flavor=flavor,
        )
        c_batch = c_future.result()
        p_batch = p_future.result()

    batch_errors = []
    if c_batch.error:
        batch_errors.append(f"native batch failed: {c_batch.error}")
    if p_batch.error:
        batch_errors.append(f"Python batch failed: {p_batch.error}")
    if batch_errors:
        return [], None, False, "; ".join(batch_errors)

    c_emissions = c_batch.emissions
    p_emissions = p_batch.emissions
    incomplete = []
    if not _batch_complete(c_emissions, mode, limit):
        detail = (
            f": {c_emissions[-1].error}"
            if c_emissions and c_emissions[-1].error
            else ""
        )
        incomplete.append(f"native returned {len(c_emissions)} records{detail}")
    if not _batch_complete(p_emissions, mode, limit):
        detail = (
            f": {p_emissions[-1].error}"
            if p_emissions and p_emissions[-1].error
            else ""
        )
        incomplete.append(f"Python returned {len(p_emissions)} records{detail}")
    if incomplete:
        return [], None, False, "; ".join(incomplete)

    configs = []
    range_drift = None
    for idx, (c_emission, p_emission) in enumerate(zip(c_emissions, p_emissions)):
        if mode != "ll" and (
            mode_unsupported(c_emission) or mode_unsupported(p_emission)
        ):
            return configs, range_drift, True, None
        c_end = is_end_emission(c_emission)
        p_end = is_end_emission(p_emission)
        if c_end and p_end:
            break
        if c_end or p_end:
            range_drift = {"idx": idx, "c_end": c_end, "p_end": p_end}
            break
        verdict, shas = classify_emissions(
            c_emission, p_emission, name in REFUSAL_COMPARED_FAMILIES
        )
        if idx in rejections:
            verdict = check_expected_rejection(
                verdict, c_emission, p_emission, rejections[idx]
            )
        if canonical and _canonical_form_missing(c_emission, p_emission):
            # Equal bytes do not excuse it: there is no canonical hash to
            # compare, record or check.
            verdict = "CANON_ERROR"
        # A pinned rejection that both engines built stays a failure: canonical
        # re-triage must not turn it into the passing CANON_EQUAL.
        elif canonical and verdict == "MISMATCH" and idx not in rejections:
            if c_emission.canonical_sha == p_emission.canonical_sha:
                verdict = "CANON_EQUAL"
            else:
                verdict = "STRUCT_DRIFT"
        # Without a canonical form there is no canonical hash to record or
        # check; the config then reads as missing, never as its raw bytes.
        ref_sha = p_emission.canonical_sha if canonical else p_emission.output_sha
        configs.append(
            _config_record(
                idx,
                verdict,
                shas,
                ref_sha if p_emission.has_output else None,
                c_emission,
                p_emission,
            )
        )
        if verdict in TERMINAL_VERDICTS:
            break
    return configs, range_drift, False, None


def _canonical_form_missing(*emissions: Emission) -> bool:
    """True when any of ``emissions`` has output and no canonical form."""
    return any(e.has_output and e.canonical_error for e in emissions)


def run_family(name, archive, mode, canonical=False, src_dir=None, flavor=None):
    if src_dir is None:
        src_dir = PARITY
    binpath, cerr = compile_c(name, archive, src_dir=src_dir)
    if binpath is None:
        return {
            "family": name,
            "status": "COMPILE_FAIL",
            "error": cerr.strip().splitlines()[-3:],
            "configs": [],
        }
    configs, range_drift, unsupported, batch_error = _run_family_hashed(
        name, binpath, mode, canonical, src_dir, flavor
    )
    if batch_error:
        return {
            "family": name,
            "status": "BATCH_INCOMPLETE",
            "error": batch_error,
            "configs": configs,
        }
    if unsupported:
        return {
            "family": name,
            "status": "MODE_UNSUPPORTED",
            "mode": mode,
            "configs": configs,
        }
    status, nbad, ncanon = family_status(configs, range_drift)
    return {
        "family": name,
        "status": status,
        "n": len(configs),
        "bad": nbad,
        "canon": ncanon,
        "range_drift": range_drift,
        "configs": configs,
    }


# ---- gate verdict ---------------------------------------------------------
# Every status run_family can return is named in exactly one of these two maps,
# plus NO_FAMILIES, which gate_verdict raises for the run as a whole.
# A status in NEITHER map fails the gate (see gate_verdict), so a status added
# later fails loudly until someone classifies it. The gate must never widen by
# omission: a one-status "fail if DRIFT" rule passes every other way the run can
# go wrong, including the ways that have not been invented yet.
#
# Only the keys are consulted. Both maps' values are prose for the reader; the
# failing ones are also printed as the gate's reason.
GATE_PASS = {
    "GREEN": "every sampled config agreed -- identical bytes, or both engines "
    "rejected the spec",
    "CANON_ONLY": "differs only in incidental SSA-id numbering",
    # ll mode never yields this; only the ir/verify modes can, for a family
    # whose emitter refuses the mode because its output has no such form. It
    # passes, compared nothing, and is listed by uncompared_families().
    "MODE_UNSUPPORTED": "the emitter refuses this mode, so nothing was compared",
}
# The gate-passing statuses that compared no bytes.
GATE_PASS_UNCOMPARED = ("MODE_UNSUPPORTED",)
GATE_FAIL = {
    "DRIFT": "configs diverge between the engines",
    "RANGE_DRIFT": "the engines disagree about how many configs exist",
    "NO_CONFIGS": "the family enumerated zero configs",
    "ALL_REJECTED": "every sampled config was rejected, so no bytes were compared",
    "COMPILE_FAIL": "the C++ emitter did not build, so nothing was compared",
    "BATCH_INCOMPLETE": "an emitter batch ended without a terminal record",
    "NO_FAMILIES": "the run discovered no families to compare",
}


class GateFailure(NamedTuple):
    """One family the gate refuses to pass, and why."""

    family: str
    status: str
    reason: str


def _gate_detail(r):
    """Evidence for a failing family, from whichever fields its record carries.

    A dashboard read back from ``--json`` is complete, but a caller may hand in
    a partial record. Missing evidence yields no clause: a gate that guesses
    which engine truncated prints a confident falsehood.
    """
    status = r.get("status")
    if status == "DRIFT" and r.get("n") is not None and r.get("bad") is not None:
        return f" ({r['bad']} of {r['n']} configs)"
    if status == "RANGE_DRIFT":
        rd = r.get("range_drift") or {}
        if "c_end" in rd:
            return f" (config {rd.get('idx')}: {'C++' if rd['c_end'] else 'Python'} ended first)"
    return ""


def gate_verdict(results):
    """The pass/fail rule over a dashboard.

    Returns ``(exit_code, failures)``, a list of :class:`GateFailure`. Pure over
    ``results`` -- no archive, no subprocess, no filesystem -- so the rule itself
    is testable on synthetic dashboards without a build.

    An empty dashboard fails. A run that compared no families is the whole-run
    form of NO_CONFIGS, and the gate's GREEN line would be claiming byte
    identity over nothing.
    """
    if not results:
        return 1, [GateFailure("<none>", "NO_FAMILIES", GATE_FAIL["NO_FAMILIES"])]
    failures = []
    for r in results:
        family = r.get("family", "<unnamed>")
        status = r.get("status")
        if status in GATE_FAIL:
            failures.append(
                GateFailure(family, status, GATE_FAIL[status] + _gate_detail(r))
            )
        elif status not in GATE_PASS:
            failures.append(
                GateFailure(
                    family,
                    str(status),
                    "unrecognized status -- classify it in GATE_PASS or GATE_FAIL",
                )
            )
    return (1 if failures else 0), failures


class UncomparedFamily(NamedTuple):
    """One family the gate passes although it compared nothing, and why."""

    family: str
    status: str
    reason: str


def uncompared_families(results) -> list[UncomparedFamily]:
    """The families that passed without comparing anything.

    The gate lets them pass, so the summary prints them in their own block,
    where a reader cannot mistake them for compared families.
    """
    return [
        UncomparedFamily(
            r.get("family", "<unnamed>"), r["status"], GATE_PASS[r["status"]]
        )
        for r in results
        if r.get("status") in GATE_PASS_UNCOMPARED
    ]


def _print_family_result(result: dict) -> None:
    """Print one completed family without affecting dashboard ordering."""
    tag = result["status"]
    extra = ""
    if result.get("n") is not None:
        extra = (
            f"  configs={result['n']} bad={result['bad']} "
            f"canon={result.get('canon', 0)}"
        )
    print(f"  {tag:16s} {result['family']}{extra}", flush=True)
    if tag == "DRIFT":
        for config in result["configs"]:
            if config["verdict"] in DRIFT_VERDICTS:
                print(
                    f"        cfg[{config['idx']}] {config['verdict']} "
                    f"c_rc={config['c_rc']} p_rc={config['p_rc']}",
                    flush=True,
                )
                for side in ("c_error", "p_error"):
                    if config.get(side):
                        print(f"          {side}: {config[side]}", flush=True)


# Child processes one pooled task keeps busy: a parity comparison runs the
# native and the Python emitter side by side, a golden run only the Python one.
PARITY_CHILDREN_PER_TASK = 2
GOLDEN_CHILDREN_PER_TASK = 1


# At most this many tasks run at once, whatever the host: each keeps an emitter
# process of a few hundred MB, so a many-core workstation does not run hundreds.
# It is the CPU count of a CI runner's job, so a CI golden check fills its CPUs.
MAX_FAMILY_WORKERS = 16


def _default_family_workers(task_count: int, children_per_task: int) -> int:
    """Size the outer pool from the child processes each task keeps busy."""
    return min(
        task_count,
        max(1, available_cpus() // children_per_task),
        MAX_FAMILY_WORKERS,
    )


def python_reference_shas(
    name,
    mode,
    canonical,
    src_dir,
    flavors: Sequence[str | None] = (None,),
    configs: Sequence[int] | None = None,
):
    """One family's Python reference hashes at each of ``flavors``, without the
    C++ engine: what a golden records, {flavor: {config index: sha}}. One
    emitter process runs ``configs`` in order (default: every config up to
    ``config_limit``), building each once for every flavor, and stops at the end
    of the emitter's list. Returns (hashes, error); a family whose emitter does
    not accept the mode yields ({}, None). With ``canonical``, an output without
    a canonical form is an error: no hash stands in for it."""
    if configs is None:
        configs = range(config_limit(name))
    batches = _run_python_batch_at_flavors(
        name, configs, mode, src_dir, canonical, True, flavors
    )
    hashes = {}
    for flavor, batch in batches.items():
        hashes[flavor], error = _reference_shas_of_batch(
            batch, configs, mode, canonical
        )
        if error is not None:
            return hashes, error
    return hashes, None


def _reference_shas_of_batch(batch: BatchResult, configs, mode, canonical):
    """The {config index: sha} one flavor's ``batch`` holds, and the error that
    cut it short (None when it ran to the end of ``configs`` or of the list);
    ({}, None) when the emitter does not accept ``mode``."""
    if batch.error:
        return {}, f"Python batch failed: {batch.error}"
    emissions = batch.emissions
    if not _batch_complete(emissions, mode, len(configs)):
        detail = f": {emissions[-1].error}" if emissions and emissions[-1].error else ""
        return {}, f"Python returned {len(emissions)} records{detail}"
    shas = {}
    for idx, emission in zip(configs, emissions):
        if mode != "ll" and mode_unsupported(emission):
            return {}, None
        if is_end_emission(emission):
            break
        if emission.returncode < 0 or emission.returncode == 124:
            return shas, f"config {idx}: {emission.error or 'crashed'}"
        if not emission.has_output:
            continue
        if canonical and emission.canonical_error:
            return shas, f"config {idx}: no canonical form: {emission.canonical_error}"
        shas[str(idx)] = emission.canonical_sha if canonical else emission.output_sha
    return shas, None


def python_reference_families(
    families,
    flavors,
    mode,
    canonical,
    family_workers,
    config_ends: Mapping[str, int] | None = None,
    selection: ConfigSelection = EVERY_CONFIG,
):
    """`python_reference_shas` for every emitter process of
    ``golden_emitter_tasks`` (the configs ``selection`` runs), in one pool of
    ``family_workers``: no family's configs wait for one process.
    ``config_ends`` holds each family's blessed config end (default:
    ``blessed_config_ends`` of the golden files that anchor them). Returns
    {flavor: ({family: {idx: sha}}, [(family, error)])} for each of
    ``flavors``; a family emitted at one flavor fills every one."""
    results = {flavor: ({}, []) for flavor in flavors}
    if not families:
        return results
    if config_ends is None:
        config_ends = blessed_config_ends(anchored_golden_files(families))
    emitted: dict[str, tuple[dict[str, dict[str, str]], list[str]]] = {}
    with ThreadPoolExecutor(max_workers=family_workers) as pool:
        futures = {
            pool.submit(
                python_reference_shas,
                name,
                mode,
                canonical,
                src_dir,
                emitted_flavors,
                configs=configs,
            ): name
            for name, src_dir, emitted_flavors, configs in golden_emitter_tasks(
                families, flavors, config_ends, selection
            )
        }
        for future in as_completed(futures):
            chunk_hashes, error = future.result()
            family_hashes, family_errors = emitted.setdefault(futures[future], ({}, []))
            for flavor, chunk_shas in chunk_hashes.items():
                family_hashes.setdefault(flavor, {}).update(chunk_shas)
            if error:
                family_errors.append(error)
    for name, (family_hashes, family_errors) in emitted.items():
        emitted_flavors = emission_flavors(name, flavors)
        for flavor in flavors:
            # A family that builds no kernel is emitted once, for every flavor.
            source = flavor if flavor in emitted_flavors else emitted_flavors[0]
            shas, errors = results[flavor]
            errors.extend((name, error) for error in family_errors)
            if family_hashes.get(source):
                shas[name] = dict(
                    sorted(family_hashes[source].items(), key=lambda item: int(item[0]))
                )
    for _shas, errors in results.values():
        errors.sort()
    return results


def _run_families(
    families: list[tuple[str, Path]],
    archive: Path,
    mode: str,
    canonical: bool = False,
    family_workers: int | None = None,
    flavor: str | None = None,
) -> list[dict]:
    """Run independent families concurrently and return discovery order.

    Results complete and print in runtime order so a slow family cannot hide
    progress from faster siblings. The returned dashboard remains in stable
    discovery order for reproducible JSON and golden checks.
    """
    if not families:
        return []
    if family_workers is None:
        # Cap concurrency to avoid excessive captured-IR memory.
        family_workers = _default_family_workers(
            len(families), PARITY_CHILDREN_PER_TASK
        )
    ordered: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=family_workers) as pool:
        futures = {
            pool.submit(
                run_family,
                name,
                archive,
                mode,
                canonical=canonical,
                src_dir=src_dir,
                flavor=flavor,
            ): index
            for index, (name, src_dir) in enumerate(families)
        }
        for future in as_completed(futures):
            result = future.result()
            ordered[futures[future]] = result
            _print_family_result(result)
    return [ordered[index] for index in range(len(families))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="ll", choices=["ll", "ir", "verify"])
    ap.add_argument(
        "--canonical",
        action="store_true",
        help="for mode=ir, re-triage byte MISMATCH into CANON_EQUAL "
        "(incidental SSA-id drift) vs STRUCT_DRIFT (real divergence)",
    )
    ap.add_argument(
        "--archive",
        default=str(Path(tempfile.gettempdir()) / "rocke_verify" / "librocke_core.a"),
    )
    ap.add_argument(
        "--library-archive",
        default="",
        help="the library-owned C++ mirrors (librocke_library.a from library/cpp); "
        f"default: {LIBRARY_ARCHIVE_NAME} beside --archive, when it exists",
    )
    ap.add_argument(
        "--only", default="", help="comma-separated family substrings to include"
    )
    ap.add_argument(
        "--exclude",
        default="",
        help="comma-separated family names to leave out (applied after --only)",
    )
    ap.add_argument(
        "--pyroot",
        default="",
        help="override the reference-side Python root (e.g. the merge-target "
        "tree) to measure C++(this branch) vs Python(other tree) drift",
    )
    ap.add_argument(
        "--shim",
        default="",
        help="dir prepended to PYTHONPATH for the reference side (stub modules "
        "the target tree lacks, e.g. ir_serialize/verify); ll-mode only",
    )
    ap.add_argument("--json", default=str(TMP / "dashboard.json"))
    ap.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="emitter tasks to run concurrently: families for a parity run, "
        "emitter processes (one config_chunks range of a family at one flavor) "
        f"for --python-only (default: at most {MAX_FAMILY_WORKERS}, and no more "
        "than the available CPUs hold at one or two emitter processes per task)",
    )
    ap.add_argument(
        "--record-golden",
        action="store_true",
        help="bless the current reference shas into the committed "
        f"golden file ({GOLDEN_FILE}). Run ONLY from a verified-"
        "good state (gates GREEN). Re-blessing is intentional and "
        "should accompany a reviewed, expected output change.",
    )
    ap.add_argument(
        "--check-golden",
        action="store_true",
        help="re-run and fail on any config whose reference sha "
        "differs from (or is missing in) the golden file. This is the "
        "anchor check only -- its exit code answers 'does output match the "
        "blessed shas', not the parity question the default run gates on.",
    )
    ap.add_argument(
        "--flavor",
        default="",
        help="LLVM flavor to emit for and to record / check under "
        f"({', '.join(_llvm_flavors())}); default ROCKE_LLVM_FLAVOR, else the host's "
        "flavor. "
        "--python-only --mode ll takes a comma-separated list, or 'all' for "
        "every flavor rocke qualifies, and emits for all of them in one pool",
    )
    ap.add_argument(
        "--golden-file",
        default=str(GOLDEN_FILE),
        help="golden file to record into / check against (default: the committed one)",
    )
    ap.add_argument(
        "--python-only",
        action="store_true",
        help="with --record-golden / --check-golden: run only the Python "
        "reference emitters (no C++ engine, no archive). The golden records "
        "Python reference hashes, and the flavor is a lowering argument, so "
        "any host can record or check every flavor this way.",
    )
    ap.add_argument(
        "--blessed-duplicates",
        type=BlessedDuplicates,
        choices=list(BlessedDuplicates),
        default=BlessedDuplicates.CHECK,
        help="with --python-only --check-golden --mode ll: what to do with a "
        "blessed config whose LLVM IR, at every flavor checked, is the IR of a "
        "lower config of its family: check it like any other (check, the "
        "default), leave it out (skip), or check those configs alone (only)",
    )
    add_shard_argument(
        ap,
        help="with --python-only --check-golden: check only the families of this "
        "CI shard, from ROCKE_TEST_SHARD or else GTEST_SHARD_INDEX and "
        "GTEST_TOTAL_SHARDS (rocke.tests.ci_shard); without either, every family",
        list_help="write the cases the CI shards split, keyed by family, to this path "
        "instead of checking them",
    )
    args = ap.parse_args()
    if args.record_golden and args.check_golden:
        ap.error("--record-golden and --check-golden are exclusive")
    if args.python_only and not (args.record_golden or args.check_golden):
        ap.error("--python-only only runs the golden record / check")
    if args.shard_from_gtest_env and not (args.python_only and args.check_golden):
        ap.error(f"{ACTIVATION_FLAG} needs --python-only --check-golden")
    shard = shard_from_arguments(ap, args)
    listing = list_keys_path(args)

    global PY_REF_ROOT, SHIM_DIR
    if args.pyroot:
        PY_REF_ROOT = Path(args.pyroot)
        print(f"[diff] reference Python root overridden -> {PY_REF_ROOT}")
    if args.shim:
        SHIM_DIR = Path(args.shim)

    golden = args.record_golden or args.check_golden
    kind = golden_kind(args.mode, args.canonical) if golden else None
    if args.flavor == "all":
        flavors = list(_llvm_flavors())
    else:
        flavors = [f for f in args.flavor.split(",") if f.strip()] or [""]
    if len(flavors) > 1 and not (args.python_only and kind == LL):
        ap.error("several --flavor values need --python-only --mode ll")
    if args.blessed_duplicates is not BlessedDuplicates.CHECK and not (
        args.python_only and args.check_golden and kind == LL
    ):
        ap.error(
            f"--blessed-duplicates failed - --blessed-duplicates="
            f"{args.blessed_duplicates.value}, expected --python-only "
            "--check-golden --mode ll"
        )

    fams = find_families(python_only=args.python_only)
    if args.only:
        subs = [s for s in args.only.split(",") if s]
        fams = [(n, d) for n, d in fams if any(s in n for s in subs)]
    if args.exclude:
        excluded = {s for s in args.exclude.split(",") if s}
        kept = [(n, d) for n, d in fams if n not in excluded]
        if fams and not kept:
            # The caller compares these families in another lane.
            if listing is not None:
                ShardKeyListing({}).write(listing)
                return 0
            print(
                f"[diff] every selected family is excluded ({args.exclude}); nothing to do"
            )
            return 0
        fams = kept
    # A filtered run records or checks only the families it ran.
    scope = [name for name, _ in fams] if (args.only or args.exclude) else None

    if args.python_only:
        selected = list(dict.fromkeys(selected_llvm_flavor(f) for f in flavors))
        selection = EVERY_CONFIG
        if args.blessed_duplicates is not BlessedDuplicates.CHECK:
            selection = ConfigSelection(
                args.blessed_duplicates,
                blessed_duplicate_configs(_golden_files(args, fams), selected),
            )
        if not fams:
            # Checking nothing would print GOLDEN OK; recording nothing would
            # empty the section. A typo in --only must not do either.
            print(f"\nNO_FAMILIES: {GATE_FAIL['NO_FAMILIES']}")
            return 1
        if selection.policy is BlessedDuplicates.ONLY:
            fams = [(name, d) for name, d in fams if name in selection.duplicates]
            if not fams:
                # Not an error: no blessed config in scope repeats a lower
                # one, and the entry that skips duplicates checks them all.
                if listing is not None:
                    ShardKeyListing({}).write(listing)
                    return 0
                print("\nno blessed duplicates in scope; nothing to check")
                return 0
        if listing is not None:
            _shard_key_listing(args, kind, flavors, fams, selection).write(listing)
            return 0
        run_fams = fams
        if args.shard_from_gtest_env:
            print(header_line(shard))
        if shard is not None:
            # Split by family, counted by case, as the key listing names them.
            cases = _shard_key_listing(args, kind, flavors, fams, selection)
            print(shard.split_line(cases.key_of_case.values()))
            run_fams = [(name, d) for name, d in fams if shard.owns(name)]
        status = 0
        config_ends = blessed_config_ends(_golden_files(args, run_fams))
        jobs = args.jobs or _default_family_workers(
            len(golden_emitter_tasks(run_fams, selected, config_ends, selection)),
            GOLDEN_CHILDREN_PER_TASK,
        )
        references = python_reference_families(
            run_fams, selected, args.mode, args.canonical, jobs, config_ends, selection
        )
        for flavor in selected:
            print(
                f"mode={args.mode}  flavor={flavor}  families={len(run_fams)}  "
                f"jobs={jobs}  python-only"
            )
            cur, errors = references[flavor]
            if errors:
                print("\n=== PYTHON REFERENCE FAILURES ===")
                for family, error in errors:
                    print(f"  {family}: {error}")
                print(
                    f"\nnothing recorded or checked for {flavor}: a family did not finish"
                )
                status = 1
                continue
            status |= _golden_step(
                args, kind, flavor, cur, scope, [], fams, shard, selection
            )
        return status

    # A golden is per flavor, so its runs always pin one; a plain parity run
    # leaves each emitter to resolve its own unless --flavor is given.
    flavor = selected_llvm_flavor(flavors[0]) if (golden or args.flavor) else None

    archive = Path(args.archive)
    if not archive.exists():
        sys.exit(
            f"archive not found: {archive}  (build: cmake -S {CKC} -B /tmp/rocke_verify && cmake --build /tmp/rocke_verify -j)"
        )

    global LIBRARY_ARCHIVE
    library_archive = (
        Path(args.library_archive)
        if args.library_archive
        else archive.parent / LIBRARY_ARCHIVE_NAME
    )
    if library_archive.exists():
        LIBRARY_ARCHIVE = library_archive.resolve()
    elif args.library_archive:
        sys.exit(f"library archive not found: {library_archive}")

    # A library emitter linked without the library archive fails to link, which
    # would read as COMPILE_FAIL on every family instead of naming the cause.
    if (
        LIBRARY_ARCHIVE is None
        and library_sources_present()
        and any(d == LIB_PARITY for _, d in fams)
    ):
        sys.exit(
            f"library/cpp carries C++ mirrors but no {LIBRARY_ARCHIVE_NAME} was "
            f"found beside {archive}; build the rocke_library_core target too "
            "(tools/check_byte_identity.py does), or pass --library-archive"
        )

    jobs = args.jobs or _default_family_workers(len(fams), PARITY_CHILDREN_PER_TASK)
    print(
        f"mode={args.mode}  flavor={flavor or 'host'}  families={len(fams)}  "
        f"jobs={jobs}  archive={archive}"
    )
    print(f"engine build-id: {archive_build_id(archive)}")
    if LIBRARY_ARCHIVE is not None:
        print(f"library archive: {LIBRARY_ARCHIVE}")
    results = _run_families(
        fams,
        archive,
        args.mode,
        canonical=args.canonical,
        family_workers=jobs,
        flavor=flavor,
    )

    Path(args.json).write_text(json.dumps(results, indent=2))
    # summary
    by = {}
    for r in results:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print("\n=== SUMMARY (mode={}) ===".format(args.mode))
    for k in sorted(by):
        print(f"  {k:16s} {by[k]}")
    exit_code, failures = gate_verdict(results)
    uncompared = uncompared_families(results)
    if uncompared:
        print("\n=== NOT COMPARED (passes; no bytes compared) ===")
        for family, status, reason in uncompared:
            print(f"  {status:16s} {family}: {reason}")
    if failures:
        print("\n=== GATE FAILURES ===")
        for family, status, reason in failures:
            print(f"  {status:16s} {family}: {reason}")
    print(f"\ndashboard: {args.json}")

    if golden:
        uncanonical = _canon_error_configs(results)
        if args.record_golden and uncanonical:
            # The python-only record refuses these too: a config without a
            # canonical form has no hash to bless.
            print(
                "\nnothing recorded: output with no canonical form: "
                + ", ".join(uncanonical)
            )
            return 1
        return _golden_step(
            args, kind, flavor, collect_ref_shas(results), scope, failures, fams
        )
    return exit_code


def _canon_error_configs(results) -> list[str]:
    """``family[idx]`` of every CANON_ERROR config in a dashboard."""
    return [
        f"{r['family']}[{c['idx']}]"
        for r in results
        for c in r.get("configs", [])
        if c.get("verdict") == "CANON_ERROR"
    ]


def _explicit_golden_file(args) -> bool:
    """--golden-file names one file for every family, overriding the routing."""
    return Path(args.golden_file).resolve() != GOLDEN_FILE.resolve()


def _golden_files(args, fams) -> dict[Path, set[str]]:
    """Each golden file this run records into or checks, with the families it
    anchors. A family is anchored beside its emitters (platform or library);
    an explicit --golden-file takes every family."""
    if _explicit_golden_file(args):
        return {Path(args.golden_file): {name for name, _ in fams}}
    return anchored_golden_files(fams)


def _misrouted_families(kind, flavor, fams) -> list[str]:
    """Run families blessed in a golden file other than the one anchoring them.

    Checked against the wrong file, a family's configs read as new, which
    fails the check without naming the cause; its blessings in the other file
    name the misrouting instead."""
    sections = {
        path: GoldenStore.load(path).section(kind, flavor)
        for path in (GOLDEN_FILE, LIB_GOLDEN_FILE)
    }
    found = []
    for name, src_dir in fams:
        home = golden_file_for(src_dir)
        found.extend(
            f"{name} (anchored in {home}, blessed in {path})"
            for path, section in sections.items()
            if path != home and name in section
        )
    return sorted(found)


def _golden_step(
    args,
    kind,
    flavor,
    cur,
    scope,
    failures,
    fams,
    shard=None,
    selection: ConfigSelection = EVERY_CONFIG,
):
    """Record `cur` into the golden, or check it against the golden, one
    golden file at a time. `fams` are the families the run selected; with a
    `shard`, `cur` holds only the families that shard owns, and only those are
    checked; a check compares the blessed configs `selection` runs."""
    files = _golden_files(args, fams)
    if args.check_golden and len(files) > 1:
        sections = {
            path: GoldenStore.load(path).section(kind, flavor) for path in files
        }
        twice = sorted(set.intersection(*(set(s) for s in sections.values())))
        if twice:
            print("\nGOLDEN CONFLICT: blessed in two golden files: " + ", ".join(twice))
            return 1
    if args.check_golden and not _explicit_golden_file(args):
        owned = [f for f in fams if shard is None or shard.owns(f[0])]
        misrouted = _misrouted_families(kind, flavor, owned)
        if misrouted:
            print("\nGOLDEN MISROUTED: blessed outside their golden file:")
            for line in misrouted:
                print(f"  {line}")
            return 1
    status = 0
    for golden_file, names in files.items():
        file_scope = None if scope is None else [f for f in scope if f in names]
        file_cur = {f: v for f, v in cur.items() if f in names}
        store = GoldenStore.load(golden_file)
        if args.check_golden and args.exclude and not args.only:
            # Leave only the explicitly excluded families to the other lane.
            # A vanished, previously blessed emitter is missing, not excluded.
            excluded = set(args.exclude.split(","))
            file_scope = sorted((store.families() | set(file_cur)) - excluded)
        if shard is not None:
            file_scope = _shard_scope(shard, store, file_cur, file_scope)
        if file_scope == []:
            if shard is not None:
                print(f"\nno family of {golden_file} falls in this shard")
            continue
        status |= _golden_step_file(
            args,
            kind,
            flavor,
            golden_file,
            store,
            file_cur,
            file_scope,
            failures,
            selection,
        )
    return status


def _shard_key_listing(
    args, kind, flavors, fams, selection: ConfigSelection = EVERY_CONFIG
) -> ShardKeyListing:
    """The cases a sharded golden check splits, keyed by family as the shards
    split them: each blessed config ``selection`` runs of each selected family
    at each flavor the run emits it at (``emission_flavors``). A family with no
    blessed config is one case."""
    key_of_case = {}
    files = _golden_files(args, fams)
    selected = list(dict.fromkeys(selected_llvm_flavor(f) for f in flavors))
    for golden_file, names in files.items():
        store = GoldenStore.load(golden_file)
        for family in sorted(names):
            for flavor in emission_flavors(family, selected):
                blessed = store.section(kind, flavor).get(family) or {"": ""}
                for config in blessed:
                    if config == "" or selection.runs(family, config):
                        key_of_case[f"{family}/{flavor}/{config}"] = family
    return ShardKeyListing(key_of_case)


def _shard_scope(
    shard: Shard, store: GoldenStore, cur: dict, scope: list[str] | None
) -> list[str]:
    """The families of `store` a sharded check compares: those `shard` owns
    among `scope`, or, with no `scope`, among every family the file names or
    the run produced. The shards of one run thus split exactly what an
    unsharded check compares."""
    if scope is None:
        scope = store.families() | set(cur)
    return sorted(family for family in scope if shard.owns(family))


def _golden_step_file(
    args,
    kind,
    flavor,
    golden_file,
    store,
    cur,
    scope,
    failures,
    selection: ConfigSelection = EVERY_CONFIG,
):
    """Record `cur` into `golden_file` (loaded as `store`), or check it
    against that file's blessed configs that `selection` runs."""
    where = f"{kind}[{flavor}]" if kind == LL else kind
    if args.record_golden:
        # The golden records the PYTHON reference sha per config, which is the
        # source of truth regardless of whether the C engine currently agrees.
        if failures:
            print(
                "\nNOTE: recording golden from a run the gate would fail: "
                + ", ".join(f"{f.family} ({f.status})" for f in failures)
                + "\n  The golden anchors the Python reference shas, which "
                "remain well-defined. But a family that ended early or compared "
                "nothing blesses FEWER configs than a clean run would, and the "
                "missing ones return later as NEW (unblessed), not as MISSING."
            )
        removed = store.record(kind, flavor, cur, families=scope)
        store.save(golden_file)
        nblessed = sum(len(v) for v in cur.values())
        what = (
            f"{len(scope)} selected families" if scope is not None else "all families"
        )
        print(
            f"\nrecorded golden {where} ({what}): {len(cur)} families, {nblessed} "
            f"configs -> {golden_file}"
        )
        if removed:
            print(
                f"REMOVED from the golden {where} (no hashes in this run): "
                + ", ".join(removed)
            )
        return 0

    blessed = store.section(kind, flavor)
    if not blessed:
        print(
            f"\nNO GOLDEN for {where} in {golden_file}.\n" + rerecord_hint(GOLDEN_NAME)
        )
        return 1
    stale = store.stale_fingerprints(scope)
    if stale:
        print(
            f"\nGOLDEN FINGERPRINT STALE ({golden_file}): {', '.join(stale)}\n"
            "  their hashes changed without a re-record (a hand edit or a merge).\n"
            + rerecord_hint(GOLDEN_NAME, stale)
        )
        return 1
    checked = {
        family: {c: sha for c, sha in configs.items() if selection.runs(family, c)}
        for family, configs in blessed.items()
    }
    result = compare(checked, cur, families=scope)
    print(f"\n=== GOLDEN CHECK ({where}, {golden_file}) ===")
    print(f"  blessed configs : {result.blessed}")
    if selection.policy is not BlessedDuplicates.CHECK:
        left_out = compare(blessed, {}, families=scope).blessed - result.blessed
        print(
            f"  left out        : {left_out} "
            f"(--blessed-duplicates {selection.policy.value})"
        )
    print(f"  UNBLESSED CHANGE: {len(result.changed)}")
    print(f"  MISSING (gone)  : {len(result.missing)}")
    print(f"  NEW (unblessed) : {len(result.new)}")
    for fam, idx in (result.changed + result.missing + result.new)[:30]:
        print(f"    {fam}[{idx}]")
    if result.changed or result.missing:
        drifting = {family for family, _ in result.changed + result.missing}
        print(
            "\nGOLDEN MISMATCH: emitted output changed vs the committed anchor; "
            "unless the change is intended, it is a regression.\n"
            + rerecord_hint(GOLDEN_NAME, drifting)
        )
    if result.new:
        print(
            "\nGOLDEN UNBLESSED: configs with output and no blessed hash are not "
            "checked; bless them.\n"
            + rerecord_hint(GOLDEN_NAME, {family for family, _ in result.new})
        )
    if not result.ok:
        return 1
    print("GOLDEN OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
