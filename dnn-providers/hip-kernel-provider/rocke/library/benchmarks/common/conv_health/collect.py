# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Static health of the shipped conv kernels: one record per catalog instance.

For every record of the grouped-convolution instance catalogs
(``dispatch/grouped_convolution_instances/<arch>_<direction>.json``) this
module builds the kernel, lowers it to LLVM IR at the LLVM flavor its catalog
is built for, hashes that IR and, unless asked for the IR alone, compiles it
with the loaded COMGR and reads the code object: registers, spills, scratch,
LDS, the occupancy estimate and its limiter, the instruction mix and the code
size. No GPU is involved.

The module is self-contained on purpose: it imports the standard library,
``rocke`` and the library's ``dispatch`` and ``kernels`` packages only, and
runs as a script against any rocKE tree::

    python -P collect.py --root <rocke> [--ir-only] -o report.json

That is how ``conv_health changed`` hashes the IR of an older revision that
has no ``conv_health`` package: it runs this file, from the newer tree, with
the older tree's packages on the path. Where the tree has
``builders.common.conv_instances`` its instance ids and kernel builds are
used; otherwise the same ids and builds are made here
(``tests/test_conv_instance_health.py`` holds the two to each other).

Record ids are ``<arch>/<direction>/<algorithm>/<dtype>/<10-hex identity
hash>``, the instance harness's ids: readable, and stable while a catalog
grows (the hash is the identity's, not the record's position). Kernel timings
are never recorded; ``--timings`` adds the tool's own per-stage seconds.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import hashlib
import importlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The report's schema. A reader refuses another one.
SCHEMA = "rocke.conv_health/v1"

#: Record statuses. ``compiler_cannot_build``: the loaded COMGR failed on IR
#: lowered for a newer LLVM than its own -- a fact about this compiler, kept
#: apart from a kernel's failure.
OK = "ok"
FAILED = "failed"
COMPILER_CANNOT_BUILD = "compiler_cannot_build"
STATUSES = (OK, FAILED, COMPILER_CANNOT_BUILD)

_DIRECTIONS = ("fwd", "dgrad", "wgrad")
_CATALOG_NAME = re.compile(r"(?P<arch>gfx[0-9a-z]+)_(?P<direction>fwd|dgrad|wgrad)")


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstanceRef:
    """One catalog record, as far as the health report needs it."""

    id: str
    label: str
    arch: str
    direction: str
    algorithm: str
    dtype: str
    llvm_flavor: str


def _harness():
    """``builders.common.conv_instances`` when this tree has it, else None."""
    try:
        return importlib.import_module("builders.common.conv_instances")
    except ImportError:
        return None


def _catalog_identities(arch: str, direction: str):
    """The identities of one catalog file, in file order (no harness)."""
    from dispatch import grouped_convolution as gc

    folder = Path(gc.__file__).resolve().with_name("grouped_convolution_instances")
    return gc.load_instance_list(folder / f"{arch}_{direction}.json").identities


def _catalogs_without_harness() -> list[tuple[str, str]]:
    from dispatch import grouped_convolution as gc

    folder = Path(gc.__file__).resolve().with_name("grouped_convolution_instances")
    found = []
    for path in folder.glob("*.json"):
        m = _CATALOG_NAME.fullmatch(path.stem)
        if m is not None:
            found.append((m["arch"], m["direction"]))
    return sorted(found)


def instance_id(identity, direction: str) -> str:
    """The harness's id of ``identity`` in ``direction``'s catalog (see the
    module docstring)."""
    return (
        f"{identity.arch}/{direction}/{identity.algorithm}/{identity.dtype_a}/"
        f"{identity.stable_hash()[:10]}"
    )


def _ref(inst_id: str, arch: str, direction: str, identity) -> InstanceRef:
    return InstanceRef(
        id=inst_id,
        label=identity.label(),
        arch=arch,
        direction=direction,
        algorithm=identity.algorithm,
        dtype=identity.dtype_a,
        llvm_flavor=identity.llvm_flavor,
    )


@contextlib.contextmanager
def _no_harness() -> Iterator[None]:
    """Make :func:`_harness` report no harness inside (for the drift test)."""
    saved = sys.modules.get("builders.common.conv_instances")
    sys.modules["builders.common.conv_instances"] = None  # type: ignore[assignment]
    try:
        yield
    finally:
        if saved is None:
            sys.modules.pop("builders.common.conv_instances", None)
        else:
            sys.modules["builders.common.conv_instances"] = saved


def all_instances() -> list[InstanceRef]:
    """Every catalog instance, sorted by id."""
    harness = _harness()
    refs = []
    if harness is not None:
        for inst in harness.instances():
            refs.append(_ref(inst.id, inst.arch, inst.direction, inst.identity))
    else:
        for arch, direction in _catalogs_without_harness():
            for identity in _catalog_identities(arch, direction):
                refs.append(
                    _ref(instance_id(identity, direction), arch, direction, identity)
                )
    refs.sort(key=lambda r: r.id)
    return refs


def read_ids(path: Path) -> list[str]:
    """Instance ids listed in ``path``: one per line, ``#`` comments and blank
    lines ignored (the harness's id-file format)."""
    ids = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.append(line)
    return ids


def select(
    refs: Sequence[InstanceRef],
    *,
    arch: str | None = None,
    direction: str | None = None,
    substring: str | None = None,
    ids: Sequence[str] | None = None,
) -> list[InstanceRef]:
    """The instances of ``refs`` that match every given criterion. ``ids``
    holds ids or labels; one that matches no instance raises ``KeyError``."""
    out = [
        r
        for r in refs
        if (arch is None or r.arch == arch)
        and (direction is None or r.direction == direction)
        and (substring is None or substring in r.id or substring in r.label)
    ]
    if ids is not None:
        wanted = set(ids)
        known = {r.id for r in refs} | {r.label for r in refs}
        unknown = sorted(wanted - known)
        if unknown:
            raise KeyError(
                f"no catalog instance {unknown[0]!r} ({len(unknown)} unknown)"
            )
        out = [r for r in out if r.id in wanted or r.label in wanted]
    return out


# ---------------------------------------------------------------------------
# One instance
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _llvm_flavor(flavor: str) -> Iterator[None]:
    previous = os.environ.get("ROCKE_LLVM_FLAVOR")
    os.environ["ROCKE_LLVM_FLAVOR"] = flavor
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = previous


_STATE: dict[str, Any] = {}


def _identity_and_block(inst_id: str):
    """The identity of ``inst_id``, its catalog's direction and the workgroup
    size dispatch launches it with (the dispatcher's own registration)."""
    if "by_id" not in _STATE:
        from dispatch import grouped_convolution as gc

        harness = _harness()
        by_id = {}
        if harness is not None:
            for inst in harness.instances():
                by_id[inst.id] = (inst.identity, inst.direction)
        else:
            for arch, direction in _catalogs_without_harness():
                for identity in _catalog_identities(arch, direction):
                    by_id[instance_id(identity, direction)] = (identity, direction)
        blocks = {}
        for direction in _DIRECTIONS:
            for spec in gc.registered_conv_grouped_instances(None, direction=direction):
                blocks[spec.name] = tuple(spec.block)
        _STATE["by_id"], _STATE["blocks"] = by_id, blocks
    identity, direction = _STATE["by_id"][inst_id]
    return identity, direction, _STATE["blocks"].get(identity.label())


def kernel_def(identity):
    """The kernel IR of ``identity``, built from the job ``--compile-all``
    builds it from, at its catalog's LLVM flavor."""
    harness = _harness()
    if harness is not None:
        return harness.kernel_def(identity)
    from kernels.conv.aot_jobs import job_for_identity, kernel_for_job
    from kernels.conv.direct_aot_jobs import (
        direct_job_for_identity,
        direct_kernel_for_job,
    )

    with _llvm_flavor(identity.llvm_flavor):
        if identity.is_direct:
            job = direct_job_for_identity(identity)
            return direct_kernel_for_job(job, identity.arch, identity.dtype_a)[0]
        return kernel_for_job(
            job_for_identity(identity), identity.arch, identity.dtype_a
        )[0]


def _instruction_lines(objdump_text: str) -> Iterator[tuple[str, str, int]]:
    """``(mnemonic, instruction text, encoded bytes)`` of every instruction."""
    for line in objdump_text.splitlines():
        if not line.startswith("\t"):
            continue
        text, _, comment = line.partition("//")
        text = " ".join(text.split())
        if not text:
            continue
        words = comment.split(":", 1)[1].split() if ":" in comment else []
        yield text.split(" ", 1)[0], text, 4 * len(words)


_MATRIX_PREFIXES = ("v_mfma", "v_smfmac", "v_wmma", "v_swmmac")
_TENSOR_LDS = ("tensor_load_to_lds", "tensor_store_from_lds")


def code_facts(objdump_text: str) -> dict[str, Any]:
    """Facts of the disassembly the ISA counters do not keep: matrix ops by
    mnemonic (their shape), tensor-DMA transfers, and the kernel's
    instruction count, code bytes and a hash of its instruction stream.

    The kernel is its instructions up to the last ``s_endpgm``; the
    ``s_nop`` / ``s_code_end`` the linker pads the code object with after it
    are counted apart (``padding_instructions``), as the phase classifier
    leaves them out too, so ``phases`` sums to ``instructions``. Words the
    disassembler cannot decode (``.long``: an ``llvm-objdump`` older than the
    target's instructions) are not instructions either: ``undecoded_words``
    counts them, and a non-zero count means every instruction count of the
    record is short by up to that many."""
    lines = list(_instruction_lines(objdump_text))
    end = max(
        (i for i, (mn, _, _) in enumerate(lines) if mn == "s_endpgm"), default=None
    )
    body = lines if end is None else lines[: end + 1]
    kernel = [line for line in body if not line[0].startswith(".")]
    matrix: dict[str, int] = {}
    tensor = {name: 0 for name in _TENSOR_LDS}
    h = hashlib.sha256()
    size = 0
    for mnemonic, text, nbytes in kernel:
        size += nbytes
        h.update(text.encode())
        h.update(b"\n")
        if mnemonic.startswith(_MATRIX_PREFIXES):
            matrix[mnemonic] = matrix.get(mnemonic, 0) + 1
        for name in _TENSOR_LDS:
            if mnemonic.startswith(name):
                tensor[name] += 1
    return {
        "matrix_ops": dict(sorted(matrix.items())),
        "tensor_load_to_lds": tensor["tensor_load_to_lds"],
        "tensor_store_from_lds": tensor["tensor_store_from_lds"],
        "instructions": len(kernel),
        "padding_instructions": len(lines) - len(body),
        "undecoded_words": len(body) - len(kernel),
        "code_bytes": size,
        "code_sha256": h.hexdigest(),
    }


_PHASES: list[Any] = []


def _phase_classifier():
    """``conv_health.phases.classify`` when that module exists, else None.

    Imported as a package module where this file is one, else from beside
    this file by path (a ``changed`` run against an older tree)."""
    if not _PHASES:
        classify = None
        for loader in (
            lambda: importlib.import_module("benchmarks.common.conv_health.phases"),
            lambda: _module_beside("phases"),
        ):
            try:
                module = loader()
            except Exception:  # noqa: BLE001 - optional; any failure means none
                module = None
            if module is not None and callable(getattr(module, "classify", None)):
                classify = module.classify
                break
        _PHASES.append(classify)
    return _PHASES[0]


def _module_beside(name: str):
    path = Path(__file__).with_name(f"{name}.py")
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(f"_conv_health_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _phases(objdump_text: str, arch: str):
    classify = _phase_classifier()
    if classify is None:
        return None
    counts = classify(objdump_text, arch=arch)
    return {str(k): v for k, v in sorted(dict(counts).items())}


def _compiler_cannot_build(flavor: str) -> bool:
    """Whether the loaded COMGR's LLVM is older than ``flavor`` (``llvm24``)."""
    from rocke.runtime.comgr import loaded_compiler_info

    info = loaded_compiler_info()
    if info is None or info.llvm_version is None:
        return False
    return info.llvm_version[0] < int(flavor.removeprefix("llvm"))


def _occupancy(hsaco: bytes, arch: str, block, wave_size: int | None, vgpr_only):
    """Waves per SIMD and per CU and the limiter, from the multi-limiter model
    with the launch's waves per workgroup; the VGPR-file model where the
    multi-limiter one has no data for the arch."""
    from rocke.benchmark.perf.occupancy import estimate_occupancy_detail

    waves_per_wg = None
    if block and wave_size:
        threads = block[0] * block[1] * block[2]
        waves_per_wg = max(-(-threads // wave_size), 1)
    detail = estimate_occupancy_detail(hsaco, arch, waves_per_wg=waves_per_wg)
    if detail:
        return {
            "model": "multi-limiter",
            "waves_per_simd": detail["waves_per_simd"],
            "waves_per_cu": detail["waves_per_cu"],
            "limited_by": detail["limited_by"],
            "waves_per_workgroup": waves_per_wg,
        }
    return {
        "model": "vgpr-file",
        "waves_per_simd": vgpr_only,
        "waves_per_cu": None,
        "limited_by": "VGPR",
        "waves_per_workgroup": waves_per_wg,
    }


def analyse(inst_id: str, *, ir_only: bool = False, timings: bool = False) -> dict:
    """The health record of one instance. Never raises for the instance's own
    failure: the record's ``status`` and ``error`` say where it stopped."""
    stage = "build"
    times: dict[str, float] = {}
    record: dict[str, Any] = {"status": OK}
    t = time.perf_counter()

    def lap(name: str) -> None:
        nonlocal t
        now = time.perf_counter()
        times[name] = round(now - t, 3)
        t = now

    identity = None
    try:
        identity, direction, block = _identity_and_block(inst_id)
        record.update(
            arch=identity.arch,
            direction=direction,
            algorithm=identity.algorithm,
            dtype=identity.dtype_a,
            label=identity.label(),
            llvm_flavor=identity.llvm_flavor,
            block=list(block) if block else None,
        )
        kernel = kernel_def(identity)
        lap("build")
        stage = "lower"
        from rocke.helpers.compile import lower_kernel_for_comgr

        with _llvm_flavor(identity.llvm_flavor):
            comgr_input = lower_kernel_for_comgr(
                kernel, arch=identity.arch, backend="python"
            )
        record["kernel_name"] = comgr_input.kernel_name
        record["ir_sha256"] = hashlib.sha256(comgr_input.llvm_text.encode()).hexdigest()
        record["ir_bytes"] = len(comgr_input.llvm_text.encode())
        # The options are COMGR's input as much as the IR: an option the
        # kernel implies (``-amdgpu-mfma-vgpr-form``) or the platform passes
        # (``-O3``) changes the code with the IR unchanged.
        record["comgr_options"] = list(comgr_input.options)
        lap("lower")
        if not ir_only:
            stage = "compile"
            from rocke.helpers.compile import compile_comgr_input

            try:
                hsaco = compile_comgr_input(comgr_input)
            except Exception as e:
                if _compiler_cannot_build(identity.llvm_flavor):
                    record["status"] = COMPILER_CANNOT_BUILD
                    record["error"] = _one_line(e)
                    return _finish(record, times, timings)
                raise
            lap("compile")
            stage = "analyse"
            record.update(_analyse_code_object(hsaco, identity.arch, block))
            lap("analyse")
    except Exception as e:  # noqa: BLE001 - recorded, the run goes on
        record["status"] = FAILED
        record["stage"] = stage
        record["error"] = f"{type(e).__name__}: {_one_line(e)}"
    return _finish(record, times, timings)


def _finish(record: dict, times: dict, timings: bool) -> dict:
    if timings:
        record["tool_seconds"] = times
    return record


def _one_line(e: BaseException) -> str:
    text = " ".join(str(e).split())
    return text if len(text) <= 600 else text[:600] + " ..."


def _analyse_code_object(hsaco: bytes, arch: str, block) -> dict:
    from rocke.analysis.isa import analyze_hsaco
    from rocke.benchmark.perf.occupancy import resources

    with tempfile.TemporaryDirectory(prefix="conv_health_") as tmp:
        path = Path(tmp) / "kernel.hsaco"
        path.write_bytes(hsaco)
        an = analyze_hsaco(path, keep_text=True)
    # AGPRs and spills from the occupancy reader: the two note parsers
    # disagree on AGPRs, and only this one reads the spill counts.
    res = resources(hsaco, arch)
    info = an.resources
    facts = code_facts(an.objdump_text)
    isa = an.isa.as_dict()
    isa["tensor_load_to_lds"] = facts.pop("tensor_load_to_lds")
    isa["tensor_store_from_lds"] = facts.pop("tensor_store_from_lds")
    out = {
        "resources": {
            "vgpr": res.get("vgpr"),
            "agpr": res.get("agpr"),
            "sgpr": res.get("sgpr"),
            "vgpr_spill": res.get("vgpr_spill"),
            "sgpr_spill": res.get("sgpr_spill"),
            "scratch_bytes": info.scratch_bytes,
            "lds_bytes": res.get("lds_bytes", info.lds_bytes),
            "max_flat_workgroup_size": info.max_flat_workgroup_size,
            "wavefront_size": info.wavefront_size,
        },
        "occupancy": _occupancy(
            hsaco, arch, block, info.wavefront_size, res.get("occupancy")
        ),
        "isa": dict(sorted(isa.items())),
        "code": {**facts, "hsaco_bytes": len(hsaco)},
        "phases": _phases(an.objdump_text, arch),
    }
    return out


# ---------------------------------------------------------------------------
# Many instances
# ---------------------------------------------------------------------------


def compiler_identity() -> dict | None:
    """The loaded COMGR's compiler: LLVM version and commit, and its
    library's file name. None when no COMGR loads."""
    from rocke.runtime import comgr

    info = comgr.loaded_compiler_info()
    if info is None or info.llvm_version is None:
        return None
    lib = info.comgr_path or info.requested_comgr or ""
    return {
        "llvm_major": info.llvm_version[0],
        "llvm_version": ".".join(str(v) for v in info.llvm_version),
        "llvm_commit": comgr.loaded_compiler_commit(),
        "comgr_library": Path(lib).name if lib else None,
    }


def compiler_key(compiler: Mapping[str, Any] | None) -> str | None:
    """``llvm<major>-<12 hex of the commit>``: the key a compiler's allowances
    are filed under; None for an unknown compiler."""
    if not compiler or compiler.get("llvm_major") is None:
        return None
    commit = compiler.get("llvm_commit") or "unknown"
    return f"llvm{compiler['llvm_major']}-{commit[:12]}"


def exit_on_sigterm() -> None:
    """Make SIGTERM raise ``SystemExit`` (as Ctrl-C raises
    ``KeyboardInterrupt``), so a terminated run still removes its temporary
    folders and stops its worker and child processes on the way out."""

    def _exit(signum, _frame):
        raise SystemExit(128 + signum)

    with contextlib.suppress(ValueError, AttributeError):  # no SIGTERM, or a thread
        signal.signal(signal.SIGTERM, _exit)


def _worker(args: tuple[str, bool, bool]) -> tuple[str, dict]:
    inst_id, ir_only, timings = args
    return inst_id, analyse(inst_id, ir_only=ir_only, timings=timings)


def _pool(workers: int) -> cf.ProcessPoolExecutor:
    return cf.ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    )


# ---------------------------------------------------------------------------
# The LLVM tools a static record reads a code object with
# ---------------------------------------------------------------------------

#: What ``rocke.analysis.isa.analyze_hsaco`` runs on each code object.
LLVM_TOOLS = ("llvm-objdump", "llvm-readelf")


class MissingToolsError(RuntimeError):
    """The LLVM tools a static record needs are nowhere to be found."""


def llvm_tool_folders(comgr: str, rocm_path: str | None) -> list[tuple[Path, str]]:
    """Where the LLVM tools predictably are, in the order they are tried,
    each with where it comes from: beside the loaded COMGR (its ROCm's
    ``lib/llvm/bin``; the CI-matched venv's ROCm has them there, off PATH),
    then ``$ROCM_PATH`` and ``/opt/rocm``."""
    roots: list[tuple[Path, str]] = []
    if comgr:
        # <rocm>/lib/libamd_comgr.so (Linux), <rocm>/bin/amd_comgr*.dll (Windows)
        roots.append(
            (Path(comgr).resolve().parent.parent, "the ROCm of the loaded COMGR")
        )
    if rocm_path:
        roots.append((Path(rocm_path), "$ROCM_PATH"))
    if os.name == "posix":
        roots.append((Path("/opt/rocm"), "/opt/rocm"))
    return [
        (root / sub / "bin", how)
        for root, how in roots
        for sub in (Path("lib") / "llvm", Path("llvm"))
    ]


def _loaded_comgr() -> str:
    """The file of the COMGR this process loads, or ""."""
    try:
        from rocke.runtime import comgr

        info = comgr.loaded_compiler_info()
    except Exception:  # noqa: BLE001 - an older tree, or no COMGR: not known
        return ""
    return (info and (info.comgr_path or info.requested_comgr)) or ""


def ensure_llvm_tools(say=None) -> str | None:
    """Make :data:`LLVM_TOOLS` runnable: when PATH lacks one, append the
    first of :func:`llvm_tool_folders` that has them all to this process's
    PATH (its workers and child collectors inherit it) and ``say`` so; the
    folder, or None when PATH had them. Raises :class:`MissingToolsError`
    naming the tools, the places searched and the fix when none has them:
    without them no static record can be made."""
    missing = [tool for tool in LLVM_TOOLS if shutil.which(tool) is None]
    if not missing:
        return None
    folders = llvm_tool_folders(_loaded_comgr(), os.environ.get("ROCM_PATH"))
    for folder, how in folders:
        if all(shutil.which(tool, path=str(folder)) for tool in missing):
            os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(folder)
            if say:
                say(
                    f"conv_health: {', '.join(missing)} not on PATH; using {folder} ({how})"
                )
            return str(folder)
    raise MissingToolsError(
        f"conv_health: a static record needs {' and '.join(LLVM_TOOLS)} to read "
        f"each code object, and {', '.join(missing)} is in none of: PATH, "
        + ", ".join(str(f) for f, _ in folders)
        + ". Put the LLVM bin folder of your ROCm on PATH (export "
        "PATH=<rocm>/lib/llvm/bin:$PATH) and run again; `collect --ir-only` "
        "and `changed` need no tools."
    )


#: Set to "1" to print progress lines whatever stderr is (``--progress``);
#: child collectors inherit it.
PROGRESS_ENV = "ROCKE_CONV_HEALTH_PROGRESS"


def default_workers(count: int) -> int:
    return max(1, min(os.cpu_count() or 1, count, 128))


def run(
    ids: Sequence[str],
    *,
    ir_only: bool = False,
    workers: int | None = None,
    timings: bool = False,
    progress=None,
) -> dict[str, dict]:
    """The records of ``ids``, over ``workers`` processes. A worker that dies
    costs only the instances it held: they are retried alone, and one that
    kills its worker again is recorded as failed."""
    workers = workers or default_workers(len(ids))
    if not ir_only:
        # Children compile with this process's COMGR and none of its cache.
        from rocke.runtime.comgr import comgr_child_env

        with contextlib.suppress(Exception):
            os.environ.update(comgr_child_env())
    records: dict[str, dict] = {}
    pending = list(ids)
    if workers == 1:
        for i in pending:
            records[i] = analyse(i, ir_only=ir_only, timings=timings)
            if progress:
                progress(len(records), len(ids))
        return records
    for alone in (False, True):
        if not pending:
            break
        left: list[str] = []
        groups = [[i] for i in pending] if alone else [pending]
        for group in groups:
            with _pool(1 if alone else workers) as pool:
                futures = {
                    pool.submit(_worker, (i, ir_only, timings)): i for i in group
                }
                try:
                    for fut in cf.as_completed(futures):
                        try:
                            inst_id, rec = fut.result()
                        except BrokenProcessPool:
                            left.append(futures[fut])
                            continue
                        records[inst_id] = rec
                        if progress:
                            progress(len(records), len(ids))
                except BaseException:
                    # Interrupted: drop the queued instances, so leaving the
                    # pool waits for the running ones only.
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
        pending = left
    for inst_id in pending:
        records[inst_id] = {
            "status": FAILED,
            "stage": "worker",
            "error": "the worker process died analysing this instance",
        }
    return records


def make_report(
    refs: Sequence[InstanceRef],
    records: Mapping[str, dict],
    *,
    ir_only: bool,
    selection: Mapping[str, Any],
) -> dict:
    """The report: header and the records sorted by id."""
    instances = {}
    for ref in sorted(refs, key=lambda r: r.id):
        rec = dict(records[ref.id])
        for key in ("arch", "direction", "algorithm", "dtype", "label", "llvm_flavor"):
            rec.setdefault(key, getattr(ref, key))
        instances[ref.id] = rec
    counts = {s: 0 for s in STATUSES}
    for rec in instances.values():
        counts[rec["status"]] += 1
    return {
        "schema": SCHEMA,
        "mode": "ir" if ir_only else "full",
        "compiler": None if ir_only else compiler_identity(),
        "selection": {k: v for k, v in selection.items() if v is not None},
        "counts": {"instances": len(instances), **counts},
        "instances": instances,
    }


def write_report(report: Mapping[str, Any], path: Path | None) -> None:
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if path is None:
        sys.stdout.write(text)
    else:
        Path(path).write_text(text, encoding="utf-8")


def read_report(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if report.get("schema") != SCHEMA:
        raise ValueError(
            f"{path}: schema {report.get('schema')!r}, expected {SCHEMA!r}"
        )
    return report


def collect(
    *,
    arch: str | None = None,
    direction: str | None = None,
    substring: str | None = None,
    ids: Sequence[str] | None = None,
    ir_only: bool = False,
    workers: int | None = None,
    timings: bool = False,
    progress=None,
) -> dict:
    """Select instances, analyse them and return the report. Raises
    :class:`MissingToolsError` before any work when a full report cannot be
    made (:func:`ensure_llvm_tools`)."""
    if not ir_only:
        ensure_llvm_tools(lambda text: print(text, file=sys.stderr, flush=True))
    refs = select(
        all_instances(), arch=arch, direction=direction, substring=substring, ids=ids
    )
    records = run(
        [r.id for r in refs],
        ir_only=ir_only,
        workers=workers,
        timings=timings,
        progress=progress,
    )
    selection = {
        "arch": arch,
        "direction": direction,
        "filter": substring,
        "ids": len(ids) if ids is not None else None,
    }
    return make_report(refs, records, ir_only=ir_only, selection=selection)


def add_selection_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--arch", help="only this arch's catalogs (gfx950, ...)")
    p.add_argument("--direction", choices=_DIRECTIONS)
    p.add_argument(
        "--filter", dest="substring", help="only ids or labels containing this"
    )
    p.add_argument("--ids", type=Path, help="only the ids listed in this file")
    p.add_argument("-j", "--jobs", type=int, default=None, help="worker processes")


def add_progress_argument(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--progress",
        action="store_true",
        help="print progress lines (by default only when stderr is a terminal)",
    )


def _progress(done: int, total: int) -> None:
    """A progress line every 200 instances, on a terminal or with
    ``--progress`` only: in a log they are noise."""
    if not (sys.stderr.isatty() or os.environ.get(PROGRESS_ENV) == "1"):
        return
    if done == total or done % 200 == 0:
        print(f"conv_health: {done}/{total}", file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--root", type=Path, help="the rocke tree to analyse (default: this one)"
    )
    p.add_argument("--ir-only", action="store_true", help="hash the IR, do not compile")
    p.add_argument(
        "--timings", action="store_true", help="record the tool's stage seconds"
    )
    p.add_argument("-o", "--output", type=Path)
    add_selection_arguments(p)
    add_progress_argument(p)
    args = p.parse_args(argv)
    if args.progress:
        os.environ[PROGRESS_ENV] = "1"
    exit_on_sigterm()
    if args.root is not None:
        root = args.root.resolve()
        for sub in ("library", "platform/python"):
            sys.path.insert(0, str(root / sub))
        os.environ["PYTHONPATH"] = os.pathsep.join(
            [str(root / "platform/python"), str(root / "library")]
            + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])
        )
    os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")
    try:
        report = collect(
            arch=args.arch,
            direction=args.direction,
            substring=args.substring,
            ids=read_ids(args.ids) if args.ids else None,
            ir_only=args.ir_only,
            workers=args.jobs,
            timings=args.timings,
            progress=_progress,
        )
    except MissingToolsError as error:
        print(error, file=sys.stderr)
        return 2
    write_report(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
