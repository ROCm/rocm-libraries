# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Compile the SDPA backward split-Q / split-KV deterministic reduce companions (gfx950, gfx942).

One object per 16-bit dtype (``f16``, ``bf16``) for ``gfx950`` and ``gfx942``, built from
``kernels_src/kernels/attention_bwd_rdna/fmha_bwd_dkdv_split_reduce.py``. Listed under
``companions`` of ``sdpa_bwd_dkdv`` (both ``gfx950`` and ``gfx942``) and ``sdpa_bwd_dq``
(``gfx942``), role ``split_reduce``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import _flydsl_env as env
from . import _sdpa_bwd_cdna_build as cdna
from . import _sdpa_bwd_split_ext as _split_ext  # noqa: F401
from ._codeobject import GeneratorError, describe, verify_arch, verify_generic
from ._extract_hsaco import HsacoExtractionError, hsaco_from_compiled
from ._instances import SDPA_BWD_TARGET
from ._manifest import FLYDSL_DIR, sha256

ROLE = "split_reduce"
DTYPES = ("f16", "bf16", "fp32")
ARCHES = (SDPA_BWD_TARGET, "gfx942", "gfx90a", "gfx11-generic", "gfx12-generic")
_GATED_ARCHES = (SDPA_BWD_TARGET, "gfx942", "gfx90a")
SYMBOL = "fmha_bwd_dkdv_split_reduce_kernel_0"
BLOCK_THREADS = 256
PARAMS = cdna._PARAMS["dkdv_split_reduce"]
_BUILDS = 2


def spec_key(arch: str, dtype: str) -> str:
    key = f"{ROLE},{dtype}"
    return key if arch == SDPA_BWD_TARGET else f"{key};arch={arch}"


def spec_hash(arch: str, dtype: str) -> str:
    return hashlib.sha256(spec_key(arch, dtype).encode()).hexdigest()[:12]


def object_name(arch: str, dtype: str) -> str:
    return f"{spec_hash(arch, dtype)}.hsaco"


def _launcher(dtype: str):
    from kernels.attention_bwd_rdna import fmha_bwd_dkdv_split_reduce as mod

    return mod, mod.build_fmha_bwd_dkdv_split_reduce_module(dtype)


def _run_gate(blob: bytes, greedy: Path, arch: str, dtype: str) -> dict:
    obj = greedy.with_name("obj.hsaco")
    obj.write_bytes(blob)
    done = subprocess.run(
        [
            sys.executable,
            str(FLYDSL_DIR / "tools" / "sdpa_bwd_gate.py"),
            "--hsaco",
            str(obj),
            "--greedy-dump",
            str(greedy),
            "--spec",
            spec_key(arch, dtype),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise GeneratorError(f"gate: {done.stderr.strip()}")
    gate = json.loads(done.stdout)
    if gate["object_sha256"] != sha256(blob):
        raise GeneratorError("gate: scanned an object other than the delivered one")
    return gate


def _compile_one(task: tuple[str, str]) -> cdna.Outcome:
    arch, dtype = task
    try:
        _, launch = _launcher(dtype)
        jf = cdna._single_jit(launch)
        work = Path(tempfile.mkdtemp(prefix=f"sdpa_bwd_split_reduce_{dtype}_"))
        gate = None
        try:
            os.environ.pop("FLYDSL_DUMP_IR", None)
            os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = str(work / "cache")
            greedy = work / "greedy.txt"
            import flydsl.compiler as flyc  # noqa: PLC0415

            with cdna._stderr_to(greedy):
                cdna._print_after_greedy()
                cf = flyc.compile(jf, *cdna.synth_compile_args(jf), compile_only=True)
            label = f"{spec_key(arch, dtype)} compiled artifact"
            blob = hsaco_from_compiled(cf, label)
            if blob[:4] != b"\x7fELF":
                raise GeneratorError(f"{label}: the extracted object is not an ELF")
            if arch in _GATED_ARCHES:
                gate = _run_gate(blob, greedy, arch, dtype)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    except HsacoExtractionError as exc:
        status = "dual_object" if cdna._DUAL_OBJECT_MARK in str(exc) else "error"
        return cdna.Outcome(status, detail=" ".join(str(exc).split())[:500])
    except Exception as exc:  # noqa: BLE001
        return cdna.Outcome(
            "error", detail=f"{type(exc).__name__}: {' '.join(str(exc).split())}"[:500]
        )
    return cdna.Outcome("ok", blob, gate=gate)


def verify(blob: bytes, arch: str, dtype: str, where: str) -> dict:
    described = describe(blob, where)
    verify_arch(described, arch, where)
    verify_generic(blob, arch, where)
    if described["symbol"] != SYMBOL:
        raise GeneratorError(
            f"{where}: kernel is {described['symbol']!r}, expected {SYMBOL!r}"
        )
    expected, _ = cdna._signature(PARAMS)
    if described["signature"] != expected:
        raise GeneratorError(
            f"{where}: kernarg layout is\n  {described['signature']}\n"
            f"but split_reduce is declared as\n  {expected}"
        )
    size = expected[-1][2] + expected[-1][1]
    if described["kernarg_segment_size"] != size:
        raise GeneratorError(
            f"{where}: kernarg segment is {described['kernarg_segment_size']} bytes, expected {size}"
        )
    threads = cdna._max_flat_workgroup_size(blob, where, described["symbol"])
    if threads != BLOCK_THREADS:
        raise GeneratorError(
            f"{where}: built for {threads} threads per workgroup, declared {BLOCK_THREADS}"
        )
    if described["group_segment_fixed_size"]:
        raise GeneratorError(
            f"{where}: uses {described['group_segment_fixed_size']} bytes of LDS; the kernel has none"
        )
    return {**described, "block_threads": threads}


def build_objects(arch: str) -> dict[str, tuple[bytes, dict]]:
    if arch not in ARCHES:
        return {}
    if env.rocm_version() == "unknown":
        raise GeneratorError(
            "the ROCm version is unknown: set ROCM_PATH to the ROCm install the build compiles against"
        )
    env.assert_flydsl_version()
    env.prepare(arch)
    tasks = [(arch, dtype) for dtype in DTYPES for _ in range(_BUILDS)]
    from . import _parallel

    outcomes = _parallel.compile_all(
        _compile_one, tasks, arch, lambda t: spec_key(t[0], t[1])
    )
    built: dict[str, tuple[bytes, dict]] = {}
    for index, dtype in enumerate(DTYPES):
        pair = outcomes[index * _BUILDS : (index + 1) * _BUILDS]
        for attempt, outcome in enumerate(pair):
            if outcome.status != "ok" or outcome.blob is None:
                raise GeneratorError(
                    f"{spec_key(arch, dtype)} build {attempt}: {outcome.status}: {outcome.detail}"
                )
        blobs = [o.blob for o in pair]
        if blobs[0] != blobs[1]:
            raise GeneratorError(
                f"{spec_key(arch, dtype)}: two fresh-process builds produced different objects"
            )
        described = verify(blobs[0], arch, dtype, spec_key(arch, dtype))
        gate = pair[0].gate
        if arch in _GATED_ARCHES:
            if gate is None or gate["rmir"]["verdict"] == "red":
                raise GeneratorError(
                    f"{spec_key(arch, dtype)}: R-MIR gate failed: {gate}"
                )
        else:
            gate = {
                "resources": {
                    "vgpr": described.get("vgpr_count", 0),
                    "sgpr": described.get("sgpr_count", 0),
                    "lds_bytes": described.get("group_segment_fixed_size", 0),
                    "scratch_bytes": described.get("private_segment_fixed_size", 0),
                }
            }
        built[dtype] = (blobs[0], gate)
    return built


def companion_entries(arch: str, folder: Path) -> list[dict]:
    if arch not in ARCHES:
        return []
    entries = []
    for dtype, (blob, gate) in build_objects(arch).items():
        name = object_name(arch, dtype)
        (folder / name).write_bytes(blob)
        entry = {
            "hash": spec_hash(arch, dtype),
            "spec": spec_key(arch, dtype),
            "file": name,
            "symbol": SYMBOL,
            "sha256": sha256((folder / name).read_bytes()),
            "resources": gate["resources"],
        }
        entries.append(entry)
    return entries
