# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared compile/launch/report plumbing for the norm2d + batchnorm2d AOT sweeps.

``case_results.ResultsWriter`` and ``early_stop.case_key`` are both typed for
conv: ``ResultsWriter.row`` rejects any ``engine`` not in conv's own
``ENGINES`` tuple (``"direct"``/``"implicit"``/``"winograd"``), and
``case_key`` imports ``ConvGeometry`` and only knows how to read a
``DirectConvProblem``/``ConvProblem``. Forcing either one to also speak
norm/batchnorm would mean widening conv-only machinery for two families that
do not share its shape -- so this module defines the minimal equivalents
instead: a JSON-Lines writer with no family allowlist, and a key built from
whatever dims dict the request already carries.

Timing reuses ``rocke.runtime.time_launches`` directly rather than
``benchmarks.common.batched_timing``'s two-round probe/chunk protocol: that
machinery exists to rank a few thousand conv tile/pipeline candidates behind
one device drain per chunk. A norm/batchnorm sweep's candidate count is the
block_size x vec grid (a few dozen at most), so a plain warmup+iters timing
loop per candidate is the lightweight tier these two AOT scripts were built
against -- no persistent HSACO cache-dir, no chunked ranking.

That "a few dozen at most" stopped holding for batchnorm2d once
``n_groups > 1`` grew a masked tail (see ``instances/common/batchnorm2d.py``):
``is_valid_spec`` no longer restricts ``hw_threads`` to a fixed set, so a
shape's valid-candidate count can run into the hundreds. ``--fast-rank``
(:func:`add_fast_rank_args`, :func:`rank_candidates`) is the same fix conv
uses for the same symptom -- rank every candidate behind one device drain per
chunk, then time only the best ``--fast-rank-finalists`` in full -- wired
through :func:`~benchmarks.common.batched_timing.rank` rather than
:mod:`benchmarks.common.batched_timing` internals, so a sweep stays opt-in to
the chunked path instead of paying it by default.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import statistics

from benchmarks.common.batched_timing import TIMINGS as _BATCHED_TIMINGS
from benchmarks.common.batched_timing import time_launches_hcbatch
from rocke.helpers.compile import compile_kernel
from rocke.runtime.launcher import KernelLauncher, LaunchConfig
from rocke.runtime import (
    time_launches,
    time_launches_direct,
    time_launches_ext,
    time_launches_staged,
)

#: The per-call protocols the norm sweeps add to
#: :data:`~benchmarks.common.batched_timing.TIMINGS` (which ranking knows).
PER_CALL_TIMINGS = ("direct", "ext")
#: Every ``--timing`` a norm / batchnorm sweep takes, in one place: the
#: ``choices=`` of its flag and the membership tests below.
NORM_TIMINGS = _BATCHED_TIMINGS + PER_CALL_TIMINGS

# Per-dtype ``--validate`` tolerance (max abs error vs a numpy reference, both
# compared in fp32): fp16's 5e-3 is ``ck_tile_parity``'s own calibrated
# layernorm2d/rmsnorm2d gate (~5 ULP at output magnitude ~1.0, see that
# module's TOL comment). bf16's mantissa is 3 bits narrower than fp16's, so
# its ULP at the same magnitude is ~8x coarser (2^-7 vs 2^-10) -- the same
# "~5 ULP of slack" rule scales to ~0.04, not fp16's 5e-3: an unscaled fp16
# gate flags normal bf16 rounding as a false failure (observed: a bf16
# layernorm2d case at max_abs=0.0078125, exactly 1 bf16 ULP, failing a flat
# 5e-3 gate).
VALIDATE_TOL = {"fp16": 5e-3, "bf16": 4e-2}


def uniform_device_array(rng, shape, dtype: str, lo: float, hi: float):
    """A :class:`~rocke.runtime.device_array.DeviceArray` of ``dtype`` holding
    ``rng`` (a ``numpy.random.Generator``) uniform samples in ``[lo, hi)``,
    rounded to ``dtype`` by :func:`rocke.numeric.storage.encode`."""
    from rocke.numeric.storage import encode
    from rocke.runtime.device_array import DeviceArray

    return DeviceArray(encode(rng.uniform(lo, hi, size=shape), dtype), dtype)


def read_fp32(array, dtype: str):
    """The fp32 host values of the ``dtype`` device array ``array``."""
    from rocke.numeric.storage import decode

    return decode(array.read(), dtype)


def case_key(
    dims: Mapping[str, int], *, dtype: str, family: str, extra: str = ""
) -> str:
    """One joinable key for a norm/batchnorm case: family + dims + dtype (+ extra)."""
    fields = ",".join(f"{k}={v}" for k, v in sorted(dims.items()))
    tail = f",{extra}" if extra else ""
    return f"{family}/{dtype}/{fields}{tail}"


class JsonlResultsWriter:
    """Appends one JSON object per case to a JSON Lines file. No-op without a path.

    Unlike ``benchmarks.common.case_results.ResultsWriter`` this takes an
    arbitrary ``**fields`` row rather than a fixed conv-shaped signature, and
    does not restrict the caller to a closed set of named engines.
    """

    def __init__(self, path: Optional[str]) -> None:
        self._path = Path(path) if path else None
        self._fh = None
        self._n = 0
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self._path.open("w", encoding="utf-8")

    @property
    def n_rows(self) -> int:
        return self._n

    def row(self, **fields: Any) -> None:
        if self._fh is None:
            return
        self._fh.write(json.dumps(fields, sort_keys=True) + "\n")
        self._fh.flush()
        self._n += 1

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def compile_candidate(spec: Any, candidate: Any, *, arch: str):
    """Build + lower one ``(candidate, spec)`` pair to a ``KernelArtifact``.

    Mirrors what the conv AOT sweeps' compile step does per candidate, minus
    the HSACO cache-dir: ``compile_kernel`` is called fresh each time, same as
    every non-cached candidate in those sweeps.
    """
    kernel_def = candidate.build(spec, arch)
    return compile_kernel(kernel_def, arch=arch)


def time_candidate(
    artifact: Any,
    *,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    args: Any,
    warmup: int = 5,
    iters: int = 25,
    timing: str = "staged",
) -> float:
    """Launch ``artifact`` and return a timing in ms for one candidate.

    ``timing="block"`` is :func:`rocke.runtime.time_launches`: ``iters``
    launches back to back between one event pair, averaged. ``timing="staged"``
    (the default) is :func:`rocke.runtime.time_launches_staged`: every call is
    its own stalled sample, the reported number is the median -- this is what
    ``batched_timing``'s docstring calls "what a number compared against
    hipDNN or MIOpen has to be," so a comparison against MIOpenDriver must use
    this protocol, not ``block``. ``timing="direct"`` is
    :func:`rocke.runtime.time_launches_direct`: the same one-sample-per-call
    shape as ``staged`` but without :class:`~rocke.runtime.StallGate` --
    MIOpen's own timing loop (``HIPOCKernelInvoke::run``) has no equivalent
    gate, so ``direct`` isolates the gate's own contribution to a ``staged``
    floor from a candidate that is genuinely launch-bound.
    ``timing="ext"`` is :func:`rocke.runtime.time_launches_ext`: the events
    ride on the kernel's own dispatch packet, exactly as MIOpen records them,
    so it carries none of the marker-packet cost the other two
    per-call protocols add -- the like-for-like protocol against MIOpen's
    reported kernel time.
    """
    return time_sequence(
        [(artifact, grid, block, args)], warmup=warmup, iters=iters, timing=timing
    )


# One launch of a multi-kernel sequence: artifact, grid, block, kernarg dict.
Step = Tuple[Any, Tuple[int, int, int], Tuple[int, int, int], Any]


def time_sequence(
    steps: Sequence[Step],
    *,
    warmup: int = 5,
    iters: int = 25,
    timing: str = "staged",
) -> float:
    """Time ``steps`` launched back to back as one sample, in ms.

    The multi-kernel form of :func:`time_candidate` (which is this with one
    step), for an operator that is several kernels -- the layernorm2d
    backward's ``dx`` / ``dwdb`` / ``dwdb_reduce``. Every protocol treats
    the whole sequence as one call; ``timing="ext"`` records the start
    event on the first kernel's dispatch packet and the stop event on the
    last's, which is how MIOpen times its own multi-kernel solvers (one
    event pair spanning every kernel of the invoker).
    """
    bound = [
        (
            KernelLauncher.from_artifact(artifact),
            LaunchConfig(grid=grid, block=block),
            args,
        )
        for artifact, grid, block, args in steps
    ]
    last = len(bound) - 1

    def chain(calls):
        if len(calls) == 1:
            return calls[0]

        def run() -> None:
            for call in calls:
                call()

        return run

    if timing == "ext":

        def bind(start, stop):
            return chain(
                [
                    launcher.bind(
                        args,
                        config=config,
                        events=(start if i == 0 else None, stop if i == last else None),
                    )
                    for i, (launcher, config, args) in enumerate(bound)
                ]
            )

        samples = time_launches_ext(bind, warmup=warmup, iters=iters)
        return statistics.median(samples)
    call_once = chain(
        [launcher.bind(args, config=config) for launcher, config, args in bound]
    )

    if timing == "block":
        return time_launches(call_once, warmup=warmup, iters=iters)
    if timing == "hcbatch":
        return time_launches_hcbatch(call_once, warmup=warmup, iters=iters)
    if timing == "staged":
        samples = time_launches_staged(call_once, warmup=warmup, iters=iters)
        return statistics.median(samples)
    if timing == "direct":
        samples = time_launches_direct(call_once, warmup=warmup, iters=iters)
        return statistics.median(samples)
    raise ValueError(f"timing must be one of {NORM_TIMINGS}, got {timing!r}")


# --------------------------------------------------------------------- #
# Shared MIOpenDriver find-mode invocation
# --------------------------------------------------------------------- #
#
# One place to build a correct MIOpenDriver argv for a norm/batchnorm case,
# used by both norm_shard_worker.py (one case at a time, from a parsed
# MIOpenDriver file) and compare_norm_vs_miopen.py (a handful of hardcoded
# cases) -- previously each built its own argv, and the layernorm one passed
# a ``-X ROWSxCOLS`` flag MIOpenDriver's layernorm driver does not have
# (confirmed against a live MIOpenDriver: it takes ``-N``/``-W`` like any
# other 4D-tensor op, plus ``-L NW`` and a ``-C 0 -D 0 -H 0`` the NW layout
# requires explicitly, and a ``-o`` (``normalized_dim``) MIOpenDriver
# restricts to ``{0, 1}`` for that layout -- ``1`` is rocke's "reduce over
# cols" semantics), so layernorm MIOpen timing silently measured nothing.

MIOPEN_ENV_EXTRA = {"MIOPEN_FIND_MODE": "1", "MIOPEN_FIND_ENFORCE": "4"}
MIOPEN_BN_RE = re.compile(
    r"GPU Kernel Min Time Forward Batch Normalization Elapsed:\s*([0-9.]+)\s*ms"
)
MIOPEN_LN_RE = re.compile(
    r"GPU Kernel Time Forward LayerNorm Elapsed:\s*([0-9.]+)\s*ms"
)
# ``-F 0`` prints both lines (MIOpenDriver runs forward, then backward); a
# backward case must read this one, not the forward line above.
MIOPEN_LN_BWD_RE = re.compile(
    r"GPU Kernel Time Backward LayerNorm Elapsed:\s*([0-9.]+)\s*ms"
)


def miopen_binary() -> Optional[str]:
    """``MIOpenDriver`` resolved off ``PATH`` -- never a hardcoded install path
    (this repo's scripts must stay relocatable; see the rocke AGENTS.md
    cross-platform rule)."""
    return shutil.which("MIOpenDriver")


def miopen_argv(case: Any) -> List[str]:
    """MIOpenDriver subcommand + flags (everything after the binary) for *case*.

    *case* is anything exposing ``family`` (``"bnorm"``/``"lnorm"``),
    ``dims_dict``, ``dtype`` and ``mode`` -- a
    :class:`~benchmarks.common.parse_norm_miopen.ParsedCase`, or an
    equivalent ad hoc object for a hardcoded comparison case.
    """
    dtype_token = "fp16" if case.dtype == "fp16" else "bfp16"
    dims = case.dims_dict
    if case.family == "bnorm":
        forw = "2" if case.mode == "inference" else "1"
        save = "1" if case.mode == "training" else "0"
        return [
            f"bnorm{dtype_token}",
            "-F",
            forw,
            "-n",
            str(dims["n"]),
            "-c",
            str(dims["c"]),
            "-H",
            str(dims["h"]),
            "-W",
            str(dims["w"]),
            "-m",
            "1",
            "-r",
            "1",
            "-s",
            save,
            "-t",
            "1",
            "-w",
            "1",
            "-V",
            "0",
            "-i",
            "20",
        ]
    return [
        f"layernorm{dtype_token}",
        "-F",
        "0" if case.mode == "backward" else "1",
        "-N",
        str(dims["rows"]),
        "-C",
        "0",
        "-D",
        "0",
        "-H",
        "0",
        "-W",
        str(dims["cols"]),
        "-L",
        "NW",
        "-m",
        "1",
        "-o",
        "1",
        "-t",
        "1",
        "-w",
        "1",
        "-V",
        "0",
        "-i",
        "20",
    ]


def miopen_result_pattern(case: Any):
    if case.family == "bnorm":
        return MIOPEN_BN_RE
    return MIOPEN_LN_BWD_RE if case.mode == "backward" else MIOPEN_LN_RE


def run_miopen_find(case: Any, *, timeout: int = 120) -> Optional[float]:
    """MIOpenDriver find-mode GPU kernel time for *case*, in ms; ``None`` if
    unavailable (no ``MIOpenDriver`` on ``PATH``, a timeout, or no match in
    its output)."""
    binary = miopen_binary()
    if binary is None:
        return None
    argv = [binary, *miopen_argv(case)]
    env = dict(os.environ)
    env.update(MIOPEN_ENV_EXTRA)
    try:
        proc = subprocess.run(
            argv, env=env, capture_output=True, text=True, timeout=timeout
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    m = miopen_result_pattern(case).search(proc.stdout + "\n" + proc.stderr)
    return float(m.group(1)) if m else None


def add_fast_rank_args(parser) -> None:
    """Add ``--fast-rank`` and its tuning flags to a norm/batchnorm sweep's parser.

    Mirrors ``benchmark_direct_conv.py``'s/``benchmark_implicit_gemm_conv.py``'s
    ``--fast-rank*`` flags, minus ``--fast-rank-scratch`` (no workspace
    accounting in this family). Defaults come straight from
    :mod:`benchmarks.common.batched_timing` so the two sweeps stay consistent.
    """
    from benchmarks.common import batched_timing as bt

    parser.add_argument(
        "--fast-rank",
        action="store_true",
        help="rank candidates with one device drain per chunk instead of "
        "timing every one in full; only the best --fast-rank-finalists are "
        "then measured with the full --warmup/--iters protocol. Use when the "
        "candidate grid is large enough that per-candidate drains dominate "
        "the sweep (see benchmarks.common.batched_timing).",
    )
    parser.add_argument("--fast-rank-finalists", type=int, default=bt.DEFAULT_FINALISTS)
    parser.add_argument("--fast-rank-chunk", type=int, default=bt.DEFAULT_CHUNK)
    parser.add_argument("--fast-rank-warmup", type=int, default=bt.DEFAULT_PROBE_WARMUP)
    parser.add_argument("--fast-rank-iters", type=int, default=bt.DEFAULT_PROBE_ITERS)
    parser.add_argument("--fast-rank-primer", type=int, default=bt.DEFAULT_PRIMER)


# One already-compiled candidate ready to rank: a label for reporting, its
# artifact, launch grid/block, and the kernarg dict every candidate in a
# fast-rank call shares (same request shape, same buffers -- ranking times,
# it does not verify, so sharing input buffers across candidates is fine).
Plan = Tuple[str, Any, Tuple[int, int, int], Tuple[int, int, int], Any]


def rank_candidates(plans: Sequence[Plan], *, args: Any, timing: str) -> List[Any]:
    """Rank already-compiled ``plans`` with :mod:`benchmarks.common.batched_timing`.

    Mirrors ``benchmark_direct_conv.py``'s ``_fast_rank_plans``: every plan is
    probed with one device drain per chunk, the best ``--fast-rank-finalists``
    are kept, and only those are timed again with the caller's full
    ``--warmup``/``--iters`` under ``timing`` -- the same protocol
    :func:`time_candidate` uses, so a finalist's reported ``ms`` is directly
    comparable to a plain (non-ranked) sweep's. A plan the probe ranked out
    keeps no ``ms`` and is never reported as the best.

    Returns one :class:`~benchmarks.common.batched_timing.Ranked` per plan, in
    ``plans`` order (``ranked[i].index == i``).
    """
    from benchmarks.common import batched_timing

    n = len(plans)

    def make_run(i: int):
        _label, artifact, grid, block, call_args = plans[i]
        launcher = KernelLauncher.from_artifact(artifact)
        config = LaunchConfig(grid=grid, block=block)
        return launcher.bind(call_args, config=config)

    def on_probe(r) -> None:
        if r.failed:
            return
        label = plans[r.index][0]
        print(f"  [{r.index + 1}/{n}] probe {r.probe_ms:8.3f} ms  {label}", flush=True)

    # batched_timing ranks only its own protocols; a per-call protocol it
    # lacks ranks under staged, then re-times its finalists under the real one.
    ranked = batched_timing.rank(
        n,
        make_run,
        warmup=args.warmup,
        iters=args.iters,
        probe_warmup=args.fast_rank_warmup,
        probe_iters=args.fast_rank_iters,
        finalists=args.fast_rank_finalists,
        chunk=args.fast_rank_chunk,
        primer=args.fast_rank_primer,
        timing=timing if timing in batched_timing.TIMINGS else "staged",
        on_probe=on_probe,
    )
    if timing in PER_CALL_TIMINGS:
        for r in ranked:
            if r.ms is not None:
                _label, artifact, grid, block, call_args = plans[r.index]
                r.ms = time_candidate(
                    artifact,
                    grid=grid,
                    block=block,
                    args=call_args,
                    warmup=args.warmup,
                    iters=args.iters,
                    timing=timing,
                )
    n_probed = sum(1 for r in ranked if r.probe_ms is not None)
    n_final = sum(1 for r in ranked if r.is_finalist)
    print(
        f"  probe: {n_probed}/{n} timed, {n_final} finalist(s) measured in "
        f"full ({timing} timing)",
        flush=True,
    )
    return ranked
