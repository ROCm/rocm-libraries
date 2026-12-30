# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tile/pipeline sweep benchmark for implicit-GEMM convolution (gfx950, gfx1250).

Supports forward (NHWC × KYXC → NHWK), backward-weight (wgrad, dY × X → dW),
and backward-data (dgrad, dY × W → dX) directions.  Select with
``--direction fwd`` (default), ``--direction wgrad``, or ``--direction dgrad``.

Builds every valid combination of tile / warp / pipeline / epilogue parameters,
runs each on GPU, and reports the best configuration ranked by TFLOPS.

Swept dimensions:
  tile_m, tile_n : 16, 32, 64, 128, 256
  tile_k         : 16, 32, 64, 128
  warp_m, warp_n : 1, 2, 4, 8
  warp_tile_m == warp_tile_n : 16, 32
  pipeline       : mem, compv3, compv4, wavelet
  epilogue       : default, cshuffle

warp_tile_k is chosen as the largest valid K for the target MFMA atom
(same policy as bake_off_implicit_gemm.py).

Run (forward):
  python benchmark_implicit_gemm_conv.py \\
      --N 8 --Hi 56 --Wi 56 --C 64 --K 64 --Y 3 --X 3 \\
      --dtype fp16 --top 10

Run (wgrad):
  python benchmark_implicit_gemm_conv.py \\
      --direction wgrad \\
      --N 8 --Hi 56 --Wi 56 --C 64 --K 64 --Y 3 --X 3 \\
      --dtype fp16 --top 10

  # Run from bench_cases_conv.json or bench_cases_conv_bwd.json:
  python benchmark_implicit_gemm_conv.py --json-file bench_cases_conv.json
  python benchmark_implicit_gemm_conv.py --json-file bench_cases_conv_bwd.json

Shape / dtype parameters mirror bake_off_implicit_gemm.py exactly.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from dataclasses import replace as dc_replace
from typing import TYPE_CHECKING, List, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from rocke import KernelDef
    from rocke.helpers.compile import KernelArtifact

    from kernels.common.conv_implicit_gemm import ConvProblem
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

# hipDeviceAttributeMaxGridDimZ. Grouped wgrad puts groups*split_k on z, which
# is the only launch in this driver that can reach the limit. The z extent is
# a 16-bit field in the dispatch packet on every arch rocke targets, so this is
# an architectural constant rather than a per-device query.
_MAX_GRID_DIM_Z = 65535

# Suppress the "fell back to Python lowerer" warning — expected in environments
# where the C++ engine extension is not built.
os.environ.setdefault("ROCKE_CPP_QUIET_FALLBACK", "1")

# ---------------------------------------------------------------------------
# Swept parameter grids
#
# All axes are imported from the AOT cache grid (the CACHE_* of
# kernels.conv.aot_jobs) so the two stay in sync: a kernel found fastest
# by this JIT sweep will always have a cached counterpart that --run-from-cache
# can offer.
#
# gfx1250 extensions (tile=512, warp=16) go beyond what gfx950/942 can use
# and are defined locally; they are skipped automatically by the spec
# validators on other targets.
# ---------------------------------------------------------------------------

from benchmarks.common import batched_timing, conv_fill  # noqa: E402
from benchmarks.common.case_results import (  # noqa: E402
    ResultsWriter,
    add_results_arg,
    add_skip_measured_arg,
    measured_keys,
    same_results_file,
)
from benchmarks.common.early_stop import (  # noqa: E402
    EarlyStop,
    add_early_stop_arg,
    case_key,
)
from benchmarks.common.module_cache import add_module_cache_arg  # noqa: E402
from benchmarks.common.tf32_verify import (  # noqa: E402
    TF32_VERIFY_TOL,
    rank_verified,
    tf32_implies_verify,
)
from builders.common.conv_reference import (
    conv_dgrad_reference,
    conv_extents,
    conv_fwd_reference,
    conv_wgrad_reference,
)
from rocke.numeric import storage
from rocke.numeric.compare import peak_relative_error
from rocke.runtime.host_buffers import as_u8_buffer
from kernels.conv.aot_jobs import _AOT_ALIAS_PIPELINES  # noqa: E402
from kernels.conv.aot_jobs import (  # noqa: E402
    conv_data_spec,
    dtype_triple,
    storage_dtype,
)
from kernels.conv.aot_jobs import (  # noqa: E402
    CACHE_EPILOGUES as _EPILOGUES,
    CACHE_PIPELINES as _PIPELINES,
    CACHE_TILE_K as _TILE_K,
    CACHE_TILE_MN as _TILE_MN,
    CACHE_WARP_MN as _WARP_MN,
    CACHE_WARP_TILE_MN as _WARP_TILE_MN,
    CACHE_WGRAD_STREAMK_MODES as _STREAMK_MODES,
    CACHE_WGRAD_STREAMK_REDUCTIONS as _STREAMK_REDUCTIONS,
)

# gfx1250-only: wider CUs allow larger tiles and more warp concurrency.
_TILE_MN_GFX1250 = _TILE_MN + (512,)
_WARP_MN_GFX1250 = _WARP_MN + (16,)
# The async leg overrides spec.pipeline (SchedulePolicy.for_pipeline("async_dma"))
# and its K-loop branch ignores it, so one canonical value stands for all of
# _PIPELINES there. "mem" is the neutral one: no scheduling hints.
_ASYNC_PIPELINE = "mem"
# --poison-out: verification fills D with 0xFF bytes (NaN) rather than zero
# before an atomic launch, so a kernel that leaves outputs unwritten (dgrad
# zero residues) fails instead of passing on the zeros. Set from the CLI.
_POISON_OUT = False
# Split-K degrees swept when --split-k 0 (auto) is passed for wgrad.
# 384: the packed-atomic fp16 wgrad of the patch-embed 1x1 s2 rows (n128 112^2/128^2 C32 K224) is fastest there.
_SPLIT_K_AUTO = (384, 128, 64, 32, 16, 8, 4, 2, 1)
# The spec split_k that builds the wgrad split-K kernel. Any value > 1 builds
# the same kernel (the degree is a kernarg); this one is only its label.
_SPLIT_K_BUILD = 2
# Forces the degree of auto (-1) wgrad/dgrad requests: auto | off | <n>. The
# conv split-K resolver reads no environment; this benchmark maps the variable
# onto its explicit ``override`` argument.
_ENV_CONV_SPLIT_K = "ROCKE_CONV_SPLIT_K"
# A forward split only pays while the unsplit grid underfills the device: a
# degree whose grid would exceed this many workgroups is not offered (it also
# keeps large layers from timing hundreds of split candidates that cannot win).
_FWD_SPLIT_K_MAX_CTAS = 16384


def _conv_split_k_override() -> int | None:
    """``ROCKE_CONV_SPLIT_K`` as the resolver's ``override`` (None = auto)."""
    from kernels.common.conv_split_k import parse_split_k_override

    try:
        return parse_split_k_override(os.environ.get(_ENV_CONV_SPLIT_K))
    except ValueError as e:
        raise ValueError(f"{_ENV_CONV_SPLIT_K}: {e}") from None


# Data types the benchmark accepts (--dtype) ...
# tf32 = fp32 tensors with TF32 matrix-core math (identity triple
# tf32/tf32/fp32; see kernels.conv.aot_jobs.conv_data_spec).
_DTYPES = ("fp16", "bf16", "fp32", "tf32")
# ... and the ones --compile-all builds when --dtype names none (tf32 only
# by explicit --dtype tf32).
_COMPILE_DTYPES = ("fp16", "bf16")

# Group-merge degrees swept for depthwise wgrad and fwd. Powers of two only:
# the merged index math splits the reduction index with a mask and a shift
# (wgrad additionally uses an xor), and both gates enumerate the same set.
#
# Reaches 64 because that is what the fwd gate accepts. It is not free for
# wgrad: its merged block filters on ``Gm <= tile_m`` and ``Z*Y*X*Gm <= tile_n``,
# which rejects 32/64 for every filter bigger than 1x1 but does admit them on
# pointwise depthwise, so a wgrad 1x1 sweep grows. That is the intended
# behaviour -- the degrees were capped at 16 by nothing more than the fwd path
# not existing yet -- and ``--sample`` is the lever if the count bites.
_GROUP_MERGE_SWEEP = (2, 4, 8, 16, 32, 64)


# Analytic merge-degree model for depthwise fwd. It centres the sweep's
# per-tile degree window (_group_merge_window); it does not pick what ships --
# the AOT cache carries every admissible degree and the timed run chooses.
#
# The functional form is hand-derived from the four things that move when Gm
# changes -- K padding, A-load vector width, cache-line utilisation, and the
# CTA's A working set. Only the weights are fitted, by random search over a
# measured depthwise corpus (the objective is an argmin over degrees, so it is
# piecewise constant in the constants and has no gradient). The cost has no
# physical unit -- only ratios between degrees are compared -- so a constant's
# absolute magnitude says nothing about its influence. Scope: gfx950, forward;
# refit before relying on it elsewhere. Method and fitting tooling are described
# in library/builders/gfx950/conv_fwd/fwd_merged_groups_case_study.md.
_FWD_MERGE_DEGREES = (1, 2, 4, 8, 16, 32, 64)
_FWD_MERGE_CONSTS = (
    # Cost of issuing the A load per K step, divided by the achieved vector
    # width, so narrow loads cost more issue.
    0.014175,  # b_aload_issue
    # Weight of the DRAM bucket against the compute bucket.
    0.00030657,  # w_memory
    # Share of the W-direction halo reuse the cache actually delivers.
    0.4249,  # r_reuse
    # Per-CTA overhead no degree can avoid (launch, prologue, epilogue).
    1.9548e6,  # d_cta_fixed
    # Effective CTAs resident machine-wide; turns the CTA count into waves.
    558.42,  # cupar
    # Footprint scale of the per-CTA A working-set brake, in elements -- the
    # only term that argues against merging.
    130.64,  # c_footprint
    # Exponent on cache-line utilisation (partial lines also burn requests).
    2.7279,  # a_util
    # Exponent on the brake; above 1 it can overturn the halved CTA count.
    1.6812,  # q_brake
)
# Machine constants, not fitted: a 128-byte cache line, a 16-byte widest load.
_FWD_MERGE_LINE_BYTES = 128
_FWD_MERGE_VEC_BYTES = 16


def _fwd_merge_pick(
    groups: int,
    m: int,
    tile_m: int,
    tile_n: int,
    y: int,
    x: int,
    stride: int,
    esize: int = 2,
    tile_k: int = 64,
) -> int:
    """Merge degree the cost model prefers for one depthwise fwd geometry.

    Evaluates the cost at every admissible degree and returns the argmin; ties
    go to the smaller degree. Pointwise (``Y*X == 1``) returns 1, matching the
    emitter gate.
    """
    B, W, r, D, P, F, A, q = _FWD_MERGE_CONSTS
    if y * x <= 1:
        return 1
    m = max(int(m), 1)
    stride = max(int(stride), 1)
    tile_m = max(int(tile_m), 1)
    best, best_cost = 1, None
    for gm in _FWD_MERGE_DEGREES:
        if gm > tile_n or groups % gm != 0:
            continue
        ctas = -(-m // tile_m) * (groups // gm)
        kpad = tile_k * -(-(y * x * gm) // tile_k)
        vw = min(gm, _FWD_MERGE_VEC_BYTES // esize)
        u = min(1.0, gm * esize / _FWD_MERGE_LINE_BYTES)
        footprint = tile_m * y * x * gm * esize
        reuse = (1.0 + (x - 1) / stride) ** r
        compute = kpad * (1.0 + B / vw)
        memory = kpad * tile_m * esize * W / max(u**A * reuse, 1e-30)
        per_cta = (compute + memory) * (1.0 + footprint / F) ** q + D
        cost = math.ceil(ctas / P) * per_cta
        if best_cost is None or cost < best_cost * (1.0 - 1e-9):
            best, best_cost = gm, cost
    return best


def _group_merge_window(
    groups: int,
    m: int,
    tile_m: int,
    tile_n: int,
    radius: int,
    y: int,
    x: int,
    stride: int,
    esize: int = 2,
) -> tuple:
    """Merge degrees worth sweeping for one tile geometry.

    The full degree axis is a free cross-product: six degrees multiply the whole
    tile/warp/pipeline/epilogue grid. The cost model (:func:`_fwd_merge_pick`)
    already predicts where the optimum sits from the geometry, so the sweep only
    has to confirm that pick and its immediate neighbours, not rediscover the
    whole curve.

    So: centre a window of ``2 * radius + 1`` degrees on the model's pick for
    this geometry. ``radius = 0`` sweeps the pick alone; the default 1 brackets
    it on both sides, which is what lets the sweep still *disagree* with the policy
    (it can report that a neighbour won) rather than merely ratifying it.

    The window is taken over the degrees admissible for this geometry, not over
    ``_FWD_MERGE_DEGREES`` positions: ``G = 72`` admits only 2/4/8, and a window
    indexed on the raw list would spend two of its three slots on 16 and 32, which
    the gate rejects anyway. Clipping at both ends keeps the width at
    ``2 * radius + 1`` whenever that many degrees are admissible at all.

    Returns degrees in descending order. Empty when
    no degree is admissible -- the shape then sweeps unmerged only, which is what
    the emitter gate would force regardless.
    """
    admissible = [
        gm
        for gm in sorted(_GROUP_MERGE_SWEEP, reverse=True)
        if groups % gm == 0 and gm <= tile_n
    ]
    if not admissible:
        return ()
    pick = _fwd_merge_pick(groups, m, tile_m, tile_n, y, x, stride, esize)
    if pick <= 1:
        # The cost model prefers unmerged (or Y*X == 1, where merging buys
        # nothing). The gate still admits some degrees, and the sweep is where a
        # wrong pick should show up, so fall back to the smallest admissible
        # degrees rather than nothing.
        idx = len(admissible) - 1
    else:
        idx = admissible.index(pick) if pick in admissible else len(admissible) - 1
    width = 2 * radius + 1
    lo = max(0, min(idx - radius, len(admissible) - width))
    return tuple(admissible[lo : lo + width])


# Scratch replica counts swept when --ws-replicas 0 is passed. Powers of two
# because the Stage 1 slab pick is `blockIdx.z % R`; 1 is the degenerate
# no-replication case (one atomic target, Stage 2 collapses to a single load).
_WS_REPLICAS_SWEEP = (1, 2, 4, 8, 16, 32)


# ---------------------------------------------------------------------------
# Result record
# ---------------------------------------------------------------------------


class FwdCombo(NamedTuple):
    """One point in the forward sweep.

    Was a bare 8-tuple from ``itertools.product`` until ``group_merge`` was
    added. A NamedTuple for the reason :class:`WgradCombo` records below: two
    sites unpack this positionally, and a 9th field appended to a bare tuple
    breaks whichever one is not updated in the same change -- quietly, because
    the extra element only exists on the depthwise leg.

    ``group_merge`` is defaulted so every non-merged construction site stays
    correct without knowing the field is there.
    """

    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_mn: int
    pipeline: str
    epilogue: str
    # Conv groups folded into one GEMM tile. > 1 only for depthwise, where the
    # per-group channel count is 1 and every access would otherwise be scalar.
    group_merge: int = 1


class WgradCombo(NamedTuple):
    """One point in the wgrad sweep.

    A NamedTuple rather than a bare tuple because four sites unpack this and
    they have to agree: when ``async_dma`` was added as a plain 9th field the
    two-stage leg kept a stale 8-field unpack, and because that leg only runs
    when ``C/groups`` is odd, nothing in CI noticed until a depthwise shape
    reached it. A defaulted field cannot reproduce that -- callers that do not
    know about it still construct correctly.
    """

    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_mn: int
    pipeline: str
    epilogue: str
    async_dma: bool
    split_k: int
    # Conv groups merged into one workgroup. Only ever > 1 for depthwise, where
    # it is swept against the split-K instances rather than combined with them.
    group_merge: int = 1
    # Scratch replica slabs for the two-stage leg. 0 means "leave the instance
    # default"; the single-stage leg ignores it entirely (it writes dW with
    # 16-bit atomics and allocates no scratch), which is why the axis is only
    # expanded on the two-stage work list.
    ws_replicas: int = 0
    # Stream-K launch mode ("dp_sk" / "persistent") and reduction. "off" on
    # every other leg; the stream-K leg keeps split_k = 1 (stream-K owns K).
    streamk: str = "off"
    streamk_reduction: str = ""


class DgradCombo(NamedTuple):
    """One point in the dgrad sweep (:func:`build_dgrad_sweep_kernel`).

    ``split_k`` is a degree, 1 for none, or -1 for the split-K resolver's pick.
    """

    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_mn: int
    pipeline: str
    epilogue: str
    split_k: int


def dgrad_sweep_grid(split_k_values: tuple[int, ...]) -> list[DgradCombo]:
    """Every point of the dgrad sweep before ``--sample``: the product of the
    conv cache axes (tile_m and tile_n, tile_k, warp_m and warp_n,
    warp_tile_mn, pipeline, epilogue) and ``split_k_values``, in that order,
    kept where the warps fit inside the tile."""
    return [
        DgradCombo(*c)
        for c in itertools.product(
            _TILE_MN,
            _TILE_MN,
            _TILE_K,
            _WARP_MN,
            _WARP_MN,
            _WARP_TILE_MN,
            _PIPELINES,
            _EPILOGUES,
            split_k_values,
        )
        if c[3] * c[5] <= c[0] and c[4] * c[5] <= c[1]
    ]


@dataclass
class Result:
    kernel_name: str
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_tile_mn: int
    warp_tile_k: int
    pipeline: str
    epilogue: str
    split_k: int
    ms: float
    tflops: float
    gbps: float
    vec_a: int = 1
    vec_b: int = 1
    vec_c: int = 1
    # wgrad only: async_dma is a swept axis, so the ranked table has to
    # distinguish the two legs. False for fwd/dgrad, which do not sweep it.
    async_dma: bool = False
    passed: bool | None = None  # None when --verify was not requested
    two_stage: bool = False  # True when timed as Stage1+Stage2 deterministic pipeline
    # Conv groups merged per workgroup. > 1 only on the depthwise merged leg;
    # without it two rows differing only in Gm would be indistinguishable in
    # the ranked table and would collide in the prune key.
    group_merge: int = 1
    # Scratch replica slabs. Two-stage leg only; same indistinguishability
    # argument as group_merge -- an --ws-replicas sweep prints one row per R
    # and they must be tellable apart.
    ws_replicas: int = 0
    # Stream-K leg only: launch mode, reduction and the resolved CTA pool.
    streamk: str = "off"
    streamk_reduction: str = ""
    streamk_ctas: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _grid_for_spec(spec, p):
    """Derive the forward launch grid from spec and problem.

    Reads ``spec.grid_*`` rather than ``p`` directly, for the same reason
    :func:`_grid_for_wgrad_spec` does: under ``group_merge`` one workgroup owns
    ``Gm`` conv groups, so the GEMM-N extent is ``Gm x`` larger and there are
    ``Gm x`` fewer group slices. Taking either off the true problem is
    host/device divergence -- and a silent one, because the true ``N_gemm`` is 1
    on depthwise, so ``gx`` would stay 1 while the kernel writes ``Gm`` columns
    and ``Gm x`` redundant CTAs raced on the same outputs. All three are equal
    to the unmerged value when ``group_merge == 1``.
    """
    M = spec.grid_M
    N_gemm = spec.grid_N_gemm
    gx = (N_gemm + spec.tile_n - 1) // spec.tile_n
    gy = (M + spec.tile_m - 1) // spec.tile_m
    # grid_order="NM": x=N-tile, y=M-tile (mirrors bake_off_implicit_gemm)
    return (gx, gy, spec.grid_groups)


def _grid_for_wgrad_spec(spec, split_k: int):
    """Derive launch grid from wgrad spec and split-K degree.

    gx/gy tile the GEMM the tile actually covers (spec.grid_M/grid_N). The group
    index rides on block_id_z, giving z = grid_groups * split_k (== split_k for
    the ungrouped groups==1 path).

    grid_* rather than wg_* because a group-merged spec has one workgroup per Gm
    conv groups: the tile is Gm times larger and there are Gm times fewer of
    them. The two are equal whenever group_merge == 1.
    """
    tile_m, tile_n = spec.tile_m, spec.tile_n
    gx = (spec.grid_N + tile_n - 1) // tile_n
    gy = (spec.grid_M + tile_m - 1) // tile_m
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_launch_grid

    return wgrad_launch_grid(gx, gy, spec.problem.groups, spec.group_merge, split_k)


def sample_combos(combos: list, frac: float, seed: int) -> list:
    """A random subset of ``combos``, ``round(frac * len(combos))`` of them
    (at least 1), drawn by ``random.Random(seed).sample``: the ``--sample``
    rule of every sweep."""
    n = max(1, round(len(combos) * frac))
    rng = random.Random(seed)
    return rng.sample(combos, min(n, len(combos)))


# How many exact-tile combos _run_wgrad_sweep appends at most. These are
# appended after --sample, so they are never thinned; the cap is what keeps
# that from inflating a sampled run without bound.
_EXACT_TILE_CAP = 1200


def _wgrad_exact_tile_combos(
    wg_M: int,
    wg_N: int,
    wave_size: int,
    degrees_fn,
    legs,
    cap: int = _EXACT_TILE_CAP,
) -> list:
    """Tiles that cover the wgrad GEMM with no partial tile, plus their warps.

    ``_TILE_MN`` and ``_WARP_MN`` are power-of-two ladders. A wgrad GEMM's free
    dims are ``K`` and ``Z*Y*X*(C/groups)``, which routinely are not powers of
    two, so a tile off that ladder either wastes lanes on a partial tile or is
    not expressible at all -- and the wasted lanes are what decide the winner
    once the kernel is re-fetch bound, because tile area is the only lever on
    bytes-per-flop. Measured on gfx942: the best configurations found anywhere
    for the shapes checked used tile edges and a warp split that the cartesian
    grid cannot express at all, since ``_TILE_MN`` is powers of two and
    ``_WARP_MN`` has no odd entry above 1.

    Rather than widen the ladders -- which multiplies the whole grid and then
    hides the good points behind ``--sample`` -- this derives a small set from
    the actual GEMM dims. The call site appends it after sampling so it is
    always measured in full.

    Warp splits are enumerated, not taken from ``_WARP_MN``: the constraint is
    ``tile % (warps * warp_tile) == 0``, which admits splits the power-of-two
    ladder has no entry for. They are deliberately *not* ranked by block size
    -- both measured winners sat at a middling block, so a "widest first" cut
    drops exactly the configurations this function exists to reach.

    The pipeline axis is pinned instead, to ``basic`` and ``mem``: the full
    grid already sweeps pipelines thoroughly and they separated by very little
    at fixed geometry, so spending the budget there would buy nothing.
    Geometry is where the new information is.
    """
    if cap <= 0:
        return []

    def _divisors(n: int, lo: int, hi: int) -> list:
        return [d for d in range(lo, min(n, hi) + 1) if d % 16 == 0 and n % d == 0]

    pow2 = set(_TILE_MN)
    # Both dims >= 64: a tile thin in either direction has a low area-to-edge
    # ratio, which is the quantity this whole set is trying to raise.
    tiles = [
        (tm, tn)
        for tm in _divisors(wg_M, 64, 256)
        for tn in _divisors(wg_N, 64, 512)
        if not (tm in pow2 and tn in pow2) and tm * tn <= 98304
    ]
    grouped: dict = {}
    for tm, tn in tiles:
        for wt in _WARP_TILE_MN:
            if tm % wt or tn % wt:
                continue
            for wm in range(1, 9):
                if tm % (wm * wt):
                    continue
                for wn in range(1, 17):
                    if tn % (wn * wt):
                        continue
                    if not (256 <= wm * wn * wave_size <= 1024):
                        continue
                    for tk in _TILE_K:
                        key = (tm, tn, tk, wm, wn, wt)
                        variants = grouped.setdefault(key, [])
                        for pipe, adma in legs:
                            if adma or pipe not in ("basic", "mem"):
                                continue
                            for ep in _EPILOGUES:
                                for sk in degrees_fn(pipe, adma):
                                    variants.append(
                                        WgradCombo(
                                            tm, tn, tk, wm, wn, wt, pipe, ep, adma, sk
                                        )
                                    )
    # Round-robin across geometries so the cap keeps one variant of every
    # geometry before it keeps a second of any -- truncating a sorted-by-tile
    # list would spend the whole budget on the first few tiles.
    out: list = []
    depth = 0
    while True:
        layer = [v[depth] for v in grouped.values() if len(v) > depth]
        if not layer:
            break
        out.extend(layer)
        if len(out) >= cap:
            break
        depth += 1
    return out[:cap]


# Verify bounds on the peak-normalised error max|out-ref| / max(max|ref|, 1).
# TF32 has two rows, native (gfx942) and emulated (gfx950); both drivers take
# them from tf32_verify.TF32_VERIFY_TOL.
VERIFY_TOL = {
    "fp16": 5e-2,
    "bf16": 5e-2,
    "fp32": 1e-3,
    **TF32_VERIFY_TOL,
}


def _tf32_is_emulated(arch: str, op_id: "str | None" = None) -> bool:
    """Whether ``arch`` (or the atom ``op_id``) runs TF32 as bf16x3 emulation.

    ``op_id`` (the kernel's MMA atom) is authoritative; without it the
    catalog's 16x16 TF32 atom for ``arch`` decides
    (:func:`kernels.conv.direct_aot_jobs.tf32_is_emulated`).
    """
    from rocke.core.arch.target import emulated_tf32_operand_lens

    if op_id is not None:
        return emulated_tf32_operand_lens(op_id) is not None
    from kernels.conv.direct_aot_jobs import tf32_is_emulated

    return tf32_is_emulated(arch)


def verify_tol(compute_dtype: str, arch: str, op_id: "str | None" = None) -> float:
    """``--verify`` bound for a kernel whose A/B MMA inputs are ``compute_dtype``.

    Keyed on the compute dtype, not the storage dtype: an fp32 output of bf16
    MFMAs is only as accurate as bf16 math.
    """
    if compute_dtype == "tf32":
        key = "tf32_emulated" if _tf32_is_emulated(arch, op_id) else "tf32_native"
        return VERIFY_TOL[key]
    return VERIFY_TOL.get(compute_dtype, VERIFY_TOL["fp32"])


def _rank_results(results: list, what: str = "") -> "tuple[list, list]":
    """``(ranked, failed)``: results by TFLOPS, verify failures split off.

    The rule is :func:`tf32_verify.rank_verified`'s, shared with the direct
    driver.
    """
    return rank_verified(results, lambda r: r.tflops, lambda r: r.passed, what)


def verify_verdict(
    out_values: np.ndarray,
    ref_out: np.ndarray,
    *,
    compute_dtype: str,
    arch: str,
    ref_floor: float = 1.0,
    op_id: str | None = None,
) -> tuple[bool, float]:
    """``(passed, error)`` of ``--verify`` for an output against its float64
    reference: the peak-normalised error (:func:`peak_relative_error`, with the
    reference peak floored at ``ref_floor``) must be below
    :func:`verify_tol` of ``compute_dtype`` on ``arch``."""
    error = peak_relative_error(out_values, ref_out, floor=ref_floor)
    return error < verify_tol(compute_dtype, arch, op_id), error


# Byte the dX buffer is filled with before a dx_interior verify launch (every
# byte of it); an untouched voxel is told from a written one bytewise
# (:func:`_dxi_shell_bad`), so it holds for any dtype.
_DXI_SENTINEL_BYTE = 0x7F


def _dxi_shell_bad(out_host: np.ndarray, halo: np.ndarray, zero: bool) -> int:
    """Shell voxels (``halo`` mask) of a ``dx_interior`` launch's output that
    are wrong: not all-zero bytes (zero-fill), or (skip) not still holding the
    sentinel -- compared byte by byte, every byte ``_DXI_SENTINEL_BYTE``, so it
    holds in any dtype (the pattern is NaN in fp16)."""
    raw = np.ascontiguousarray(out_host).view(np.uint8)
    raw = raw.reshape(*out_host.shape, out_host.dtype.itemsize)
    if zero:
        return int(raw.any(-1)[halo].sum())
    return int((raw != _DXI_SENTINEL_BYTE).any(-1)[halo].sum())


def _verify_interior(
    *, rt, run, ident, problem, out_dev, out_t, out_dtype, ref_out, label, u8
) -> bool:
    """Verify a ``dx_interior`` dgrad launch against the full reference.

    dX is pre-filled with a sentinel. The voxels the interior launch computes
    (the interior; plus, for the x-halo kernels, the w columns of interior
    rows) are compared with the reference as ``_verify_kernel`` compares (peak
    normalised, 5e-2); every other voxel must still hold the sentinel (skip,
    ``dx_interior`` 1) or be exactly 0 (zero-fill, 2: the whole shell)."""
    from kernels.conv.conv_dgrad_interior import (
        DXI_ZERO,
        dx_interior_axes,
        dx_interior_writes_w,
        interior_mask_np,
        written_mask_np,
    )

    rt.memset(out_dev, _DXI_SENTINEL_BYTE, out_t.nbytes)
    run()
    out_host = np.empty_like(out_t)
    rt.memcpy_d2h(u8(out_host), out_dev, out_t.nbytes)
    out = storage.decode(out_host, out_dtype).astype(np.float64)
    keep_w = dx_interior_writes_w(ident)
    zero = ident.dx_interior == DXI_ZERO
    ax = dx_interior_axes(ident)
    comp = (
        interior_mask_np(problem, ax) if zero else written_mask_np(problem, keep_w, ax)
    )
    halo = ~comp
    ref_scale = max(float(np.abs(ref_out).max()), 1.0)
    diff = np.abs(out - ref_out)[comp]
    rel_err = float(diff.max() / ref_scale)
    n_bad = _dxi_shell_bad(out_host, halo, zero)
    ok = rel_err < 5e-2 and n_bad == 0
    status = (
        f"PASS (rel_err={rel_err:.2e}, max_abs={float(diff.max()):.2e}; "
        f"{int(comp.sum())} computed voxels, {int(halo.sum())} shell voxels "
        f"{'zero' if zero else 'untouched'})"
        if ok
        else f"FAIL(rel_err={rel_err:.2e}, shell voxels not {'zero' if zero else 'untouched'}: {n_bad})"
    )
    print(f"  verify {label}: {status}", flush=True)
    return ok


def _verify_kernel(
    *,
    rt,
    launcher=None,
    values: "dict | None" = None,
    grid: "tuple | None" = None,
    block: "tuple | None" = None,
    launch_fn=None,
    out_dev,
    out_t: np.ndarray,
    out_dtype: str,
    zero_init_out: bool,
    ref_out: np.ndarray,
    kernel_name: str,
    dump_fail: "str | None",
    extra_values: "dict | None" = None,
    u8,
    arch: str,
    compute_dtype: "str | None" = None,
    ref_floor: float = 1.0,
    op_id: "str | None" = None,
) -> bool:
    """Launch a kernel, compare against reference, optionally dump on failure.

    Parameters
    ----------
    out_t, out_dtype:
        A host array shaped and typed like the output (its storage dtype
        ``out_dtype``, see :mod:`rocke.numeric.storage`); the kernel's output
        is read back into a new array like it.
    ref_out:
        The float64 reference output.
    zero_init_out:
        Zero the output buffer before launching (required for split-K atomic
        accumulation; not needed for direct-store kernels).
    launch_fn:
        Optional callable that performs the full launch sequence in place of
        the single ``launcher(values, config=...)`` call below — e.g. a
        multi-kernel deterministic pipeline (two-stage wgrad: Stage1 GEMM →
        Stage2 reduce). It must clear its own scratch/output buffers, so pass
        ``zero_init_out=False`` alongside it. When given, ``launcher``,
        ``values``, ``grid``, and ``block`` are ignored.
    dump_fail:
        Directory path to dump tensors into on first failure, or ``None`` to
        just print the error.
    extra_values:
        Additional {name: array} values saved alongside out/ref/diff when
        ``dump_fail`` is set (e.g. the input values for wgrad).
    ref_floor:
        Floor of the reference peak in the error's denominator
        (:func:`conv_fill.ref_floor` of the direction; 1 for U(-1, 1) data).

    Returns
    -------
    tuple[bool, bool]
        ``(stop, passed)`` — ``stop`` is ``True`` if a dump was triggered and
        the sweep should abort; ``passed`` is ``True`` if the kernel output
        matched the reference within tolerance.
    """
    if zero_init_out:
        # --poison-out: fill with 0xFF instead, so a kernel that leaves output
        # elements unwritten (dgrad zero residues) fails verification.
        rt.memset(out_dev, 0xFF if _POISON_OUT else 0, out_t.nbytes)

    if launch_fn is not None:
        launch_fn()
    else:
        from rocke.runtime.launcher import LaunchConfig

        launcher(values, config=LaunchConfig(grid=grid, block=block, fence=True))

    out_host = np.empty_like(out_t)
    rt.memcpy_d2h(u8(out_host), out_dev, out_t.nbytes)
    out_values = storage.decode(out_host, out_dtype).astype(np.float64)
    diff = out_values - ref_out
    # Peak-normalised relative error: max|out-ref| / max(max|ref|, ref_floor).
    # Caveat: a large relative error on a small-magnitude weight can be masked
    # by the global-max denominator, and 5e-2 is fairly loose for bf16
    # reductions over K_wg ~ 25k.  A mean/L2 relative check or a tighter bf16
    # bound would catch subtler reduction bugs -- revisit when verify is
    # re-enabled after the fwd fixes in #9824.
    # Tolerance follows the *compute* dtype, not the storage dtype: an fp32 dW
    # holding the result of bf16 MFMAs is no more accurate than bf16 math, so
    # keying off out_dtype would apply the 1e-3 fp32 bound to a 16-bit result
    # and fail every kernel. compute_dtype is the A/B dtype when the caller
    # separates them; without it, fall back to the output dtype.
    if compute_dtype is None:
        compute_dtype = "fp16" if out_dtype in ("fp16", "bf16") else "fp32"
    passed, err = verify_verdict(
        out_values,
        ref_out,
        compute_dtype=compute_dtype,
        arch=arch,
        ref_floor=ref_floor,
        op_id=op_id,
    )
    # The achieved error is printed on a pass too: split-K reductions trade
    # accuracy for speed (a 16-bit atomic rounds every partial sum into the
    # output), and comparing them needs the number, not just the verdict.
    status = (
        f"PASS (rel_err={err:.2e}, max_abs={float(np.abs(diff).max()):.2e})"
        if passed
        else f"FAIL(rel_err={err:.2e})"
    )
    print(f"  verify {kernel_name}: {status}", flush=True)

    if not passed and dump_fail:
        import pathlib

        dump_dir = pathlib.Path(dump_fail)
        dump_dir.mkdir(parents=True, exist_ok=True)

        def _save(name, array):
            np.savetxt(
                dump_dir / f"{kernel_name}_{name}.txt",
                np.asarray(array).flatten(),
                fmt="%.6f",
            )

        _save("out", out_values)
        _save("ref", ref_out)
        _save("diff", diff)
        for name, extra_values in (extra_values or {}).items():
            _save(name, extra_values)

        max_idx = int(diff.argmax())
        unravel = np.unravel_index(max_idx, diff.shape)
        print(
            f"  [dump] saved to {dump_dir}/  "
            f"max_diff={err:.4e} at index {unravel} (flat {max_idx})\n"
            f"  [dump] out={float(out_values.flatten()[max_idx]):.6f}  "
            f"ref={float(ref_out.flatten()[max_idx]):.6f}",
            flush=True,
        )
        return True, False  # dump triggered → stop the sweep; kernel failed

    return False, passed


# ---------------------------------------------------------------------------
# MIOpen driver command parser
# ---------------------------------------------------------------------------

_MIOPEN_DTYPE_MAP = {
    "conv": "fp32",
    "convfp32": "fp32",
    "convfp16": "fp16",
    "convbfp16": "bf16",
    "convint8": "fp16",  # int8 not supported; fall back to fp16 and warn
}


def parse_json_case(entry: dict):
    """Parse a single JSON benchmark-case entry into a ``(ConvProblem, dtype)`` tuple.

    Supports entries from bench_cases_conv.json and bench_cases_conv_bwd.json.
    Fields: N, Cin, Cout, H, W, Kh, Kw, stride (int or [sH,sW]), pad (int or [pH,pW]),
    dilation (int or [dH,dW]), groups, dtype, math ("fp32" | "tf32"), layout,
    Di/D/Kd for 3-D.

    Raises ``ValueError`` for unsupported layouts (NCHW), op types, dtypes or
    math modes.
    """
    op = entry.get("op", "conv2d")
    layout = entry.get("layout", "NHWC").upper()

    if op not in ("conv2d", "conv3d", "conv1d"):
        raise ValueError(f"op={op!r} is not supported")

    dtype = entry.get("dtype", "fp16")
    if dtype not in ("fp16", "bf16", "fp32", "tf32"):
        raise ValueError(
            f"dtype={dtype!r} is not supported (only fp16, bf16, fp32, tf32)"
        )
    # TF32 is fp32 storage with a math mode: spelled "tf32", or "fp32" with
    # "math": "tf32" ("math": "fp32" is the IEEE default). A math field is
    # checked, not coerced: anything else, or one that contradicts the
    # dtype, is rejected rather than read as fp32.
    if "math" in entry:
        math_mode = entry["math"]
        if not isinstance(math_mode, str) or math_mode not in ("fp32", "tf32"):
            raise ValueError(
                f"math={math_mode!r} is not supported (only 'fp32' or 'tf32')"
            )
        if dtype not in ("fp32", "tf32") or (dtype == "tf32" and math_mode != "tf32"):
            raise ValueError(f"math={math_mode!r} does not apply to dtype={dtype!r}")
        dtype = math_mode

    from kernels.common.conv_implicit_gemm import ConvProblem

    def _scalar_or_pair(val, idx_h=0, idx_w=1):
        if isinstance(val, (list, tuple)):
            return int(val[idx_h]), int(val[idx_w])
        return int(val), int(val)

    if op == "conv1d":
        N = int(entry.get("N", 1))
        C = int(entry.get("Cin", entry.get("C", 1)))
        K = int(entry.get("Cout", entry.get("K", 1)))
        L = int(entry.get("L", 1))
        Kl = int(entry.get("Kl", 1))
        stride = int(entry.get("stride", 1))
        pad = int(entry.get("pad", 0))
        dilation = int(entry.get("dilation", 1))
        groups = int(entry.get("groups", 1))
        problem = ConvProblem(
            N=N,
            Hi=1,
            Wi=L,
            C=C,
            K=K,
            Y=1,
            X=Kl,
            sH=1,
            sW=stride,
            pH=0,
            pW=pad,
            dH=1,
            dW=dilation,
            groups=groups,
        )
        return problem, dtype

    if op == "conv3d":
        N = int(entry.get("N", 1))
        C = int(entry.get("Cin", entry.get("C", 1)))
        K = int(entry.get("Cout", entry.get("K", 1)))
        Di = int(entry.get("D", entry.get("Di", 1)))
        Hi = int(entry.get("H", entry.get("Hi", 1)))
        Wi = int(entry.get("W", entry.get("Wi", 1)))
        Kd = int(entry.get("Kd", entry.get("Z", 1)))
        Kh = int(entry.get("Kh", entry.get("Y", 1)))
        Kw = int(entry.get("Kw", entry.get("X", 1)))
        strides = entry.get("strides", entry.get("stride", 1))
        if isinstance(strides, (list, tuple)):
            sD, sH, sW = int(strides[0]), int(strides[1]), int(strides[2])
        else:
            sD = sH = sW = int(strides)
        pads_before = entry.get("pads_before", entry.get("pad", 0))
        if isinstance(pads_before, (list, tuple)):
            pD, pH, pW = int(pads_before[0]), int(pads_before[1]), int(pads_before[2])
        else:
            pD = pH = pW = int(pads_before)
        dilations = entry.get("dilations", entry.get("dilation", 1))
        if isinstance(dilations, (list, tuple)):
            dD, dH, dW = int(dilations[0]), int(dilations[1]), int(dilations[2])
        else:
            dD = dH = dW = int(dilations)
        groups = int(entry.get("groups", 1))
        problem = ConvProblem(
            N=N,
            Di=Di,
            Hi=Hi,
            Wi=Wi,
            C=C,
            K=K,
            Z=Kd,
            Y=Kh,
            X=Kw,
            sD=sD,
            sH=sH,
            sW=sW,
            pD=pD,
            pH=pH,
            pW=pW,
            dD=dD,
            dH=dH,
            dW=dW,
            groups=groups,
        )
        return problem, dtype

    # conv2d
    if layout not in ("NHWC", "NWC"):
        raise ValueError(
            f"layout={layout!r} is not supported; only NHWC/NWC inputs are accepted"
        )
    N = int(entry.get("N", 1))
    C = int(entry.get("Cin", entry.get("C", 1)))
    K = int(entry.get("Cout", entry.get("K", 1)))
    Hi = int(entry.get("H", entry.get("Hi", 1)))
    Wi = int(entry.get("W", entry.get("Wi", 1)))
    Kh = int(entry.get("Kh", entry.get("Y", 1)))
    Kw = int(entry.get("Kw", entry.get("X", 1)))

    stride = entry.get("stride", 1)
    sH, sW = _scalar_or_pair(stride)

    # Support both symmetric pad and pads_before/pads_after
    if "pads_before" in entry:
        pads_before = entry["pads_before"]
        pH = (
            int(pads_before[0])
            if isinstance(pads_before, (list, tuple))
            else int(pads_before)
        )
        pW = (
            int(pads_before[1])
            if isinstance(pads_before, (list, tuple))
            else int(pads_before)
        )
    else:
        pad = entry.get("pad", 0)
        pH, pW = _scalar_or_pair(pad)

    dilation = entry.get("dilation", 1)
    dH, dW = _scalar_or_pair(dilation)

    groups = int(entry.get("groups", 1))

    problem = ConvProblem(
        N=N,
        Hi=Hi,
        Wi=Wi,
        C=C,
        K=K,
        Y=Kh,
        X=Kw,
        sH=sH,
        sW=sW,
        pH=pH,
        pW=pW,
        dH=dH,
        dW=dW,
        groups=groups,
    )
    return problem, dtype


def parse_miopen_cmd(cmd: str, *, require_layout: bool = False):
    """Parse a MIOpenDriver command string into a ``(ConvProblem, dtype, forw)`` tuple.

    Accepts the full command line (including the binary path and driver name),
    e.g.::

        ./bin/MIOpenDriver convfp16 -n 8 -c 3 -H 224 -W 224 -k 64 \\
            -y 11 -x 11 -p 2 -q 2 -u 4 -v 4 -l 1 -j 1 -m conv -g 1 -F 1 \\
            -t 1 -in_layout=NHWC

    2-D (``-_ 2``, the default) NHWC/NWC and 3-D (``-_ 3``: ``-!`` depth,
    ``-@`` filter depth, ``-#`` depth stride, ``-$`` depth pad, ``-^`` depth
    dilation) NDHWC convolutions are supported; anything else raises
    ``ValueError``.

    ``dtype`` is ``"fp16"``, ``"bf16"``, ``"fp32"`` or ``"tf32"``: the plain
    fp32 driver (``conv``/``convfp32``) with ``-M 0`` (MIOpen's "use TF32 if possible" math
    type) is ``"tf32"``. ``-M`` has no effect on the 16-bit drivers, which
    MIOpen never runs as TF32. ``forw`` is the raw MIOpenDriver ``-F`` value
    (1=fwd, 2=bwd_data, 4=bwd_weight, 0=all).

    MIOpen's default layout is NCHW/NCDHW, which this benchmark does not run.
    A command without ``-I``/``--in_layout`` is read as channels-last with a
    warning, or rejected with ``require_layout=True``.
    """
    import shlex

    tokens = shlex.split(cmd)

    # Strip binary path (anything before the driver keyword).
    driver_kw = None
    driver_idx = None
    for i, t in enumerate(tokens):
        # The driver keyword precedes every flag; stop at the first flag so a
        # flag *value* (e.g. the "conv" in "-m conv") is never taken for it.
        if t.startswith("-"):
            break
        key = t.split("/")[-1].lower()
        if key in _MIOPEN_DTYPE_MAP:
            driver_kw = key
            driver_idx = i
            break
    if driver_kw is None:
        raise ValueError(
            f"No MIOpenDriver keyword found in command "
            f"(expected one of: {list(_MIOPEN_DTYPE_MAP)})"
        )
    dtype = _MIOPEN_DTYPE_MAP[driver_kw]
    if driver_kw == "convint8":
        print(
            f"[warn] convint8 is not supported by this benchmark; " f"treating as fp16",
            file=sys.stderr,
        )

    # Re-parse the tokens after the driver keyword using argparse. Each flag
    # takes its short form, the legacy ``--<short>`` spelling and MIOpenDriver's
    # own long name.
    # No abbreviations: ``-i 10`` (iterations) would otherwise match
    # ``-in_layout``.
    sub = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    sub.add_argument("-n", "--n", "--batchsize", dest="N", type=int, default=1)
    sub.add_argument("-c", "--c", "--in_channels", dest="C", type=int, default=1)
    sub.add_argument("-H", "--H", "--in_h", dest="Hi", type=int, default=1)
    sub.add_argument("-W", "--W", "--in_w", dest="Wi", type=int, default=1)
    sub.add_argument("-k", "--k", "--out_channels", dest="K", type=int, default=1)
    sub.add_argument("-y", "--y", "--fil_h", dest="Y", type=int, default=1)
    sub.add_argument("-x", "--x", "--fil_w", dest="X", type=int, default=1)
    sub.add_argument("-p", "--p", "--pad_h", dest="pH", type=int, default=0)
    sub.add_argument("-q", "--q", "--pad_w", dest="pW", type=int, default=0)
    sub.add_argument("-u", "--u", "--conv_stride_h", dest="sH", type=int, default=1)
    sub.add_argument("-v", "--v", "--conv_stride_w", dest="sW", type=int, default=1)
    sub.add_argument("-l", "--l", "--dilation_h", dest="dH", type=int, default=1)
    sub.add_argument("-j", "--j", "--dilation_w", dest="dW", type=int, default=1)
    sub.add_argument("-g", "--g", "--group_count", dest="groups", type=int, default=1)
    sub.add_argument("-F", "--F", "--forw", dest="forw", type=int, default=1)
    # 3-D (-_ 3); defaults are MIOpenDriver's.
    sub.add_argument("-!", "--in_d", dest="Di", type=int, default=32)
    sub.add_argument("-@", "--fil_d", dest="Z", type=int, default=3)
    sub.add_argument("-#", "--conv_stride_d", dest="sD", type=int, default=1)
    sub.add_argument("-$", "--pad_d", dest="pD", type=int, default=0)
    sub.add_argument("-^", "--dilation_d", dest="dD", type=int, default=1)
    sub.add_argument(
        "-I", "-in_layout", "--in_layout", dest="in_layout", type=str, default=None
    )
    sub.add_argument(
        "-f", "-fil_layout", "--fil_layout", dest="fil_layout", type=str, default=None
    )
    sub.add_argument(
        "-O", "-out_layout", "--out_layout", dest="out_layout", type=str, default=None
    )
    # 0 = TF32 if possible, 1 = IEEE (MIOpenDriver's default).
    sub.add_argument("-M", "--math_type", dest="math_type", type=int, default=1)
    # Ignored flags — consumed to avoid parse errors.
    sub.add_argument("-m", "--m", "--mode", dest="_mode", type=str, default="conv")
    sub.add_argument("-t", "--t", "--time", dest="_time", type=int, default=0)
    sub.add_argument("-V", "--V", "--verify", dest="_verify", type=int, default=1)
    sub.add_argument("-i", "--iter", dest="_iter", type=int, default=10)
    sub.add_argument(
        "-_", "--_", "--spatial_dim", dest="spatial_dim", type=int, default=2
    )

    miopen_args, _ = sub.parse_known_args(tokens[driver_idx + 1 :])

    if _MIOPEN_DTYPE_MAP[driver_kw] == "fp32" and miopen_args.math_type == 0:
        dtype = "tf32"

    spatial = miopen_args.spatial_dim
    if spatial not in (2, 3):
        raise ValueError(f"-_ {spatial}: only 2-D and 3-D convolutions are supported")
    is_3d = spatial == 3
    accepted = ("NDHWC",) if is_3d else ("NHWC", "NWC")
    if miopen_args.in_layout is None:
        msg = (
            "no -I/--in_layout given: MIOpenDriver defaults to "
            f"{'NCDHW' if is_3d else 'NCHW'}, this benchmark runs "
            f"{accepted[0]}"
        )
        if require_layout:
            raise ValueError(msg)
        print(f"[warn] {msg}; reading the shape as {accepted[0]}", file=sys.stderr)
    for name in ("in_layout", "fil_layout", "out_layout"):
        layout = getattr(miopen_args, name)
        if layout is not None and layout.upper() not in accepted:
            raise ValueError(
                f"{name} {layout!r} is not supported; only "
                f"{'/'.join(accepted)} is accepted for a "
                f"{'3-D' if is_3d else '2-D'} convolution"
            )

    from kernels.common.conv_implicit_gemm import ConvProblem

    depth = (
        dict(
            Di=miopen_args.Di,
            Z=miopen_args.Z,
            sD=miopen_args.sD,
            pD=miopen_args.pD,
            dD=miopen_args.dD,
        )
        if is_3d
        else {}
    )
    problem = ConvProblem(
        N=miopen_args.N,
        Hi=miopen_args.Hi,
        Wi=miopen_args.Wi,
        C=miopen_args.C,
        K=miopen_args.K,
        Y=miopen_args.Y,
        X=miopen_args.X,
        sH=miopen_args.sH,
        sW=miopen_args.sW,
        pH=miopen_args.pH,
        pW=miopen_args.pW,
        dH=miopen_args.dH,
        dW=miopen_args.dW,
        groups=miopen_args.groups,
        **depth,
    )
    return problem, dtype, miopen_args.forw


# ---------------------------------------------------------------------------
# CK Profiler comparison
# ---------------------------------------------------------------------------

_CK_DTYPE_STR = {"fp32": "fp32", "fp16": "fp16", "bf16": "bfp16"}

# MIOpenDriver -F flag → rocke direction string.  Values 0/3/5/6 run multiple
# passes; we expand them at the call site.
_FORW_TO_DIRECTIONS: dict[int, list[str]] = {
    0: ["fwd", "dgrad", "wgrad"],
    1: ["fwd"],
    2: ["dgrad"],
    3: ["fwd", "dgrad"],
    4: ["wgrad"],
    5: ["fwd", "wgrad"],
    6: ["dgrad", "wgrad"],
}


def _run_ckprofiler(
    problem, dtype: str, ckprofiler: str, converter_script: str, forw: int, verify: int
) -> "list[dict]":
    """Delegate to convert_miopen_driver_to_profiler.py for the given ConvProblem.

    Builds a synthetic args namespace that mirrors what the converter script's
    argparse produces, then calls its init_const_args / run_ck_profiler functions
    directly — no logic is duplicated here.

    ``forw`` follows MIOpenDriver -F convention:
      0 fwd+bwd_data+bwd_weight   1 fwd   2 bwd_data   4 bwd_weight
      3 fwd+bwd_data   5 fwd+bwd_weight   6 bwd_data+bwd_weight

    Returns a list of dicts with keys ``direction``, ``ms``, ``tflops``, ``gbps``
    parsed from ckProfiler's "Best Perf:" output lines.
    """
    import importlib.util
    import subprocess
    import types

    ck_dtype_str = _CK_DTYPE_STR.get(dtype)
    if ck_dtype_str is None:
        print(
            f"[ckprofiler] dtype={dtype!r} is not supported by ckProfiler; skipping",
            file=sys.stderr,
        )
        return []

    # Load the converter script as a module without executing its __main__ block.
    spec = importlib.util.spec_from_file_location("_ck_converter", converter_script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    p = problem

    # Build a namespace that matches the attributes the converter's argparse produces.
    ck_args = types.SimpleNamespace(
        ck_profiler_cmd=ckprofiler,
        data_type=ck_dtype_str,
        in_layout="NHWC" if not p.is_3d else "NDHWC",
        spatial_dim=3 if p.is_3d else 2,
        batchsize=p.N,
        in_channels=p.C,
        out_channels=p.K,
        group_count=p.groups,
        in_h=p.Hi,
        in_w=p.Wi,
        fil_h=p.Y,
        fil_w=p.X,
        conv_stride_h=p.sH,
        conv_stride_w=p.sW,
        pad_h=p.pH,
        pad_w=p.pW,
        dilation_h=p.dH,
        dilation_w=p.dW,
        # 3-D fields
        in_d=p.Di if p.is_3d else 1,
        fil_d=p.Z if p.is_3d else 1,
        conv_stride_d=p.sD if p.is_3d else 1,
        pad_d=p.pD if p.is_3d else 0,
        dilation_d=p.dD if p.is_3d else 1,
        forw=forw,
        verify=verify,
        time=1,
        instance=-1,
        list_instances=False,
    )

    # Patch run_ck_profiler_cmd to capture stdout while still printing it.
    # ckProfiler (grouped_conv) prints:
    #   Best configuration parameters:
    #   name: ...
    #   avg_time: <ms>
    #   tflops: <tflops>
    #   GB/s: <gbps>
    _best_cfg_re = re.compile(
        r"Best configuration parameters:.*?avg_time:\s*([\d.]+).*?tflops:\s*([\d.]+).*?GB/s:\s*([\d.]+)",
        re.DOTALL,
    )
    # Also accept the compact single-line format used by other CK profilers:
    #   Best Perf: <ms> ms, <tflops> TFlops, <gbps> GB/s
    _best_perf_re = re.compile(
        r"Best Perf:\s*([\d.]+)\s*ms,\s*([\d.]+)\s*TFlops,\s*([\d.]+)\s*GB/s"
    )
    captured_rows: list[dict] = []
    _orig_run_cmd = mod.run_ck_profiler_cmd

    def _patched_run_cmd(cmd):
        print("ckProfiler command:")
        print(" ".join(cmd))
        result = subprocess.run(
            cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        output = result.stdout + result.stderr
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        # Infer direction from the op name embedded in the command.
        direction = "fwd"
        for token in cmd:
            if "bwd_weight" in token:
                direction = "wgrad"
                break
            if "bwd_data" in token:
                direction = "bwd_data"
                break
        for m in _best_cfg_re.finditer(output):
            captured_rows.append(
                {
                    "direction": direction,
                    "ms": float(m.group(1)),
                    "tflops": float(m.group(2)),
                    "gbps": float(m.group(3)),
                }
            )
        for m in _best_perf_re.finditer(output):
            captured_rows.append(
                {
                    "direction": direction,
                    "ms": float(m.group(1)),
                    "tflops": float(m.group(2)),
                    "gbps": float(m.group(3)),
                }
            )

    mod.run_ck_profiler_cmd = _patched_run_cmd
    try:
        mod.init_const_args(ck_args)
        # init_const_args overwrites ck_profiler_cmd with a hardcoded relative
        # path ("../build/bin/ckProfiler"); restore the user-supplied binary.
        ck_args.ck_profiler_cmd = ckprofiler
        mod.run_ck_profiler(ck_args)
    finally:
        mod.run_ck_profiler_cmd = _orig_run_cmd

    return captured_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tile/pipeline sweep benchmark for implicit-GEMM conv (fwd + wgrad)"
    )
    parser.add_argument(
        "--direction",
        default=None,
        choices=["fwd", "wgrad", "dgrad"],
        help="convolution direction: forward (fwd), backward-weight (wgrad), or backward-data (dgrad) (default: fwd). With --compile-all: build only this direction (default: all three).",
    )
    parser.add_argument(
        "--arch",
        default="gfx950",
        help="gfx target (gfx942, gfx950, gfx1250, ...) (default: gfx950)",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=_DTYPES,
        help="data type (default: fp16). tf32 = fp32 tensors, TF32 matrix-core "
        "math. --compile-all builds the cache for fp16 and bf16 unless --dtype "
        "names one.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=10,
        help="print top-N results ranked by TFLOPS (default: 10)",
    )
    parser.add_argument(
        "--warmup", type=int, default=3, help="warmup iterations (default: 3)"
    )
    add_early_stop_arg(parser)
    batched_timing.add_timing_arg(parser)
    batched_timing.add_hip_device_flags_arg(parser)
    parser.add_argument(
        "--iters", type=int, default=10, help="timed iterations (default: 10)"
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help=(
            "number of parallel compile workers (default: 1, serial). "
            "Uses multiprocessing (ProcessPoolExecutor) so each worker runs "
            "libamd_comgr in its own process, bypassing the GIL. "
            "Set to 0 to use one worker per CPU (os.cpu_count()), but no more "
            f"than one per {_ITEMS_PER_AUTO_WORKER} kernels to build."
        ),
    )
    parser.add_argument(
        "--all-vector-sizes",
        action="store_true",
        dest="all_vector_sizes",
        help="--run-from-cache: run every cached vector-width combination. By "
        "default only kernels using the widest widths the problem admits are "
        "run (one combination per configuration; configurations whose tile "
        "cannot reach those widths are skipped).",
    )
    parser.add_argument(
        "--deterministic",
        nargs="?",
        const="any",
        default=None,
        choices=["any", "f32"],
        help="--run-from-cache, opt-in: offer only kernels and launches whose "
        "reduction is bitwise deterministic (no atomics into the output or "
        "into order-dependent scratch; benchmarks/common/det_classify.py, "
        "conservative). 'f32' also drops reductions whose partial sums are "
        "rounded below f32 (bf16 scratch slabs).",
    )
    parser.add_argument(
        "--pins",
        default=None,
        metavar="JSON",
        help="--run-from-cache, opt-in: a pins file (derive_conv_pins.py: case "
        "-> kernel label [@split_k=...]). A pinned case offers only its pinned "
        "kernel at its pinned launch -- a dispatch table rather than a sweep; "
        "unpinned cases sweep as usual. The pinned launch (split-K degree) is "
        "honoured with --fast-rank; the serial path runs the pinned kernel at "
        "its usual degrees.",
    )
    parser.add_argument(
        "--sample",
        type=float,
        default=None,
        metavar="FRAC",
        help=(
            "randomly sample FRAC of the candidate combinations before sweeping "
            "(e.g. 0.1 for ~10%%). Uses a fixed seed (--seed) for reproducibility."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RNG seed used by --sample (default: 0)",
    )
    parser.add_argument(
        "--exact-tiles",
        type=int,
        default=_EXACT_TILE_CAP,
        metavar="N",
        help=(
            "wgrad only: cap on the exact-tile combos appended to the sweep -- "
            "tiles derived from the GEMM dims that divide them with no partial "
            "tile, which the power-of-two ladders cannot express. Appended "
            "after --sample so they are never thinned. 0 disables "
            f"(default: {_EXACT_TILE_CAP})"
        ),
    )
    parser.add_argument(
        "--group-merge-window",
        type=int,
        default=1,
        dest="group_merge_window",
        metavar="RADIUS",
        help=(
            "depthwise fwd only: sweep only the merge degrees within RADIUS of "
            "the cost model's pick for each tile geometry, instead of "
            "all of %(sweep)s. RADIUS=0 sweeps the pick alone, 1 (default) "
            "brackets it on both sides so the sweep can still report that a "
            "neighbour beat the pick, -1 restores the exhaustive degree axis. "
            "Sweeping the degree as a free cross-product multiplies the whole "
            "tile/warp/pipeline grid by the size of the degree axis."
        ).replace("%(sweep)s", str(list(_GROUP_MERGE_SWEEP))),
    )
    parser.add_argument(
        "--unmerged-frac",
        type=float,
        default=0.10,
        dest="unmerged_frac",
        metavar="FRAC",
        help=(
            "depthwise fwd only: fraction of the unmerged (Gm=1) combos to keep "
            "(default: 0.10). On depthwise the unmerged leg is a baseline rather "
            "than the expected winner, and it is the slower leg to compile "
            "(scalar activation loads), so sampling it keeps the sweep short. "
            "Use 1.0 to restore the exhaustive baseline. Seeded by --seed."
        ),
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify every kernel against a float64 reference; ranking skips failures",
    )
    parser.add_argument(
        "--dump-fail",
        default=None,
        metavar="PATH",
        dest="dump_fail",
        help=(
            "on the first verify FAIL, save kernel output, reference, and "
            "abs-diff tensors to PATH/{kernel_name}_{out,ref,diff}.txt and stop "
            "the sweep. Implies --verify."
        ),
    )
    rank_grp = parser.add_argument_group(
        "Fast ranking (AOT --run-from-cache only)",
        "Time every cached kernel in batches between two device drains, then "
        "spend the full --warmup/--iters only on the best few. Replaces "
        "--early-stop and --split-k-prune for the run; --early-stop-record "
        "still gets the case's best time. Stream-K kernels keep the per-kernel "
        "path: their workspace contract is per launch config.",
    )
    rank_grp.add_argument(
        "--fast-rank",
        action="store_true",
        dest="fast_rank",
        help="probe every cached kernel with a batched 1+N launch round and "
        "measure only the finalists in full. --verify then checks the "
        "finalists rather than every kernel.",
    )
    rank_grp.add_argument(
        "--fast-rank-finalists",
        type=int,
        default=batched_timing.DEFAULT_FINALISTS,
        dest="fast_rank_finalists",
        metavar="N",
        help=f"kernels carried from the probe into the full-fidelity round "
        f"(default: {batched_timing.DEFAULT_FINALISTS}). This also caps the "
        f"ranked table.",
    )
    rank_grp.add_argument(
        "--fast-rank-chunk",
        type=int,
        default=batched_timing.DEFAULT_CHUNK,
        dest="fast_rank_chunk",
        metavar="N",
        help=f"kernels timed between two device drains "
        f"(default: {batched_timing.DEFAULT_CHUNK})",
    )
    rank_grp.add_argument(
        "--fast-rank-scratch",
        type=int,
        default=2048,
        dest="fast_rank_scratch",
        metavar="MiB",
        help="device scratch the probe may hold before it closes a chunk "
        "(default: 2048). Only two-stage wgrad allocates enough for this to "
        "bite; fwd allocates none at all.",
    )
    rank_grp.add_argument(
        "--fast-rank-warmup",
        type=int,
        default=batched_timing.DEFAULT_PROBE_WARMUP,
        dest="fast_rank_warmup",
        metavar="N",
        help=f"probe warmup launches per kernel, covering its cold code object "
        f"and scratch (default: {batched_timing.DEFAULT_PROBE_WARMUP})",
    )
    rank_grp.add_argument(
        "--fast-rank-iters",
        type=int,
        default=batched_timing.DEFAULT_PROBE_ITERS,
        dest="fast_rank_iters",
        metavar="N",
        help=f"probe timed launches per kernel "
        f"(default: {batched_timing.DEFAULT_PROBE_ITERS})",
    )
    rank_grp.add_argument(
        "--fast-rank-recheck",
        type=int,
        default=0,
        dest="fast_rank_recheck",
        metavar="N",
        help="opt-in (staged timing): re-time the best N finalists in "
        "interleaved rounds (median over all their samples) and rank by that; "
        "the other finalists are scaled to the same clock footing (default: 0, off)",
    )
    rank_grp.add_argument(
        "--fast-rank-reprobe",
        type=int,
        default=0,
        dest="fast_rank_reprobe",
        metavar="K",
        help="opt-in: probe the best K candidates a second time in reverse "
        "order and keep the lower probe of the two (default: 0, off)",
    )
    rank_grp.add_argument(
        "--fast-rank-reprobe-staged",
        action="store_true",
        dest="fast_rank_reprobe_staged",
        help="with --fast-rank-reprobe: the second probe uses staged samples "
        "(the reported protocol) and replaces the block probe",
    )
    rank_grp.add_argument(
        "--fast-rank-interleave",
        type=int,
        default=0,
        dest="fast_rank_interleave",
        metavar="R",
        help="opt-in (staged): time the finalists in R interleaved rounds "
        "(ceil(--iters / R) samples per visit) instead of one block each "
        "(default: 0, off)",
    )
    rank_grp.add_argument(
        "--fast-rank-recheck-rounds",
        type=int,
        default=5,
        dest="fast_rank_recheck_rounds",
        metavar="R",
        help="interleaved rounds of --fast-rank-recheck (default: 5)",
    )
    rank_grp.add_argument(
        "--fast-rank-recheck-iters",
        type=int,
        default=4,
        dest="fast_rank_recheck_iters",
        metavar="K",
        help="kept staged samples per candidate per round (default: 4)",
    )
    rank_grp.add_argument(
        "--fast-rank-recheck-window",
        type=float,
        default=0.0,
        dest="fast_rank_recheck_window",
        metavar="F",
        help="only finalists within this fraction of the best round-2 time "
        "are re-timed (default: 0 = the best N regardless)",
    )
    rank_grp.add_argument(
        "--fast-rank-primer",
        type=int,
        default=batched_timing.DEFAULT_PRIMER,
        dest="fast_rank_primer",
        metavar="N",
        help=f"launches issued before the first measured chunk of a case, to "
        f"bring the device's clocks up so the kernels probed first are not "
        f"measured at idle clocks (default: {batched_timing.DEFAULT_PRIMER})",
    )

    add_results_arg(
        parser.add_argument_group(
            "Per-case results (AOT --run-from-cache only)",
            "A machine-readable row per case, which benchmark_conv_compare.py "
            "merges with the direct-conv sweep's and run_conv_shards.py "
            "concatenates across cards.",
        ),
        merged=False,
    )
    add_skip_measured_arg(parser)

    add_module_cache_arg(
        parser.add_argument_group(
            "Loaded binaries (AOT --run-from-cache only)",
            "A cached binary is shape-generic, so its HIP module is loaded "
            "once per run instead of once per case.",
        )
    )

    parser.add_argument(
        "--debug-init",
        nargs="?",
        const=1.0,
        default=None,
        type=float,
        dest="debug_init",
        metavar="VALUE",
        help=(
            "initialise X and dY (wgrad) / A and B (fwd) to a constant value "
            "instead of random. Defaults to 1.0 when given without a value. "
            "With ones the expected dW[k,y,x,c] = N * valid_spatial_count(y,x) "
            "— a simple integer pattern easy to verify by eye or compare exactly."
        ),
    )
    parser.add_argument(
        "--split-k",
        type=int,
        default=-1,
        dest="split_k",
        metavar="N",
        help=(
            "wgrad split-K degree (and the forward one, for the cached "
            "split-K forward binaries): "
            "0 = sweep the degrees of --split-k-degrees plus the one the "
            "split-K resolver picks for each kernel, "
            "1 = disabled, "
            ">1 = fixed degree, "
            "-1 = auto (the split-K resolver, per kernel; the benchmark "
            "resolves it for the CU count of the device being timed, while "
            "the builders and conv dispatch resolve for the arch's default "
            "part, so on a part with fewer CUs the two can differ; the "
            "cached atomic forward split, "
            "split_tail and stream-K / hybrid binaries have no forward cost "
            "model, so for them -1 sweeps as 0 does). "
            "Applies to --run-from-cache too, where the degree is a kernarg "
            "and the cached binary is launched at whichever degree this "
            "selects; there 1 selects nothing, since the non-split-K kernel "
            "is a separate binary."
        ),
    )
    parser.add_argument(
        "--split-k-degrees",
        type=lambda v: tuple(int(x) for x in v.split(",") if x.strip()),
        default=_SPLIT_K_AUTO,
        dest="split_k_degrees",
        metavar="LIST",
        help=(
            "comma-separated split-K degrees swept by --split-k 0 and timed for "
            "each cached split-K binary under --run-from-cache (default: "
            "%(auto)s). The degree the split-K resolver picks is always added."
        ).replace("%(auto)s", ",".join(map(str, _SPLIT_K_AUTO))),
    )

    parser.add_argument(
        "--two-stage",
        default="auto",
        choices=["auto", "always", "never"],
        dest="two_stage",
        help=(
            "two-stage deterministic wgrad pipeline (Stage1 GEMM → workspace → Stage2 reduce), "
            "also for --run-from-cache: "
            "auto = two-stage only when C/groups is odd (where the packed atomic "
            "cannot be built), except under --run-from-cache, where the cached "
            "two-stage kernels always compete with the packed-atomic ones; "
            "always = time the two-stage kernels alongside the packed-atomic ones "
            "(nothing is dropped), so both split-K reductions compete; "
            "never = skip two-stage entirely (default: auto)"
        ),
    )

    parser.add_argument(
        "--ws-replicas",
        type=int,
        default=-1,
        dest="ws_replicas",
        metavar="R",
        help=(
            "two-stage scratch replica slabs (Stage 1 picks one with "
            "blockIdx.z %% R, Stage 2 folds all R): "
            "-1 = use the instance default (one point), "
            "0 = sweep all of %(sweep)s, "
            ">=1 = fixed count. Only affects the two-stage leg; the "
            "single-stage leg allocates no scratch."
        ).replace("%(sweep)s", str(list(_WS_REPLICAS_SWEEP))),
    )

    parser.add_argument(
        "--streamk",
        default="off",
        choices=["off", "dp_sk", "persistent", "all"],
        dest="streamk",
        help=(
            "wgrad stream-K kernels (gfx942/gfx950): off (default) = none; "
            "dp_sk / persistent = that launch mode; all = both. The JIT sweep "
            "adds a stream-K leg (default epilogue, split_k=1) over the "
            "--streamk-reductions; --compile-all adds the stream-K kernels to "
            "the cache; --run-from-cache runs the cached ones that match."
        ),
    )
    parser.add_argument(
        "--streamk-reductions",
        default=",".join(_STREAMK_REDUCTIONS),
        dest="streamk_reductions",
        metavar="LIST",
        help=(
            "comma-separated stream-K reductions to sweep with --streamk "
            "(default: %(default)s). 'atomic' accumulates into dW with f32 "
            "atomics, so it only applies when dW is fp32."
        ),
    )
    parser.add_argument(
        "--streamk-ctas",
        type=int,
        default=-1,
        dest="streamk_ctas",
        metavar="N",
        help=(
            "stream-K CTA pool, a launch parameter (default: -1 = the arch "
            "default: one CTA per CU for linear/tree, several per CU for "
            "workspace/atomic)."
        ),
    )

    parser.add_argument(
        "--csv-top",
        type=int,
        default=5,
        dest="csv_top",
        metavar="N",
        help=(
            "how many ranked results per case to write to --csv (default: 5, "
            "the long-standing hardcoded cap). Raise it to dump the whole "
            "sweep for offline analysis; the top-5 default keeps the CK "
            "comparison report short."
        ),
    )

    parser.add_argument(
        "--split-k-prune",
        type=float,
        default=None,
        dest="split_k_prune",
        metavar="PCT",
        help=(
            "Only effective with --split-k 0 (sweep) or --run-from-cache. "
            "If a kernel's TFLOPS at a given split-K degree drops by at least PCT%% "
            "relative to its best split-K seen so far, skip all remaining split-K "
            "degrees for that tile/warp/pipeline/epilogue configuration. "
            "With --run-from-cache a degree early-stopped after another was "
            "measured prunes the rest too. "
            "Example: --split-k-prune 15 prunes when performance drops by >=15%%."
        ),
    )

    parser.add_argument(
        "--csv",
        default=None,
        metavar="FILE",
        help=(
            "write combined rocke + ckProfiler results to FILE (CSV format). "
            "Each row is one rocke kernel; ck_tflops, ck_ms, ck_gbps, and "
            "speedup_rocke_vs_ck columns are populated when --ckprofiler is also set."
        ),
    )

    ck_grp = parser.add_argument_group(
        "ckProfiler comparison",
        "Run ckProfiler on the same conv problem(s) for side-by-side comparison "
        "via convert_miopen_driver_to_profiler.py. "
        "Uses --direction and --verify to control direction and verification. "
        "Requires a built ckProfiler binary.",
    )
    ck_grp.add_argument(
        "--ckprofiler",
        default=None,
        metavar="PATH",
        help="Path to the ckProfiler binary. When set, ckProfiler is run for each case "
        "before the rocke sweep.",
    )
    ck_grp.add_argument(
        "--ckprofiler-script",
        default=None,
        metavar="PATH",
        help="Path to convert_miopen_driver_to_profiler.py (default: auto-detected from CK repo).",
    )

    miopen_grp = parser.add_argument_group(
        "MIOpen input",
        "Load the conv problem from a MIOpenDriver command instead of explicit shape flags. "
        "When set, ConvProblem and dtype are derived from the command; "
        "--dtype / shape flags are ignored.",
    )
    miopen_grp.add_argument(
        "--miopen-cmd",
        default=None,
        metavar="CMD",
        help="MIOpenDriver command string, e.g. "
        '"./MIOpenDriver convfp16 -n 8 -c 64 -H 56 -W 56 -k 64 -y 3 -x 3 '
        '-p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -g 1 -F 1 -in_layout=NHWC"',
    )
    miopen_grp.add_argument(
        "--miopen-file",
        default=None,
        metavar="FILE",
        help="Path to a file containing one MIOpenDriver command per line; "
        "the benchmark is run once per line (blank lines and # comments ignored).",
    )

    json_grp = parser.add_argument_group(
        "JSON input",
        "Load benchmark cases from a JSON file (bench_cases_conv.json or "
        "bench_cases_conv_bwd.json). Each entry in the array becomes one sweep. "
        "When set, --dtype / shape flags and MIOpen flags are ignored.",
    )
    json_grp.add_argument(
        "--json-file",
        default=None,
        metavar="FILE",
        help="Path to a JSON file containing an array of benchmark case objects, "
        "e.g. bench_cases_conv.json or bench_cases_conv_bwd.json. "
        "Supported fields: N, Cin, Cout, H, W, Kh, Kw, stride, pad, dilation, "
        "groups, dtype, layout, op (conv2d/conv3d/conv1d). "
        "Entries with unsupported dtypes or layouts are skipped with a warning.",
    )
    json_grp.add_argument(
        "--json-filter-suite",
        default=None,
        metavar="SUITE",
        help='Only run JSON entries whose "suite" field matches SUITE '
        '(e.g. "regular", "extended").',
    )
    json_grp.add_argument(
        "--json-filter-priority",
        default=None,
        metavar="PRIORITY",
        help='Only run JSON entries whose "priority" field matches PRIORITY '
        '(e.g. "P0", "P1").',
    )
    json_grp.add_argument(
        "--start-from-case",
        default=None,
        metavar="CASE_ID",
        help='Skip all JSON entries before the one whose "case_id" matches CASE_ID '
        '(e.g. "G0028"). The matching entry and all following entries are run.',
    )

    conv = parser.add_argument_group("ConvProblem", "convolution shape parameters")
    conv.add_argument("--N", type=int, default=8, help="batch size")
    conv.add_argument("--Di", type=int, default=None, help="input depth (3-D only)")
    conv.add_argument("--Hi", type=int, default=56, help="input height")
    conv.add_argument("--Wi", type=int, default=56, help="input width")
    conv.add_argument("--C", type=int, default=64, help="input channels")
    conv.add_argument("--K", type=int, default=64, help="output channels / filters")
    conv.add_argument("--Z", type=int, default=None, help="filter depth (3-D only)")
    conv.add_argument("--Y", type=int, default=3, help="filter height")
    conv.add_argument("--X", type=int, default=3, help="filter width")
    conv.add_argument("--sD", type=int, default=None, help="depth stride (3-D only)")
    conv.add_argument("--sH", type=int, default=1, help="vertical stride")
    conv.add_argument("--sW", type=int, default=1, help="horizontal stride")
    conv.add_argument("--pD", type=int, default=None, help="depth padding (3-D only)")
    conv.add_argument("--pH", type=int, default=1, help="vertical padding")
    conv.add_argument("--pW", type=int, default=1, help="horizontal padding")
    conv.add_argument("--dD", type=int, default=None, help="depth dilation (3-D only)")
    conv.add_argument("--dH", type=int, default=1, help="vertical dilation")
    conv.add_argument("--dW", type=int, default=1, help="horizontal dilation")
    conv.add_argument(
        "--groups",
        "-g",
        type=int,
        default=1,
        help="number of conv groups; C and K must each be divisible by groups (default: 1)",
    )

    cache_grp = parser.add_argument_group(
        "AOT mode",
        "Ahead-of-time compilation: build shape-generic kernels whose "
        "problem dimensions are runtime kernel arguments. A single compiled "
        "HSACO handles any compatible shape.",
    )
    cache_grp.add_argument(
        "--compile-all",
        action="store_true",
        dest="compile_all",
        help="AOT only: compile every valid tile/pipeline/epilogue/vec-size "
        "variant for the target arch+dtype across --directions and save "
        "the HSACOs to --cache-dir. Shape-independent: no problem is needed "
        "and no GPU is used. Parallelised with --jobs.",
    )
    cache_grp.add_argument(
        "--run-from-cache",
        default=None,
        metavar="DIR",
        dest="run_from_cache",
        help="AOT only: load pre-compiled HSACOs from DIR, keep the ones whose "
        "vector widths and baked capabilities fit the requested shape, and "
        "benchmark those. Nothing is compiled.",
    )
    cache_grp.add_argument(
        "--cache-dir",
        default=None,
        metavar="DIR",
        dest="cache_dir",
        help="Directory for AOT HSACO cache (default: ./kernel_cache).",
    )
    cache_grp.add_argument(
        "--directions",
        default=None,
        dest="directions",
        help="Comma-separated directions to build or run. --compile-all defaults "
        "to --direction if given, else all three; --run-from-cache defaults to "
        "each case's own direction.",
    )
    cache_grp.add_argument(
        "--limit",
        type=int,
        default=None,
        dest="limit",
        help="AOT only: stop after building this many kernels (smoke tests).",
    )

    conv_fill.add_argument(parser)
    parser.add_argument(
        "--poison-out",
        action="store_true",
        dest="poison_out",
        help="verify: fill the output with NaN (0xFF bytes) instead of zero "
        "before a launch that expects a zeroed output, so an unwritten element "
        "fails verification",
    )
    parser.add_argument(
        "--kernels-file",
        default=None,
        help="--run-from-cache only: run just the cached kernels whose labels the file "
        "lists (a label without its fwd-/dgrad-/wgrad- prefix names every direction)",
    )
    args = parser.parse_args()
    # Before anything creates the HIP context.
    batched_timing.apply_hip_device_flags(args.hip_device_flags)
    conv_fill.set_mode(args.fill, args.fill_normal)
    global _POISON_OUT
    _POISON_OUT = args.poison_out
    if args.skip_measured and not args.run_from_cache:
        print(
            "error: --skip-measured resumes an AOT sweep; pass " "--run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    if args.results and not args.run_from_cache:
        # The JIT sweep has no cached kernels to name, and its per-case best is
        # a kernel it just built -- a different artifact, and --csv already
        # covers it. Saying so beats accepting the flag and writing nothing.
        print(
            "error: --results records an AOT sweep; pass --run-from-cache DIR "
            "(the JIT sweep writes --csv instead)",
            file=sys.stderr,
        )
        return 2
    if getattr(args, "deterministic", False) and not args.run_from_cache:
        print(
            "error: --deterministic filters the kernels of an AOT cache; "
            "pass --run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    if args.fast_rank and not args.run_from_cache:
        # The JIT sweep builds and loads its kernels one at a time, so
        # batching their launches would save nothing; saying so beats
        # accepting the flag and ignoring it.
        print(
            "error: --fast-rank ranks the kernels of an AOT cache; "
            "pass --run-from-cache DIR",
            file=sys.stderr,
        )
        return 2
    # --dtype unset: one fp16 run for shape flags, every dtype for --compile-all.
    args.compile_dtypes = (args.dtype,) if args.dtype is not None else _COMPILE_DTYPES
    if args.dtype is None:
        args.dtype = "fp16"
    # A TF32 ranking is only meaningful over verified kernels.
    tf32_implies_verify(
        args, "tf32" in args.compile_dtypes, "--dtype tf32 implies --verify"
    )
    # --direction likewise: fwd for shape flags, every direction for
    # --compile-all unless one is named.
    args.compile_directions = (
        (args.direction,) if args.direction is not None else ("fwd", "wgrad", "dgrad")
    )
    if args.direction is None:
        args.direction = "fwd"

    # Checked here rather than left to the slice: --csv-top is a bare bound on
    # rocke_results, so 0 would write a headers-only CSV and a negative value
    # would drop that many of the worst-ranked rows -- both after a full sweep
    # and both exiting 0, which reads as a successful run that found nothing.
    if args.csv_top < 1:
        print(f"--csv-top must be >= 1 (got {args.csv_top})", file=sys.stderr)
        return 2
    # Checked up front: the per-combo resolver calls skip a combo on
    # ValueError, which would hide a bad value as an empty sweep.
    try:
        _conv_split_k_override()
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    if args.ckprofiler is not None and args.ckprofiler_script is None:
        print("error: --ckprofiler requires --ckprofiler-script", file=sys.stderr)
        return 2

    if args.streamk == "off" and (
        args.streamk_reductions != ",".join(_STREAMK_REDUCTIONS)
        or args.streamk_ctas != -1
    ):
        print(
            "warning: --streamk-reductions / --streamk-ctas are ignored "
            "without --streamk",
            file=sys.stderr,
        )
    args.streamk_modes = {
        "off": (),
        "all": _STREAMK_MODES,
    }.get(args.streamk, (args.streamk,))
    args.streamk_reductions = tuple(
        r.strip() for r in args.streamk_reductions.split(",") if r.strip()
    )
    for r in args.streamk_reductions:
        if r not in _STREAMK_REDUCTIONS:
            print(
                f"--streamk-reductions: unknown reduction {r!r} "
                f"(expected some of {', '.join(_STREAMK_REDUCTIONS)})",
                file=sys.stderr,
            )
            return 2
    if args.streamk_ctas == 0 or args.streamk_ctas < -1:
        print(
            f"--streamk-ctas must be -1 (auto) or > 0 (got {args.streamk_ctas})",
            file=sys.stderr,
        )
        return 2

    if args.miopen_cmd is None and args.miopen_file is None and args.json_file is None:
        if args.Di is not None and args.Z is None:
            print("--Z (filter depth) is required when --Di is set", file=sys.stderr)
            return 2
        if args.Z is not None and args.Di is None:
            print("--Di (input depth) is required when --Z is set", file=sys.stderr)
            return 2

    from rocke import compile_kernel
    from rocke.core.arch import ArchTarget
    from kernels.common.conv_implicit_gemm import (
        ConvDataSpec,
        ConvProblem,
        ImplicitGemmConvSpec,
        build_implicit_gemm_conv,
        is_valid_spec,
        is_valid_spec_for_problem,
    )
    from kernels.common.conv_implicit_gemm_wgrad import (
        WgradConvSpec,
        build_implicit_gemm_conv_wgrad,
        is_valid_wgrad_spec,
    )
    from kernels.common.conv_implicit_gemm_dgrad import (
        DgradConvSpec,
        build_implicit_gemm_conv_dgrad,
        is_valid_dgrad_spec,
    )
    from rocke.runtime import synchronize_and_release, time_launches
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    arch = args.arch
    target = ArchTarget.from_gfx(arch)

    # Build the list of (problem, dtype, direction) cases to sweep.
    cases: list  # List[Tuple[ConvProblem, str, str]]
    if args.json_file is not None:
        import json

        path = args.json_file
        with open(path) as f:
            entries = json.load(f)
        if not isinstance(entries, list):
            print(f"error: {path}: expected a JSON array at top level", file=sys.stderr)
            return 2
        cases = []
        start_from = args.start_from_case
        reached_start = start_from is None
        for idx, entry in enumerate(entries):
            case_id = entry.get("case_id", f"#{idx + 1}")
            if not reached_start:
                if case_id == start_from:
                    reached_start = True
                else:
                    continue
            if args.json_filter_suite is not None:
                if entry.get("suite") != args.json_filter_suite:
                    continue
            if args.json_filter_priority is not None:
                if entry.get("priority") != args.json_filter_priority:
                    continue
            try:
                prob, dt = parse_json_case(entry)
                cases.append((prob, dt, args.direction))
            except ValueError as e:
                print(f"[warn] {path} case {case_id}: skipping — {e}", file=sys.stderr)
        if not cases:
            print(
                f"error: {path}: no valid cases found "
                f"(check --json-filter-suite / --json-filter-priority)",
                file=sys.stderr,
            )
            return 2
    elif args.miopen_file is not None:
        path = args.miopen_file
        lines = open(path).readlines()
        cases = []
        for lineno, line in enumerate(lines, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                prob, dt, forw = parse_miopen_cmd(line)
                for _dir in _FORW_TO_DIRECTIONS.get(forw, ["fwd"]):
                    cases.append((prob, dt, _dir))
            except ValueError as e:
                print(f"[warn] {path}:{lineno}: skipping — {e}", file=sys.stderr)
    elif args.miopen_cmd is not None:
        prob, dt, forw = parse_miopen_cmd(args.miopen_cmd)
        cases = [(prob, dt, _dir) for _dir in _FORW_TO_DIRECTIONS.get(forw, ["fwd"])]
    else:
        problem = ConvProblem(
            N=args.N,
            Di=args.Di,
            Hi=args.Hi,
            Wi=args.Wi,
            C=args.C,
            K=args.K,
            Z=args.Z,
            Y=args.Y,
            X=args.X,
            sD=args.sD,
            sH=args.sH,
            sW=args.sW,
            pD=args.pD,
            pH=args.pH,
            pW=args.pW,
            dD=args.dD,
            dH=args.dH,
            dW=args.dW,
            groups=args.groups,
        )
        cases = [(problem, args.dtype, args.direction)]

    # A TF32 case can come from --dtype, a JSON case or a MIOpenDriver
    # ``-M 0`` command; whichever, its ranking is only meaningful over
    # verified kernels.
    tf32_implies_verify(
        args,
        any(len(c) > 1 and c[1] == "tf32" for c in cases),
        "tf32 cases imply --verify",
    )

    _csv_fields = [
        "rank",
        "shape",
        "sH",
        "sW",
        "pH",
        "pW",
        "dH",
        "dW",
        "groups",
        "dtype",
        "direction",
        "tile_m",
        "tile_n",
        "tile_k",
        "warp_m",
        "warp_n",
        "warp_tile_mn",
        "warp_tile_k",
        "pipeline",
        "epilogue",
        "split_k",
        # Merge degree (fwd depthwise; 1 = unmerged). It is recoverable from the
        # ``_gm{N}`` suffix on ``kernel_name``, but only as a regex over a symbol
        # whose format is not a contract -- and the merged/unmerged split is the
        # axis a before/after comparison is grouped by, so it gets a real column.
        "group_merge",
        "rocke_ms",
        "rocke_tflops",
        "rocke_gbps",
        "passed",
        "kernel_name",
        "ck_tflops",
        "ck_ms",
        "ck_gbps",
        "speedup_rocke_vs_ck",
    ]

    all_rc = 0

    # ---- AOT dispatch (--compile-all or --run-from-cache) ----
    if args.compile_all or args.run_from_cache:
        return _cache_dispatch(args, arch, target, cases)

    # Maps (shape, dtype, direction) -> best CK tflops/ms/gbps for that case.
    # Populated before the rocke sweep so the CSV join is available immediately.
    ck_best: dict[tuple, dict] = {}

    _csv_file = None
    _csv_writer = None
    if args.csv is not None:
        _csv_file = open(args.csv, "w", newline="")
        _csv_writer = csv.DictWriter(_csv_file, fieldnames=_csv_fields)
        _csv_writer.writeheader()
        _csv_file.flush()

    n_csv_rows = 0
    try:
        for case_idx, (problem, dtype, direction) in enumerate(cases):
            _elem_bytes = 4 if storage_dtype(dtype) == "fp32" else 2
            _A_bytes = (
                problem.N
                * (problem.Di or 1)
                * problem.Hi
                * problem.Wi
                * problem.C
                * _elem_bytes
            )
            _B_bytes = (
                problem.K
                * (problem.Z or 1)
                * problem.Y
                * problem.X
                * problem.C
                * _elem_bytes
            )
            _D_bytes = problem.M * problem.K * _elem_bytes
            if max(_A_bytes, _B_bytes, _D_bytes) > _INT32_MAX:
                print(
                    f"[skip] {problem.short()}: tensor byte sizes "
                    f"(A={_A_bytes}, B={_B_bytes}, D={_D_bytes}) "
                    f"exceed int32 range — kernel buffer args would overflow",
                    flush=True,
                )
                continue
            if len(cases) > 1:
                print(f"\n{'#'*72}", flush=True)
                print(
                    f"# Case {case_idx + 1}/{len(cases)}: {problem.short()} "
                    f"dtype={dtype} direction={direction}",
                    flush=True,
                )
                print(f"{'#'*72}", flush=True)

            if args.ckprofiler is not None:
                _ck_forw = {"fwd": 1, "dgrad": 2, "wgrad": 4}[direction]
                ck_rows = _run_ckprofiler(
                    problem=problem,
                    dtype=dtype,
                    ckprofiler=args.ckprofiler,
                    converter_script=args.ckprofiler_script,
                    forw=_ck_forw,
                    verify=int(args.verify),
                )
                # Keep the best (highest tflops) CK result for this case.
                _key = (problem.short(), dtype, direction)
                for row in ck_rows:
                    if row["direction"] == direction:
                        prev = ck_best.get(_key)
                        if prev is None or row["tflops"] > prev["tflops"]:
                            ck_best[_key] = row

            _common = dict(
                args=args,
                problem=problem,
                dtype=dtype,
                arch=arch,
                target=target,
                compile_kernel=compile_kernel,
                jobs=args.jobs,
                ConvDataSpec=ConvDataSpec,
                synchronize_and_release=synchronize_and_release,
                time_launches=time_launches,
                Runtime=Runtime,
                KernelLauncher=KernelLauncher,
                LaunchConfig=LaunchConfig,
                u8=as_u8_buffer,
                case_idx=case_idx,
            )

            if direction == "wgrad":
                rc, rocke_results = _run_wgrad_sweep(
                    **_common,
                    WgradConvSpec=WgradConvSpec,
                    build_implicit_gemm_conv_wgrad=build_implicit_gemm_conv_wgrad,
                    is_valid_wgrad_spec=is_valid_wgrad_spec,
                )
            elif direction == "dgrad":
                rc, rocke_results = _run_dgrad_sweep(
                    **_common,
                    DgradConvSpec=DgradConvSpec,
                    build_implicit_gemm_conv_dgrad=build_implicit_gemm_conv_dgrad,
                    is_valid_dgrad_spec=is_valid_dgrad_spec,
                )
            else:
                rc, rocke_results = _run_sweep(
                    **_common,
                    ImplicitGemmConvSpec=ImplicitGemmConvSpec,
                    build_implicit_gemm_conv=build_implicit_gemm_conv,
                    is_valid_spec_for_problem=is_valid_spec_for_problem,
                )
            all_rc = all_rc or rc

            if _csv_writer is not None and rocke_results:
                _shape = problem.short()
                _key = (_shape, dtype, direction)
                _ck = ck_best.get(_key)
                for rank, r in enumerate(rocke_results[: args.csv_top], 1):
                    speedup = (r.tflops / _ck["tflops"]) if _ck else None
                    _csv_writer.writerow(
                        {
                            "rank": rank,
                            "shape": _shape,
                            "sH": problem.sH,
                            "sW": problem.sW,
                            "pH": problem.pH,
                            "pW": problem.pW,
                            "dH": problem.dH,
                            "dW": problem.dW,
                            "groups": problem.groups,
                            "dtype": dtype,
                            "direction": direction,
                            "tile_m": r.tile_m,
                            "tile_n": r.tile_n,
                            "tile_k": r.tile_k,
                            "warp_m": r.warp_m,
                            "warp_n": r.warp_n,
                            "warp_tile_mn": r.warp_tile_mn,
                            "warp_tile_k": r.warp_tile_k,
                            "pipeline": r.pipeline,
                            "epilogue": r.epilogue,
                            "split_k": r.split_k,
                            "group_merge": r.group_merge,
                            "rocke_ms": r.ms,
                            "rocke_tflops": r.tflops,
                            "rocke_gbps": r.gbps,
                            "passed": r.passed,
                            "kernel_name": r.kernel_name,
                            "ck_tflops": _ck["tflops"] if _ck else "",
                            "ck_ms": _ck["ms"] if _ck else "",
                            "ck_gbps": _ck["gbps"] if _ck else "",
                            "speedup_rocke_vs_ck": (
                                f"{speedup:.4f}" if speedup is not None else ""
                            ),
                        }
                    )
                    n_csv_rows += 1
                _csv_file.flush()
    finally:
        if _csv_file is not None:
            _csv_file.close()
            if n_csv_rows:
                print(f"\nResults written to {args.csv} ({n_csv_rows} rows).")

    return all_rc


def _compile_one(args_tuple):
    """Top-level picklable worker for ProcessPoolExecutor.

    Receives (kernel, arch) and returns (kernel_name, artifact).  Must be
    defined at module level so pickle can locate it by name.
    """
    kernel, arch = args_tuple
    from rocke import compile_kernel as _compile_kernel

    artifact = _compile_kernel(kernel, arch=arch)
    return kernel.name, artifact


def _build_fwd_one(args_tuple):
    """Top-level picklable worker: validate + build IR for one fwd combo.

    Returns ``(combo, spec, kernel)`` on success, or ``None`` if the combo is
    invalid/unsupported.  Must live at module level for pickle.
    """
    combo, problem, dtype, arch, mma_family, wave_size = args_tuple
    # Re-wrap: pickling round-trips the NamedTuple fine, but the caller is free
    # to hand us a plain tuple and the defaulted field must still resolve.
    combo = FwdCombo(*combo)
    (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_tile_mn,
        pipeline,
        epilogue,
    ) = combo[:8]
    group_merge = combo.group_merge

    from rocke.core.arch import ArchTarget
    from kernels.common.conv_implicit_gemm import (
        ImplicitGemmConvSpec,
        build_implicit_gemm_conv,
        is_valid_spec_for_problem,
    )

    target = ArchTarget.from_gfx(arch)
    atom = target.mma.select_largest_k(
        family=mma_family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        return None

    warp_tile_k = atom.k
    spec = ImplicitGemmConvSpec(
        problem=problem,
        name="rocke_bench_igemm_conv",
        data=conv_data_spec(dtype),
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=warp_tile_k,
        wave_size=wave_size,
        pipeline=pipeline,
        epilogue=epilogue,
        groups=problem.groups,
        group_merge=group_merge,
    )
    ok, _ = is_valid_spec_for_problem(spec, problem, arch)
    if not ok:
        return None
    try:
        kernel = build_implicit_gemm_conv(spec, arch=arch)
    except ValueError:
        return None
    return combo, spec, kernel


def _build_wgrad_one(args_tuple):
    """Top-level picklable worker: validate + build IR for one wgrad combo.

    Returns ``(combo, spec, resolved_split_k, kernel)`` on success, or ``None``.
    Must live at module level for pickle.
    """
    combo, problem, dtype, arch = args_tuple
    combo = WgradCombo(*combo)
    (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_tile_mn,
        pipeline,
        epilogue,
        async_dma,
        split_k,
    ) = combo[:10]
    group_merge = combo.group_merge

    from rocke.core.arch import ArchTarget
    from kernels.common.conv_implicit_gemm_wgrad import (
        WgradConvSpec,
        build_implicit_gemm_conv_wgrad,
        is_valid_wgrad_spec,
    )

    target = ArchTarget.from_gfx(arch)
    _mma_family = "wmma" if target.wave_size == 32 else "mma"
    atom = target.mma.select_largest_k(
        family=_mma_family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        return None

    warp_tile_k = atom.k
    # Deduced per combo rather than carried as a run-level flag: the gate reads
    # warp_tile_mn, which is itself a sweep axis, so a single bool for the whole
    # run would arm the K-outer tile on combos it does not apply to. This is the
    # same predicate dispatch uses.
    lds_k_outer = WgradConvSpec.default_lds_k_outer(
        arch=arch,
        dtype_a=storage_dtype(dtype),
        dtype_b=storage_dtype(dtype),
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        wave_size=target.wave_size,
    )
    # Likewise deduced per combo: the M-outer row stride is a function of
    # tile_k, which is a sweep axis. None means "no derivation for this
    # regime", and the spec keeps its own default.
    lds_k_pad = WgradConvSpec.default_lds_k_pad(
        arch=arch,
        tile_k=tile_k,
        dtype_a=storage_dtype(dtype),
        dtype_b=storage_dtype(dtype),
        lds_k_outer=lds_k_outer,
        async_dma=async_dma,
        wave_size=target.wave_size,
    )
    from kernels.common.conv_split_k import resolve_conv_split_k

    # The dispatcher's resolver, sized for the device being timed (its CU
    # count, resolved once in the parent and seeded into the build workers,
    # as the --run-from-cache path resolves it; builders and dispatch use the
    # arch default). An explicit degree is held inside gridDim.z. A combo it
    # cannot serve is skipped, like any other invalid combo.
    try:
        resolved_split_k = resolve_conv_split_k(
            "wgrad",
            problem,
            arch=arch,
            dtype=dtype,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            block_size=warp_m * warp_n * target.wave_size,
            override=_conv_split_k_override(),
            group_merge=group_merge,
            split_k=split_k,
            reduction="atomic",
            num_cus=_device_num_cus(),
        ).split_k
    except ValueError:
        return None

    spec = WgradConvSpec(
        problem=problem,
        name="rocke_bench_igemm_wgrad",
        data=conv_data_spec(dtype),
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=warp_tile_k,
        wave_size=target.wave_size,
        pipeline=pipeline,
        epilogue=epilogue,
        split_k=resolved_split_k,
        group_merge=group_merge,
        lds_k_outer=lds_k_outer,
        lds_k_pad=lds_k_pad,
        async_dma=async_dma,
        # Per-combo, from the same policy the AOT cache generator uses.
        # Stream-K never reaches the K loop prefetch_addr rewrites, so it is
        # left off there.
        prefetch_addr=combo.streamk == "off"
        and WgradConvSpec.default_prefetch_addr(
            arch=arch,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            lds_k_outer=lds_k_outer,
            wave_size=target.wave_size,
            async_dma=async_dma,
        ),
        # Stream-K leg: the launch mode and reduction pick the kernel; the CTA
        # pool stays at -1 here (it is a kernarg, resolved at launch).
        **(
            {}
            if combo.streamk == "off"
            else {
                "streamk": combo.streamk,
                "streamk_reduction": combo.streamk_reduction,
            }
        ),
    )
    ok, _ = is_valid_wgrad_spec(spec, arch)
    if not ok:
        return None
    try:
        kernel = build_implicit_gemm_conv_wgrad(spec, arch=arch)
    except ValueError:
        return None
    return combo, spec, resolved_split_k, kernel


def _build_wgrad_two_stage_one(args_tuple):
    """Top-level picklable worker: build Stage 1 + Stage 2 IR for one wgrad combo.

    Returns ``(combo, spec, resolved_split_k, s1_kernel, s2_kernel)`` on success,
    or ``None``.  Only yields results for combos where ``split_k > 1`` — the
    two-stage path is meaningless for split_k=1.
    Must live at module level for pickle.
    """
    combo, problem, dtype, arch = args_tuple
    # Must unpack the same 10-field combo as _build_wgrad_one. This branch is
    # only reachable when C/groups is odd, which nothing in CI exercises, so it
    # silently kept a stale 9-field unpack after async_dma was added and raised
    # "too many values to unpack" the moment a depthwise shape reached it.
    combo = WgradCombo(*combo)
    (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_tile_mn,
        pipeline,
        epilogue,
        async_dma,
        split_k,
    ) = combo[:10]
    group_merge = combo.group_merge
    ws_replicas = combo.ws_replicas

    from rocke.core.arch import ArchTarget
    from kernels.common.conv_implicit_gemm_wgrad import (
        WgradConvSpec,
        build_implicit_gemm_conv_wgrad,
        is_valid_wgrad_spec,
    )
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        build_conv_wgrad_workspace_reduce,
    )

    target = ArchTarget.from_gfx(arch)
    _mma_family = "wmma" if target.wave_size == 32 else "mma"
    atom = target.mma.select_largest_k(
        family=_mma_family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        return None

    warp_tile_k = atom.k
    from kernels.common.conv_split_k import resolve_conv_split_k

    try:
        resolved_split_k = resolve_conv_split_k(
            "wgrad",
            problem,
            arch=arch,
            dtype=dtype,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            block_size=warp_m * warp_n * target.wave_size,
            override=_conv_split_k_override(),
            group_merge=group_merge,
            ws_replicas=ws_replicas,
            split_k=split_k,
            reduction="workspace",
            allow_unsplit=False,
            num_cus=_device_num_cus(),
        ).split_k
    except ValueError:
        return None  # nothing to split: the two-stage leg does not apply

    # Two-stage only makes sense for split_k > 1.
    if resolved_split_k <= 1:
        return None

    from dataclasses import replace as dc_replace

    # Hoisted out of the constructor below so the row-stride derivation can see
    # it: an explicit pad is rejected under the K-outer tile.
    _ts_k_outer = WgradConvSpec.default_lds_k_outer(
        arch=arch,
        dtype_a=storage_dtype(dtype),
        dtype_b=storage_dtype(dtype),
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        wave_size=target.wave_size,
    )

    spec = WgradConvSpec(
        problem=problem,
        name="rocke_bench_igemm_wgrad_2s",
        data=conv_data_spec(dtype),
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=warp_tile_k,
        wave_size=target.wave_size,
        pipeline=pipeline,
        epilogue=epilogue,
        split_k=resolved_split_k,
        group_merge=group_merge,
        two_stage=True,
        # 0 = leave the instance default rather than restate it here, so the
        # benchmark does not pin a value the instance may retune.
        **({} if ws_replicas <= 0 else {"ws_replicas": ws_replicas}),
        # Carried for the same comparability reason as lds_k_outer below: the
        # two legs must differ only in the epilogue, or the side-by-side
        # timings are measuring two different kernels.
        async_dma=async_dma,
        # Same per-combo K-outer gate the single-stage leg uses
        # (_build_wgrad_one). Without it the two-stage leg builds M-outer
        # kernels while the atomic leg builds K-outer ones, so the two sets of
        # timings the driver prints side by side are not comparable and the
        # K-outer win is never measured on the deterministic path.
        lds_k_outer=_ts_k_outer,
        # Same reasoning again: both legs must take the same LDS row stride.
        lds_k_pad=WgradConvSpec.default_lds_k_pad(
            arch=arch,
            tile_k=tile_k,
            dtype_a=storage_dtype(dtype),
            dtype_b=storage_dtype(dtype),
            lds_k_outer=_ts_k_outer,
            async_dma=async_dma,
            wave_size=target.wave_size,
        ),
    )
    # Same per-combo policy as the single-stage leg, so the two legs stay
    # comparable.
    spec = dc_replace(
        spec,
        prefetch_addr=WgradConvSpec.default_prefetch_addr(
            arch=arch,
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            lds_k_outer=spec.lds_k_outer,
            wave_size=target.wave_size,
            async_dma=async_dma,
        ),
    )
    ok, _ = is_valid_wgrad_spec(spec, arch)
    if not ok:
        return None
    try:
        s1_kernel = build_implicit_gemm_conv_wgrad(spec, arch=arch)
    except ValueError:
        return None

    s2_spec = WgradReduceSpec(
        problem=problem,
        dtype_d=storage_dtype(dtype),
        groups=problem.groups,
        # Must match Stage 1. Folding fewer slabs than Stage 1 wrote silently
        # drops part of the sum; folding more reads past the scratch.
        ws_replicas=spec.ws_replicas,
    )
    # WgradReduceSpec carries no tile configuration -- it is a function of
    # (problem, dtype_d, groups, ws_replicas) alone -- so every combo in a
    # sweep that shares those produces a bit-identical Stage-2 kernel. Memoise
    # it; see _S2_IR_CACHE (keyed on the name, which carries ws_replicas).
    _s2_key = (arch, s2_spec.kernel_name())
    s2_kernel = _S2_IR_CACHE.get(_s2_key)
    if s2_kernel is None:
        try:
            s2_kernel = build_conv_wgrad_workspace_reduce(s2_spec, arch=arch)
        except (ValueError, Exception):
            return None
        _S2_IR_CACHE[_s2_key] = s2_kernel

    return combo, spec, resolved_split_k, s1_kernel, s2_kernel


def _dgrad_sweep_spec(
    combo: DgradCombo, *, problem: ConvProblem, dtype: str, arch: str
) -> DgradConvSpec | None:
    """The dgrad spec of ``combo`` on ``problem`` and ``arch``, or ``None`` when
    the combo has none.

    ``dtype`` is the problem dtype (``--dtype``). The spec takes the largest-K
    MMA atom of ``combo.warp_tile_mn`` that fits ``combo.tile_k``, the vector
    widths, K-outer B tile and uniform K decode of the dgrad spec's default
    policies, and for ``combo.split_k == -1`` the degree the split-K resolver
    picks (1 on a wave32 target; ``ROCKE_CONV_SPLIT_K`` overrides it). ``None``
    when no atom fits, when an explicit split-K degree above 1 asks for the
    cshuffle epilogue, or when :func:`is_valid_dgrad_spec` rejects the spec.
    """
    (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        warp_tile_mn,
        pipeline,
        epilogue,
        split_k,
    ) = combo

    if split_k > 1 and epilogue == "cshuffle":
        return None

    from rocke.core.arch import ArchTarget
    from kernels.common.conv_implicit_gemm_dgrad import (
        DgradConvSpec,
        is_valid_dgrad_spec,
    )

    vec_a, vec_b, vec_c = DgradConvSpec.default_vector_sizes(
        problem.cpg, problem.kpg, storage_dtype(dtype)
    )

    target = ArchTarget.from_gfx(arch)
    _mma_family = "wmma" if target.wave_size == 32 else "mma"
    atom = target.mma.select_largest_k(
        family=_mma_family,
        a_dtype=dtype,
        b_dtype=dtype,
        c_dtype="fp32",
        m=warp_tile_mn,
        n=warp_tile_mn,
        k_max=tile_k,
    )
    if atom is None:
        return None

    warp_tile_k = atom.k
    if split_k == -1:
        if _mma_family == "wmma":
            resolved_split_k = 1
        else:
            from kernels.common.conv_split_k import resolve_conv_split_k

            resolved_split_k = resolve_conv_split_k(
                "dgrad",
                problem,
                arch=arch,
                dtype=dtype,
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                block_size=warp_m * warp_n * target.wave_size,
                override=_conv_split_k_override(),
            ).split_k
    else:
        resolved_split_k = split_k

    spec = DgradConvSpec(
        problem=problem,
        # Deduced per combo, not a run-level flag: warp_tile_mn is itself a
        # sweep axis, and the predicate keys on it. Mirrors the wgrad caller.
        # The M-outer path keeps coverage through the in-process A/B tests in
        # library/tests/test_conv_dgrad_correctness.py, which construct both
        # layouts directly rather than going through this driver.
        lds_k_outer=DgradConvSpec.default_lds_k_outer(
            arch=arch,
            dtype_b=storage_dtype(dtype),
            warp_tile_n=warp_tile_mn,
            cpg=problem.cpg,
            wave_size=target.wave_size,
            pipeline=pipeline,
        ),
        name="rocke_bench_igemm_dgrad",
        data=conv_data_spec(dtype),
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
        warp_m=warp_m,
        warp_n=warp_n,
        warp_tile_m=warp_tile_mn,
        warp_tile_n=warp_tile_mn,
        warp_tile_k=warp_tile_k,
        wave_size=target.wave_size,
        pipeline=pipeline,
        epilogue=epilogue,
        split_k=resolved_split_k,
        vector_size_a=vec_a,
        vector_size_b=vec_b,
        # The default epilogue stores scalar; the validator rejects any wider
        # vector_size_c with it.
        vector_size_c=1 if epilogue == "default" else vec_c,
        # Per-combo, from the same policy the AOT cache generator uses.
        # 3-D runs the plain K loop (or the tap-outer one); the uniform
        # decode loop is 2-D only.
        uniform_k_decode=not problem.is_3d
        and DgradConvSpec.default_uniform_k_decode(
            arch=arch, wave_size=target.wave_size, pipeline=pipeline
        ),
    )
    ok, _ = is_valid_dgrad_spec(spec, arch)
    return spec if ok else None


def build_dgrad_sweep_kernel(
    combo: DgradCombo, *, problem: ConvProblem, dtype: str, arch: str
) -> tuple[DgradConvSpec, KernelDef] | None:
    """``(spec, kernel)`` the dgrad sweep builds for ``combo`` on ``problem``
    and ``arch``, or ``None`` when the combo is not a sweep candidate.

    ``dtype`` is the problem dtype (``--dtype``). ``None`` when no MMA atom of
    ``combo.warp_tile_mn`` fits ``combo.tile_k``, when an explicit split-K
    degree above 1 asks for the cshuffle epilogue, when
    :func:`is_valid_dgrad_spec` rejects the spec, or when the dgrad builder
    refuses it with ``ValueError``, a refusal the validator does not foresee
    (e.g. a tile no load width divides among the block's threads).
    """
    spec = _dgrad_sweep_spec(combo, problem=problem, dtype=dtype, arch=arch)
    if spec is None:
        return None
    from kernels.common.conv_implicit_gemm_dgrad import (
        build_implicit_gemm_conv_dgrad,
    )

    try:
        kernel = build_implicit_gemm_conv_dgrad(spec, arch=arch)
    except ValueError:
        return None
    return spec, kernel


# Process-local memo for the two-stage Stage-2 (workspace-reduce) kernel.
#
# WgradReduceSpec is a function of (problem, dtype_d, groups) only -- it carries
# no tile/warp/pipeline configuration -- so every combination in a wgrad sweep
# produces the same Stage-2 kernel. Building and compiling it per combination
# costs one redundant compile per combination (over a thousand on a large
# sweep) for a kernel that is bit-identical every time, and the two-stage leg is
# exactly the deterministic path taken by odd-cpg/depthwise shapes.
#
# Keyed by (arch, kernel_name) so a run that sweeps several shapes or arches in
# one process cannot alias them. These live for the lifetime of a pool worker;
# with N workers the kernel is built and compiled N times rather than once per
# combination.
_S2_IR_CACHE: dict = {}
_S2_ART_CACHE: dict = {}


def _build_and_compile_fwd_one(args_tuple):
    """Merged worker: validate + build IR + compile for one fwd combo.

    Returns ``(combo, spec, artifact)`` on success, or ``None`` if the combo is
    invalid (allowing other pool workers to continue uninterrupted).
    """
    result = _build_fwd_one(args_tuple)
    if result is None:
        return None
    combo, spec, kernel = result
    from rocke import compile_kernel as _compile_kernel

    artifact = _compile_kernel(kernel, arch=args_tuple[3])
    return combo, spec, artifact


def _build_and_compile_wgrad_one(args_tuple):
    """Merged worker: validate + build IR + compile for one wgrad combo.

    Returns ``(combo, spec, resolved_split_k, artifact)`` on success, or ``None``.
    """
    result = _build_wgrad_one(args_tuple)
    if result is None:
        return None
    combo, spec, resolved_split_k, kernel = result
    from rocke import compile_kernel as _compile_kernel

    artifact = _compile_kernel(kernel, arch=args_tuple[3])
    return combo, spec, resolved_split_k, artifact


def _build_and_compile_wgrad_two_stage_one(args_tuple):
    """Merged worker: validate + build IR + compile Stage1+Stage2 for one wgrad combo.

    Returns ``(combo, spec, resolved_split_k, s1_artifact, s2_artifact)`` on success,
    or ``None``.
    """
    result = _build_wgrad_two_stage_one(args_tuple)
    if result is None:
        return None
    combo, spec, resolved_split_k, s1_kernel, s2_kernel = result
    from rocke import compile_kernel as _compile_kernel

    arch = args_tuple[3]
    s1_artifact = _compile_kernel(s1_kernel, arch=arch)
    # Stage 2 is identical for every combo -- see _S2_CACHE.
    _s2_key = (arch, s2_kernel.name)
    s2_artifact = _S2_ART_CACHE.get(_s2_key)
    if s2_artifact is None:
        s2_artifact = _compile_kernel(s2_kernel, arch=arch)
        _S2_ART_CACHE[_s2_key] = s2_artifact
    return combo, spec, resolved_split_k, s1_artifact, s2_artifact


def compile_dgrad_sweep_candidate(
    combo: DgradCombo, *, problem: ConvProblem, dtype: str, arch: str
) -> tuple[DgradConvSpec, KernelArtifact] | None:
    """``(spec, artifact)``: the kernel :func:`build_dgrad_sweep_kernel` builds
    for ``combo``, compiled for ``arch``; ``None`` when the combo is not a
    sweep candidate. Any other failure raises."""
    built = build_dgrad_sweep_kernel(combo, problem=problem, dtype=dtype, arch=arch)
    if built is None:
        return None
    spec, kernel = built
    from rocke import compile_kernel as _compile_kernel

    return spec, _compile_kernel(kernel, arch=arch)


def _build_and_compile_dgrad_one(args_tuple):
    """Merged worker: :func:`compile_dgrad_sweep_candidate` of one dgrad combo.

    Returns ``(combo, spec, resolved_split_k, artifact)`` on success, or ``None``.
    """
    combo, problem, dtype, arch = args_tuple
    compiled = compile_dgrad_sweep_candidate(
        combo, problem=problem, dtype=dtype, arch=arch
    )
    if compiled is None:
        return None
    spec, artifact = compiled
    return combo, spec, spec.split_k, artifact


def _worker_pool(max_workers: int):
    """A ProcessPoolExecutor whose workers do NOT inherit this process's heap.

    Uses forkserver so workers start from a clean snapshot rather than a
    copy-on-write fork of the parent. This avoids CPython refcount writes
    privatising shared pages and keeps per-worker RSS low.
    """
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    try:
        ctx = multiprocessing.get_context("forkserver")
    except ValueError:  # platform without forkserver
        ctx = multiprocessing.get_context("spawn")
    # A CU count the parent already resolved is handed to the workers, so no
    # build worker initialises the HIP runtime just to read it.
    seed = {}
    if _DEVICE_NUM_CUS:
        seed = {
            "initializer": _seed_device_num_cus,
            "initargs": (_DEVICE_NUM_CUS[0],),
        }
    return ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx, **seed)


#: Work items each automatically sized pool worker gets at least. A worker
#: imports the kernel modules before its first item, and the pool starts and
#: joins its workers one at a time, so one worker per CPU on a many-core host
#: spends longer starting and stopping than it saves. On a many-core host with
#: a cold COMGR cache, a sweep of a few hundred dgrad combos ran fastest at 16
#: to 28 combos per worker: much faster than at one worker per CPU, and slower
#: again with far fewer or far more combos per worker.
_ITEMS_PER_AUTO_WORKER = 16


def _pool_size(jobs: int, num_items: int) -> int:
    """Workers of a pool over ``num_items`` items: ``jobs``, or for ``jobs == 0``
    one per CPU (``os.cpu_count()``) but no more than one per
    ``_ITEMS_PER_AUTO_WORKER`` items."""
    if jobs != 0:
        return jobs
    by_work = -(-num_items // _ITEMS_PER_AUTO_WORKER)
    return max(1, min(os.cpu_count() or 1, by_work))


def _build_ir_parallel(work, worker_fn, jobs: int) -> list:
    """Run *worker_fn* over *work* items in parallel, returning non-None results.

    When *jobs* == 1 runs serially to avoid subprocess overhead.
    When *jobs* == 0 sizes the pool with :func:`_pool_size`.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed, BrokenExecutor

    if jobs == 1:
        return [r for item in work for r in [worker_fn(item)] if r is not None]

    max_workers = _pool_size(jobs, len(work))
    results = []
    n_killed = 0
    with _worker_pool(max_workers) as pool:
        futures = {pool.submit(worker_fn, item): i for i, item in enumerate(work)}
        done = 0
        total = len(work)
        for fut in as_completed(futures):
            try:
                r = fut.result()
            except BrokenExecutor:
                # Worker process was killed (e.g. OOM); skip this item and keep going.
                n_killed += 1
                done += 1
                continue
            except Exception:
                done += 1
                continue
            if r is not None:
                results.append(r)
            done += 1
            if done % max(1, total // 10) == 0 or done == total:
                print(f"  IR built {done}/{total} ({len(results)} valid)", flush=True)
    if n_killed:
        print(
            f"  Warning: {n_killed} IR build worker(s) were killed (OOM?); "
            "results may be incomplete.",
            flush=True,
        )
    return results


def _compile_kernels_parallel(kernels, compile_kernel, arch: str, jobs: int) -> dict:
    """Compile *kernels* (a list of KernelDef) in parallel.

    Deduplicates by kernel name before submitting.  Returns a
    ``{name: KernelArtifact}`` dict covering every unique name in *kernels*.

    When *jobs* == 1 the compilation is serial (no subprocess overhead).
    When *jobs* == 0 the pool is sized by :func:`_pool_size`.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed

    unique: dict = {}
    for k in kernels:
        if k.name not in unique:
            unique[k.name] = k

    if not unique:
        return {}

    artifact_map: dict = {}

    if jobs == 1:
        for name, k in unique.items():
            artifact_map[name] = compile_kernel(k, arch=arch)
        return artifact_map

    work = [(k, arch) for k in unique.values()]
    max_workers = _pool_size(jobs, len(work))

    print(
        f"Compiling {len(unique)} unique kernels with {max_workers} workers ...",
        flush=True,
    )

    with _worker_pool(max_workers) as pool:
        futures = {pool.submit(_compile_one, item): item[0].name for item in work}
        done = 0
        for fut in as_completed(futures):
            name, artifact = fut.result()
            artifact_map[name] = artifact
            done += 1
            if done % max(1, len(unique) // 10) == 0 or done == len(unique):
                print(f"  compiled {done}/{len(unique)}", flush=True)

    return artifact_map


def _fwd_sweep_inputs(
    a_shape: tuple, b_shape: tuple, dtype: str, args, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The forward sweep's float32 ``(A, B)`` (activations, weights): the
    ``--debug-init`` constant when given, else drawn from ``rng`` (A first)
    per ``--fill`` (:mod:`benchmarks.common.conv_fill`; ``dtype`` is the io
    dtype)."""
    if args.debug_init is not None:
        return _sweep_values(a_shape, args, rng), _sweep_values(b_shape, args, rng)
    return conv_fill.fwd_operands(a_shape, b_shape, dtype, rng)


def _sweep_values(shape: tuple, args, rng: np.random.Generator) -> np.ndarray:
    """float32 values of one sweep input: the ``--debug-init`` constant when
    given, else U(-1, 1) drawn from ``rng``."""
    if args.debug_init is not None:
        return np.full(shape, args.debug_init, dtype=np.float32)
    return rng.uniform(-1.0, 1.0, shape).astype(np.float32)


def _run_sweep(
    *,
    args,
    problem,
    dtype: str,
    arch: str,
    target,
    compile_kernel,
    jobs: int = 1,
    ConvDataSpec,
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
    is_valid_spec_for_problem,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
    u8,
    case_idx: int = 0,
    **_ignored,  # absorbs keys from _common not used by this sweep
) -> int:
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs

    _u8 = u8

    p = problem

    _storage = storage_dtype(dtype)
    rng = np.random.default_rng(42)

    if p.is_3d:
        _A_f32, _B_f32 = _fwd_sweep_inputs(
            (p.N, p.Di, p.Hi, p.Wi, p.C), (p.K, p.Z, p.Y, p.X, p.cpg), dtype, args, rng
        )
        d_shape = (p.N, p.Do, p.Ho, p.Wo, p.K)
    else:
        _A_f32, _B_f32 = _fwd_sweep_inputs(
            (p.N, p.Hi, p.Wi, p.C), (p.K, p.Y, p.X, p.cpg), dtype, args, rng
        )
        d_shape = (p.N, p.Ho, p.Wo, p.K)
    A_t = storage.encode(_A_f32, _storage)
    B_t = storage.encode(_B_f32, _storage)
    D_t = np.empty(d_shape, dtype=A_t.dtype)

    bytes_xfer = float(A_t.nbytes + B_t.nbytes + D_t.nbytes)
    flop = float(p.flops)

    sig = conv_args_signature(storage_dtype(dtype), is_3d=p.is_3d)
    # AOT args: extents, strides and magic constants the kernel would otherwise
    # have had folded in as compile-time constants.
    # Built per spec below: the tile is part of the args object because the
    # kernel bakes it, and the sweep walks specs with different tiles.

    _mma_family = "wmma" if target.wave_size == 32 else "mma"

    # Early check: does the target have any MMA atom for this dtype?
    # A wave32/WMMA target may lack an atom for a given dtype (e.g. a future
    # target without fp32 WMMA), so bail with a clear message rather than
    # silently sweeping everything and reporting "No valid configurations".
    if (
        target.mma.select_largest_k(
            family=_mma_family,
            a_dtype=dtype,
            b_dtype=dtype,
            c_dtype="fp32",
            m=16,
            n=16,
        )
        is None
    ):
        print(
            f"error: {arch} has no {dtype} MMA atom — "
            f"{dtype} convolution is not supported on this target.",
            file=sys.stderr,
        )
        return 2, []

    _tile_mn = _TILE_MN_GFX1250 if arch == "gfx1250" else _TILE_MN
    _warp_mn = _WARP_MN_GFX1250 if arch == "gfx1250" else _WARP_MN
    combos = [
        FwdCombo(*c)
        for c in itertools.product(
            _tile_mn,
            _tile_mn,
            _TILE_K,
            _warp_mn,
            _warp_mn,
            _WARP_TILE_MN,
            _PIPELINES,
            _EPILOGUES,
        )
        # geometry pre-filter: warp warps must fit inside the tile before spawning
        # subprocesses — combos that fail this are rejected by is_valid_spec anyway.
        if c[3] * c[5] <= c[0] and c[4] * c[5] <= c[1]
    ]

    # Depthwise (cpg == kpg == 1) additionally sweeps group-merged instances.
    # This is the one shape class where the unmerged sweep has nothing to find:
    # the GEMM-N extent is a single element, so every activation load and every
    # store is scalar no matter which tile/pipeline/epilogue wins. Merging folds
    # Gm groups onto GemmN and GemmK so both regain a Gm-wide run.
    _depthwise = p.cpg == 1 and p.kpg == 1 and p.groups > 1
    if _depthwise:
        # The unmerged leg is a *baseline* here rather than the expected
        # winner, and it is the slower leg to compile (scalar activation loads
        # keep the B tile wide), so sweeping it exhaustively spends the budget on
        # the baseline. Sample it by default; --unmerged-frac 1.0 restores the
        # exhaustive baseline.
        if args.unmerged_frac < 1.0:
            _n_unmerged = len(combos)
            combos = sample_combos(combos, args.unmerged_frac, args.seed + case_idx)
            print(
                f"  depthwise: sampling {len(combos)}/{_n_unmerged} unmerged "
                f"(Gm=1) combos — on depthwise this leg is the baseline, not a "
                f"candidate. --unmerged-frac 1.0 restores all of it.",
                flush=True,
            )

        # Merge degree swept per tile geometry rather than as a free
        # cross-product. See _group_merge_window; --group-merge-window -1
        # restores the exhaustive degree axis.
        _full_degrees = args.group_merge_window < 0
        _all_degrees = tuple(sorted(_GROUP_MERGE_SWEEP, reverse=True))
        _windows = {
            (_tm, _tn): (
                _all_degrees
                if _full_degrees
                else _group_merge_window(
                    p.groups,
                    p.M,
                    _tm,
                    _tn,
                    args.group_merge_window,
                    p.Y,
                    p.X,
                    p.sW,
                    2 if dtype in ("fp16", "bf16") else 4,
                )
            )
            for _tm in _tile_mn
            for _tn in _tile_mn
        }
        _gm_combos = [
            FwdCombo(*c, _gm)
            for c in itertools.product(
                _tile_mn,
                _tile_mn,
                _TILE_K,
                _warp_mn,
                _warp_mn,
                _WARP_TILE_MN,
                _PIPELINES,
                _EPILOGUES,
            )
            if c[3] * c[5] <= c[0] and c[4] * c[5] <= c[1]
            for _gm in _windows[(c[0], c[1])]
            # Mirrors fwd_group_merge_available so the pool is not spun up for
            # combos the gate rejects anyway. ``Gm <= tile_n`` because the merged
            # GEMM-N extent *is* Gm; a larger degree would put group columns
            # outside the tile the diagonal mask is written against. The
            # ``default`` epilogue is dropped rather than filtered late: merging
            # takes the store vector past 1, which is_valid_spec answers with
            # "default epilogue is not supported with vector size c".
            # Redundant against _group_merge_window's own filter, kept because
            # the --group-merge-window -1 path bypasses that filter entirely.
            if p.groups % _gm == 0 and _gm <= c[1] and c[7] != "default"
        ]
        combos = combos + _gm_combos
        _swept_degrees = sorted({_gm for _w in _windows.values() for _gm in _w})
        print(
            f"  depthwise: +{len(_gm_combos)} group-merged combos "
            f"(Gm in {_swept_degrees or [1]}"
            f"{'' if _full_degrees else ', windowed per tile on the cost-model pick'}"
            f") swept alongside the unmerged ones. "
            f"Merging divides the grid by Gm and multiplies GemmK by it, so "
            f"MFMA issue is unchanged and the redundant MACs land in lanes that "
            f"were idle.",
            flush=True,
        )

    if args.sample is not None:
        total = len(combos)
        effective_seed = args.seed + case_idx
        combos = sample_combos(combos, args.sample, effective_seed)
        print(
            f"Sampling {len(combos)}/{total} combinations "
            f"({args.sample*100:.0f}%, seed={effective_seed}).",
            flush=True,
        )

    print(
        f"Sweeping {len(combos)} combinations for {arch} {dtype} {p.short()} ...",
        flush=True,
    )

    # ---------------------------------------------------------------------------
    # Phase 1+2 – filter, build IR, and compile in one parallel sweep.
    # Workers that fail is_valid return None immediately, freeing the slot for
    # the next combo without blocking the rest of the pool.
    # ---------------------------------------------------------------------------
    if jobs != 1:
        print(
            f"Building IR + compiling {len(combos)} combos in parallel ...", flush=True
        )
    work = [
        (combo, problem, dtype, arch, _mma_family, target.wave_size) for combo in combos
    ]
    pending = _build_ir_parallel(work, _build_and_compile_fwd_one, jobs)
    n_skipped = len(combos) - len(pending)
    n_built = len(pending)

    # ---------------------------------------------------------------------------
    # Phase 3 – GPU run: load modules and time each kernel serially.
    # ---------------------------------------------------------------------------
    from rocke.runtime.hip_module import HipError

    # Private, deliberately: the reported load width has to be the one the
    # emitter picked, and a second copy of the tile-geometry clamp here would
    # drift from it silently -- the ranked table is what the Gm policy gets
    # tuned against.
    from kernels.common.conv_implicit_gemm import _choose_load_vec

    rt = Runtime()
    results: List[Result] = []

    # Upload inputs once; reuse across all kernels.
    A_dev = rt.alloc(A_t.nbytes)
    B_dev = rt.alloc(B_t.nbytes)
    D_dev = rt.alloc(D_t.nbytes)
    rt.memcpy_h2d(A_dev, _u8(A_t), A_t.nbytes)
    rt.memcpy_h2d(B_dev, _u8(B_t), B_t.nbytes)
    rt.memset(D_dev, 0, D_t.nbytes)

    ref_out: np.ndarray | None = None
    if args.verify:
        ref_out = _reference_output("fwd", p, A_t, B_t, _storage)
        print(f"Reference computed ({tuple(ref_out.shape)}, float64).", flush=True)

    _stop = EarlyStop.for_case(args, problem, dtype, "fwd")
    n_run = 0
    for combo, spec, artifact in pending:
        combo = FwdCombo(*combo)
        (
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_tile_mn,
            pipeline,
            epilogue,
        ) = combo[:8]
        group_merge = combo.group_merge
        warp_tile_k = spec.warp_tile_k

        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=sig,
            )
        except HipError as e:
            n_skipped += 1
            print(
                f"[skip] kernel load failed for {artifact.kernel_name} "
                f"tile={tile_m}x{tile_n}x{tile_k} "
                f"warp={warp_m}x{warp_n} "
                f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
                f"{pipeline}/{epilogue}: {e}",
                file=sys.stderr,
                flush=True,
            )
            continue

        grid = _grid_for_spec(spec, p)
        block = (spec.launch_block_size, 1, 1)
        stream = 0

        # AOT: the whole problem shape travels as kernargs.
        values = ConvArgs.from_problem(
            p, tile_m=spec.tile_m, tile_n=spec.tile_n
        ).to_launch_values(
            int(A_dev),
            int(B_dev),
            int(D_dev),
            A_t.nbytes,
            B_t.nbytes,
            D_t.nbytes,
        )
        cfg = LaunchConfig(grid=grid, block=block, stream=stream)

        # Verify every kernel against the pre-computed reference (when --verify).
        kernel_passed: bool | None = None
        if args.verify or args.dump_fail:
            stopped, kernel_passed = _verify_kernel(
                rt=rt,
                launcher=launcher,
                values=values,
                grid=grid,
                block=block,
                out_dev=D_dev,
                out_t=D_t,
                out_dtype=_storage,
                zero_init_out=False,
                ref_out=ref_out,
                kernel_name=artifact.kernel_name,
                dump_fail=args.dump_fail,
                u8=_u8,
                arch=arch,
                ref_floor=conv_fill.ref_floor(),
                compute_dtype=dtype,
            )
            if stopped:
                rt.free(A_dev)
                rt.free(B_dev)
                rt.free(D_dev)
                return 1, []
            rt.memset(D_dev, 0, D_t.nbytes)

        ms = _stop.measure(
            launcher.bind(values, config=cfg),
            warmup=args.warmup,
            iters=args.iters,
            stream=stream,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(stream)

        cur_tflops = (flop / ms) * 1e-9
        cur_gbps = (bytes_xfer / ms) * 1e-6
        n_run += 1

        # Mirrors the builder (conv_implicit_gemm.py ~:1185 and ~:2190): the
        # access widths come from the *merged per-group* channel counts, not
        # from C/K. On depthwise cpg == kpg == 1, so this reads (Gm, Gm) under
        # merge and (1, 1) without -- which is the whole thing being measured.
        # Reading p.C/p.K here printed vec=8/8/8 for every row of a G=144 sweep,
        # making the merged and unmerged legs indistinguishable in the table.
        _pl = spec.merged_problem
        _va, _vb, _vc = ImplicitGemmConvSpec.default_vector_sizes(
            _pl.cpg, _pl.kpg, storage_dtype(dtype)
        )
        _tile_vec = _choose_load_vec(spec)
        _va = min(_va, _tile_vec)
        # B is only 1/Gm dense under merge and the diagonal mask is per-element,
        # so the builder forces it scalar; a vector load takes one predicate for
        # the whole run and cannot express that.
        _vb = 1 if group_merge > 1 else min(_vb, _tile_vec)
        results.append(
            Result(
                kernel_name=artifact.kernel_name,
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_mn=warp_tile_mn,
                warp_tile_k=warp_tile_k,
                pipeline=pipeline,
                epilogue=epilogue,
                split_k=1,
                ms=ms,
                tflops=cur_tflops,
                gbps=cur_gbps,
                vec_a=_va,
                vec_b=_vb,
                vec_c=_vc,
                passed=kernel_passed,
                group_merge=group_merge,
            )
        )

        print(
            f"[{n_run:4d}] tile={tile_m}x{tile_n}x{tile_k} "
            f"warp={warp_m}x{warp_n} "
            f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
            f"{pipeline}/{epilogue:9s} "
            f"vec={_va}/{_vb}/{_vc} "
            f"{f'gm{group_merge} ' if group_merge > 1 else ''}"
            f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
            flush=True,
        )

    # Free GPU buffers.
    rt.free(A_dev)
    rt.free(B_dev)
    rt.free(D_dev)

    print(
        f"\nSweep done: {n_built} compiled, {n_skipped} skipped.",
        flush=True,
    )

    if not results:
        print("No valid configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results, _failed = _rank_results(results)
    if not results:
        print("No configuration passed verify.", file=sys.stderr)
        return 1, _failed
    top_n = min(args.top, len(results))

    show_verify = args.verify
    width = 96 if show_verify else 84
    print(f"\n{'='*width}")
    print(f"Top {top_n} configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*width}")
    hdr = (
        f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  {'verify':>6}  config"
        if show_verify
        else f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  config"
    )
    print(hdr)
    print("-" * width)
    for rank, r in enumerate(results[:top_n], 1):
        cfg_str = (
            f"tile={r.tile_m}x{r.tile_n}x{r.tile_k} "
            f"warp={r.warp_m}x{r.warp_n} "
            f"atom={r.warp_tile_mn}x{r.warp_tile_mn}x{r.warp_tile_k} "
            f"vec={r.vec_a}/{r.vec_b}/{r.vec_c} "
            f"{f'gm{r.group_merge} ' if r.group_merge > 1 else ''}"
            f"{r.pipeline}/{r.epilogue}"
        )
        if show_verify:
            v = "PASS" if r.passed else "FAIL"
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}  {v:>6}  {cfg_str}"
            )
        else:
            print(
                f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}  {cfg_str}"
            )

    best = results[0]
    print(f"\nBest: {best.tflops:.1f} TFLOPS — {best.kernel_name}")
    return 0, results + _failed


def _run_wgrad_sweep(
    *,
    args,
    problem,
    dtype: str,
    arch: str,
    target,
    compile_kernel,
    jobs: int = 1,
    ConvDataSpec,
    WgradConvSpec,
    build_implicit_gemm_conv_wgrad,
    is_valid_wgrad_spec,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
    u8,
    case_idx: int = 0,
    **_ignored,
) -> int:
    """Sweep wgrad configurations and rank by TFLOPS.

    Wgrad GEMM dims:
        M    = K            (output channels — weight rows)
        N_wg = Y*X*C        (filter spatial × input channel — weight cols)
        K_wg = N*Ho*Wo      (output positions — reduction)

    Operands:
        A (dY): output gradient, shape (N, Ho, Wo, K)
        B (X):  input activations, shape (N, Hi, Wi, C)
        D (dW): weight gradient, shape (K, Y, X, C)

    Split-K (``--split-k``):
        1        — disabled (normal epilogue, z-grid = 1).
        >1       — fixed degree; dW is zero-initialised before each launch,
                   kernel atomic-adds partials, result is final dW.
        0 (auto) — sweep all degrees in _SPLIT_K_AUTO.
    """
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs

    _u8 = u8
    p = problem

    _storage = storage_dtype(dtype)
    _storage_d = dtype_triple(dtype)[2]
    rng = np.random.default_rng(42)

    _cpg = p.C // p.groups
    in_spatial, out_spatial, filter_spatial = conv_extents(p)
    X_t = storage.encode(_sweep_values((p.N, *in_spatial, p.C), args, rng), _storage)
    dY_t = storage.encode(_sweep_values((p.N, *out_spatial, p.K), args, rng), _storage)
    dw_shape = (p.K, *filter_spatial, _cpg)
    dW_t = np.empty(dw_shape, dtype=storage.host_dtype(_storage_d))
    # --dump-fail saves the input values the kernel read beside a failure.
    _inputs = (
        {"dY": storage.decode(dY_t, _storage), "X": storage.decode(X_t, _storage)}
        if args.dump_fail
        else None
    )

    bytes_xfer = float(dY_t.nbytes + X_t.nbytes + dW_t.nbytes)
    flop = float(p.flops)

    # AOT: wgrad-specific signature with runtime problem dims. There is only
    # one form now -- ks/ks_count are always kernargs -- so the split and
    # unsplit launches below share it.
    sig = conv_args_signature(storage_dtype(dtype), direction="wgrad", is_3d=p.is_3d)

    # Pre-compute wgrad AOT args (dims, strides, magic numbers).
    # Built per spec below; see the forward sweep.

    # split_k values used to build kernel specs:
    #   0   → "sweep every degree": compile the non-split kernel (split_k=1) and
    #          the split-K kernel (_SPLIT_K_BUILD); the split-K kernel takes its
    #          degree as a kernarg, so it is compiled once and launched at every
    #          degree of _split_k_degrees() > 1.
    #  -1   → one combo per tile config, degree resolved by the CK formula.
    #  else → one kernel launched at exactly that degree.
    # The split degree never reaches the IR (ks/ks_count are kernargs on every
    # pipeline, async and unrolled included), so every degree > 1 builds the
    # same kernel -- compiling one per degree would only repeat the work.
    def _split_k_values_for(pipeline: str, async_dma: bool) -> tuple:
        if args.split_k != 0:
            return (args.split_k,)
        return (1, _SPLIT_K_BUILD)

    # async_dma is a swept axis rather than a flag: unlike lds_k_outer it is not
    # deducible from (arch, spec). It removes the register staging of the tile,
    # but it also forces the K-outer row stride to 0 -- and a stride on a
    # multiple of the LDS bank period is the pathology K-outer exists to avoid --
    # and it coarsens the load-width ladder to the chunk widths the intrinsic
    # accepts. Both terms are functions of tile width and channel run, which are
    # sweep axes, so the sweep has to answer it.
    #
    # On the async leg the pipeline is pinned: SchedulePolicy.for_pipeline is
    # called with "async_dma" rather than spec.pipeline, and the K-loop branch
    # ignores it too, so sweeping it there would compile the same body under
    # several kernel names and measure one kernel several times.
    _legs = [(_p, False) for _p in _PIPELINES] + [(_ASYNC_PIPELINE, True)]

    # Depthwise has no usable non-split instance: split_k == 1 leaves one
    # workgroup per (merged) group, which cannot fill the device. The
    # reduction degree is where the parallelism comes from here, so drop the
    # non-split kernel rather than compile and time it.
    _depthwise = p.cpg == 1 and p.kpg == 1 and p.groups > 1

    def _degrees(pipeline: str, async_dma: bool) -> tuple:
        vals = _split_k_values_for(pipeline, async_dma)
        if _depthwise:
            vals = tuple(v for v in vals if v != 1)
        return vals

    combos = [
        WgradCombo(*_geom, _pipeline, _epilogue, _async_dma, _sk)
        for _geom in itertools.product(
            _TILE_MN, _TILE_MN, _TILE_K, _WARP_MN, _WARP_MN, _WARP_TILE_MN
        )
        # geometry pre-filter: warp warps must fit inside the tile.
        if _geom[3] * _geom[5] <= _geom[0] and _geom[4] * _geom[5] <= _geom[1]
        for _epilogue in _EPILOGUES
        for _pipeline, _async_dma in _legs
        for _sk in _degrees(_pipeline, _async_dma)
    ]

    # Depthwise (cpg == kpg == 1) additionally sweeps group-merged instances.
    # Merging fixes the load width -- a depthwise free axis is one element wide,
    # so every load is scalar -- while split-K fixes occupancy. They act on the
    # CTA count in opposite directions and compose, so the merged family is
    # swept over the same split-K degrees as the unmerged one. No flag: merging
    # is only legal for depthwise, and for depthwise the scalar per-channel load
    # is exactly what it exists to fix.
    if _depthwise:
        _spatial = (p.Z if getattr(p, "is_3d", False) else 1) * p.Y * p.X
        _gm_combos = [
            WgradCombo(*_geom, _pipeline, _epilogue, False, _sk, _gm)
            for _geom in itertools.product(
                _TILE_MN, _TILE_MN, _TILE_K, _WARP_MN, _WARP_MN, _WARP_TILE_MN
            )
            if _geom[3] * _geom[5] <= _geom[0] and _geom[4] * _geom[5] <= _geom[1]
            for _epilogue in _EPILOGUES
            # 'basic' is the Python-unrolled K-loop. Merging shrinks the grid,
            # the groups-aware selector answers with a deeper split_k, and the
            # shorter K-slice drops the iteration count back under the unroll
            # cap -- so the merged combos are precisely the ones that would
            # fully unroll and cost minutes each to compile. The unrolled body
            # has never won a depthwise sweep, so skip it rather than pay it.
            for _pipeline in (_p for _p in _PIPELINES if _p != "basic")
            for _gm in _GROUP_MERGE_SWEEP
            for _sk in _degrees(_pipeline, False)
            # The merged GEMM must fit one tile, or a tile straddles group pairs
            # the diagonal mask cannot separate. Filtered here rather than left
            # to the validator so the combo count does not balloon.
            if p.groups % _gm == 0
            and _gm <= p.groups
            and _gm <= _geom[0]
            and _spatial * _gm <= _geom[1]
        ]
        combos = combos + _gm_combos
        print(
            f"  depthwise: +{len(_gm_combos)} group-merged combos "
            f"(Gm in {_GROUP_MERGE_SWEEP}) swept alongside the unmerged ones, "
            f"two-stage only. Merging widens the loads and divides the grid by "
            f"Gm; split-K multiplies it back, so the two compose.",
            flush=True,
        )

    if args.sample is not None:
        total = len(combos)
        effective_seed = args.seed + case_idx
        combos = sample_combos(combos, args.sample, effective_seed)
        print(
            f"Sampling {len(combos)}/{total} wgrad combinations "
            f"({args.sample*100:.0f}%, seed={effective_seed}).",
            flush=True,
        )

    # Appended after sampling, deliberately: these are derived from the GEMM
    # dims rather than drawn from the power-of-two ladders, so there are few of
    # them and thinning them would defeat the point of deriving them.
    _exact = _wgrad_exact_tile_combos(
        wg_M=p.kpg,
        wg_N=(p.Z if getattr(p, "is_3d", False) else 1) * p.Y * p.X * p.cpg,
        wave_size=target.wave_size,
        degrees_fn=_degrees,
        legs=_legs,
        cap=args.exact_tiles,
    )
    if _exact:
        _seen = set(combos)
        _exact = [c for c in _exact if c not in _seen]
        combos = combos + _exact
        print(
            f"  +{len(_exact)} exact-tile combos (tiles that divide "
            f"{p.kpg}x{(p.Z if getattr(p, 'is_3d', False) else 1) * p.Y * p.X * p.cpg} "
            f"with no partial tile; off the power-of-two ladder).",
            flush=True,
        )

    _spk_label = {0: "sweep", -1: "auto(CK)"}.get(args.split_k, str(args.split_k))
    print(
        f"Sweeping {len(combos)} wgrad combinations for {arch} {dtype} {p.short()} "
        f"(split_k={_spk_label}) ...",
        flush=True,
    )
    if p.is_pointwise:
        print("  (pointwise 1x1/s1/p0 — using explicit GEMM descriptors)", flush=True)

    # ---------------------------------------------------------------------------
    # Phase 1+2 – filter, build IR, and compile in one parallel sweep.
    # Workers that fail is_valid return None immediately, freeing the slot for
    # the next combo without blocking the rest of the pool.
    # ---------------------------------------------------------------------------
    if jobs != 1:
        print(
            f"Building IR + compiling {len(combos)} wgrad combos in parallel ...",
            flush=True,
        )
    work = [(combo, problem, dtype, arch) for combo in combos]
    # Resolve the device CU count here, once; the build workers are seeded
    # with it (_worker_pool) instead of each querying the device.
    _device_num_cus()
    pending = _build_ir_parallel(work, _build_and_compile_wgrad_one, jobs)
    # Re-sort: group by config (all combo dims except split_k), then split_k descending
    # so the descending degree order is preserved for --split-k-prune.
    pending.sort(key=lambda r: (r[0][:9], -r[2]))
    n_skipped = len(combos) - len(pending)
    n_built = len(pending)

    # Two-stage path: build + compile Stage 1 and Stage 2 in one pass.
    _cpg_is_odd = (p.C // p.groups) % 2 != 0
    # Exact tiles are the other trigger: Stage 1 stores f32 straight to the
    # scratch, so it carries no cshuffle C tile in LDS, and the LDS freed is
    # what lets the wide exact tiles run at a K depth the cshuffle leg cannot
    # afford. Those tiles are the reason the set exists, so measure them on
    # both legs.
    _run_two_stage = args.two_stage == "always" or (
        args.two_stage == "auto" and (_cpg_is_odd or bool(_exact))
    )
    # When only the exact tiles triggered it, run the second leg on just those
    # rather than on the whole cartesian grid -- the grid has already been
    # measured on the atomic leg and doubling it buys nothing.
    _two_stage_src = combos if (args.two_stage == "always" or _cpg_is_odd) else _exact
    if _run_two_stage:
        if args.two_stage == "auto" and _cpg_is_odd:
            print(
                f"  C/groups={p.C // p.groups} is odd — enabling two-stage deterministic path.",
                flush=True,
            )
        elif args.two_stage == "auto":
            print(
                f"  running the {len(_two_stage_src)} exact-tile combos on the "
                "two-stage leg as well (no cshuffle C tile in LDS).",
                flush=True,
            )
        # The replica axis is expanded here rather than in `combos` because
        # the single-stage leg has no scratch and would just build R identical
        # kernels under R different names.
        if args.ws_replicas == 0:
            _ws_reps = _WS_REPLICAS_SWEEP
        elif args.ws_replicas < 0:
            _ws_reps = (0,)  # 0 => leave the instance default
        else:
            _ws_reps = (args.ws_replicas,)
        work_2s = [
            (combo._replace(ws_replicas=_r), problem, dtype, arch)
            for combo in _two_stage_src
            for _r in _ws_reps
        ]
        if len(_ws_reps) > 1:
            print(
                f"  sweeping ws_replicas over {list(_ws_reps)} "
                f"({len(work_2s)} two-stage configs).",
                flush=True,
            )
        pending_2s = _build_ir_parallel(
            work_2s, _build_and_compile_wgrad_two_stage_one, jobs
        )
        pending_2s.sort(key=lambda r: (r[0][:8], -r[2]))
        n_built += len(pending_2s)
    else:
        pending_2s = []

    # Stream-K leg (--streamk): one kernel per geometry x pipeline x launch
    # mode x reduction. Stream-K runs the default epilogue on a plain K loop
    # and owns the K partition, so there is no cshuffle, async or split-K
    # axis here; the pipelines that alias another's code are skipped as in
    # the AOT grid. The CTA pool is a kernarg (--streamk-ctas).
    _sk_reductions = tuple(
        r
        for r in args.streamk_reductions
        # The atomic reduction adds into dW, which needs a 32-bit dW (tf32
        # stores dW as fp32).
        if r != "atomic" or dtype_triple(dtype)[2] == "fp32"
    )
    pending_sk = []
    if args.streamk_modes and arch not in ("gfx942", "gfx950"):
        print(f"  --streamk: stream-K wgrad is gfx942/gfx950 only; skipped on {arch}.")
    elif args.streamk_modes and _sk_reductions:
        sk_combos = [
            WgradCombo(
                *_geom,
                _pipeline,
                "default",
                False,
                1,
                streamk=_mode,
                streamk_reduction=_red,
            )
            for _geom in itertools.product(
                _TILE_MN, _TILE_MN, _TILE_K, _WARP_MN, _WARP_MN, _WARP_TILE_MN
            )
            if _geom[3] * _geom[5] <= _geom[0] and _geom[4] * _geom[5] <= _geom[1]
            for _pipeline in _PIPELINES
            if _pipeline not in _AOT_ALIAS_PIPELINES["wgrad"]
            for _mode in args.streamk_modes
            for _red in _sk_reductions
        ]
        if args.sample is not None:
            sk_combos = sample_combos(sk_combos, args.sample, args.seed + case_idx)
        print(
            f"  stream-K: building {len(sk_combos)} combos "
            f"(modes {list(args.streamk_modes)} x reductions "
            f"{list(_sk_reductions)}) ...",
            flush=True,
        )
        pending_sk = _build_ir_parallel(
            [(c, problem, dtype, arch) for c in sk_combos],
            _build_and_compile_wgrad_one,
            jobs,
        )
        n_skipped += len(sk_combos) - len(pending_sk)
        n_built += len(pending_sk)

    # ---------------------------------------------------------------------------
    # Phase 3 – GPU run: load modules and time each kernel serially.
    # ---------------------------------------------------------------------------
    from rocke.runtime.hip_module import HipError

    rt = Runtime()
    results: List[Result] = []

    dY_dev = rt.alloc(dY_t.nbytes)
    X_dev = rt.alloc(X_t.nbytes)
    dW_dev = rt.alloc(dW_t.nbytes)
    rt.memcpy_h2d(dY_dev, _u8(dY_t), dY_t.nbytes)
    rt.memcpy_h2d(X_dev, _u8(X_t), X_t.nbytes)
    rt.memset(dW_dev, 0, dW_t.nbytes)

    ref_out: np.ndarray | None = None
    if args.verify or args.dump_fail:
        ref_out = _reference_output("wgrad", p, dY_t, X_t, _storage)
        print(
            f"Wgrad reference computed ({tuple(ref_out.shape)}, float64).", flush=True
        )

    _do_prune = args.split_k == 0 and args.split_k_prune is not None
    _prune_threshold = (args.split_k_prune or 0.0) / 100.0
    # Maps (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile_mn, pipeline, epilogue)
    # -> best TFLOPS seen so far across split-K degrees for that config.
    _best_tflops: dict = {}
    # Set of config keys that have been pruned (skip remaining split-K degrees).
    _pruned_configs: set = set()

    _stop = EarlyStop.for_case(args, problem, dtype, "wgrad")
    n_run = 0
    for combo, spec, resolved_split_k, artifact in pending:
        (
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            warp_tile_mn,
            pipeline,
            epilogue,
            _async_dma,
            _,
        ) = combo[:10]
        _gm = combo[10] if len(combo) > 10 else 1
        warp_tile_k = spec.warp_tile_k
        # A split-K kernel under --split-k 0 is timed at every usable degree;
        # otherwise at the one degree its combo asked for.
        _sweep = args.split_k == 0 and resolved_split_k > 1

        if _do_prune:
            _cfg_key = (
                tile_m,
                tile_n,
                tile_k,
                warp_m,
                warp_n,
                warp_tile_mn,
                pipeline,
                epilogue,
                _async_dma,
            )
            if _cfg_key in _pruned_configs:
                n_skipped += 1
                continue

        _kernel_sig = sig
        try:
            launcher = KernelLauncher(
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                signature=_kernel_sig,
            )
        except HipError as e:
            n_skipped += 1
            print(
                f"[skip] kernel load failed for {artifact.kernel_name} "
                f"tile={tile_m}x{tile_n}x{tile_k} "
                f"warp={warp_m}x{warp_n} "
                f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
                f"{pipeline}/{epilogue}: {e}",
                file=sys.stderr,
                flush=True,
            )
            continue

        _launch_degrees = (
            _split_k_degrees(
                p,
                arch=arch,
                dtype=dtype,
                tile_m=spec.tile_m,
                tile_n=spec.tile_n,
                tile_k=spec.tile_k,
                block_size=spec.block_size,
                group_merge=spec.group_merge,
                two_stage=False,
                degrees=args.split_k_degrees,
            )
            if _sweep
            else (resolved_split_k,)
        )

        for _i, _launch_sk in enumerate(_launch_degrees):
            if _do_prune and _sweep and _cfg_key in _pruned_configs:
                n_skipped += len(_launch_degrees) - _i
                break
            block = (spec.block_size, 1, 1)
            stream = 0

            grid = _grid_for_wgrad_spec(spec, _launch_sk)
            values = ConvArgs.from_problem(
                p,
                direction="wgrad",
                tile_m=spec.tile_m,
                tile_n=spec.tile_n,
                tile_k=spec.tile_k,
            ).to_launch_values(
                int(dY_dev),
                int(X_dev),
                int(dW_dev),
                dY_t.nbytes,
                X_t.nbytes,
                dW_t.nbytes,
                split_k=_launch_sk,
            )
            _is_atomic_launch = _launch_sk > 1

            cfg = LaunchConfig(grid=grid, block=block, stream=stream)

            kernel_passed = None
            if args.verify or args.dump_fail:
                stopped, kernel_passed = _verify_kernel(
                    rt=rt,
                    launcher=launcher,
                    values=values,
                    grid=grid,
                    block=block,
                    out_dev=dW_dev,
                    out_t=dW_t,
                    out_dtype=_storage_d,
                    zero_init_out=_is_atomic_launch,
                    ref_out=ref_out,
                    kernel_name=artifact.kernel_name,
                    dump_fail=args.dump_fail,
                    extra_values=_inputs,
                    u8=_u8,
                    arch=arch,
                    compute_dtype=dtype,
                )
                if stopped:
                    rt.free(dY_dev)
                    rt.free(X_dev)
                    rt.free(dW_dev)
                    return 1, []

            if _is_atomic_launch:
                from rocke.runtime import resolve_stream

                _vals_snap = dict(values)
                _cfg_snap = cfg
                _resolved_stream = resolve_stream(stream)

                def _launch_spk(_v=_vals_snap, _c=_cfg_snap, _s=_resolved_stream):
                    rt.memset_async(dW_dev, 0, dW_t.nbytes, _s)
                    launcher(_v, config=_c)

                timed_fn = _launch_spk
            else:
                _vals_snap = dict(values)
                _cfg_snap = cfg
                timed_fn = launcher.bind(_vals_snap, config=_cfg_snap)

            ms = _stop.measure(
                timed_fn,
                warmup=args.warmup,
                iters=args.iters,
                stream=stream,
                passed=kernel_passed,
            )
            if ms is None:
                _stop.report(f"{artifact.kernel_name} spk{_launch_sk}")
                continue
            synchronize_and_release(stream)

            cur_tflops = (flop / ms) * 1e-9
            cur_gbps = (bytes_xfer / ms) * 1e-6
            n_run += 1

            _va, _vb, _vc = WgradConvSpec.default_vector_sizes(
                p.C, p.K, storage_dtype(dtype), split_k=_launch_sk
            )
            results.append(
                Result(
                    kernel_name=artifact.kernel_name,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    warp_m=warp_m,
                    warp_n=warp_n,
                    warp_tile_mn=warp_tile_mn,
                    warp_tile_k=warp_tile_k,
                    pipeline=pipeline,
                    epilogue=epilogue,
                    split_k=_launch_sk,
                    async_dma=_async_dma,
                    ms=ms,
                    tflops=cur_tflops,
                    gbps=cur_gbps,
                    vec_a=_va,
                    vec_b=_vb,
                    vec_c=_vc,
                    group_merge=_gm,
                    passed=kernel_passed,
                )
            )

            _spk_label = f"spk{_launch_sk}"
            prune_marker = ""
            if _do_prune:
                _cfg_key = (
                    tile_m,
                    tile_n,
                    tile_k,
                    warp_m,
                    warp_n,
                    warp_tile_mn,
                    pipeline,
                    epilogue,
                    _async_dma,
                )
                best = _best_tflops.get(_cfg_key)
                if best is None:
                    _best_tflops[_cfg_key] = cur_tflops
                else:
                    if cur_tflops > best:
                        _best_tflops[_cfg_key] = cur_tflops
                    elif (best - cur_tflops) / best >= _prune_threshold:
                        _pruned_configs.add(_cfg_key)
                        prune_marker = f"  [pruned: {cur_tflops:.1f} < {best:.1f} * {1 - _prune_threshold:.2f}]"

            print(
                f"[{n_run:4d}] tile={tile_m}x{tile_n}x{tile_k} "
                f"warp={warp_m}x{warp_n} "
                f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
                f"{pipeline}/{epilogue:9s} {_spk_label:<7s} "
                f"{'async ' if _async_dma else '      '}"
                f"{f'gm{_gm} ' if _gm > 1 else '    '}"
                f"vec={_va}/{_vb}/{_vc} "
                f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms"
                f"{prune_marker}",
                flush=True,
            )

    rt.free(dY_dev)
    rt.free(X_dev)
    rt.free(dW_dev)

    # ---------------------------------------------------------------------------
    # Phase 3b – two-stage GPU run: Stage1 → workspace → Stage2 → dW.
    # ---------------------------------------------------------------------------
    if pending_2s:
        print(
            f"\nSweeping {len(pending_2s)} two-stage (deterministic) wgrad configs ...",
            flush=True,
        )
        from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
            _wgrad_stage1_signature,
            wgrad_stage1_launch_values,
            wgrad_two_stage_workspace_nbytes,
        )
        from kernels.common.conv_wgrad_workspace_reduce import (
            WgradReduceSpec,
            wgrad_reduce_signature,
        )

        rt2 = Runtime()
        dY_dev2 = rt2.alloc(dY_t.nbytes)
        X_dev2 = rt2.alloc(X_t.nbytes)
        dW_dev2 = rt2.alloc(dW_t.nbytes)
        rt2.memcpy_h2d(dY_dev2, _u8(dY_t), dY_t.nbytes)
        rt2.memcpy_h2d(X_dev2, _u8(X_t), X_t.nbytes)
        rt2.memset(dW_dev2, 0, dW_t.nbytes)
        ws_dev = None
        ws_nbytes_cur = 0

        for combo, spec, resolved_split_k, s1_art, s2_art in pending_2s:
            # 10-field combo, same as the single-stage leg.
            (
                tile_m,
                tile_n,
                tile_k,
                warp_m,
                warp_n,
                warp_tile_mn,
                pipeline,
                epilogue,
                _async_dma,
                _,
            ) = combo[:10]
            _gm = combo[10] if len(combo) > 10 else 1
            warp_tile_k = spec.warp_tile_k

            ws_nbytes = wgrad_two_stage_workspace_nbytes(spec)
            if ws_dev is None or ws_nbytes > ws_nbytes_cur:
                if ws_dev is not None:
                    rt2.free(ws_dev)
                ws_dev = rt2.alloc(ws_nbytes)
                ws_nbytes_cur = ws_nbytes

            s2_spec = WgradReduceSpec(
                problem=spec.problem,
                dtype_d=spec.data.dtype_d,
                groups=spec.problem.groups,
                # Must match Stage 1 or the fold covers the wrong slab count.
                ws_replicas=spec.ws_replicas,
            )
            try:
                s1_launcher = KernelLauncher(
                    hsaco=s1_art.hsaco,
                    kernel_name=s1_art.kernel_name,
                    signature=_wgrad_stage1_signature(spec),
                )
                s2_launcher = KernelLauncher(
                    hsaco=s2_art.hsaco,
                    kernel_name=s2_art.kernel_name,
                    signature=wgrad_reduce_signature(s2_spec),
                )
            except Exception as e:
                n_skipped += 1
                print(
                    f"[skip] two-stage kernel load failed for "
                    f"tile={tile_m}x{tile_n}x{tile_k} "
                    f"warp={warp_m}x{warp_n} "
                    f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
                    f"{pipeline}/{epilogue}: {e}",
                    file=sys.stderr,
                    flush=True,
                )
                continue

            # Under --split-k 0 the one Stage 1 binary is timed at every usable
            # degree (the degree is a kernarg); otherwise at its combo's degree.
            _launch_degrees_2s = (
                _split_k_degrees(
                    p,
                    arch=arch,
                    dtype=dtype,
                    tile_m=spec.tile_m,
                    tile_n=spec.tile_n,
                    tile_k=spec.tile_k,
                    block_size=spec.block_size,
                    group_merge=spec.group_merge,
                    two_stage=True,
                    degrees=args.split_k_degrees,
                    ws_replicas=spec.ws_replicas,
                )
                if args.split_k == 0
                else (resolved_split_k,)
            )
            for _launch_sk in _launch_degrees_2s:
                s1_grid = _grid_for_wgrad_spec(spec, _launch_sk)
                s1_values = wgrad_stage1_launch_values(
                    spec,
                    dY_ptr=int(dY_dev2),
                    X_ptr=int(X_dev2),
                    dW_ptr=int(dW_dev2),
                    dY_bytes=dY_t.nbytes,
                    X_bytes=X_t.nbytes,
                    dW_bytes=dW_t.nbytes,
                    ws_ptr=int(ws_dev),
                    ws_bytes=ws_nbytes,
                )
                s2_values, s2_cfg = _stage2_launch(
                    s2_spec,
                    ws_ptr=ws_dev,
                    ws_bytes=ws_nbytes,
                    dw_ptr=dW_dev2,
                    dw_bytes=dW_t.nbytes,
                )
                s1_cfg = LaunchConfig(
                    grid=s1_grid, block=(spec.block_size, 1, 1), stream=0
                )
                from rocke.runtime import resolve_stream

                _2s_stream = resolve_stream(s1_cfg.stream)

                def _launch_two_stage(
                    _s1=s1_launcher,
                    _s2=s2_launcher,
                    _v1=s1_values,
                    _v2=s2_values,
                    _c1=s1_cfg,
                    _c2=s2_cfg,
                    _ws=ws_dev,
                    _ws_nb=ws_nbytes,
                    _s=_2s_stream,
                ):
                    # Stage 1 accumulates into the scratch, so it has to start from
                    # zero; dW is a plain store target for Stage 2 and needs no
                    # clearing, but zeroing it keeps a failed launch visible. Queued
                    # on the launch stream, not drained for (see _streamk_launch).
                    rt2.memset_async(_ws, 0, _ws_nb, _s)
                    rt2.memset_async(dW_dev2, 0, dW_t.nbytes, _s)
                    _s1(_v1, config=_c1)
                    _s2(_v2, config=_c2)

                kernel_passed = None
                if args.verify or args.dump_fail:
                    stopped, kernel_passed = _verify_kernel(
                        rt=rt2,
                        launch_fn=_launch_two_stage,
                        out_dev=dW_dev2,
                        out_t=dW_t,
                        out_dtype=_storage_d,
                        zero_init_out=False,
                        ref_out=ref_out,
                        kernel_name=s1_art.kernel_name,
                        dump_fail=args.dump_fail,
                        extra_values=_inputs,
                        u8=_u8,
                        arch=arch,
                        compute_dtype=dtype,
                    )
                    if stopped:
                        if ws_dev is not None:
                            rt2.free(ws_dev)
                        rt2.free(dY_dev2)
                        rt2.free(X_dev2)
                        rt2.free(dW_dev2)
                        return 1, []

                ms = _stop.measure(
                    _launch_two_stage,
                    warmup=args.warmup,
                    iters=args.iters,
                    stream=0,
                    passed=kernel_passed,
                )
                if ms is None:
                    _stop.report(f"{s1_art.kernel_name} spk{_launch_sk}")
                    continue
                synchronize_and_release(0)

                cur_tflops = (flop / ms) * 1e-9
                cur_gbps = (bytes_xfer / ms) * 1e-6
                n_run += 1

                _va, _vb, _vc = WgradConvSpec.default_vector_sizes(
                    p.C, p.K, storage_dtype(dtype), split_k=_launch_sk
                )
                results.append(
                    Result(
                        kernel_name=s1_art.kernel_name,
                        tile_m=tile_m,
                        tile_n=tile_n,
                        tile_k=tile_k,
                        warp_m=warp_m,
                        warp_n=warp_n,
                        warp_tile_mn=warp_tile_mn,
                        warp_tile_k=warp_tile_k,
                        pipeline=pipeline,
                        epilogue=epilogue,
                        split_k=_launch_sk,
                        ms=ms,
                        tflops=cur_tflops,
                        gbps=cur_gbps,
                        vec_a=_va,
                        vec_b=_vb,
                        vec_c=_vc,
                        two_stage=True,
                        group_merge=_gm,
                        ws_replicas=spec.ws_replicas,
                        passed=kernel_passed,
                    )
                )
                print(
                    f"[{n_run:4d}] tile={tile_m}x{tile_n}x{tile_k} "
                    f"warp={warp_m}x{warp_n} "
                    f"atom={warp_tile_mn}x{warp_tile_mn}x{warp_tile_k} "
                    f"{pipeline}/{epilogue:9s} spk{_launch_sk}2s  "
                    f"{f'gm{_gm} ' if _gm > 1 else '    '}"
                    f"wsr{spec.ws_replicas} "
                    f"vec={_va}/{_vb}/{_vc} "
                    f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
                    flush=True,
                )

        if ws_dev is not None:
            rt2.free(ws_dev)
        rt2.free(dY_dev2)
        rt2.free(X_dev2)
        rt2.free(dW_dev2)

    # ---------------------------------------------------------------------------
    # Phase 3c – stream-K GPU run. Each launch zeroes what its reduction
    # accumulates into (dW for atomic, the scratch for workspace, the flag
    # table for linear/tree) and the workspace reduction runs its Stage 2.
    # ---------------------------------------------------------------------------
    if pending_sk:
        from dataclasses import replace as _dc_replace

        from kernels.common.conv_implicit_gemm_wgrad import wgrad_streamk_signature

        print(f"\nSweeping {len(pending_sk)} stream-K wgrad configs ...", flush=True)
        rt3 = Runtime()
        dY_dev3 = rt3.alloc(dY_t.nbytes)
        X_dev3 = rt3.alloc(X_t.nbytes)
        dW_dev3 = rt3.alloc(dW_t.nbytes)
        rt3.memcpy_h2d(dY_dev3, _u8(dY_t), dY_t.nbytes)
        rt3.memcpy_h2d(X_dev3, _u8(X_t), X_t.nbytes)
        _sk_stage2: dict = {}
        _sk_stopped = False
        try:
            for combo, spec, _, artifact in pending_sk:
                spec = _dc_replace(spec, streamk_ctas=args.streamk_ctas)
                _mode = _streamk_mode_label(spec.streamk, spec.streamk_reduction)
                _cfg_str = (
                    f"tile={spec.tile_m}x{spec.tile_n}x{spec.tile_k} "
                    f"warp={spec.warp_m}x{spec.warp_n} "
                    f"atom={spec.warp_tile_m}x{spec.warp_tile_n}x{spec.warp_tile_k} "
                    f"{spec.pipeline}/{spec.epilogue:9s}"
                )
                try:
                    launcher = KernelLauncher(
                        hsaco=artifact.hsaco,
                        kernel_name=artifact.kernel_name,
                        signature=wgrad_streamk_signature(spec),
                    )
                    run, sk_extras, pool = _streamk_launch(
                        rt=rt3,
                        launcher=launcher,
                        spec=spec,
                        problem=p,
                        arch=arch,
                        ptrs=(int(dY_dev3), int(X_dev3), int(dW_dev3)),
                        sizes=(dY_t.nbytes, X_t.nbytes, dW_t.nbytes),
                        stage2=_sk_stage2,
                        KernelLauncher=KernelLauncher,
                        LaunchConfig=LaunchConfig,
                    )
                except (HipError, ValueError) as e:
                    n_skipped += 1
                    print(f"[skip] stream-K {_cfg_str} {_mode}: {e}", flush=True)
                    continue
                try:
                    kernel_passed = None
                    if args.verify or args.dump_fail:
                        _sk_stopped, kernel_passed = _verify_kernel(
                            rt=rt3,
                            launch_fn=run,
                            out_dev=dW_dev3,
                            out_t=dW_t,
                            out_dtype=_storage_d,
                            zero_init_out=True,
                            ref_out=ref_out,
                            kernel_name=artifact.kernel_name,
                            dump_fail=args.dump_fail,
                            extra_values=_inputs,
                            u8=_u8,
                            arch=arch,
                            compute_dtype=dtype,
                        )
                        if _sk_stopped:
                            break
                    ms = _stop.measure(
                        run,
                        warmup=args.warmup,
                        iters=args.iters,
                        stream=0,
                        passed=kernel_passed,
                    )
                    if ms is None:
                        _stop.report(f"{artifact.kernel_name} {_mode}")
                        continue
                    synchronize_and_release(0)
                finally:
                    rt3.free(sk_extras["ws_ptr"])

                cur_tflops = (flop / ms) * 1e-9
                cur_gbps = (bytes_xfer / ms) * 1e-6
                n_run += 1
                _va, _vb, _vc = WgradConvSpec.default_vector_sizes(
                    p.C, p.K, storage_dtype(dtype), split_k=1
                )
                results.append(
                    Result(
                        kernel_name=artifact.kernel_name,
                        tile_m=spec.tile_m,
                        tile_n=spec.tile_n,
                        tile_k=spec.tile_k,
                        warp_m=spec.warp_m,
                        warp_n=spec.warp_n,
                        warp_tile_mn=spec.warp_tile_m,
                        warp_tile_k=spec.warp_tile_k,
                        pipeline=spec.pipeline,
                        epilogue=spec.epilogue,
                        split_k=1,
                        ms=ms,
                        tflops=cur_tflops,
                        gbps=cur_gbps,
                        vec_a=_va,
                        vec_b=_vb,
                        vec_c=_vc,
                        passed=kernel_passed,
                        streamk=spec.streamk,
                        streamk_reduction=spec.streamk_reduction,
                        streamk_ctas=pool,
                    )
                )
                print(
                    f"[{n_run:4d}] {_cfg_str} {_mode:<10s} ctas={pool:<5d} "
                    f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
                    flush=True,
                )
        finally:
            rt3.free(dY_dev3)
            rt3.free(X_dev3)
            rt3.free(dW_dev3)
        if _sk_stopped:
            return 1, []

    print(f"\nWgrad sweep done: {n_built} compiled, {n_skipped} skipped.", flush=True)

    if not results:
        print("No valid wgrad configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results, _failed = _rank_results(results, "wgrad ")
    if not results:
        print("No wgrad configuration passed verify.", file=sys.stderr)
        return 1, _failed
    top_n = min(args.top, len(results))

    print(f"\n{'='*92}")
    print(f"Top {top_n} wgrad configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*92}")
    hdr = f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  {'mode':<14}  config"
    print(hdr)
    print("-" * 92)
    for rank, r in enumerate(results[:top_n], 1):
        mode = f"spk{r.split_k}2s" if r.two_stage else f"spk{r.split_k}"
        if r.streamk != "off":
            mode = _streamk_mode_label(r.streamk, r.streamk_reduction)
        if r.group_merge > 1:
            mode += f" gm{r.group_merge}"
        if r.ws_replicas > 0:
            mode += f" wsr{r.ws_replicas}"
        cfg_str = (
            f"tile={r.tile_m}x{r.tile_n}x{r.tile_k} "
            f"warp={r.warp_m}x{r.warp_n} "
            f"atom={r.warp_tile_mn}x{r.warp_tile_mn}x{r.warp_tile_k} "
            f"vec={r.vec_a}/{r.vec_b}/{r.vec_c} "
            f"{r.pipeline}/{r.epilogue}"
            f"{' async' if r.async_dma else ''}"
        )
        print(
            f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}  {mode:<14}  {cfg_str}"
        )

    best = results[0]
    print(f"\nBest: {best.tflops:.1f} TFLOPS — {best.kernel_name}")
    return 0, results + _failed


def _run_dgrad_sweep(
    *,
    args,
    problem,
    dtype: str,
    arch: str,
    target,
    compile_kernel,
    jobs: int = 1,
    ConvDataSpec,
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
    is_valid_dgrad_spec,
    synchronize_and_release,
    time_launches,
    Runtime,
    KernelLauncher,
    LaunchConfig,
    u8,
    **_ignored,
) -> int:
    """Sweep dgrad configurations and rank by TFLOPS.

    Dgrad GEMM dims:
        M    = N*Hi*Wi      (input spatial positions)
        N_dg = C            (input channels)
        K_dg = Y*X*K        (filter spatial x output channels -- reduction)

    Operands:
        A (dY): output gradient, shape (N, Ho, Wo, K)
        B (W):  weights, shape (K, Y, X, C)
        D (dX): input gradient, shape (N, Hi, Wi, C)

    Split-K (``--split-k``):
        1        -- disabled (normal epilogue, z-grid = 1).
        >1       -- fixed degree; dX is zero-initialised before each launch,
                   kernel atomic-adds partials, result is final dX.
        0 (auto) -- sweep all degrees in _SPLIT_K_AUTO.
    """
    import ctypes

    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_args import ConvArgs

    _u8 = u8
    p = problem

    if p.is_3d:
        # The dgrad kernel (tilde sub-GEMMs, 4-D dX) is 2-D only.
        print(
            f"error: dgrad of a 3-D convolution ({p.short()}) is not supported "
            f"by the implicit-GEMM dgrad kernel (2-D only).",
            file=sys.stderr,
        )
        return 2, []

    _storage = storage_dtype(dtype)
    rng = np.random.default_rng(42)
    # NHWK / KYXC / NHWC; NDHWK / KZYXC / NDHWC for a 3-D problem.
    d_o, z, d_i = ((p.Do,), (p.Z,), (p.Di,)) if p.is_3d else ((), (), ())
    dY_t = storage.encode(
        _sweep_values((p.N, *d_o, p.Ho, p.Wo, p.K), args, rng), _storage
    )
    W_t = storage.encode(_sweep_values((p.K, *z, p.Y, p.X, p.cpg), args, rng), _storage)
    dX_t = np.empty((p.N, *d_i, p.Hi, p.Wi, p.C), dtype=dY_t.dtype)
    # --dump-fail saves the input values the kernel read beside a failure.
    _inputs = (
        {"dY": storage.decode(dY_t, _storage), "W": storage.decode(W_t, _storage)}
        if args.dump_fail
        else None
    )

    bytes_xfer = float(dY_t.nbytes + W_t.nbytes + dX_t.nbytes)
    flop = float(p.flops)

    vec_a, vec_b, vec_c = DgradConvSpec.default_vector_sizes(
        p.cpg, p.kpg, storage_dtype(dtype)
    )
    # AOT: dgrad signature with runtime dims + sub_gemm tilde buffer.
    # The dgrad ABI already carries the tilde record buffer; there is no
    # separate "extended" form.
    base_sig = conv_args_signature(
        storage_dtype(dtype), direction="dgrad", is_3d=p.is_3d
    )
    ext_sig = base_sig

    # Pre-compute dgrad AOT args.
    # Built per spec below; see the forward sweep.

    split_k_values = args.split_k_degrees if args.split_k == 0 else (args.split_k,)

    combos = dgrad_sweep_grid(split_k_values)

    if args.sample is not None:
        total = len(combos)
        combos = sample_combos(combos, args.sample, args.seed)
        print(
            f"Sampling {len(combos)}/{total} dgrad combinations "
            f"({args.sample*100:.0f}%, seed={args.seed}).",
            flush=True,
        )

    _spk_label = {0: "sweep", -1: "auto(CK)"}.get(args.split_k, str(args.split_k))
    print(
        f"Sweeping {len(combos)} dgrad combinations for {arch} {dtype} {p.short()} "
        f"(split_k={_spk_label}) ...",
        flush=True,
    )

    from kernels.common.conv_implicit_gemm_dgrad import pack_sub_gemm_buffer
    import struct as _struct

    # ---- Phase 1+2: build IR + compile in one parallel sweep ----
    # Workers that fail is_valid return None immediately, freeing the slot for
    # the next combo without blocking the rest of the pool.
    if jobs != 1:
        print(
            f"Building IR + compiling {len(combos)} dgrad combos in parallel ...",
            flush=True,
        )
    work = [(combo, problem, dtype, arch) for combo in combos]
    pending = _build_ir_parallel(work, _build_and_compile_dgrad_one, jobs)
    n_skipped = len(combos) - len(pending)
    n_built = len(pending)

    print(
        f"Compiled {n_built}/{len(pending)} dgrad kernels "
        f"({n_skipped} skipped total).",
        flush=True,
    )

    # ---- Phase 3: allocate GPU buffers, verify, benchmark ----
    rt = Runtime()
    results: List[Result] = []

    dY_dev = rt.alloc(dY_t.nbytes)
    W_dev = rt.alloc(W_t.nbytes)
    dX_dev = rt.alloc(dX_t.nbytes)
    rt.memcpy_h2d(dY_dev, _u8(dY_t), dY_t.nbytes)
    rt.memcpy_h2d(W_dev, _u8(W_t), W_t.nbytes)
    rt.memset(dX_dev, 0, dX_t.nbytes)

    ref_out: np.ndarray | None = None
    if args.verify or args.dump_fail:
        ref_out = _reference_output("dgrad", p, dY_t, W_t, _storage)
        print(
            f"Dgrad reference computed ({tuple(ref_out.shape)}, float64).", flush=True
        )

    _stop = EarlyStop.for_case(args, problem, dtype, "dgrad")
    n_measured = 0
    for _combo, spec, resolved_split_k, artifact in pending:
        sub_gemms = spec.compute_sub_gemms()
        buf_i32 = pack_sub_gemm_buffer(sub_gemms, spec.tile_m, spec.tile_n)
        buf_bytes = _struct.pack(f"{len(buf_i32)}i", *buf_i32)
        sgbuf_dev = rt.alloc(len(buf_bytes))
        rt.memcpy_h2d(
            sgbuf_dev,
            (ctypes.c_uint8 * len(buf_bytes)).from_buffer_copy(buf_bytes),
            len(buf_bytes),
        )
        flat_tiles = sub_gemms[-1].block_end
        # Conv group rides blockIdx.y (see conv_implicit_gemm_dgrad); the tilde
        # sub-GEMM geometry is channel-independent so flat_tiles is per-group.
        _groups = max(int(spec.problem.groups), 1)
        if spec.tapk_pp_persist or spec.xh_persist:
            from kernels.common.conv_implicit_gemm_dgrad import dgrad_persistent_grid
            from rocke.runtime.hip_module import get_device_num_cus

            flat_tiles = dgrad_persistent_grid(
                flat_tiles, 1, get_device_num_cus(0), per_cu=spec.xh_persist or 1
            )
        grid = (flat_tiles, _groups, resolved_split_k)
        # AOT: the whole problem shape travels as kernargs, including the
        # tilde record buffer the CTA dispatch search reads.
        values = ConvArgs.from_problem(
            p, direction="dgrad", tile_m=spec.tile_m, tile_n=spec.tile_n
        ).to_launch_values(
            int(dY_dev),
            int(W_dev),
            int(dX_dev),
            dY_t.nbytes,
            W_t.nbytes,
            dX_t.nbytes,
            sub_gemm_buf=int(sgbuf_dev),
            num_sub_gemms=len(sub_gemms),
        )

        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=ext_sig,
        )
        block = (spec.launch_block_size, 1, 1)
        stream = 0
        cfg = LaunchConfig(grid=grid, block=block, stream=stream)

        _zero_init = spec.needs_atomic

        kernel_passed = None
        if args.verify or args.dump_fail:
            stopped, kernel_passed = _verify_kernel(
                rt=rt,
                launcher=launcher,
                values=values,
                grid=grid,
                block=block,
                out_dev=dX_dev,
                out_t=dX_t,
                out_dtype=_storage,
                zero_init_out=_zero_init,
                ref_out=ref_out,
                kernel_name=artifact.kernel_name,
                dump_fail=args.dump_fail,
                extra_values=_inputs,
                u8=_u8,
                arch=arch,
                compute_dtype=dtype,
            )
            if stopped:
                rt.free(sgbuf_dev)
                rt.free(dY_dev)
                rt.free(W_dev)
                rt.free(dX_dev)
                return 1, []

        if _zero_init:
            from rocke.runtime import resolve_stream

            _atomic_stream = resolve_stream(stream)

            def _launch_atomic(_s=_atomic_stream):
                rt.memset_async(dX_dev, 0, dX_t.nbytes, _s)
                launcher(values, config=cfg)

            timed_fn = _launch_atomic
        else:
            timed_fn = launcher.bind(values, config=cfg)

        ms = _stop.measure(
            timed_fn,
            warmup=args.warmup,
            iters=args.iters,
            stream=stream,
            passed=kernel_passed,
        )
        if ms is None:
            _stop.report(artifact.kernel_name)
            continue
        synchronize_and_release(stream)

        cur_tflops = (flop / ms) * 1e-9
        cur_gbps = (bytes_xfer / ms) * 1e-6
        n_measured += 1

        results.append(
            Result(
                kernel_name=artifact.kernel_name,
                tile_m=spec.tile_m,
                tile_n=spec.tile_n,
                tile_k=spec.tile_k,
                warp_m=spec.warp_m,
                warp_n=spec.warp_n,
                warp_tile_mn=spec.warp_tile_m,
                warp_tile_k=spec.warp_tile_k,
                pipeline=spec.pipeline,
                epilogue=spec.epilogue,
                split_k=resolved_split_k,
                ms=ms,
                tflops=cur_tflops,
                gbps=cur_gbps,
                vec_a=vec_a,
                vec_b=vec_b,
                vec_c=vec_c,
                passed=kernel_passed,
            )
        )

        _lva = vec_a if resolved_split_k <= 1 else 1
        print(
            f"[{n_measured:4d}] tile={spec.tile_m}x{spec.tile_n}x{spec.tile_k} "
            f"warp={spec.warp_m}x{spec.warp_n} "
            f"atom={spec.warp_tile_m}x{spec.warp_tile_n}x{spec.warp_tile_k} "
            f"{spec.pipeline}/{spec.epilogue:9s} spk{resolved_split_k:<3d} "
            f"vec={_lva}/{vec_b}/{vec_c} "
            f"{cur_tflops:6.1f} TFLOPS  {ms:.3f} ms",
            flush=True,
        )

        rt.free(sgbuf_dev)

    rt.free(dY_dev)
    rt.free(W_dev)
    rt.free(dX_dev)

    print(
        f"\nDgrad sweep done: {n_measured} measured, {n_skipped} skipped.", flush=True
    )

    if not results:
        print("No valid dgrad configurations found.", file=sys.stderr)
        if _stop.summary():
            print(_stop.summary(), file=sys.stderr)
        return 1, []

    results, _failed = _rank_results(results, "dgrad ")
    if not results:
        print("No dgrad configuration passed verify.", file=sys.stderr)
        return 1, _failed
    top_n = min(args.top, len(results))

    print(f"\n{'='*80}")
    print(f"Top {top_n} dgrad configurations for {arch} {dtype} {p.short()}")
    print(f"{'='*80}")
    hdr = f"{'rank':>4}  {'TFLOPS':>7}  {'ms':>8}  {'GBps':>7}  config"
    print(hdr)
    print("-" * 80)
    for rank, r in enumerate(results[:top_n], 1):
        _lva_r = r.vec_a if r.split_k <= 1 else 1
        cfg_str = (
            f"tile={r.tile_m}x{r.tile_n}x{r.tile_k} "
            f"warp={r.warp_m}x{r.warp_n} "
            f"atom={r.warp_tile_mn}x{r.warp_tile_mn}x{r.warp_tile_k} "
            f"{r.pipeline}/{r.epilogue} spk{r.split_k} "
            f"vec={_lva_r}/{r.vec_b}/{r.vec_c}"
        )
        print(f"{rank:>4}  {r.tflops:>7.1f}  {r.ms:>8.3f}  {r.gbps:>7.1f}  {cfg_str}")

    best = results[0]
    print(f"\nBest: {best.tflops:.1f} TFLOPS — {best.kernel_name}")
    return 0, results + _failed


# ---------------------------------------------------------------------------
# AOT dispatch: --compile-all and --run-from-cache
# ---------------------------------------------------------------------------


def _cache_dispatch(args, arch, target, cases) -> int:
    """Handle the AOT-only benchmark modes.

    ``--compile-all`` fills the cache and never touches a GPU; the artifacts it
    writes are shape-generic, so the same cache serves every later run.
    ``--run-from-cache`` takes the parsed cases, asks the cache which kernels
    can run each one, and benchmarks those.
    """
    from pathlib import Path

    from benchmarks.common.kernel_sweep import compile_all, describe_cache
    from benchmarks.common.kernel_cache import KernelCache

    directions = (
        tuple(d.strip() for d in args.directions.split(",") if d.strip())
        if getattr(args, "directions", None)
        else None
    )
    for d in directions or ():
        if d not in ("fwd", "wgrad", "dgrad"):
            print(f"error: --directions: unknown direction {d!r}", file=sys.stderr)
            return 2

    if args.compile_all:
        cache_dir = Path(args.cache_dir) if args.cache_dir else Path("./kernel_cache")
        rc = 0
        for dtype in args.compile_dtypes:
            rc = max(
                rc,
                compile_all(
                    cache=KernelCache(cache_dir, arch),
                    arch=arch,
                    dtype=dtype,
                    target=target,
                    directions=directions or args.compile_directions,
                    jobs=max(1, int(args.jobs or 1)),
                    limit=args.limit,
                    streamk_modes=args.streamk_modes,
                    streamk_reductions=args.streamk_reductions,
                ),
            )
        return rc

    cache = KernelCache(Path(args.run_from_cache), arch)
    # Only the directions this run launches (see _run_from_cache): describing
    # the whole cache would parse every other direction's entries for nothing.
    used = directions or sorted(
        {case[2] if len(case) > 2 else args.direction for case in cases}
    )
    rc = describe_cache(cache, directions=used)
    if rc:
        return rc
    return _run_from_cache(args, arch, target, cases, cache, directions)


def _nhwc_candidates(candidates):
    """``candidates`` without the NCHW-output twins (``out_nchw``).

    A twin stores Y / dX channels-first (and a patch twin reads a KCYX
    filter), and this benchmark runs NHWC tensors only: it would be timed --
    and could rank first -- for a layout it does not produce.
    """
    return [c for c in candidates if not c[0].out_nchw]


def _filter_wgrad_two_stage_candidates(candidates, two_stage_mode):
    """Cached-candidate wgrad two-stage filter.

    By default both split-K reductions compete: the cached two-stage
    (scratch + reduce) kernels are timed next to the packed-atomic ones
    whatever C/groups is -- the JIT sweep builds them for odd C/groups only,
    but here they are already compiled, and deep f32-workspace splits beat
    the atomic ones on many even shapes. Only an explicit
    ``--two-stage never`` drops them outright; "auto" and "always" leave
    ``candidates`` untouched regardless of C/groups parity.
    """
    if two_stage_mode != "never":
        return candidates
    return [c for c in candidates if not c[0].two_stage]


def _run_from_cache(args, arch, target, cases, cache, directions) -> int:
    """Benchmark every cached kernel that can run each requested case.

    No cached kernel is compiled here: the whole point of the AOT split is
    that a compiled kernel is shape-generic, so picking one for a shape is a
    filter, not a build. The one exception is the two-stage wgrad Stage 2
    reduce, a small shape-generic kernel compiled once per dW dtype.
    """
    from benchmarks.common.module_cache import ModuleCache
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import HipError, Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    # A cached binary is shape-generic: its module is loaded on the first case
    # that offers it and reused by every later one.
    modules = ModuleCache(args.module_cache_bytes)
    # --skip-measured: cases a previous run of this sweep already recorded,
    # timed the way this run times them. Read before opening --results below:
    # when the two flags name the same file, the writer must not truncate it
    # out from under this read.
    done = measured_keys(args.skip_measured, "implicit", args.timing)
    # One row per case, for the comparison driver and the shard runner to
    # merge. Does nothing without --results.
    results_out = ResultsWriter(
        args.results,
        "implicit",
        args.timing,
        append=same_results_file(args.results, args.skip_measured),
        runners_up=args.runners_up,
        settings={"fill": conv_fill.describe(), "poison_out": _POISON_OUT},
    )
    # The run's measurement settings, echoed where the log starts and on
    # every --results row.
    print(f"settings: {results_out.settings}", flush=True)
    n_skipped = 0
    _u8 = as_u8_buffer

    overall_rc = 0
    pins = _load_pins(getattr(args, "pins", None))
    # Stage 2 reduce launchers for two-stage wgrad, compiled once per dW dtype.
    stage2_kernels: dict = {}
    # --kernels-file: only the cached kernels named there (labels as the
    # results print them, with or without the direction prefix)
    kernel_map = conv_fill.load_kernels_file(getattr(args, "kernels_file", None))
    for case_idx, case in enumerate(cases, 1):
        problem = case[0]
        case_dtype = case[1] if len(case) > 1 else args.dtype
        case_direction = case[2] if len(case) > 2 else args.direction

        for direction in directions or (case_direction,):
            if case_key(problem, case_dtype, direction) in done:
                # Counted, not printed: resuming a few thousand cases would
                # otherwise open with a few thousand lines of nothing.
                n_skipped += 1
                continue
            # The problem the kernels launch on (fwd and dgrad run width-folded, as
            # the dispatcher launches it); the tensors, the reference and the
            # FLOP count stay the case's own -- the fold keeps every byte.
            run_problem = _launch_problem(direction, problem)
            try:
                batch_chunks = _batch_chunks(direction, run_problem, case_dtype)
            except ValueError as e:
                print(
                    f"Case {case_idx} {problem.short()} {case_dtype} {direction}: {e}",
                    flush=True,
                )
                overall_rc = 1
                continue
            # A kernel launches on one batch slice at a time, so it is offered
            # against the largest slice: the grid limits apply to that.
            fit_problem = dc_replace(run_problem, N=batch_chunks[0][1])
            keep = (
                None
                if kernel_map is None
                else conv_fill.kernels_for(
                    kernel_map, case_key(problem, case_dtype, direction)
                )
            )
            candidates = _nhwc_candidates(
                (ident, path, meta)
                for ident, path, meta in cache.compatible(
                    fit_problem, direction=direction
                )
                if ident.dtype_a == case_dtype
                and (keep is None or ident.label() in keep)
            )
            if not candidates:
                _, why = next(
                    (
                        (i, cache.supports_problem(i, fit_problem)[1])
                        for i, _ in cache.list_all(direction)
                    ),
                    (None, "cache has no kernels for this direction"),
                )
                print(
                    f"Case {case_idx} {problem.short()} {case_dtype} {direction}: "
                    f"no compatible kernel ({why})",
                    flush=True,
                )
                continue

            if (
                direction == "wgrad"
                and problem.cpg == problem.kpg == 1 < problem.groups
            ):
                # Depthwise: the non-split kernel leaves one workgroup per
                # group and cannot fill the device, so -- as in the JIT
                # sweep -- only split-K kernels are offered. Stream-K
                # kernels (split_k = 1, but K partitioned over the CTA pool)
                # stay.
                candidates = [
                    c for c in candidates if c[0].split_k > 1 or c[0].streamk != "off"
                ]
                if not candidates:
                    print(
                        f"Case {case_idx} {problem.short()} {case_dtype} wgrad: "
                        f"no compatible kernel (depthwise runs split-K and "
                        f"stream-K kernels only; the cache has none for this "
                        f"shape)",
                        flush=True,
                    )
                    continue
            if direction == "wgrad" and len(batch_chunks) > 1:
                # A batch too large for the kernels' i32 addressing runs as
                # slices that accumulate into dW: only the kernels that add
                # into dW can serve it.
                candidates = [c for c in candidates if _wgrad_accumulates(c[0])]
                if not candidates:
                    print(
                        f"Case {case_idx} {problem.short()} {case_dtype} wgrad: "
                        f"no compatible kernel (the batch runs as "
                        f"{len(batch_chunks)} slices, which needs a split-K "
                        f"kernel that accumulates into dW)",
                        flush=True,
                    )
                    continue
            if direction == "wgrad":
                candidates = _filter_wgrad_two_stage_candidates(
                    candidates, args.two_stage
                )
                if not candidates:
                    print(
                        f"Case {case_idx} {problem.short()} {case_dtype} wgrad: "
                        "no compatible kernel (two-stage disabled by "
                        "--two-stage never)",
                        flush=True,
                    )
                    continue
            if direction == "wgrad":
                # Stream-K kernels run only when asked for (--streamk), and
                # only the requested modes/reductions, as in the JIT sweep.
                n_before = len(candidates)
                candidates = [
                    c
                    for c in candidates
                    if c[0].streamk == "off"
                    or (
                        c[0].streamk in args.streamk_modes
                        and c[0].streamk_reduction in args.streamk_reductions
                    )
                ]
                if not candidates:
                    print(
                        f"Case {case_idx} {problem.short()} {case_dtype} wgrad: "
                        f"no compatible kernel ({n_before} stream-K kernels "
                        f"filtered out; see --streamk / --streamk-reductions)",
                        flush=True,
                    )
                    continue
            pin = pins.get(case_key(problem, case_dtype, direction))
            if pin is not None:
                from kernels.conv.kernel_label import strip_launch_suffix

                candidates = [
                    c for c in candidates if c[0].label() == strip_launch_suffix(pin)
                ]
                if not candidates:
                    print(
                        f"Case {case_idx} {problem.short()} {case_dtype} {direction}: "
                        f"pinned kernel not in the cache: {pin}",
                        flush=True,
                    )
                    overall_rc = 1
                    continue
            args._pin_launch = pin
            if getattr(args, "deterministic", False):
                from benchmarks.common.det_classify import may_be_deterministic

                # Binary level: keep every binary some launch degree of which can
                # be deterministic; the per-degree check below decides each launch.
                n_before = len(candidates)
                candidates = [
                    c
                    for c in candidates
                    if may_be_deterministic(direction, c[0], args.deterministic)
                ]
                print(
                    f"  --deterministic: {len(candidates)} of {n_before} kernels kept",
                    flush=True,
                )
                if not candidates:
                    if pin is not None:
                        print(
                            f"Case {case_idx} {problem.short()} {case_dtype} {direction}: "
                            f"pinned kernel is not deterministic "
                            f"(--deterministic {args.deterministic}): {pin}",
                            flush=True,
                        )
                        overall_rc = 1
                    continue
            n_compatible = len(candidates)
            n_vec_pruned = 0
            if not args.all_vector_sizes:
                kept = _widest_vector_sizes(candidates)
                n_vec_pruned = len(candidates) - len(kept)
                candidates = kept
            if args.sample is not None:
                # Same sampling as the JIT sweep: a fixed-seed subset, so a
                # cache holding tens of thousands of kernels for one shape can
                # be surveyed in minutes rather than hours.
                candidates = sample_combos(
                    candidates, args.sample, args.seed + case_idx
                )
            print(
                f"\nCase {case_idx}: {problem.short()} {case_dtype} {direction} — "
                f"{n_compatible} compatible kernels"
                + (
                    f", {n_compatible - n_vec_pruned} with the widest vector "
                    f"sizes (--all-vector-sizes keeps them all)"
                    if n_vec_pruned
                    else ""
                )
                + (
                    f", sampled {len(candidates)} (--sample {args.sample})"
                    if args.sample is not None
                    else ""
                ),
                flush=True,
            )
            if len(batch_chunks) > 1:
                print(
                    f"  operands exceed the kernels' 2^31-byte addressing: each "
                    f"kernel runs as {len(batch_chunks)} launches over batch "
                    f"slices of N={', '.join(str(n) for _, n in batch_chunks)} "
                    f"and is timed over all of them",
                    flush=True,
                )

            case_storage = storage_dtype(case_dtype)
            rng = np.random.default_rng(42)
            # Operand shapes follow the direction: fwd contracts A x B -> D,
            # wgrad contracts dY x X -> dW, dgrad contracts dY x W -> dX. The
            # three tensors always bind to the same three kernarg slots, so
            # only their extents differ.
            if problem.is_3d:
                # NDHWC / NDHWK / KZYXC: the 3-D kernels index a depth axis.
                nhwc = (problem.N, problem.Di, problem.Hi, problem.Wi, problem.C)
                nhwk = (problem.N, problem.Do, problem.Ho, problem.Wo, problem.K)
                krsc = (problem.K, problem.Z, problem.Y, problem.X, problem.cpg)
            else:
                nhwc = (problem.N, problem.Hi, problem.Wi, problem.C)
                nhwk = (problem.N, problem.Ho, problem.Wo, problem.K)
                krsc = (problem.K, problem.Y, problem.X, problem.cpg)
            if direction == "wgrad":
                a_shape, b_shape, d_shape = nhwk, nhwc, krsc
            elif direction == "dgrad":
                a_shape, b_shape, d_shape = nhwk, krsc, nhwc
            else:
                a_shape, b_shape, d_shape = nhwc, krsc, nhwk

            if direction == "fwd":
                a_values = conv_fill.fill_x(a_shape, rng)
                b_values = conv_fill.fill_w(b_shape, case_dtype, rng)
            else:
                a_values = rng.uniform(-1.0, 1.0, a_shape)
                b_values = rng.uniform(-1.0, 1.0, b_shape)
            A_t = storage.encode(a_values, case_storage)
            B_t = storage.encode(b_values, case_storage)
            D_t = np.empty(d_shape, dtype=A_t.dtype)

            rt = Runtime()
            A_dev = rt.alloc(A_t.nbytes)
            B_dev = rt.alloc(B_t.nbytes)
            D_dev = rt.alloc(D_t.nbytes)
            rt.memcpy_h2d(A_dev, _u8(A_t), A_t.nbytes)
            rt.memcpy_h2d(B_dev, _u8(B_t), B_t.nbytes)

            flop = float(problem.flops)
            bytes_xfer = float(A_t.nbytes + B_t.nbytes + D_t.nbytes)
            results = []
            # --verify / --dump-fail: one reference per case and direction;
            # every cached kernel is checked against it before it is timed.
            ref_out = (
                _reference_output(direction, problem, A_t, B_t, case_storage)
                if args.verify or args.dump_fail
                else None
            )
            _stop = EarlyStop.for_case(args, problem, case_dtype, direction)
            n_failed = 0

            # Device scratch of the launch configs in flight (two-stage
            # workspaces, dgrad sub-GEMM tables): one per (kernel, degree),
            # so it is freed as the sweep goes rather than per case.
            live_extras: list = []

            # --fast-rank takes every kernel of the case, stream-K included:
            # its workspace is accounted like any other launch config's, and
            # its per-launch zeroing is queued rather than drained for.
            if args.fast_rank:
                if candidates:
                    failed, stopped = _fast_rank_candidates(
                        args=args,
                        candidates=candidates,
                        modules=modules,
                        direction=direction,
                        problem=problem,
                        run_problem=run_problem,
                        batch_chunks=batch_chunks,
                        case_dtype=case_dtype,
                        arch=arch,
                        rt=rt,
                        ptrs=(A_dev, B_dev, D_dev),
                        sizes=(A_t.nbytes, B_t.nbytes, D_t.nbytes),
                        stage2_kernels=stage2_kernels,
                        ref_out=ref_out,
                        D_t=D_t,
                        flop=flop,
                        bytes_xfer=bytes_xfer,
                        results=results,
                        stop=_stop,
                        u8=_u8,
                    )
                    n_failed += failed
                    if failed:
                        overall_rc = 1
                    if stopped:
                        for buf in (A_dev, B_dev, D_dev):
                            rt.free(buf)
                        return 1
                candidates = []

            n_cand = len(candidates)
            for cand_idx, (ident, hsaco_path, meta) in enumerate(candidates, 1):
                kernel_name = meta.get("kernel_name")
                if not kernel_name:
                    print(
                        f"  [skip] {ident.label()}: cache entry has no "
                        f"kernel_name (rebuild the cache)",
                        flush=True,
                    )
                    continue
                try:
                    launcher = modules.launcher(
                        hsaco_path=hsaco_path,
                        kernel_name=kernel_name,
                        signature=_signature_for_identity(ident, case_dtype),
                    )
                except HipError as e:
                    print(f"  [skip] {ident.label()}: {e}", flush=True)
                    continue

                # A stream-K binary partitions K itself over a CTA pool (a
                # kernarg) and has its own ABI, workspace and zeroing
                # contract per reduction, so it gets its own launch setup and
                # one launch; its workspace is released after the loop.
                sk_bound = None
                sk_live: list = []
                if direction == "wgrad" and ident.streamk != "off":
                    try:
                        sk_run, sk_extras, sk_label = _cached_streamk_run(
                            args,
                            problem,
                            ident,
                            rt,
                            arch,
                            launcher,
                            (A_dev, B_dev, D_dev),
                            (A_t.nbytes, B_t.nbytes, D_t.nbytes),
                            stage2_kernels,
                            KernelLauncher,
                            LaunchConfig,
                        )
                    except ValueError as e:
                        print(f"  [skip] {ident.label()}: {e}", flush=True)
                        continue
                    sk_live.append(sk_extras)
                    sk_bound = (sk_run, sk_label)

                # A split-K wgrad binary is one kernel for every degree > 1
                # (the degree is a kernarg), so --split-k decides whether it
                # is timed at one degree or at each degree it can use.
                if direction in ("wgrad", "fwd") and ident.split_k > 1:
                    degrees = _runtime_split_ks(
                        problem, ident, args.split_k, args.split_k_degrees
                    )
                    if not degrees:
                        print(
                            f"  [skip] {ident.label()}: "
                            + (
                                "no split-K degree > 1 fits this problem"
                                + (
                                    " (K tiles, i32 workspace, workgroup cap)"
                                    if direction == "fwd"
                                    else ""
                                )
                                if args.split_k == 0
                                else (
                                    "the forward split-K policy does not "
                                    "split this problem (the plain binary serves it)"
                                    if direction == "fwd" and args.split_k == -1
                                    else f"--split-k {args.split_k} does not fit "
                                    f"this problem (degree 1 is a separate "
                                    f"non-split-K binary)"
                                )
                            ),
                            flush=True,
                        )
                        continue
                else:
                    degrees = (None,)

                # --split-k-prune, as in the JIT sweep: degrees run from the
                # largest down, and once this kernel is PCT% off its best
                # degree (or early-stopped after one was measured) the
                # smaller degrees are not tried. A degree that is
                # early-stopped before any was measured does not prune: the
                # largest splits can be the slowest (K slices of a tile or
                # two, all contending on the output atomics) on a kernel
                # whose best degree is several steps down.
                kernel_best_ms = None
                _prune_stop = False
                for split_k in degrees:
                    if _prune_stop:
                        break
                    if getattr(args, "deterministic", False):
                        from benchmarks.common.det_classify import is_deterministic

                        if not is_deterministic(
                            direction, ident, split_k, args.deterministic
                        ):
                            continue
                    # Free the previous launch config's scratch before
                    # allocating the next. Every path that gets here has
                    # drained the device after its last launch: _verify_kernel
                    # fences its launches and copies the output back,
                    # time_launches drains whether it returns or raises (an
                    # early-stopped kernel returns from it too), and both
                    # exception handlers below drain before skipping a kernel.
                    _free_extras(rt, live_extras)
                    bound = sk_bound or _cached_bind_batch(
                        batch_chunks,
                        direction,
                        run_problem,
                        ident,
                        meta,
                        rt,
                        launcher,
                        case_dtype,
                        split_k,
                        (A_dev, B_dev, D_dev),
                        (A_t.nbytes, B_t.nbytes, D_t.nbytes),
                        arch,
                        stage2_kernels,
                        KernelLauncher,
                        LaunchConfig,
                        live_extras,
                    )
                    if bound is None:
                        continue
                    run, label = bound
                    if ref_out is not None:
                        # The output is zeroed first: the atomic split-K
                        # epilogues accumulate into it. A kernel that fails is
                        # reported and not timed, so it can never rank; so is
                        # one whose launch fails.
                        try:
                            if direction == "dgrad" and getattr(
                                ident, "dx_interior", 0
                            ):
                                # an interior launch leaves (or zeroes) the
                                # shell: checked as the fast-rank path does
                                passed = _verify_interior(
                                    rt=rt,
                                    run=run,
                                    ident=ident,
                                    problem=problem,
                                    out_dev=D_dev,
                                    out_t=D_t,
                                    out_dtype=case_storage,
                                    ref_out=ref_out,
                                    label=label,
                                    u8=_u8,
                                )
                                stopped = False
                            else:
                                stopped, passed = _verify_kernel(
                                    rt=rt,
                                    launch_fn=run,
                                    out_dev=D_dev,
                                    out_t=D_t,
                                    out_dtype=case_storage,
                                    zero_init_out=True,
                                    ref_out=ref_out,
                                    kernel_name=label,
                                    dump_fail=args.dump_fail,
                                    u8=_u8,
                                    arch=arch,
                                    compute_dtype=case_dtype,
                                    ref_floor=conv_fill.ref_floor(direction),
                                )
                        except (HipError, RuntimeError) as e:
                            print(f"  verify {label}: FAIL({e})", flush=True)
                            # A launch that raised can leave work queued
                            # before it (e.g. the two-stage scratch clear) in
                            # flight on this config's scratch. A drain that
                            # fails here ends the sweep: the device is in an
                            # error state and the scratch cannot be freed.
                            synchronize_and_release()
                            stopped, passed = False, False
                        if stopped:
                            _free_extras(rt, live_extras)
                            _free_extras(rt, sk_live)
                            for buf in (A_dev, B_dev, D_dev):
                                rt.free(buf)
                            return 1
                        if not passed:
                            n_failed += 1
                            overall_rc = 1
                            continue
                    try:
                        ms = _stop.measure(
                            run,
                            warmup=args.warmup,
                            iters=args.iters,
                            stream=0,
                        )
                    except (HipError, RuntimeError) as e:
                        print(f"  [skip] {ident.label()}: {e}", flush=True)
                        # time_launches drained before raising, but it does
                        # not raise a failed drain (the launch error is the
                        # one it reports). Drain again so a failed drain ends
                        # the sweep here rather than freeing this config's
                        # scratch with launches possibly still using it.
                        synchronize_and_release()
                        continue
                    if ms is None:
                        _stop.report(label)
                        if args.split_k_prune is not None and (
                            kernel_best_ms is not None
                        ):
                            break
                        continue
                    if args.split_k_prune is not None and split_k is not None:
                        # TFLOPS down PCT% from this kernel's best degree.
                        if kernel_best_ms is not None and kernel_best_ms <= ms * (
                            1.0 - args.split_k_prune / 100.0
                        ):
                            _prune_stop = True
                        if kernel_best_ms is None or ms < kernel_best_ms:
                            kernel_best_ms = ms
                    results.append(
                        (flop / (ms * 1e9), bytes_xfer / (ms * 1e6), ms, label)
                    )
                    # One line per measured launch, as the JIT sweep prints,
                    # so a long run shows its progress and partial results.
                    print(
                        f"  [{cand_idx:>{len(str(n_cand))}}/{n_cand}] "
                        f"{results[-1][0]:7.1f} TFLOPS  {ms:8.3f} ms  {label}",
                        flush=True,
                    )

                _free_extras(rt, sk_live)

            synchronize_and_release()
            # Safe only here: every candidate of this case has drained by now
            # (the device sync above), so no launch can still be using a
            # module end_case unloads.
            modules.end_case()
            _free_extras(rt, live_extras)
            for buf in (A_dev, B_dev, D_dev):
                rt.free(buf)
            if ref_out is not None:
                print(
                    f"  verify: {n_failed} of the launched kernels failed",
                    flush=True,
                )
            if not results:
                print("  No successful launches.", flush=True)
                if _stop.summary():
                    print(f"  {_stop.summary()}", flush=True)
                overall_rc = 1
                continue

            results.sort(key=lambda r: -r[0])
            top = min(args.top, len(results))
            print(f"  Top-{top}:", flush=True)
            for rank, (tflops, gbps, ms, label) in enumerate(results[:top], 1):
                print(
                    f"  {rank:>4}  {tflops:>7.1f} TFLOPS  {gbps:>7.1f} GB/s  "
                    f"{ms:>8.3f} ms  {label}",
                    flush=True,
                )
            # The line benchmark_conv_compare.py reads, as the JIT sweep prints.
            tflops, gbps, ms, label = results[0]
            print(f"\nBest: {tflops:.1f} TFLOPS — {label}  {ms:.3f} ms", flush=True)
            results_out.row(
                key=case_key(problem, case_dtype, direction),
                case=case_idx,
                shape=problem.short(),
                dtype=case_dtype,
                direction=direction,
                tflops=tflops,
                ms=ms,
                gbps=gbps,
                kernel=label,
                candidates=n_compatible,
                # The tail of the Top-N just printed, names only.
                runners_up=[r[-1] for r in results[1 : 1 + results_out.runners_up]],
            )

    results_out.close()
    if n_skipped:
        print(
            f"\n{n_skipped} case(s) skipped: already in {args.skip_measured}",
            flush=True,
        )
    if len(cases) > 1:
        print(f"\n{modules.summary()}", flush=True)
        if results_out.n_rows:
            print(f"{results_out.n_rows} row(s) written to {args.results}", flush=True)
    return overall_rc


def _load_pins(path) -> dict:
    """``{case key: kernel label [@split_k=...]}`` of a pins file (or ``{}``)."""
    if not path:
        return {}
    import json

    from benchmarks.common.early_stop import case_key as _ck

    out = {}
    for name, pin in json.load(open(path))["cases"].items():
        problem, dtype, forw = parse_miopen_cmd(pin["cmd"])
        direction = {1: "fwd", 2: "dgrad", 4: "wgrad"}.get(int(forw))
        if direction is None:
            raise SystemExit(f"--pins: {name}: the command must name one direction")
        out[_ck(problem, dtype, direction)] = pin["kernel"]
    return out


def _launch_problem(direction, problem):
    """The problem the cached kernels of ``direction`` launch on for ``problem``.

    A forward or dgrad pass whose width folds into its channels runs folded
    (:func:`kernels.common.conv_implicit_gemm_dgrad.fold_width`) -- the same
    bytes in all three tensors, fewer and wider sub-GEMMs (dgrad) or
    vector-wide patch rows (fwd) -- exactly as ``dispatch.grouped_convolution``
    launches it, so what is benchmarked here is what dispatch runs. Every
    other problem (and wgrad) launches as it is.
    """
    if direction not in ("fwd", "dgrad"):
        return problem
    from kernels.common.conv_implicit_gemm_dgrad import fold_width

    return fold_width(problem)


def _extras_bytes(extras) -> int:
    """Device bytes :func:`_extras_and_grid` allocated for one launch config."""
    return (
        int(extras.get("ws_bytes", 0))
        + int(extras.get("sub_gemm_bytes", 0))
        + int(extras.get("sk_flags_bytes", 0))
    )


def _pinned_launch_deterministic(direction, ident, split_k, args) -> bool:
    """True unless ``--deterministic`` is set and ``ident`` launched at
    ``split_k`` (a pinned degree, possibly a :class:`TailSplit`) is not
    deterministic under it (:func:`benchmarks.common.det_classify.is_deterministic`)."""
    mode = getattr(args, "deterministic", False)
    if not mode:
        return True
    from benchmarks.common.det_classify import is_deterministic

    return is_deterministic(direction, ident, split_k, mode)


def _fast_rank_candidates(
    *,
    args,
    candidates,
    modules,
    direction,
    problem,
    run_problem,
    batch_chunks,
    case_dtype,
    arch,
    rt,
    ptrs,
    sizes,
    stage2_kernels,
    ref_out,
    D_t,
    flop,
    bytes_xfer,
    results,
    stop,
    u8,
):
    """Rank one case's cached kernels with :mod:`benchmarks.common.batched_timing`.

    The probe times every kernel with one device drain per chunk instead of
    three per kernel, and only the best ``--fast-rank-finalists`` are timed
    again with the full ``--warmup``/``--iters``; those are the numbers that
    reach ``results``.

    What makes this harder here than in the direct-conv sweep is scratch. A
    serial sweep frees a launch config's workspace before binding the next, so
    it holds one; a probe holds a kernel's launch for as long as it could
    still rank. Only two directions allocate any: dgrad's sub-GEMM table (a
    few KB) and two-stage wgrad's f32 workspace (which is not small). So the
    chunk is closed on a byte budget as well as a count, and a kernel the
    probe rules out gives its scratch back at the end of the chunk that
    measured it.

    Stream-K kernels rank here too. Their workspace is per launch config, as
    the two-stage one is, so it is accounted and released the same way; what
    kept them out was the zeroing their reduction needs before every launch,
    which used to drain the device and so serialised the batch around them.
    It is queued on the launch stream now (see :func:`_streamk_launch`), and
    same-stream FIFO is what makes it safe for the ``atomic`` reduction to
    clear the shared dW while the previous candidate's launches are still in
    flight.

    Two differences from the serial path, both of them the point of the flag:
    ``--verify`` checks the finalists rather than every kernel, and
    ``--split-k-prune`` does not apply (a kernel's degrees are ranked like any
    other candidates, and a probe launch costs about what the prune saved).

    Returns ``(n_failed, stopped)``; ``stopped`` is a ``--dump-fail`` dump,
    which ends the sweep as it does on the serial path.
    """
    from benchmarks.common import batched_timing
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import HipError
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    # (identity, path, meta, split_k). The split-K sweep is flattened into the
    # candidate list so a degree ranks like any other kernel.
    items = []
    for ident, hsaco_path, meta in candidates:
        if not meta.get("kernel_name"):
            print(
                f"  [skip] {ident.label()}: cache entry has no kernel_name "
                f"(rebuild the cache)",
                flush=True,
            )
            continue
        degrees = _fast_rank_degrees(direction, problem, ident, args)
        if not degrees:
            print(
                f"  [skip] {ident.label()}: no split-K degree fits this "
                f"problem (see --split-k)",
                flush=True,
            )
            continue
        for split_k in degrees:
            if getattr(args, "deterministic", False):
                from benchmarks.common.det_classify import is_deterministic

                if not is_deterministic(direction, ident, split_k, args.deterministic):
                    continue
            items.append((ident, hsaco_path, meta, split_k))

    pin = getattr(args, "_pin_launch", None)
    if pin is not None:
        # A pinned case runs its pinned launch only (same label spelling as
        # the results: identity label + " @split_k=<degree>"). The pinned
        # degree is launched even when this run's degree list does not offer
        # it -- a pin is a launch, not a filter on the sweep.
        want = " ".join(pin.split())
        m = re.search(r"@split_k=(\d+)(?:/full(\d+))?", want)
        if m and candidates:
            sk = int(m.group(1))
            if m.group(2) is not None:
                sk = TailSplit(sk, int(m.group(2)))
            ident, hsaco_path, meta = candidates[0]
            if ident.label() == want.split()[0] and not any(
                it[0].label() == ident.label() and str(it[3]) == str(sk) for it in items
            ):
                # The per-degree --deterministic filter above never saw this
                # degree: check it here, and fail the case rather than time a
                # launch the run promised to exclude.
                if not _pinned_launch_deterministic(direction, ident, sk, args):
                    print(
                        f"  pinned launch is not deterministic "
                        f"(--deterministic {args.deterministic}): {pin}",
                        flush=True,
                    )
                    return 1, False
                items.append((ident, hsaco_path, meta, sk))
        items = [
            it
            for it in items
            if (it[0].label() + (f" @split_k={it[3]}" if it[3] is not None else ""))
            == want
        ]
        items = items[:1]  # a launch some degree lists offer twice runs once
        if not items:
            print(
                f"  [skip] pinned launch not offered for this case: {pin}", flush=True
            )
    n = len(items)
    if not n:
        return 0, False
    width = len(str(n))
    owned: dict = {}  # item index -> the extras its bind allocated
    labels: dict = {}
    held = {"bytes": 0}
    state = {"stopped": False}

    def _release(mine) -> None:
        for extras in mine:
            held["bytes"] -= _extras_bytes(extras)
            for key in ("ws_ptr", "sub_gemm_buf", "sk_flags"):
                if key in extras:
                    rt.free(extras[key])

    def make_run(i):
        ident, hsaco_path, meta, split_k = items[i]
        # A kernel swept at several split-K degrees is one binary, and so is
        # one offered to the next case: the module cache holds it for both.
        try:
            launcher = modules.launcher(
                hsaco_path=hsaco_path,
                kernel_name=meta["kernel_name"],
                signature=_signature_for_identity(ident, case_dtype),
            )
        except HipError as e:
            print(f"  [skip] {ident.label()}: {e}", flush=True)
            return None
        mine: list = []
        if direction == "wgrad" and ident.streamk != "off":
            # Its own ABI, workspace and zeroing contract; one launch, on the
            # case's problem rather than a batch slice, as the serial path
            # runs it.
            try:
                sk_run, sk_extras, sk_label = _cached_streamk_run(
                    args,
                    problem,
                    ident,
                    rt,
                    arch,
                    launcher,
                    ptrs,
                    sizes,
                    stage2_kernels,
                    KernelLauncher,
                    LaunchConfig,
                )
            except ValueError as e:
                print(f"  [skip] {ident.label()}: {e}", flush=True)
                return None
            mine.append(sk_extras)
            bound = (sk_run, sk_label)
        else:
            bound = _cached_bind_batch(
                batch_chunks,
                direction,
                run_problem,
                ident,
                meta,
                rt,
                launcher,
                case_dtype,
                split_k,
                ptrs,
                sizes,
                arch,
                stage2_kernels,
                KernelLauncher,
                LaunchConfig,
                mine,
            )
        if bound is None:
            _release(mine)
            return None
        owned[i] = mine
        held["bytes"] += sum(_extras_bytes(e) for e in mine)
        run, labels[i] = bound
        return run

    def on_drop(i) -> None:
        _release(owned.pop(i, ()))

    def on_probe(r) -> None:
        if r.failed:
            return
        print(
            f"  [{r.index + 1:>{width}}/{n}] probe {r.probe_ms:8.3f} ms  "
            f"{labels[r.index]}",
            flush=True,
        )

    def on_finalist(i, run):
        if ref_out is None:
            return None
        if direction == "dgrad" and getattr(items[i][0], "dx_interior", 0):
            try:
                return _verify_interior(
                    rt=rt,
                    run=run,
                    ident=items[i][0],
                    problem=problem,
                    out_dev=ptrs[2],
                    out_t=D_t,
                    out_dtype=storage_dtype(case_dtype),
                    ref_out=ref_out,
                    label=labels[i],
                    u8=u8,
                )
            except (HipError, RuntimeError) as e:
                print(f"  verify {labels[i]}: FAIL({e})", flush=True)
                synchronize_and_release()
                return False
        try:
            stopped, passed = _verify_kernel(
                rt=rt,
                launch_fn=run,
                out_dev=ptrs[2],
                out_t=D_t,
                out_dtype=storage_dtype(case_dtype),
                zero_init_out=True,
                ref_out=ref_out,
                kernel_name=labels[i],
                dump_fail=args.dump_fail,
                u8=u8,
                arch=arch,
                compute_dtype=case_dtype,
                ref_floor=conv_fill.ref_floor(direction),
            )
        except (HipError, RuntimeError) as e:
            print(f"  verify {labels[i]}: FAIL({e})", flush=True)
            # A launch that raised can leave queued work in flight on this
            # config's scratch; drain before anything frees it.
            synchronize_and_release()
            return False
        state["stopped"] = state["stopped"] or stopped
        return passed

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
        timing=args.timing,
        recheck=args.fast_rank_recheck,
        recheck_rounds=args.fast_rank_recheck_rounds,
        recheck_iters=args.fast_rank_recheck_iters,
        recheck_window=args.fast_rank_recheck_window,
        reprobe=args.fast_rank_reprobe,
        interleave=args.fast_rank_interleave,
        reprobe_staged=args.fast_rank_reprobe_staged,
        on_probe=on_probe,
        on_finalist=on_finalist,
        on_drop=on_drop,
        held_bytes=lambda: held["bytes"],
        chunk_bytes=args.fast_rank_scratch * 1024 * 1024,
    )

    n_probed = sum(1 for r in ranked if r.probe_ms is not None)
    n_final = sum(1 for r in ranked if r.is_finalist)
    print(
        f"  probe: {n_probed}/{n} timed, {n_final} finalist(s) measured in full "
        f"({args.timing} timing)",
        flush=True,
    )
    n_failed = 0
    for r in ranked:
        if r.ms is None:
            continue
        if r.passed is False:
            # As on the serial path: a kernel that failed verification is
            # reported and never ranked.
            n_failed += 1
            continue
        stop.note(r.ms, passed=r.passed)
        results.append(
            (flop / (r.ms * 1e9), bytes_xfer / (r.ms * 1e6), r.ms, labels[r.index])
        )
        print(
            f"  [{r.index + 1:>{width}}/{n}] {results[-1][0]:7.1f} TFLOPS  "
            f"{r.ms:8.3f} ms  {labels[r.index]}",
            flush=True,
        )

    # The finalists were timed holding theirs; nothing outside this call owns
    # any of it.
    for i in list(owned):
        _release(owned.pop(i))
    return n_failed, state["stopped"]


def _free_extras(rt, live_extras: list) -> None:
    """Free the device buffers :func:`_extras_and_grid` allocated, and forget them."""
    for extras in live_extras:
        for key in ("ws_ptr", "sub_gemm_buf", "sk_flags"):
            if key in extras:
                rt.free(extras[key])
    live_extras.clear()


def _widest_vector_sizes(candidates):
    """Keep only the kernels that use the widest vector widths the problem admits.

    The cache holds a binary per (vector_size_a, vector_size_b,
    vector_size_c) of every configuration, so a problem whose channel runs
    allow 8-wide access is offered the 8-, 4-, 2- and 1-wide copies of each
    kernel -- and tiles too small for 8-wide loads (too few elements per
    thread) only in narrower copies. Narrower access does not win, so only the
    kernels at the problem's widest combination are run.

    "Widest" is taken per kernel kind -- direction, epilogue, split-K mode,
    group merging and the K loop (synchronous or async-DMA) -- because the
    kind caps some widths regardless of the problem: the default epilogue
    stores scalar (c = 1), a group-merged kernel derives its widths in the
    builder (recorded as 0), and an async-DMA kernel records the chunk widths
    its copies use where a synchronous one records its width caps, which its
    loader can narrow at build time, so the two do not compare. Default-epilogue
    kernels are dropped altogether where a kernel of the same kind can store
    wider than 1 for this problem -- except for wave64 wgrad (see below).
    ``supports_problem`` has already dropped widths the problem cannot take,
    so the widest combination present in a kind is the problem's maximum;
    configurations that cannot reach it are dropped, and every configuration
    left runs exactly one combination. Widest = greatest (sum, a, b, c).
    """

    def kind(ident):
        return (
            ident.direction,
            ident.epilogue,
            ident.split_k,
            ident.two_stage,
            ident.group_merge,
            ident.streamk,
            ident.streamk_reduction,
            bool(getattr(ident, "async_dma", False)),
        )

    def rank(ident):
        # An async-DMA binary leaves A / B unset and records the chunk widths
        # its copies use instead; it ranks by those against the other async
        # binaries of its kind (kind() keeps it apart from the synchronous
        # kernels, whose recorded caps are not their effective load widths).
        a = ident.vector_size_a
        b = ident.vector_size_b
        if a is None:
            a = getattr(ident, "async_chunk_a", 0) or 8
        if b is None:
            b = getattr(ident, "async_chunk_b", 0) or 8
        c = ident.vector_size_c or 0
        return (a + b + c, a, b, c)

    # The default epilogue stores scalar (c = 1) straight from the MMA
    # accumulators. Where the same kind of kernel can store wider -- a
    # cshuffle variant reaching c > 1 for this problem -- the default-epilogue
    # kernels are dropped. Where nothing stores wider (two-stage wgrad is
    # default-only, or the problem's output run is odd) they stay.
    def store_kind(ident):
        return (
            ident.direction,
            ident.split_k,
            ident.two_stage,
            ident.group_merge,
            ident.streamk,
            ident.streamk_reduction,
        )

    widest_store = {}
    for ident, *_ in candidates:
        k = store_kind(ident)
        widest_store[k] = max(widest_store.get(k, 0), ident.vector_size_c)
    # wave64 wgrad keeps them: its default epilogue needs no LDS C tile, which
    # on the wgrad tiles is larger than the A/B tiles and caps the resident
    # workgroups per CU, so the scalar-store kernel stays a candidate even
    # where a cshuffle one stores wider. So do the lds_xor K loops: there the default
    # epilogue's point is the LDS the cshuffle C tile would take (one more
    # workgroup per CU), not the store width (gfx942 3-D fwd, 256x64x32).
    candidates = [
        c
        for c in candidates
        if not (
            c[0].epilogue == "default"
            and not (c[0].direction == "wgrad" and c[0].wave_size == 64)
            and widest_store[store_kind(c[0])] > 1
            and not getattr(c[0], "lds_xor", False)
        )
    ]

    best = {}
    for ident, *_ in candidates:
        k = kind(ident)
        if k not in best or rank(ident) > best[k]:
            best[k] = rank(ident)
    return [c for c in candidates if rank(c[0]) == best[kind(c[0])]]


def _reference_output(
    direction: str,
    problem,
    A_t: np.ndarray,
    B_t: np.ndarray,
    storage_dtype_name: str,
) -> np.ndarray:
    """float64 reference output of a ``direction`` kernel, for --verify.

    ``A_t`` / ``B_t`` are the stored (``storage_dtype_name``) operands bound to
    the A / B kernarg slots: X / W (fwd), dY / X (wgrad), dY / W (dgrad). The
    forward reference is rounded to the output storage dtype and the backward
    ones are not, as the sweeps compared them before.
    """
    a_values = storage.decode(A_t, storage_dtype_name)
    b_values = storage.decode(B_t, storage_dtype_name)
    if direction == "wgrad":
        return conv_wgrad_reference(b_values, a_values, problem)
    if direction == "dgrad":
        return conv_dgrad_reference(a_values, b_values, problem)
    reference = conv_fwd_reference(a_values, b_values, problem)
    return storage.round_to(reference, storage_dtype_name).astype(np.float64)


def _signature_for_identity(ident, dtype):
    """Launch signature matching what this cached kernel was built with."""
    from kernels.common.conv_abi import conv_args_signature

    if ident.direction == "wgrad":
        return conv_args_signature(
            storage_dtype(dtype),
            direction="wgrad",
            is_3d=ident.is_3d,
            two_stage=ident.two_stage,
            streamk=ident.streamk_reduction if ident.streamk != "off" else None,
            **(
                {"split_flags": True}
                if (getattr(ident, "ws_fuse", 0) or getattr(ident, "ws_tree", 0))
                else {}
            ),
        )
    if ident.direction == "dgrad":
        return conv_args_signature(
            storage_dtype(dtype), direction="dgrad", is_3d=ident.is_3d
        )
    return conv_args_signature(
        storage_dtype(dtype),
        is_3d=ident.is_3d,
        two_stage=ident.two_stage,
        split_k=ident.split_k > 1 and not ident.two_stage,
        split_tail=bool(getattr(ident, "split_tail", False)),
        split_flags=bool(
            getattr(ident, "split_flag_store", False)
            or getattr(ident, "split_zero_first", False)
        ),
        **({"split_det": True} if getattr(ident, "split_det", False) else {}),
    )


def _ws_replicas_of(ident) -> int:
    """Scratch slabs per group of a cached two-stage wgrad binary.

    Recorded in the identity; entries that predate the field were all built
    with the default count.
    """
    from kernels.common.conv_implicit_gemm_wgrad import wgrad_ws_replicas

    return wgrad_ws_replicas(ident.ws_replicas)


def _ws_slabs_used(problem, ident, split_k) -> int:
    """Scratch slabs a two-stage wgrad launch at ``split_k`` actually touches.

    Stage 1 picks slab ``blockIdx.z % R`` (ungrouped, no group merging), and
    z runs over the ``split_k`` slices only, so a launch whose degree is below
    the binary's replica count ``R`` never writes slabs ``split_k .. R-1``.
    Zeroing and folding just the first ``min(R, split_k)`` slabs gives the
    same dW bit for bit (the skipped slabs only ever add +0.0) and saves
    ``(R - split_k)`` dW-sized f32 clears and reads. Grouped /
    group-merged launches index slabs by group too and keep all ``R``, and so
    does every 2-D launch (the dispatch launch plan allocates and folds all
    ``R`` for it). ``ROCKE_WGRAD_WS_ALL_SLABS=1`` restores the full clear and
    fold.
    """
    reps = _ws_replicas_of(ident)
    if (
        os.environ.get("ROCKE_WGRAD_WS_ALL_SLABS", "0") not in ("", "0")
        or not problem.is_3d
        or max(1, problem.groups) > 1
        or max(1, getattr(ident, "group_merge", 1) or 1) > 1
        or getattr(ident, "streamk", "off") != "off"
        or not split_k
        or split_k < 1
    ):
        return reps
    return max(1, min(reps, int(split_k)))


def _wgrad_s2_rezero() -> bool:
    """ROCKE_WGRAD_S2_REZERO=1: self-clearing two-stage scratch (see _stage2_reduce)."""
    return os.environ.get("ROCKE_WGRAD_S2_REZERO", "0") not in ("", "0")


# The canonical Stage 2 of a cached two-stage wgrad launch (what every pin and
# route of a two-stage wgrad kernel is verified and timed with): a 4-wide
# vector fold where the dW row length allows, and above STAGE2_FOLD_MIN slabs
# the looped slab-parallel fold STAGE2_FOLD. The ROCKE_WGRAD_S2_* variables
# (:data:`STAGE2_ENV`) override it for experiments only;
# :func:`stage2_env_overrides` lists the ones set, so replay / route checks can
# refuse them.
STAGE2_VEC = 4
STAGE2_FOLD_MIN = 16
STAGE2_FOLD = {"fold_loop": 4, "slab_par": 4, "tile_m": 1}
STAGE2_ENV = (
    "ROCKE_WGRAD_S2_VEC",
    "ROCKE_WGRAD_S2_REZERO",
    "ROCKE_WGRAD_S2_FOLD_MIN",
    "ROCKE_WGRAD_S2_FOLD_U",
    "ROCKE_WGRAD_S2_FOLD_P",
    "ROCKE_WGRAD_S2_FOLD_TM",
    "ROCKE_WGRAD_WS_ALL_SLABS",
    "ROCKE_PBD_S2_MSPLIT",
    "ROCKE_PBD_S2_MCH",
    "ROCKE_PBD_S2_UNROLL",
    "ROCKE_PBD_S2_WWG",
    "ROCKE_PBD_S2_LOAD_AUX",
    "ROCKE_PBD_S2_PIXPRE",
)


def stage2_env_overrides() -> dict:
    """``{name: value}`` of the Stage-2 override variables set in the environment."""
    return {k: os.environ[k] for k in STAGE2_ENV if os.environ.get(k, "") != ""}


def stage2_policy(
    problem,
    ws_replicas: int,
    *,
    vec: int = STAGE2_VEC,
    rezero: bool = False,
    ws_bf16: bool = False,
    fold_min: int = STAGE2_FOLD_MIN,
    fold: "dict | None" = None,
) -> dict:
    """``WgradReduceSpec`` fields (beyond problem / dtype / groups / replicas)
    of the Stage 2 folding ``ws_replicas`` slabs. Pure: the defaults are the
    canonical Stage 2; :func:`_stage2_reduce` passes the env overrides."""
    from kernels.common.conv_wgrad_workspace_reduce import _wg_N as _s2_wg_N

    if vec <= 1 or _s2_wg_N(problem) % vec:
        vec = 1
    # rezero (opt-in): the fold leaves the scratch zero
    # (WgradReduceSpec.rezero) and the launcher skips its per-launch clear.
    rz = 1 if (vec > 1 and rezero) else 0
    if ws_bf16 and vec <= 1:
        raise ValueError(
            "bf16 scratch slabs (ws_store 2) need the vector Stage 2 (wg_N % 4 == 0)"
        )
    # Many slabs (ws_store at a large split degree, the deterministic wgrad):
    # a looped, slab-parallel ordered fold instead of the flat R-load unroll.
    # Only above fold_min slabs, so binaries folding fewer are unchanged.
    out = {}
    if vec > 1:
        out["vec"] = vec
    if rz:
        out["rezero"] = rz
    if ws_bf16:
        out["ws_bf16"] = True
    if vec > 1 and not rz and max(1, problem.groups) == 1 and ws_replicas > fold_min:
        out.update(STAGE2_FOLD if fold is None else fold)
    return out


def _stage2_reduce(
    problem,
    dtype_d,
    arch,
    compiled,
    KernelLauncher,
    ws_replicas,
    rezero_ok=True,
    ws_bf16=False,
):
    """Stage 2 (scratch fold + cast to dW) for a cached two-stage wgrad kernel.

    The reduce kernel takes wg_M / wg_N / groups as kernargs, so its IR
    depends only on the dW dtype and the replica count -- which must be the
    Stage 1 binary's, or the fold covers the wrong slabs. It is compiled once
    per (dtype, replicas) in a run (``compiled`` memoises it) rather than
    cached. Returns ``(launcher, spec)``.
    """
    from rocke import compile_kernel
    from kernels.common.conv_wgrad_workspace_reduce import (
        WgradReduceSpec,
        build_conv_wgrad_workspace_reduce,
        wgrad_reduce_signature,
    )

    # The canonical Stage 2 (stage2_policy), with the ROCKE_WGRAD_S2_*
    # experiment overrides applied: 4 N elements per thread (16-byte f32
    # loads, 8-byte bf16 stores) when the dW row length allows
    # (ROCKE_WGRAD_S2_VEC=1 keeps the scalar fold), the opt-in rezero, and the
    # looped fold above ROCKE_WGRAD_S2_FOLD_MIN slabs.
    fields = stage2_policy(
        problem,
        ws_replicas,
        vec=int(os.environ.get("ROCKE_WGRAD_S2_VEC", str(STAGE2_VEC)) or STAGE2_VEC),
        rezero=rezero_ok and _wgrad_s2_rezero(),
        ws_bf16=ws_bf16,
        fold_min=int(
            os.environ.get("ROCKE_WGRAD_S2_FOLD_MIN", str(STAGE2_FOLD_MIN))
            or STAGE2_FOLD_MIN
        ),
        fold={
            "fold_loop": int(os.environ.get("ROCKE_WGRAD_S2_FOLD_U", "") or 0)
            or STAGE2_FOLD["fold_loop"],
            "slab_par": int(os.environ.get("ROCKE_WGRAD_S2_FOLD_P", "") or 0)
            or STAGE2_FOLD["slab_par"],
            "tile_m": int(os.environ.get("ROCKE_WGRAD_S2_FOLD_TM", "") or 0)
            or STAGE2_FOLD["tile_m"],
        },
    )
    vec, rz = fields.get("vec", 1), fields.get("rezero", 0)
    _fold = {k: fields[k] for k in STAGE2_FOLD if k in fields}
    spec = WgradReduceSpec(
        problem=problem,
        dtype_d=dtype_d,
        groups=problem.groups,
        ws_replicas=ws_replicas,
        **fields,
    )
    key = (
        (dtype_d, ws_replicas, vec, rz)
        + (("wsb",) if ws_bf16 else ())
        + tuple(sorted(_fold.items()))
    )
    if key not in compiled:
        art = compile_kernel(build_conv_wgrad_workspace_reduce(spec), arch=arch)
        compiled[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=wgrad_reduce_signature(spec),
        )
    return compiled[key], spec


def _pbd_msplit(ident) -> int:
    """Stage-2 workgroups per split tile: ROCKE_PBD_S2_MSPLIT, else every
    MFMA row block of a warp its own (at most 4)."""
    mfm = ident.tile_m // (ident.warp_m * ident.warp_tile_m)
    want = int(os.environ.get("ROCKE_PBD_S2_MSPLIT", "0") or 0) or min(4, mfm)
    while mfm % want:
        want -= 1
    return max(1, want)


def _pbd_stage2_run(
    run1,
    ident,
    problem,
    extras,
    ptrs,
    sizes,
    arch,
    compiled,
    KernelLauncher,
    LaunchConfig,
):
    """``run1`` followed by the pp_box_det stage-2 fold (conv_dgrad_box_det),
    compiled once per tile geometry in a run (``compiled`` memoises it)."""
    from rocke import compile_kernel
    from benchmarks.common.det_classify import pbd_slot_bytes
    from kernels.conv.conv_dgrad_box_det import (
        DgradBoxDetReduceSpec,
        build_dgrad_box_det_reduce,
        dgrad_box_det_reduce_signature,
    )

    lay = extras["pbd"]
    if ident.pp_box_det >= 3:
        return run1  # (the last slice of a tile folds in-kernel)
    if not lay["n_tiles"]:
        return run1
    dt = ident.dtype_d
    vec = ident.vector_size_c or 8
    msplit = _pbd_msplit(ident)
    g = ident.tile_m // (ident.warp_m * ident.warp_tile_m) // msplit
    mch = max(
        1,
        int(os.environ.get("ROCKE_PBD_S2_MCH", "0") or 0)
        or getattr(ident, "cshuffle_m_chunks", 1)
        or 1,
    )
    while g % mch:
        mch -= 1
    spec = DgradBoxDetReduceSpec(
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        warp_m=ident.warp_m,
        warp_n=ident.warp_n,
        dtype_d=dt,
        store_vec=vec,
        m_chunks=mch,
        wave_size=ident.wave_size,
        msplit=msplit,
        unroll=int(os.environ.get("ROCKE_PBD_S2_UNROLL", "1") or 1),
        wave_wg=os.environ.get("ROCKE_PBD_S2_WWG", "0") == "1",
        slot_bytes=pbd_slot_bytes(ident.pp_box_det),
        load_aux=int(os.environ.get("ROCKE_PBD_S2_LOAD_AUX", "0") or 0),
        pix_pre=os.environ.get("ROCKE_PBD_S2_PIXPRE", "1") == "1",
    )
    key = ("pbd", spec)
    if key not in compiled:
        art = compile_kernel(build_dgrad_box_det_reduce(spec, arch=arch), arch=arch)
        compiled[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=dgrad_box_det_reduce_signature(spec),
        )
    s2 = compiled[key]
    values = {
        "ws": extras["sub_gemm_buf"],
        "dx": ptrs[2],
        "tab_word": lay["tab_word"],
        "ws_word": lay["ws_word"],
        "C": problem.C,
        "dx_bytes": sizes[2],
    }
    cfg = LaunchConfig(
        grid=(
            lay["n_tiles"],
            spec.msplit,
            spec.warp_m * spec.warp_n if spec.wave_wg else 1,
        ),
        block=(spec.block_size, 1, 1),
        stream=0,
    )

    run2 = s2.bind(values, config=cfg)  # kernargs packed once

    def run(run1=run1, run2=run2):
        run1()
        run2()

    return run


def _stage2_launch(s2_spec, *, ws_ptr, ws_bytes, dw_ptr, dw_bytes):
    """``(values, config)`` of the Stage 2 fold of ``s2_spec`` into dW.

    Stage 2 (:class:`WgradReduceSpec`) folds the f32 scratch at ``ws_ptr``
    into dW for both the two-stage split-K path and the stream-K
    ``workspace`` reduction; every leg launches it through here.
    """
    from rocke.runtime.launcher import LaunchConfig
    from kernels.common.conv_wgrad_workspace_reduce import wgrad_reduce_grid

    values = {
        "ws_ptr": ws_ptr,
        "dw_ptr": dw_ptr,
        "wg_M": s2_spec.wg_M,
        "wg_N": s2_spec.wg_N,
        "ws_bytes": ws_bytes,
        "dw_bytes": dw_bytes,
        "groups": s2_spec.groups,
    }
    config = LaunchConfig(
        grid=wgrad_reduce_grid(s2_spec), block=(s2_spec.block_size, 1, 1), stream=0
    )
    return values, config


def _streamk_launch(
    *,
    rt,
    launcher,
    spec,
    problem,
    arch: str,
    ptrs,
    sizes,
    stage2: dict,
    KernelLauncher,
    LaunchConfig,
):
    """Set up one stream-K wgrad launch per the kernel's zeroing contract.

    ``spec`` is the stream-K :class:`WgradConvSpec` (its ``streamk_ctas`` is
    the CTA pool, -1 = the arch default); ``problem`` the launch shape;
    ``ptrs`` / ``sizes`` the dY, X, dW buffers. Allocates the reduction's
    workspace and returns ``(run, extras, pool)``: ``run()`` zeroes what the
    reduction accumulates into -- dW for ``atomic``, the f32 scratch for
    ``workspace``, only the flag table for ``linear``/``tree`` -- launches the
    kernel and, for ``workspace``, the Stage 2 reduce into dW; ``extras``
    carries the workspace in the shape :func:`_free_extras` frees and
    :func:`_extras_bytes` accounts, as the other legs' scratch is; ``pool`` is
    the resolved CTA pool.

    The zeroing is queued on the launch stream, not drained for: see
    :meth:`rocke.runtime.hip_module.Runtime.memset_async`. Same-stream FIFO
    orders it against this kernel's launches, and against those of any other
    kernel queued in the same batch -- which is what lets the probe time
    stream-K kernels back to back on one shared dW.
    """
    from rocke.runtime import resolve_stream

    from kernels.common.conv_implicit_gemm_wgrad import (
        wgrad_streamk_grid,
        wgrad_streamk_launch,
        wgrad_streamk_launch_values,
        wgrad_streamk_workspace_layout,
        wgrad_streamk_workspace_nbytes,
    )

    reduction = spec.streamk_reduction
    ws_bytes = wgrad_streamk_workspace_nbytes(spec, arch=arch, problem=problem)
    flags_bytes, _ = wgrad_streamk_workspace_layout(spec, arch=arch, problem=problem)
    grid = wgrad_streamk_grid(spec, arch=arch, problem=problem)
    pool = wgrad_streamk_launch(spec, arch=arch).pool
    # An all-data-parallel partition (no stream-K CTAs) needs no workspace,
    # but the kernargs still carry the pointers, so a 4-byte stub stands in
    # for the empty allocation.
    alloc_bytes = max(ws_bytes, 4)
    ws = rt.alloc(alloc_bytes)
    stream = resolve_stream(0)
    try:
        extra = {}
        if reduction == "workspace":
            extra = {"ws_ptr": ws, "ws_bytes": ws_bytes}
        elif reduction in ("linear", "tree"):
            extra = {"sk_flags": ws, "sk_partials": int(ws) + flags_bytes}
        values = wgrad_streamk_launch_values(
            spec, *ptrs, *sizes, arch=arch, problem=problem, **extra
        )
        cfg = LaunchConfig(grid=grid, block=(spec.block_size, 1, 1), stream=0)
        s2 = None
        if reduction == "workspace":
            s2_launcher, s2_spec = _stage2_reduce(
                problem,
                spec.data.dtype_d,
                arch,
                stage2,
                KernelLauncher,
                spec.ws_replicas,
                rezero_ok=False,
            )
            s2 = (
                s2_launcher,
                *_stage2_launch(
                    s2_spec,
                    ws_ptr=ws,
                    ws_bytes=ws_bytes,
                    dw_ptr=ptrs[2],
                    dw_bytes=sizes[2],
                ),
            )
    except Exception:
        rt.free(ws)
        raise

    def run():
        if reduction == "atomic":
            rt.memset_async(ptrs[2], 0, sizes[2], stream)
        elif reduction == "workspace":
            rt.memset_async(ws, 0, ws_bytes, stream)
        elif flags_bytes:
            rt.memset_async(ws, 0, flags_bytes, stream)
        launcher(values, config=cfg)
        if s2 is not None:
            s2[0](s2[1], config=s2[2])

    return run, {"ws_ptr": ws, "ws_bytes": alloc_bytes}, pool


def _streamk_mode_label(mode: str, reduction: str) -> str:
    """Short ranked-table label of a stream-K kernel, e.g. ``skdp-tree``."""
    m = {"dp_sk": "dp", "persistent": "pers"}.get(mode, mode)
    r = {"linear": "lin", "workspace": "ws", "atomic": "atom"}.get(reduction, reduction)
    return f"sk{m}-{r}"


def _cached_streamk_run(
    args,
    problem,
    ident,
    rt,
    arch,
    launcher,
    ptrs,
    sizes,
    stage2,
    KernelLauncher,
    LaunchConfig,
):
    """``(run, extras, label)`` for a cached stream-K wgrad binary.

    The launch helpers take a spec; this one describes the cached binary on
    the launch shape. Nothing is built from it -- the partition, workspace and
    kernargs depend only on the tile, the warp layout, the stream-K mode and
    reduction, the scratch replicas and the launch shape.
    """
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    spec = WgradConvSpec(
        problem=problem,
        data=conv_data_spec(ident.dtype_a, ident.dtype_b, ident.dtype_d),
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        tile_k=ident.tile_k,
        warp_m=ident.warp_m,
        warp_n=ident.warp_n,
        warp_tile_m=ident.warp_tile_m,
        warp_tile_n=ident.warp_tile_n,
        warp_tile_k=ident.warp_tile_k,
        wave_size=ident.wave_size,
        pipeline=ident.pipeline,
        epilogue=ident.epilogue,
        streamk=ident.streamk,
        streamk_reduction=ident.streamk_reduction,
        streamk_ctas=args.streamk_ctas,
        ws_replicas=_ws_replicas_of(ident),
    )
    run, extras, pool = _streamk_launch(
        rt=rt,
        launcher=launcher,
        spec=spec,
        problem=problem,
        arch=arch,
        ptrs=ptrs,
        sizes=sizes,
        stage2=stage2,
        KernelLauncher=KernelLauncher,
        LaunchConfig=LaunchConfig,
    )
    return run, extras, f"{ident.label()} @streamk_ctas={pool}"


_DEVICE_NUM_CUS: list = []


def _device_num_cus():
    """CU count of the device the cached binaries launch on, or None.

    The split-K cost model is sized for the arch's default part; a part of the
    arch built with fewer CUs fills differently, so the degree the benchmark
    launches a cached split-K binary at is resolved for the device it times
    on. Queried once; None (the arch default) where no device answers.
    """
    if not _DEVICE_NUM_CUS:
        try:
            from rocke.runtime.hip_module import get_device_num_cus

            _DEVICE_NUM_CUS.append(get_device_num_cus(0))
        except Exception:  # noqa: BLE001 -- no runtime: keep the arch default
            _DEVICE_NUM_CUS.append(None)
    return _DEVICE_NUM_CUS[0]


def _seed_device_num_cus(num_cus) -> None:
    """Pool initializer: take the parent's resolved CU count (see
    :func:`_worker_pool`), so :func:`_device_num_cus` never queries a device
    in a worker."""
    _DEVICE_NUM_CUS[:] = [num_cus]


def _split_k_degrees(
    problem,
    *,
    arch: str,
    dtype: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    block_size: int,
    group_merge: int,
    two_stage: bool,
    degrees: tuple = _SPLIT_K_AUTO,
    ws_replicas: int = 0,
    include_resolved: bool = True,
    direction: str = "wgrad",
) -> tuple:
    """Split-K degrees to launch a wgrad split-K kernel with, largest first.

    The degree is a kernarg, so one split-K binary is timed at every degree of
    ``degrees`` (``--split-k-degrees``) and at the degree the split-K resolver
    picks for this binary -- the degree dispatch launches it at, so the sweep
    always measures what production would run. A degree is kept if it is > 1
    (degree 1 is the separate non-split kernel), does not exceed the number of
    K tiles (a larger degree only adds empty slices), and keeps
    ``(groups / group_merge) * degree`` inside the grid's z limit.

    ``include_resolved=False`` leaves the resolver's degree out, for a caller
    that has already pinned one. The validity rules still apply to it -- they
    are a property of the problem, not of how the degree was chosen -- so a
    pinned degree the shape cannot take drops out here rather than failing at
    launch.

    ``direction="fwd"`` serves the split-K forward binary: the resolver's
    degree is the forward policy's
    (:func:`kernels.common.conv_split_k.select_split_k_fwd`), added only where it
    splits -- where it does not, the plain forward binary is the one to time --
    and a degree is also dropped when its grid exceeds
    ``_FWD_SPLIT_K_MAX_CTAS`` workgroups or its fp32 workspace passes the i32
    byte range.
    """
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_split_k import resolve_conv_split_k

    args_ = ConvArgs.from_problem(
        problem,
        direction=direction,
        tile_m=tile_m,
        tile_n=tile_n,
        tile_k=tile_k,
    )
    k_tiles = -(-args_.gemm_k // tile_k)
    grid_groups = max(1, problem.groups // max(1, group_merge))
    candidates = set(degrees)
    if include_resolved and direction == "wgrad":
        try:
            candidates.add(
                resolve_conv_split_k(
                    "wgrad",
                    problem,
                    arch=arch,
                    dtype=dtype,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    block_size=block_size,
                    override=_conv_split_k_override(),
                    group_merge=group_merge,
                    ws_replicas=ws_replicas,
                    reduction="workspace" if two_stage else "atomic",
                    allow_unsplit=False,
                    num_cus=_device_num_cus(),
                ).split_k
            )
        except ValueError:
            pass  # this binary's reduction cannot serve the problem; nothing to add
    elif include_resolved and direction == "fwd":
        try:
            candidates.add(
                resolve_conv_split_k(
                    "fwd",
                    problem,
                    arch=arch,
                    dtype=dtype,
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    block_size=block_size,
                    override=_conv_split_k_override(),
                    allow_unsplit=False,
                ).split_k
            )
        except ValueError:
            pass  # the forward split does not pay here; nothing to add

    def _fits(sk: int) -> bool:
        if direction != "fwd":
            return True
        if args_.num_pid_m * args_.num_pid_n * grid_groups * sk > _FWD_SPLIT_K_MAX_CTAS:
            return False
        # The forward workspace is sk fp32 slabs of the output; it is
        # addressed through an i32 byte count like every operand.
        from kernels.common.conv_fwd_split_k_reduce import (
            fwd_split_k_workspace_nbytes,
        )

        return fwd_split_k_workspace_nbytes(args_.gemm_m, problem.K, sk) <= _INT32_MAX

    return tuple(
        sk
        for sk in sorted(candidates, reverse=True)
        if 1 < sk <= k_tiles and grid_groups * sk <= _MAX_GRID_DIM_Z and _fits(sk)
    )


# Cluster split-K forward gate (see _runtime_split_ks): fewer than this many
# output tiles (groups included), and at least this deep a reduction.
_FWD_SPLIT_K_CLUSTER_MAX_TILES = 256
_FWD_SPLIT_K_CLUSTER_MIN_GEMM_K = 1500


def _fwd_cluster_split_pays(problem, ident) -> bool:
    """Is ``problem`` a small-output / deep-reduction layer the cluster
    split-K forward binary ``ident`` is for?"""
    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_implicit_gemm import fwd_split_k_cluster_problem_reason

    args_ = ConvArgs.from_problem(
        problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
    )
    tiles = args_.num_pid_m * args_.num_pid_n * max(1, problem.groups)
    return (
        # The fold walks 4-channel quads of the packed [M][K] output.
        fwd_split_k_cluster_problem_reason(problem) is None
        and tiles < _FWD_SPLIT_K_CLUSTER_MAX_TILES
        and args_.gemm_k >= _FWD_SPLIT_K_CLUSTER_MIN_GEMM_K
    )


def _fast_rank_degrees(direction, problem, ident, args) -> tuple:
    """Degrees ``--fast-rank`` ranks one cached binary at.

    ``(None,)`` for a binary launched without a split-K degree; ``()`` when it
    is a split-K binary no degree of which fits ``problem`` (the caller skips
    it). A split-K wgrad or forward binary is one kernel for every degree > 1
    (the degree is a kernarg), so it ranks at each degree it can use, as the
    serial path times it. The forward one has no default degree to fall back
    on: offered without one, its launch is refused and the binary skipped.
    """
    if direction == "wgrad" and ident.streamk != "off":
        # A stream-K binary partitions K over its CTA pool itself; the
        # split-K kernarg is not its knob, so it ranks once.
        return (None,)
    if direction in ("wgrad", "fwd") and ident.split_k > 1:
        return _runtime_split_ks(problem, ident, args.split_k, args.split_k_degrees)
    return (None,)


def _runtime_split_ks(
    problem, ident, requested: int = 0, degrees: tuple = _SPLIT_K_AUTO
) -> tuple:
    """Degrees to launch a cached split-K wgrad or forward binary at.

    ``requested`` is ``--split-k``, with the same meaning it has on the JIT
    sweep: 0 sweeps ``degrees`` (``--split-k-degrees``) plus the resolver's
    pick, -1 launches at the resolver's pick only, and a positive value pins
    that degree. The benchmark resolves for the device being timed
    (:func:`_device_num_cus`); builders and conv dispatch resolve for the
    arch's default part, so on a part of the arch with fewer CUs an auto
    degree here can differ from the one they build. -1 means "resolver only"
    for wgrad and the two-stage (WMMA) forward split; where the forward policy
    does not split the problem it yields no degree, so the plain forward
    binary alone is timed. The atomic (MFMA) forward split, ``split_tail`` and
    stream-K / ``split_hybrid`` binaries have no forward cost model, so for
    them -1 acts as 0: the binary is swept over ``degrees`` plus the
    wave-filling degrees (or its tail launches / stream-K workgroup counts).
    The cache records ``split_k=2`` only as a marker that the binary is the
    split-K one -- the degree itself is a kernarg -- so nothing here is baked
    in and every mode is reachable at launch.

    Degree 1 is not among them: that is the separate non-atomic kernel, a
    different binary, so ``--split-k 1`` yields no degree and the caller skips
    the entry rather than silently timing it at some other degree.
    """
    if ident.direction == "fwd" and ident.split_k_cluster:
        # The cluster binary bakes its degree. It is only offered where the
        # single launch pays: few output tiles (the grid alone cannot fill
        # the device) and a deep reduction; elsewhere -- e.g. many small
        # grouped tiles -- the cluster barrier costs more than it saves.
        if requested not in (0, -1, ident.split_k_cluster):
            return ()
        if not _fwd_cluster_split_pays(problem, ident):
            return ()
        return _split_k_degrees(
            problem,
            arch=ident.arch,
            dtype=ident.dtype_d,
            tile_m=ident.tile_m,
            tile_n=ident.tile_n,
            tile_k=ident.tile_k,
            block_size=ident.warp_m * ident.warp_n * ident.wave_size,
            group_merge=1,
            two_stage=True,
            degrees=(ident.split_k_cluster,),
            include_resolved=False,
            direction="fwd",
        )
    if requested == 0:
        swept, include_resolved = degrees, True
    elif requested == -1:
        swept, include_resolved = (), True
    else:
        swept, include_resolved = (requested,), False
    if ident.direction == "fwd":
        if ident.two_stage:
            # The WMMA workspace split-K forward.
            return _split_k_degrees(
                problem,
                arch=ident.arch,
                dtype=ident.dtype_d,
                tile_m=ident.tile_m,
                tile_n=ident.tile_n,
                tile_k=ident.tile_k,
                block_size=ident.warp_m * ident.warp_n * ident.wave_size,
                group_merge=1,
                two_stage=True,
                degrees=swept,
                include_resolved=include_resolved,
                direction="fwd",
            )
        # The atomic (MFMA) forward split-K binary: no workspace, D zeroed.
        fwd_degrees = _fwd_split_k_degrees(
            problem,
            ident,
            degrees if requested in (0, -1) else swept,
            wave_fill=requested in (0, -1),
        )
        if getattr(ident, "split_tail", False):
            return (
                _fwd_split_tail_launches(problem, ident) if requested in (0, -1) else ()
            )
        if getattr(ident, "split_streamk", False) or getattr(ident, "split_hybrid", 0):
            # A stream-K (or split_hybrid) binary's degree is its workgroup
            # count; its flat grid decodes one group, and its partition math is
            # exact for fewer than 2^15 workgroups.
            if max(1, problem.groups) != 1:
                return ()
            gs = (
                _fwd_streamk_launches(problem, ident) if requested in (0, -1) else swept
            )
            return tuple(g for g in gs if int(g) < _FWD_STREAMK_MAX_WGS)
        return fwd_degrees
    return _split_k_degrees(
        problem,
        arch=ident.arch,
        dtype=ident.dtype_d,
        tile_m=ident.tile_m,
        tile_n=ident.tile_n,
        tile_k=ident.tile_k,
        block_size=ident.warp_m * ident.warp_n * ident.wave_size,
        group_merge=max(1, ident.group_merge),
        two_stage=ident.two_stage,
        degrees=swept,
        ws_replicas=ident.ws_replicas,
        include_resolved=include_resolved,
    )


# A forward split-K degree is only worth a launch while the grid it makes
# stays within a few waves of workgroups and every slice keeps several K
# tiles: past that the extra slices only add output atomics. The forward
# split exists for grids too small to fill the device, so these bounds cut
# the degree sweep to the useful corner instead of timing every degree of
# --split-k-degrees on every split binary.
_FWD_SPLIT_MAX_CTAS = 4096
_FWD_SPLIT_MIN_TILES_PER_SLICE = 4


def _fwd_split_k_degrees(problem, ident, degrees, wave_fill: bool = True) -> tuple:
    """Degrees to launch a cached forward split-K binary at, largest first.

    There is no forward split-K cost model yet, so this is ``degrees``
    (``--split-k-degrees``, or the one ``--split-k`` pins) cut to the
    degrees that keep the grid under :data:`_FWD_SPLIT_MAX_CTAS` workgroups
    and every slice at least :data:`_FWD_SPLIT_MIN_TILES_PER_SLICE` K tiles
    (and gridDim.z in range). ``wave_fill`` adds the degrees whose grid fills
    whole waves of the device's CUs
    (:func:`~kernels.common.conv_split_k.fwd_wave_filling_split_ks`).
    """
    from kernels.common.conv_args import ConvArgs

    args_ = ConvArgs.from_problem(
        problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
    )
    k_tiles = -(-args_.gemm_k // ident.tile_k)
    groups = max(1, problem.groups)
    tiles = args_.num_pid_m * args_.num_pid_n * groups
    # Plus the degrees whose grid fills whole waves of the device's CUs (a
    # power of two rarely does on a part whose CU count is not one, e.g. a
    # gfx942 part with fewer CUs than the arch default).
    num_cus = _device_num_cus() if wave_fill else None
    if num_cus:
        from kernels.common.conv_split_k import fwd_wave_filling_split_ks

        degrees = tuple(degrees) + fwd_wave_filling_split_ks(tiles, num_cus)
    return tuple(
        sk
        for sk in sorted(set(degrees), reverse=True)
        if 1 < sk
        and sk * _FWD_SPLIT_MIN_TILES_PER_SLICE <= k_tiles
        and tiles * sk <= _FWD_SPLIT_MAX_CTAS
        and groups * sk <= _MAX_GRID_DIM_Z
    )


class TailSplit(int):
    """A ``split_tail`` launch: the split-K degree (the int itself) of the
    tail tiles, and ``full_tiles``, the tiles (in launch order) that run the
    whole reduction unsplit. Prints as ``<degree>/full<full_tiles>``."""

    def __new__(cls, degree: int, full_tiles: int):
        obj = super().__new__(cls, degree)
        obj.full_tiles = int(full_tiles)
        return obj

    def __str__(self) -> str:
        return f"{int(self)}/full{self.full_tiles}"

    __repr__ = __str__

    def __format__(self, spec: str) -> str:
        return str(self) if not spec else format(int(self), spec)


# Stream-K (split_streamk) workgroup counts, in resident workgroups per CU.
_FWD_STREAMK_WGS_PER_CU = (1, 2)
# The stream-K partition w*(T/G) + (w*(T%G))/G stays inside i32 below this
# workgroup count.
_FWD_STREAMK_MAX_WGS = 1 << 15


def _fwd_streamk_launches(problem, ident) -> tuple:
    """Launches of a ``split_streamk`` binary: its workgroup count G (the
    split degree kernarg), one or two resident workgroups per CU, while every
    workgroup keeps a few K tiles of work."""
    from kernels.common.conv_args import ConvArgs

    num_cus = _device_num_cus()
    if not num_cus or max(1, problem.groups) != 1:
        return ()
    args_ = ConvArgs.from_problem(
        problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
    )
    iters = args_.num_pid_m * args_.num_pid_n * -(-args_.gemm_k // ident.tile_k)
    gs = [n * num_cus for n in _FWD_STREAMK_WGS_PER_CU]
    # Opt-in (launch-parameter search): ROCKE_FWD_STREAMK_GS adds workgroup
    # counts -- absolute ("192,256") or per CU ("1.5c,3c").
    for tok in _env_list("ROCKE_FWD_STREAMK_GS"):
        g = int(round(float(tok[:-1]) * num_cus)) if tok.endswith("c") else int(tok)
        if g > 0 and g not in gs:
            gs.append(g)
    return tuple(g for g in gs if g * _FWD_SPLIT_MIN_TILES_PER_SLICE <= iters)


def _env_list(name: str) -> list:
    return [t.strip() for t in os.environ.get(name, "").split(",") if t.strip()]


# Tail-split degrees tried per full-tile count; a few: the tail is short.
_FWD_SPLIT_TAIL_DEGREES = (2, 3, 4, 6)


def _fwd_split_tail_launches(problem, ident) -> tuple:
    """Launches of a ``split_tail`` binary: for each workgroup-slot count
    ``R = n * CUs`` (n = 1..4, i.e. 1-4 resident workgroups per CU) that does
    not divide the tile count, the full tiles are the whole waves
    ``T - T % R`` and the remainder is split at each degree of
    :data:`_FWD_SPLIT_TAIL_DEGREES` that keeps a few K tiles per slice."""
    from kernels.common.conv_args import ConvArgs

    num_cus = _device_num_cus()
    if not num_cus:
        return ()
    args_ = ConvArgs.from_problem(
        problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
    )
    tiles = args_.num_pid_m * args_.num_pid_n
    k_tiles = -(-args_.gemm_k // ident.tile_k)
    out = []
    # Opt-in (launch-parameter search): ROCKE_FWD_TAIL_DEGREES adds tail
    # degrees, ROCKE_FWD_TAIL_SLOTS adds resident workgroups per CU (n).
    degs = list(_FWD_SPLIT_TAIL_DEGREES) + [
        int(t)
        for t in _env_list("ROCKE_FWD_TAIL_DEGREES")
        if int(t) not in _FWD_SPLIT_TAIL_DEGREES
    ]
    ns = list(range(1, 5)) + [
        int(t) for t in _env_list("ROCKE_FWD_TAIL_SLOTS") if int(t) not in range(1, 5)
    ]
    for n in ns:
        slots = n * num_cus
        full = tiles - tiles % slots
        if full <= 0 or full == tiles:
            continue
        for sk in degs:
            if sk * _FWD_SPLIT_MIN_TILES_PER_SLICE <= k_tiles and (
                max(1, problem.groups) * sk <= _MAX_GRID_DIM_Z
            ):
                out.append(TailSplit(sk, full))
    return tuple(out)


_INT32_MAX = 2**31 - 1


def _batch_chunks(direction, problem, dtype) -> list:
    """``[(n0, n), ...]``: the batch slices one launch each covers.

    An AOT conv kernel takes its operand byte sizes as i32 kernargs and
    addresses each operand through a buffer resource whose out-of-bounds
    sentinel is the i32 maximum, so no operand it is launched on may exceed
    2^31 - 1 bytes. fwd and dgrad compute every image independently, and N is
    a kernarg: a batch whose activations are larger runs as consecutive
    launches of the same binary over equal slices of N, at offset pointers. A
    weight tensor, which has no batch, cannot be split.

    wgrad reduces over N, so its slices are not independent launches -- but
    they can accumulate: a kernel that adds into dW (the packed-atomic split-K
    family), run over consecutive slices with dW zeroed once before the first,
    computes the whole reduction. The caller offers only such kernels when
    this returns more than one slice (see :func:`_wgrad_accumulates`).

    Raises ``ValueError`` for a problem no split can bring into range.
    """
    elem = 4 if storage_dtype(dtype) == "fp32" else 2
    spatial_in = (problem.Di or 1) * problem.Hi * problem.Wi
    spatial_out = (problem.Do if problem.is_3d else 1) * problem.Ho * problem.Wo
    per_image = max(spatial_in * problem.C, spatial_out * problem.K) * elem
    weights = problem.K * (problem.Z or 1) * problem.Y * problem.X * problem.cpg * elem
    if weights > _INT32_MAX:
        raise ValueError(
            f"the weight tensor ({weights} bytes) exceeds the kernels' "
            f"2^31-byte operand addressing"
        )
    if per_image * problem.N <= _INT32_MAX:
        return [(0, problem.N)]
    if per_image > _INT32_MAX:
        raise ValueError(
            f"one image's activations ({per_image} bytes) exceed the kernels' "
            f"2^31-byte operand addressing"
        )
    n_chunks = -(-problem.N // (_INT32_MAX // per_image))
    step = -(-problem.N // n_chunks)
    return [(n0, min(step, problem.N - n0)) for n0 in range(0, problem.N, step)]


def _wgrad_accumulates(ident) -> bool:
    """Whether a cached wgrad binary adds into dW rather than storing it.

    Only those can run a wgrad problem as batch slices (:func:`_batch_chunks`):
    the packed-atomic split-K family accumulates into a dW zeroed once. The
    non-split kernel stores dW, and two-stage and stream-K finish with a
    reduce that overwrites it, so each slice would erase the previous ones.
    """
    return ident.split_k > 1 and not ident.two_stage and ident.streamk == "off"


def _cached_bind_batch(batch_chunks, direction, problem, ident, *rest):
    """:func:`_cached_bind` over the batch slices of :func:`_batch_chunks`.

    ``rest`` is the rest of :func:`_cached_bind`'s arguments. One slice binds
    the problem as is; several bind one launch each -- the A and D operands
    (the activations; B is the weights) offset to the slice's first image --
    and ``run`` issues them in order.
    """
    if len(batch_chunks) == 1:
        return _cached_bind(direction, problem, ident, *rest)
    (meta, rt, launcher, case_dtype, split_k, ptrs, sizes, *tail) = rest
    runs = []
    if direction == "wgrad":
        # A (dY) and B (X) are the activations, D (dW) the reduction target:
        # every slice adds into the whole dW, which only the first one zeroes.
        if not _wgrad_accumulates(ident):
            print(
                f"  [skip] {ident.label()}: a wgrad problem split into "
                f"{len(batch_chunks)} batch slices needs a kernel that "
                f"accumulates into dW",
                flush=True,
            )
            return None
        a_image, b_image = sizes[0] // problem.N, sizes[1] // problem.N
    else:
        a_image, d_image = sizes[0] // problem.N, sizes[2] // problem.N
    for n0, n in batch_chunks:
        if direction == "wgrad":
            sl_ptrs = (ptrs[0] + n0 * a_image, ptrs[1] + n0 * b_image, ptrs[2])
            sl_sizes = (n * a_image, n * b_image, sizes[2])
        else:
            sl_ptrs = (ptrs[0] + n0 * a_image, ptrs[1], ptrs[2] + n0 * d_image)
            sl_sizes = (n * a_image, sizes[1], n * d_image)
        bound = _cached_bind(
            direction,
            dc_replace(problem, N=n),
            ident,
            meta,
            rt,
            launcher,
            case_dtype,
            split_k,
            sl_ptrs,
            sl_sizes,
            *tail,
            # dgrad slices write disjoint dX ranges, so each clears its own;
            # wgrad slices share one dW, which only the first one clears.
            zero_dw=direction == "dgrad" or n0 == 0,
        )
        if bound is None:
            return None
        runs.append(bound[0])

    def run(runs=tuple(runs)):
        for launch in runs:
            launch()

    return run, bound[1]


def _cached_bind_interior(
    problem,
    ident,
    meta,
    rt,
    launcher,
    case_dtype,
    split_k,
    ptrs,
    sizes,
    arch,
    stage2_kernels,
    KernelLauncher,
    LaunchConfig,
    live_extras,
):
    """``(run, label)`` of a ``dx_interior`` dgrad launch: the base binary on
    the interior view problem (dX pointer at the view origin, the full
    tensor's dX strides), then the pp_box_det stage 2 (rows mapped to full
    pixel indices, the full dX) and, in zero-fill mode, the shell zero-fill."""
    from kernels.conv.conv_dgrad_interior import (
        DXI_ZERO,
        DgradHaloZeroSpec,
        dx_interior_axes,
        build_dgrad_halo_zero,
        dgrad_halo_zero_signature,
        halo_zero_launch,
        launch_view,
    )

    from benchmarks.common.kernel_sweep import _launch_values_for

    n_elem = (
        problem.N
        * (problem.Di if problem.is_3d else 1)
        * problem.Hi
        * problem.Wi
        * problem.C
    )
    eb = sizes[2] // n_elem
    # (pp_boxes + dx_interior: the halo problem with interior records;
    # xh_dx_wmask without dx_interior: the W-extended view of a pW=1 problem)
    vp, off_e, stride_vals, pix_map = launch_view(ident, problem)
    vptrs = (ptrs[0], ptrs[1], ptrs[2] + off_e * eb)
    vsizes = (sizes[0], sizes[1], sizes[2] - off_e * eb)
    try:
        extras, grid = _extras_and_grid(
            "dgrad",
            vp,
            ident,
            rt,
            case_dtype,
            split_k=split_k,
            pbd_pix_map=pix_map,
        )
    except ValueError as e:
        print(f"  [skip] {ident.label()}: {e}", flush=True)
        return None
    live_extras.append(extras)
    values = _launch_values_for("dgrad", vp, ident, vptrs, vsizes, extras)
    values.update(stride_vals)
    cfg = LaunchConfig(
        grid=grid,
        block=(
            meta.get("block_size") or (ident.warp_m * ident.warp_n * ident.wave_size),
            1,
            1,
        ),
        stream=0,
    )
    run = launcher.bind(values, config=cfg)
    if extras.get("pbd") is not None:
        run = _pbd_stage2_run(
            run,
            ident,
            problem,
            extras,
            ptrs,
            sizes,
            arch,
            stage2_kernels,
            KernelLauncher,
            LaunchConfig,
        )
    if ident.dx_interior == DXI_ZERO:
        from rocke import compile_kernel

        zspec = DgradHaloZeroSpec()
        key = ("dxi_zero", zspec)
        if key not in stage2_kernels:
            art = compile_kernel(build_dgrad_halo_zero(zspec), arch=arch)
            stage2_kernels[key] = KernelLauncher(
                hsaco=art.hsaco,
                kernel_name=art.kernel_name,
                signature=dgrad_halo_zero_signature(zspec),
            )
        zv, zgrid, zblock = halo_zero_launch(
            problem, eb, ptrs[2], sizes[2], zspec, dx_interior_axes(ident)
        )
        run_z = stage2_kernels[key].bind(
            zv, config=LaunchConfig(grid=zgrid, block=zblock, stream=0)
        )
        _main = run

        def run(_main=_main, run_z=run_z):
            _main()
            run_z()

    label = ident.label()
    if split_k is not None:
        label += f" @split_k={split_k}"
    return run, label


def _cached_bind(
    direction,
    problem,
    ident,
    meta,
    rt,
    launcher,
    case_dtype,
    split_k,
    ptrs,
    sizes,
    arch,
    stage2_kernels,
    KernelLauncher,
    LaunchConfig,
    live_extras: list,
    zero_dw: bool = True,
):
    """``(run, label)`` of a cached (non-stream-K) binary at ``split_k``.

    ``zero_dw=False`` leaves out the dW clear of the packed-atomic split-K
    wgrad launch: the later batch slices of a sliced wgrad problem add into
    the dW the first slice zeroed (:func:`_cached_bind_batch`). Sliced dgrad
    never passes it: each slice owns its dX range and clears it.

    ``ptrs`` / ``sizes`` are the A, B, D buffers. The device scratch the
    launch config allocates is appended to ``live_extras`` (freed by
    :func:`_free_extras`). Returns None, after saying why, when the binary
    cannot launch ``problem``.
    """
    from rocke.runtime import resolve_stream

    from benchmarks.common.kernel_sweep import _launch_values_for

    dxi = getattr(ident, "dx_interior", 0) if direction == "dgrad" else 0
    if dxi or (direction == "dgrad" and getattr(ident, "xh_dx_wmask", False)):
        # Interior-only dX (kernels/conv/conv_dgrad_interior.py): the
        # binary runs the interior view problem, its dX the full tensor's
        # interior (offset pointer, full strides).
        return _cached_bind_interior(
            problem,
            ident,
            meta,
            rt,
            launcher,
            case_dtype,
            split_k,
            ptrs,
            sizes,
            arch,
            stage2_kernels,
            KernelLauncher,
            LaunchConfig,
            live_extras,
        )
    try:
        extras, grid = _extras_and_grid(
            direction, problem, ident, rt, case_dtype, split_k=split_k
        )
    except ValueError as e:
        print(f"  [skip] {ident.label()}: {e}", flush=True)
        return None
    live_extras.append(extras)
    values = _launch_values_for(direction, problem, ident, ptrs, sizes, extras)
    cluster = None
    if direction == "fwd" and ident.split_k_cluster:
        # One (1, 1, S) cluster per output tile: the K slices of a tile are
        # consecutive in z, so z must hold whole clusters and the launch
        # degree must be the baked one.
        S = ident.split_k_cluster
        if split_k != S or grid[2] % S or any(g < 1 for g in grid):
            print(
                f"  [skip] {ident.label()}: cluster split-K launched at degree "
                f"{split_k} with grid {grid}",
                flush=True,
            )
            return None
        cluster = (1, 1, S)
    cfg = LaunchConfig(
        grid=grid,
        block=(
            meta.get("block_size") or (ident.warp_m * ident.warp_n * ident.wave_size),
            1,
            1,
        ),
        stream=0,
        cluster=cluster,
    )
    run = launcher.bind(values, config=cfg)
    # The stream ``bind`` resolved ``cfg.stream`` to, so a zeroing step below
    # queues ahead of this kernel's launches rather than draining for them.
    stream = resolve_stream(cfg.stream)
    # wgrad: the dispatcher's rule (wgrad_clears_dw); dgrad: the same
    # packed-atomic epilogue rule on dX
    from dispatch.grouped_convolution import wgrad_clears_dw

    atomic_out = wgrad_clears_dw(ident) if direction == "wgrad" else ident.split_k > 1
    if (
        zero_dw
        and direction in ("wgrad", "dgrad")
        and atomic_out
        and not ident.two_stage
        and ident.streamk == "off"
        # pp_box_det folds its split tiles' slots into dX (below): no clear.
        and extras.get("pbd") is None
    ):
        # The packed-atomic split-K epilogue accumulates into dW, so every
        # launch needs dW zeroed first -- part of the algorithm's cost, as the
        # JIT sweep times it and as the two-stage leg below times its scratch
        # clear. Queued on the launch stream: dW is shared by every candidate
        # of the case, and FIFO is what keeps one candidate's clear behind the
        # previous one's launches when the probe batches them.
        _launch = run

        def run(_launch=_launch, dw_ptr=ptrs[2], dw_bytes=sizes[2], stream=stream):
            rt.memset_async(dw_ptr, 0, dw_bytes, stream)
            _launch()

    elif (
        direction == "fwd"
        and ident.split_k > 1
        and not ident.two_stage
        and int(getattr(ident, "split_det", 0)) == 3
    ):
        # split_det 3: the kernel stores every contribution's f32 partial into
        # its own [M, K] slab; Stage 2 (the wgrad workspace fold over an
        # M x K "dW") sums them in slab order and casts into D.
        from kernels.common._conv_implicit_gemm_common import ConvProblem as _CP
        from kernels.common.conv_args import ConvArgs as _CA

        _gm = _CA.from_problem(problem, tile_m=ident.tile_m, tile_n=ident.tile_n).gemm_m
        _fold_p = _CP(N=1, Hi=1, Wi=1, C=problem.K, K=_gm, Y=1, X=1)
        s2_launcher, s2_spec = _stage2_reduce(
            _fold_p,
            ident.dtype_d,
            arch,
            stage2_kernels,
            KernelLauncher,
            extras["det_slabs"],
            rezero_ok=False,
        )
        s2_values, s2_cfg = _stage2_launch(
            s2_spec,
            ws_ptr=extras["sk_partials"],
            ws_bytes=extras["det_slab_bytes"],
            dw_ptr=ptrs[2],
            dw_bytes=sizes[2],
        )
        _launch = run

        def run(
            _launch=_launch, s2_launcher=s2_launcher, s2_values=s2_values, s2_cfg=s2_cfg
        ):
            _launch()
            s2_launcher(s2_values, config=s2_cfg)

    elif (
        direction == "fwd"
        and ident.split_k > 1
        and not ident.two_stage
        and (
            getattr(ident, "split_flag_store", False)
            or getattr(ident, "split_zero_first", False)
            or getattr(ident, "split_det", False)
        )
    ):
        # Slice 0 of every split tile stores plainly (split_flag_store): D
        # needs no clear.
        pass
    elif direction == "fwd" and ident.split_k > 1 and not ident.two_stage:
        # The atomic forward split-K epilogue atomic-adds every K slice into D, so
        # each launch zeroes D first -- part of the algorithm's cost. A
        # split_tail launch zeroes only the rows of its split tail.
        _launch = run
        d_off = 0
        if getattr(ident, "split_tail", False) and extras.get("full_tiles"):
            from kernels.common.conv_args import ConvArgs
            from kernels.common.conv_implicit_gemm import fwd_split_tail_zero_rows

            _a = ConvArgs.from_problem(
                problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
            )
            row0 = fwd_split_tail_zero_rows(
                _a.gemm_m, ident.tile_m, _a.num_pid_n, extras["full_tiles"]
            )
            d_off = (sizes[2] // max(1, _a.gemm_m)) * row0

        def run(
            _launch=_launch,
            d_ptr=ptrs[2] + d_off,
            d_bytes=sizes[2] - d_off,
            stream=stream,
        ):
            if d_bytes > 0:
                rt.memset_async(d_ptr, 0, d_bytes, stream)
            _launch()

    elif direction == "dgrad" and extras.get("dx_zero_from_row") is not None:
        # tapk_pp_persist 2: zero the stream-K tail's dX rows.
        _launch = run
        from kernels.common.conv_implicit_gemm_dgrad import _dg_M

        _rows = max(1, _dg_M(problem))
        _off = min(sizes[2], extras["dx_zero_from_row"] * (sizes[2] // _rows))

        def run(
            _launch=_launch,
            dx_ptr=ptrs[2] + _off,
            dx_bytes=sizes[2] - _off,
            stream=stream,
        ):
            if dx_bytes > 0:
                rt.memset_async(dx_ptr, 0, dx_bytes, stream)
            _launch()

    elif direction == "dgrad" and extras.get("pbd") is not None:
        # Deterministic box split-K (pp_box_det): stage 1, then the fixed-order
        # fold of every split tile's slots into dX. No dX clear.
        run = _pbd_stage2_run(
            run,
            ident,
            problem,
            extras,
            ptrs,
            sizes,
            arch,
            stage2_kernels,
            KernelLauncher,
            LaunchConfig,
        )
    elif direction == "dgrad" and (
        extras.get("zero_dx") or (ident.pp_streamk and not ident.pp_sk_mode & 1)
    ):
        # Honest timing: the product path memsets dX inside the call, and a
        # stream-K dgrad accumulates into dX, so every launch zeroes it first
        # -- part of the algorithm's cost.
        _launch = run

        def run(_launch=_launch, dx_ptr=ptrs[2], dx_bytes=sizes[2], stream=stream):
            rt.memset_async(dx_ptr, 0, dx_bytes, stream)
            _launch()

    elif direction == "wgrad" and ident.two_stage and getattr(ident, "ws_fuse", 0):
        # ws_fuse: Stage 1 reduces in its epilogue into dW -- no scratch
        # clear and no Stage 2 (the tile counters reset themselves).
        pass
    elif direction == "wgrad" and ident.needs_stage2:
        # Two-stage is three steps and all of them are the algorithm's cost:
        # zero the scratch (Stage 1 accumulates), Stage 1, then the fold/cast
        # into dW.
        s2_launcher, s2_spec = _stage2_reduce(
            problem,
            ident.dtype_d,
            arch,
            stage2_kernels,
            KernelLauncher,
            extras.get("ws_slabs", _ws_replicas_of(ident)),
            rezero_ok=not getattr(ident, "ws_store", 0),
            ws_bf16=getattr(ident, "ws_store", 0) == 2,
        )
        s2_values, s2_cfg = _stage2_launch(
            s2_spec,
            ws_ptr=extras["ws_ptr"] + extras.get("ws_s2_off", 0),
            ws_bytes=extras["ws_bytes"] - extras.get("ws_s2_off", 0),
            dw_ptr=ptrs[2],
            dw_bytes=sizes[2],
        )

        def run(
            values=values,
            cfg=cfg,
            extras=extras,
            s2_launcher=s2_launcher,
            s2_values=s2_values,
            s2_cfg=s2_cfg,
            stream=stream,
            ws_store=bool(getattr(ident, "ws_store", 0)),
            rezero=bool(getattr(s2_spec, "rezero", 0)),
        ):
            if not ws_store and not rezero:
                # (ws_store writes every element of the slabs Stage 2 folds;
                # a rezero Stage 2 leaves them zero for this launch)
                rt.memset_async(extras["ws_ptr"], 0, extras["ws_bytes"], stream)
            launcher(values, config=cfg)
            s2_launcher(s2_values, config=s2_cfg)

    if direction == "fwd" and ident.needs_stage2:
        # Split-K forward: Stage 1 stores every slab element (no clearing),
        # then Stage 2 folds the slabs and casts into D. Both are its cost.
        # The cluster form folds in-kernel and has no Stage 2.
        s2_launcher, s2_values, s2_cfg = _fwd_stage2(
            problem,
            case_dtype,
            arch,
            stage2_kernels,
            KernelLauncher,
            extras,
            d_ptr=ptrs[2],
            d_bytes=sizes[2],
        )

        # Both stages pre-packed (bind), like the single-kernel path: a timed
        # loop of launcher(values, ...) repacks the arguments on every call,
        # which costs more host time than these small kernels run, so the
        # loop timed the host instead of the GPU.
        stage1 = run
        stage2 = s2_launcher.bind(s2_values, config=s2_cfg)

        def run(stage1=stage1, stage2=stage2):
            stage1()
            stage2()

    label = ident.label()
    if split_k is not None:
        label += f" @split_k={split_k}"
    return run, label


def _fwd_stage2(
    problem, dtype_d, arch, compiled, KernelLauncher, extras, *, d_ptr, d_bytes
):
    """``(launcher, values, config)`` of the split-K forward Stage 2 fold.

    The fold is shape-generic (the element count is a kernarg) and specialised
    for the degree, which unrolls its slab loop so every load issues at once --
    a runtime loop over the slabs costs ~2.5x on the small layers split-K
    serves. It is compiled once per (dtype, vector width, degree) in a run,
    like wgrad's Stage 2.
    """
    from rocke import compile_kernel
    from rocke.runtime.launcher import LaunchConfig
    from kernels.common.conv_fwd_split_k_reduce import (
        FwdSplitKReduceSpec,
        build_conv_fwd_split_k_reduce,
        fwd_split_k_reduce_grid,
        fwd_split_k_reduce_signature,
        fwd_split_k_reduce_vec,
    )

    elems = extras["elems"]
    spec = FwdSplitKReduceSpec(
        dtype_d=dtype_d, vec=fwd_split_k_reduce_vec(elems), degree=extras["split_k"]
    )
    key = ("fwd_split_k", dtype_d, spec.vec, spec.degree)
    if key not in compiled:
        art = compile_kernel(build_conv_fwd_split_k_reduce(spec, arch=arch), arch=arch)
        compiled[key] = KernelLauncher(
            hsaco=art.hsaco,
            kernel_name=art.kernel_name,
            signature=fwd_split_k_reduce_signature(spec),
        )
    values = {
        "ws_ptr": extras["ws_ptr"],
        "d_ptr": d_ptr,
        "elems": elems,
        "ws_bytes": extras["ws_bytes"],
        "d_bytes": d_bytes,
        "ks_count": extras["split_k"],
    }
    cfg = LaunchConfig(
        grid=fwd_split_k_reduce_grid(spec, elems),
        block=(spec.block_size, 1, 1),
        stream=0,
    )
    return compiled[key], values, cfg


def _extras_and_grid(
    direction, problem, ident, rt, dtype, split_k=None, pbd_pix_map=None
):
    """Trailing kernargs and the launch grid for one cached kernel.

    Both backward directions need host-side state that an AOT kernel takes as
    a buffer rather than baking in:

    * **dgrad** indexes a table of tilde sub-GEMM records. The decomposition
      depends on the launch shape, so the host enumerates it and passes the
      records plus their count; the grid is the total tile count across them.
    * **wgrad** with ``two_stage`` atomic-adds partial sums into an f32
      workspace sized ``groups * ws_replicas * wg_M * wg_N``, and every wgrad
      launch passes the split-K degree as ``ks``/``ks_count``.
    """
    from kernels.common.conv_args import ConvArgs

    extras: dict = {}
    if direction == "dgrad":
        import numpy as np

        from kernels.common.conv_implicit_gemm_dgrad import pack_sub_gemm_buffer
        from kernels.conv.kernel_identity import dgrad_sub_gemms

        # The records of the binary's own decomposition (a patch kernel's one
        # record over the filter, say), as the dispatcher builds them.
        sub_gemms = dgrad_sub_gemms(ident, problem)
        if len(sub_gemms) > (ident.max_sub_gemms or 64):
            raise ValueError(
                f"problem needs {len(sub_gemms)} tilde sub-GEMMs, kernel's "
                f"record table supports {ident.max_sub_gemms} (max_sub_gemms)"
            )
        flat = np.array(
            pack_sub_gemm_buffer(sub_gemms, ident.tile_m, ident.tile_n),
            dtype=np.int32,
        )
        if ident.pp_streamk and ident.pp_sk_mode & 1:
            # Stream-K fix-up: the workspace slots and the per-tile counters
            # follow the table (DgradConvSpec.pp_sk_mode), zeroed once; the
            # counters reset themselves.
            from kernels.common.conv_implicit_gemm_dgrad import (
                pp_streamk_fixup_words,
            )

            extra = pp_streamk_fixup_words(ident, problem) - flat.size
            flat = np.concatenate([flat, np.zeros(max(0, extra), np.int32)])
        _alloc_bytes = flat.nbytes
        if getattr(ident, "pp_box_det", 0):
            # Deterministic box split-K: header, stage-2 table and the
            # slots (f32; bf16 for pp_box_det 2 / 4) follow the table
            # (conv_dgrad_box_det.pp_box_det_pack); the slots are fully
            # written by stage 1, never cleared.
            from benchmarks.common.det_classify import pbd_slot_bytes
            from kernels.conv.conv_dgrad_box_det import pp_box_det_pack

            _w, _lay = pp_box_det_pack(
                sub_gemms,
                problem,
                tile_m=ident.tile_m,
                tile_n=ident.tile_n,
                pp_box_order=getattr(ident, "pp_box_order", 0),
                slot_bytes=pbd_slot_bytes(ident.pp_box_det),
                **({"pix_map": pbd_pix_map} if pbd_pix_map is not None else {}),
            )
            flat = np.array(_w, dtype=np.int32)
            _alloc_bytes = int(_lay["total_words"]) * 4
            extras["pbd"] = _lay
        buf = rt.alloc(_alloc_bytes)
        rt.memcpy_h2d(buf, flat.ctypes.data, flat.nbytes)
        if extras.get("pbd") is not None:
            # pp_box_det 3/4 tile counters: zeroed once, reset by the kernel.
            _l = extras["pbd"]
            rt.memset(buf + 4 * _l["cnt_word"], 0, 4 * _l["blocks"])
        extras["sub_gemm_buf"] = buf
        extras["num_sub_gemms"] = len(sub_gemms)
        # Not a kernarg: what a batched ranking charges this config's scratch
        # budget (see _extras_bytes). The table is small, but the accounting
        # should name everything it holds.
        extras["sub_gemm_bytes"] = int(_alloc_bytes)
        # The product plan (ConvDgradAotPlan.zero_dx) zeroes dX first when the
        # sub-GEMMs leave residues unwritten (1x1 at stride 2): part of the
        # cost, charged as the plan runs it (also where the kernel zeroes its
        # own residues, dgrad_fuses_dx_zero_fill).
        from builders.common.convolution_backward_data import _dx_fully_written

        extras["zero_dx"] = not _dx_fully_written(problem, sub_gemms, bool(ident.patch))
        blocks = sum(
            -(-sg.gemm_m // ident.tile_m) * -(-sg.gemm_n // ident.tile_n)
            for sg in sub_gemms
        )
        if ident.pp_streamk:
            # Stream-K: a persistent grid, the tiles are walked in-kernel.
            return extras, (ident.pp_streamk, 1, 1)
        if ident.pp_boxes:
            # Box records: each record's blocks are its tiles x its own
            # split-K degree (DgradConvSpec.pp_boxes).
            return extras, (sub_gemms[-1].block_end, max(1, problem.groups), 1)
        if getattr(ident, "tapk_pp_persist", 0) or getattr(ident, "xh_persist", 0):
            # A persistent binary walks the tiles itself (the ping-pong: one
            # workgroup per CU; the x-halo kernel: xh_persist per CU).
            from kernels.common.conv_implicit_gemm_dgrad import dgrad_persistent_grid
            from rocke.runtime.hip_module import get_device_num_cus

            n_tiles = blocks
            blocks = dgrad_persistent_grid(
                blocks,
                1,
                get_device_num_cus(0),
                per_cu=getattr(ident, "xh_persist", 0) or 1,
            )
            if ident.tapk_pp_persist == 2:
                # Stream-K tail: the tiles past the whole rounds accumulate
                # into dX atomically; their rows (from the first tail tile's
                # M tile on) are zeroed before every launch.
                n_full = n_tiles - n_tiles % blocks
                n_pid_n = -(-sub_gemms[0].gemm_n // ident.tile_n)
                extras["dx_zero_from_row"] = (n_full // n_pid_n) * ident.tile_m
        # The flat tile count is per group; the kernel reads its conv group
        # from blockIdx.y, as in the dispatcher's _dgrad_grid.
        return extras, (blocks, max(1, problem.groups), max(1, ident.split_k))

    if direction == "wgrad":
        # The degree is a launch parameter; ConvArgs turns it into the
        # ks/ks_count pair the kernel reads. A split-K binary is launched at
        # the degree the caller picked; with none picked, resolve it the same
        # way every other AOT-cache reader does (identity.split_k is only a
        # 1-or-2 split-capable flag, never the real degree -- see
        # resolve_wgrad_identity_split_k).
        if split_k is None:
            from kernels.common.conv_split_k import resolve_wgrad_identity_split_k

            split_k = resolve_wgrad_identity_split_k(ident, problem)
        extras["split_k"] = split_k
        _xg = max(1, getattr(ident, "xwin_groups", 1) or 1)
        if _xg > 1 and split_k % _xg:
            raise ValueError(
                f"xwin_groups={_xg} runs {_xg} K slices per workgroup: "
                f"split_k={split_k} is not a multiple"
            )
        if getattr(ident, "xwin_gn", 0) == 2:
            _gx = _grid_for(direction, problem, ident, split_k)[0]
            if _gx < _xg:
                raise ValueError(
                    f"xwin_gn=2 shares the dY tile over {_xg} consecutive N tiles: "
                    f"needs >= {_xg} N tiles (got {_gx})"
                )
        if ident.two_stage:
            # One slab per (group, replica), not per K-slice: the slices
            # atomic-add into the replica slabs (see WgradConvSpec.ws_replicas).
            from kernels.common.conv_implicit_gemm_wgrad_two_stage import (
                wgrad_workspace_nbytes,
            )

            ws_slabs = _ws_slabs_used(problem, ident, split_k)
            ws_bytes = wgrad_workspace_nbytes(problem, ws_slabs)
            extras["ws_slabs"] = ws_slabs
            if getattr(ident, "ws_tree", 0):
                # ws_tree: per-level slab regions; Stage 2 folds the last one.
                from kernels.common.conv_implicit_gemm_wgrad import (
                    wgrad_ws_tree_flags,
                    wgrad_ws_tree_slabs,
                )

                _tot, _fin = wgrad_ws_tree_slabs(split_k, ident.ws_tree)
                ws_bytes = wgrad_workspace_nbytes(problem, _tot)
                extras["ws_slabs"] = _fin
                extras["ws_s2_off"] = wgrad_workspace_nbytes(problem, _tot - _fin)
                _gx, _gy, _ = _grid_for(direction, problem, ident, split_k)
                nb = 4 * wgrad_ws_tree_flags(split_k, ident.ws_tree, _gx * _gy)
                fl = rt.alloc(nb)
                rt.memset(fl, 0, nb)
                extras["sk_flags"] = fl
                extras["sk_flags_bytes"] = nb
            if (getattr(ident, "ws_fuse", 0) or getattr(ident, "ws_store", 0)) and max(
                1, problem.groups
            ) > 1:
                raise ValueError("ws_fuse / ws_store serve ungrouped problems only")
            if getattr(ident, "ws_store", 0) and split_k > _ws_replicas_of(ident):
                raise ValueError(
                    f"ws_store writes one scratch slab per slice: split_k={split_k} > "
                    f"ws_replicas={_ws_replicas_of(ident)}"
                )
            ws = rt.alloc(ws_bytes)
            rt.memset(ws, 0, ws_bytes)
            extras["ws_ptr"] = ws
            extras["ws_bytes"] = ws_bytes
            if getattr(ident, "ws_fuse", 0):
                # Four i32 per (M, N) tile, zeroed once: the kernel resets them.
                _gx, _gy, _ = _grid_for(direction, problem, ident, split_k)
                nb = 16 * _gx * _gy
                fl = rt.alloc(nb)
                rt.memset(fl, 0, nb)
                extras["sk_flags"] = fl
                extras["sk_flags_bytes"] = nb
        return extras, _grid_for(direction, problem, ident, split_k)

    if ident.two_stage:
        # Split-K forward: one fp32 slab of the output per K slice. Every slab
        # element is stored by Stage 1, so it is not cleared.
        from kernels.common.conv_fwd_split_k_reduce import (
            fwd_split_k_workspace_nbytes,
        )

        if split_k is None or split_k < 1:
            raise ValueError(f"split-K forward launched without a degree ({split_k})")
        elems = (
            ConvArgs.from_problem(
                problem, tile_m=ident.tile_m, tile_n=ident.tile_n
            ).gemm_m
            * problem.K
        )
        ws_bytes = fwd_split_k_workspace_nbytes(elems, 1, split_k)
        if ws_bytes > _INT32_MAX:
            raise ValueError(f"split-K workspace of {ws_bytes} bytes exceeds i32")
        extras["split_k"] = split_k
        extras["elems"] = elems
        extras["tile_k"] = ident.tile_k
        extras["ws_ptr"] = rt.alloc(ws_bytes)
        extras["ws_bytes"] = ws_bytes
        return extras, _grid_for(direction, problem, ident, split_k)

    if direction == "fwd" and ident.split_k > 1:
        # The atomic forward split-K binary: the degree rides in ks/ks_count
        # and on z.
        if split_k is None:
            split_k = max(1, ident.split_k)
        extras["split_k"] = int(split_k)
        if getattr(ident, "split_tail", False):
            # The tiles that run unsplit (TailSplit); 0 = split every tile.
            # A /full<T> reused on a smaller shape clamps to its tile count.
            from kernels.common.conv_args import ConvArgs as _TA

            _ta = _TA.from_problem(
                problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
            )
            extras["full_tiles"] = min(
                int(getattr(split_k, "full_tiles", 0) or 0),
                _ta.num_pid_m * _ta.num_pid_n,
            )
        if getattr(ident, "split_det", False):
            # split_det: one i32 counter per output tile (zeroed once, the
            # owner resets it) and the f32 partial-tile slots, in one buffer.
            from kernels.common.conv_implicit_gemm import fwd_split_det_slots

            _a = ConvArgs.from_problem(
                problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
            )
            _tiles = _a.num_pid_m * _a.num_pid_n
            fb = 8 * _tiles * max(1, problem.groups)
            fb = -(-fb // 256) * 256
            slots = fwd_split_det_slots(
                _tiles,
                max(1, problem.groups),
                int(split_k),
                split_tail=bool(getattr(ident, "split_tail", False)),
                full_tiles=int(extras.get("full_tiles", 0) or 0),
                split_hybrid=int(getattr(ident, "split_hybrid", 0) or 0),
            )
            nb = fb + 4 * ident.tile_m * ident.tile_n * max(1, slots)
            if nb > (1 << 31) - 4:
                # The partial slots are addressed by i32 byte offsets.
                raise ValueError(f"split_det: {slots} partial-tile slots exceed 2 GiB")
            if int(getattr(ident, "split_det", 0)) == 3:
                # Two-stage: one [M, K] f32 slab per contribution.
                from kernels.common.conv_implicit_gemm import fwd_split_det_slabs

                extras["det_slabs"] = fwd_split_det_slabs(
                    _tiles,
                    int(split_k),
                    split_hybrid=int(getattr(ident, "split_hybrid", 0) or 0),
                )
                extras["det_slab_bytes"] = (
                    4 * _a.gemm_m * problem.K * extras["det_slabs"]
                )
                # The fold's i32 ws_bytes kernarg and its gridDim.y (M / 4
                # rows per workgroup) bound the launch.
                if (
                    extras["det_slab_bytes"] > (1 << 31) - 4
                    or -(-_a.gemm_m // 4) > 65535
                ):
                    raise ValueError(
                        f"split_det 3: {extras['det_slabs']} [M={_a.gemm_m}, K={problem.K}] f32 "
                        f"slabs exceed the fold's limits (2 GiB scratch, 65535 x 4 rows)"
                    )
                nb = fb + extras["det_slab_bytes"]
            fl = rt.alloc(nb)
            rt.memset(fl, 0, nb)
            extras["sk_flags"] = fl
            extras["sk_partials"] = int(fl) + fb
            extras["sk_flags_bytes"] = nb
        if getattr(ident, "split_streamk", False) or getattr(ident, "split_hybrid", 0):
            # Stream-K / split_hybrid: a flat grid of ``split_k`` workgroups.
            return extras, (int(split_k), 1, 1)
        if getattr(ident, "split_flag_store", False) or getattr(
            ident, "split_zero_first", False
        ):
            # Two i32 per output tile, zeroed once: the kernel resets them.
            _a = ConvArgs.from_problem(
                problem, tile_m=ident.tile_m, tile_n=ident.tile_n, tile_k=ident.tile_k
            )
            nb = 8 * _a.num_pid_m * _a.num_pid_n * max(1, problem.groups)
            fl = rt.alloc(nb)
            rt.memset(fl, 0, nb)
            extras["sk_flags"] = fl
            extras["sk_flags_bytes"] = nb
        gx, gy, gz = _grid_for(direction, problem, ident)
        if getattr(ident, "split_tail_compact", False):
            # Compact split_tail grid: the full tiles once, the tail per slice.
            _tiles = gx * gy
            _full = min(int(extras.get("full_tiles", 0) or 0), _tiles)
            return extras, (_full + (_tiles - _full) * int(split_k), 1, gz)
        return extras, (gx, gy, gz * split_k)

    return extras, _grid_for(direction, problem, ident)


def _grid_for(direction, problem, ident, split_k=None):
    from kernels.common.conv_args import ConvArgs

    tm, tn = ident.tile_m, ident.tile_n
    if direction == "wgrad":
        gx, gy, _ = ConvArgs.from_problem(
            problem, direction="wgrad", tile_m=tm, tile_n=tn, tile_k=ident.tile_k
        ).grid()
        # identity.split_k is a split-capable flag, never the degree: the
        # caller resolves the degree first (_extras_and_grid does).
        if split_k is None:
            raise ValueError(
                "a wgrad grid needs the resolved split-K degree "
                "(resolve_wgrad_identity_split_k)"
            )
        from kernels.common.conv_implicit_gemm_wgrad import wgrad_launch_grid

        # xwin_groups: G slices per workgroup (G | split_k, checked by the
        # caller).
        sk = split_k // max(1, getattr(ident, "xwin_groups", 1) or 1)
        return wgrad_launch_grid(gx, gy, problem.groups, ident.group_merge, sk)
    if direction == "dgrad":
        return ConvArgs.from_problem(
            problem, direction="dgrad", tile_m=tm, tile_n=tn
        ).grid()
    gx, gy, gz = ConvArgs.from_problem(problem, tile_m=tm, tile_n=tn).grid()
    if getattr(ident, "two_stage", False):
        # Split-K forward: the group and the K slice share z.
        return gx, gy, gz * (split_k or 1)
    # A group-merged fwd kernel runs one workgroup per Gm groups. Its merged
    # GEMM-N (Gm) fits one tile, as the true one (kpg = 1) does, so gx agrees.
    return gx, gy, gz // max(1, ident.group_merge)


if __name__ == "__main__":
    raise SystemExit(main())
