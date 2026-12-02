# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The implicit-GEMM convolution AOT grid: which kernels the cache builds, and
how one of them is built.

A :class:`BuildJob` is one kernel: a :class:`KernelIdentity` plus the spec
kwargs and capability axes that produce it. The generators below walk the
grid (``CACHE_*``) and yield jobs; :func:`job_for_identity` inverts them for one
identity and :func:`kernel_for_job` turns a job into kernel IR. Nothing here
compiles, caches or launches -- that is :mod:`benchmarks.common.kernel_sweep`
-- so the dispatcher (:mod:`dispatch.grouped_convolution`) can build any
registered instance without reaching above its layer.

What the implicit-GEMM cache sweeps
-----------------------------------
One binary per point of the grid below that passes its direction's spec
validator (``--compile-all`` prints the per-direction breakdown of what
survived). Values are the ``CACHE_*`` constants of this module; the dtype is
fp16 or bf16 (one cache pass per dtype, A/B/D all of that dtype).

Base tile geometry, every direction (wgrad adds to it, see below)::

    tile_m, tile_n   16, 32, 64, 128, 256
    tile_k           16, 32, 64
    warp_m, warp_n   1, 2, 4, 8   (warp_m * warp_tile must divide tile_m, same for n)
    warp_tile_m/n    16, 32       (square; warp_tile_k = the widest MMA atom
                                   for the dtype, which must divide tile_k)
    accumulator      (tile_m/warp_m) * (tile_n/warp_n) / wave_size <= 256
                     f32 registers per lane (CACHE_MAX_ACC_REGS; above that
                     the kernel spills and is the slowest to compile)
    epilogue         default, cshuffle
    pipeline         mem, compv3, compv4, wavelet (wavelet: gfx1250 WMMA only;
                     "basic" is never cached -- it emits mem's code)

Per direction, on top of that:

* **fwd** -- vector widths: a = b in {1, 2, 4, 8} (X and W run along cpg),
  c in {1, 2, 4, 8} (Y along kpg). K loop: plain, ``unroll_k`` (double-
  buffered 2x loop), and ``async_dma`` (direct-to-LDS; built once per
  geometry, under pipeline "mem", since it ignores the pipeline). Plus
  group-merged depthwise kernels (``group_merge`` in 4..64, cshuffle, plain
  and ``unroll_k`` loops, load widths derived by the builder, on the tile
  subset the ``CACHE_FWD_GROUP_MERGE_*`` constants allow), served only to
  depthwise problems whose merged GEMM-N fits the tile. Plus, on the
  ``CACHE_FWD_SPLIT_K_ARCHS`` targets, the split-K kernel (``split_k`` > 1,
  recorded as 2 with ``two_stage``; fp32 workspace slabs + the Stage 2 fold,
  the degree a kernarg swept at launch) on the small tiles, pipelines and
  widths of ``CACHE_FWD_SPLIT_K_*`` (on MFMA the ``CACHE_FWD_SPLIT_K_MFMA_*``
  subset), and its cluster form where the target launches workgroup clusters
  and the flavor lowers them.
* **wgrad** -- tile_m/tile_n also take 144 and 192, and warp_m/warp_n also
  take 3 and 6 (``CACHE_WGRAD_EXTRA_*``): wgrad's GEMM N is Z*Y*X*cpg, which
  carries a factor of 9 for a 3x3 filter, and the base ladder steps by 2x, so
  it has nothing to offer between 128 and 256. Vector widths: a in {1, 2, 4, 8} (dY along kpg), b = c in
  {1, 2, 4, 8} (X and dW along cpg); with the default epilogue (all
  two-stage kernels) c = 1 and b in {1, 2, 4, 8}. pipeline "wavelet" is not cached (wgrad
  builds it as mem). Both the non-split kernel (``split_k`` = 1) and the
  split-K kernel (``split_k`` > 1, recorded as 2; the degree is a kernarg and
  the benchmark sweeps it at launch) are cached, the latter as atomic or
  two-stage (f32 scratch + Stage-2 reduce, ``ws_replicas`` = 8). Plus
  group-merged depthwise kernels (``group_merge`` in 2..64, split-K
  two-stage only, load widths derived by the builder), served only to
  depthwise problems whose merged GEMM fits the tile. ``lds_k_outer`` and
  ``prefetch_addr`` follow ``WgradConvSpec.default_lds_k_outer`` /
  ``default_prefetch_addr`` per geometry. On gfx950 the register-prefetch
  K loop (``prefetch_global_regs``) is built next to the plain loop of the 8 / 8
  wide kernels on the ``CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES`` cover, and
  next to every fp32 K-outer 4 / 4 wide kernel, with
  the cshuffle epilogue (split_k = 1 and atomic split-K) and two-stage
  split-K -- and for the fp32 K-outer kernels also with the default
  epilogue's atomic split-K (pointwise copies included). On wave32 (WMMA, gfx1250) the
  synchronous default-epilogue kernels (split_k = 1 and atomic split-K) are
  built on the whole grid; the cshuffle epilogue, two-stage split-K and the
  ``async_dma`` loop (global_load_async_to_lds) only on the
  ``CACHE_WGRAD_WMMA_GEOMETRIES`` cover. The async loop is built next to the
  plain K loop of each non-two-stage configuration, once per geometry with
  the A / B chunk widths the copy picks recorded in the identity
  (``async_chunk_a`` / ``_b``).
  Opt-in (``streamk_modes``; ``--compile-all --streamk``): stream-K
  kernels, default epilogue only, ``split_k`` = 1, c = 1. At the widest
  vector width W of the dtype (a = W; b in {W, 1}): one per launch mode
  (``dp_sk``, ``persistent``) x reduction (``linear``, ``workspace`` with
  ``ws_replicas`` = 8, and ``atomic`` where dW is fp32). Fully scalar
  (a = b = 1), on tiles with tile_n >= 128 only: ``dp_sk`` x (``tree``,
  ``workspace``), for large-filter depthwise layers. The CTA pool is a
  kernarg, so it is not swept here.
* **dgrad** -- vector widths: a in {1, 2, 4, 8} (dY along kpg), b = c in
  {1, 2, 4, 8} (W and dX along cpg); with the default epilogue c = 1 and b in
  {1, 2, 4, 8}. One tilde binary per configuration serves every stride and
  dilation: the tilde decomposition is computed on the host and passed in
  the sub-GEMM record buffer, up to 1024 sub-GEMMs (stride 32x32). Next to
  it, on wave64 MFMA targets outside the wavelet pipeline, a stride-1 /
  dilation-1 binary of the same configuration (``CACHE_DGRAD_STRIDE1``),
  which rebuilds its single sub-GEMM record from the kernargs instead of
  searching and loading the buffer, stores through the unit-stride
  epilogue, and runs the tap-outer K loop (``tap_outer_k``, in place of
  ``uniform_k_decode``; served to problems whose kpg is a multiple of
  tile_k). A stride-1 binary with the flat K loop is not built: it serves
  the same problems as the tilde binary of its configuration with the same
  K loop. On gfx950 a capped sub-grid adds the dY halo mode of the tap-outer
  loop (``dy_halo`` = 2): the three halo tiles (``CACHE_DGRAD_HALO_TILES``)
  x square filters 3/5/7 (baked, ``filter_h/w``) x the widest output row
  served (``halo_max_wo`` in ``CACHE_DGRAD_HALO_MAX_WO``) x the
  ``dy_halo_setprio`` / ``dy_halo_kouter_pad`` pairs of the tile
  (``_dgrad_halo_knobs``), K-outer only (b = c in {2, 4, 8}, a = 8). The B
  tile takes the layout the JIT sweep
  picks (``DgradConvSpec.default_lds_k_outer``): K-outer wherever the arch,
  dtype, atom (for fp32 storage, also the B tile width) and pipeline allow it
  and the B load is wider than one element, M-outer otherwise; the M-outer row
  pad follows ``DgradConvSpec.default_lds_k_pad`` (fp32 K-packed and gfx950
  TF32 kernels). ``uniform_k_decode`` follows
  ``DgradConvSpec.default_uniform_k_decode``. On gfx950
  (``CACHE_DGRAD_SPLIT_K_ARCHS``) the a = b = 8 cshuffle tilde kernels of the
  ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover also get a split-K copy (atomic dX
  through the cshuffle epilogue, c = 2, the plain K loop, the degree baked);
  the launch zeroes dX first.

Every direction builds the grouped kernel only: it serves groups == 1 as well
(``CACHE_GROUPED``), so there is no separate ungrouped binary -- except the
fwd and wgrad pointwise twins below.

Not swept (spec defaults): fwd ``lds_k_outer`` (off), wgrad ``async_dma``,
``chiplet_swizzle``, ``lds_layout``, ``waves_per_eu``, accumulator epilogues,
``cshuffle_no_alias`` and the pointwise fast path (1x1 problems run the general
kernels), apart from two covers. Forward: on ``CACHE_FWD_POINTWISE_ARCHS`` each
register-prefetch kernel (plain, non-temporal store, filter pre-split,
overlapped loop; not the uniform-decode, split-K or 3-D ones) gets an
ungrouped pointwise twin (:func:`_fwd_pointwise_twin`). Wgrad: on ``CACHE_WGRAD_POINTWISE_ARCHS`` each
fp32-storage (fp32, TF32) K-outer, widest-vector (4 / 4), default-epilogue
split-K kernel (atomic and two-stage) gets an ungrouped pointwise twin
(``is_pointwise``, 2-D only) with the flat dY / X addressing, served to 1x1 /
stride 1 / pad 0 problems with one group -- the fp32 register-prefetch and the
TF32 overlapped register-prefetch kernels included. The direct-conv cache sweeps its own grid: see
:mod:`benchmarks.common.direct_kernel_sweep`.

3-D convolution (NDHWC) is opt-in (``spatial_dims`` containing 3;
``--compile-all --spatial-dims 2,3``): every job of the 2-D grid that has a 3-D form
gets a 3-D copy (:func:`_lift_3d`), built against a 3-D probe and recorded as
``is_3d``, so its binary only serves 3-D problems and the 2-D entries keep
their hashes; dgrad lifts its tilde binaries only (not split-K). The forward
split-K and group-merged kernels have no 3-D form and are dropped.

Two more are not swept but are not left at the spec default either -- both are
pure functions of the geometry, so they are derived rather than searched.
wgrad ``lds_k_outer`` comes from
:meth:`~kernels.common.conv_implicit_gemm_wgrad.WgradConvSpec.default_lds_k_outer`,
and ``lds_k_pad`` from
:meth:`~kernels.common.conv_implicit_gemm_wgrad.WgradConvSpec.default_lds_k_pad`,
which supplies the bank-conflict-free row stride for the M-outer tile and
stands aside (returning ``None``) wherever ``default_lds_k_outer`` chose the
K-outer one, since that layout takes its stride from the builder.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from kernels.common.conv_split_k import FWD_SPLIT_K_ARCHS
from kernels.conv.kernel_identity import KernelIdentity, current_llvm_flavor

# ---------------------------------------------------------------------------
# Implicit-GEMM AOT configuration grid
#
# These axes match the JIT sweep in benchmark_implicit_gemm_conv.py (minus the
# gfx1250-only extremes). An AOT cache is compiled once, so every axis value
# that can produce the fastest kernel on the target must be present --
# a value omitted here is permanently missing from --run-from-cache regardless
# of what the benchmark found.
#
# GFX1250-only extensions (tile=512, warp=16) are omitted: they require a
# minimum register file that gfx950 and gfx942 do not have, so those kernels
# fail spec validation and are silently skipped on those targets. The grid
# below does build for gfx1250 (WMMA: "mem" and "wavelet" pipelines, group-
# merged depthwise kernels included); only those extensions are left out.
# ---------------------------------------------------------------------------

CACHE_TILE_MN: Tuple[int, ...] = (16, 32, 64, 128, 256)
CACHE_TILE_K: Tuple[int, ...] = (16, 32, 64)
CACHE_WARP_MN: Tuple[int, ...] = (1, 2, 4, 8)
CACHE_WARP_TILE_MN: Tuple[int, ...] = (16, 32)

# ---- wgrad-only geometry extension ----------------------------------------
# wgrad is the one direction whose GEMM dims are filter-shaped rather than
# tensor-shaped: N = Z*Y*X*cpg and M = kpg. For a 3x3 filter N carries a
# factor of 9, which the power-of-two ladder has no way to represent, and the
# ladder's steps are 2x apart -- so between 128 and 256 it offers nothing at
# all. 144 and 192 fill that gap with the multiples of 16 that a 9*cpg N
# actually lands on.
#
# Both failure modes this fixes were measured, and they are not the same one:
#
#  * cpg = 48 (N = 432): no power of two divides it, so every base-grid
#    kernel runs a partial tile on the N edge and the waves on it do
#    full-tile work for a fraction of a tile of output.
#  * cpg = 128 (N = 1152): 128 divides it exactly and the edge is clean, yet
#    192 still wins -- 6 fatter tiles beat 9 thinner ones on grid shape and
#    per-workgroup arithmetic intensity, which divisibility says nothing
#    about.
#
# So do not read these as "edge tiles for indivisible shapes". The ladder is
# simply too coarse for this direction, and clean division is one of several
# reasons a 1.5x step can win.
#
# Warps 3 and 6 come with them rather than separately: a 144 tile is only
# reachable with warp_m in (1, 3) at warp_tile 16 (144 % (2*16) != 0), so the
# odd splits are what makes the new edges usable at all. Adding the warps
# without the tiles changes nothing -- no power-of-two tile divides by 3.
#
# fwd and dgrad keep the base grid: their GEMM dims come from N*Ho*Wo and C,
# which have no factor of 9 to chase, and widening all three directions costs
# several times the disk for no measured gain.
CACHE_WGRAD_EXTRA_TILE_MN: Tuple[int, ...] = (144, 192)

# ---- wave32 (WMMA) wgrad geometries ---------------------------------------
# The WMMA wgrad variants beyond the synchronous default epilogue (cshuffle,
# two-stage split-K, the async K loop) are built on these (tile_m, tile_n,
# tile_k, warp_m, warp_n) only; the default-epilogue kernels keep the whole
# ladder above. Profiling the wgrad layers of
# the reference corpora over a pruned grid (tile_m 32..256 bounded by kpg,
# tile_n 64..256, tile_k 32/64, 4 or 8 waves), with the cached kernels
# (split_k = 1 default epilogue, split-K cshuffle), each of these was the
# fastest geometry of at least one layer, and together they hold the fastest
# measured time of every layer. The rest of the ladder never won one; the JIT
# sweep still walks it.
CACHE_WGRAD_WMMA_GEOMETRIES: Tuple[Tuple[int, int, int, int, int], ...] = (
    (32, 64, 32, 2, 4),
    (32, 64, 64, 2, 2),
    (32, 64, 64, 2, 4),
    (32, 128, 32, 2, 2),
    (32, 128, 64, 1, 4),
    (32, 128, 64, 1, 8),
    (32, 256, 32, 1, 8),
    (32, 256, 64, 1, 4),
    (64, 64, 64, 2, 4),
    (64, 64, 64, 4, 2),
    (64, 128, 64, 2, 2),
    (64, 128, 64, 2, 4),
    (128, 64, 64, 4, 2),
    (128, 128, 32, 1, 4),
    (128, 128, 32, 2, 2),
    (128, 128, 64, 2, 2),
    (128, 128, 64, 4, 2),
    (256, 64, 64, 4, 2),
    (256, 128, 64, 4, 2),
)
# The register-prefetch K loop (WgradConvSpec.prefetch_global_regs) on gfx950: built
# as an extra kernel next to the plain synchronous loop of the widest-vector
# (8 / 8) configurations, on these (tile_m, tile_n, tile_k, warp_m, warp_n,
# warp_tile) only, for every cached pipeline, with the cshuffle epilogue
# (split_k = 1 and atomic split-K) and two-stage split-K. Profiling the wgrad
# layers of the reference corpora with the variant built on every such
# configuration, each of these geometries carried the fastest kernel of at
# least one layer; the rest never did, and neither did the default-epilogue
# split_k = 1 kernel.
CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS: Tuple[str, ...] = ("gfx950",)
# Arches whose fp32-storage (fp32, TF32) split-K wgrad kernels also get an
# ungrouped pointwise copy (see _wgrad_pointwise_copy).
CACHE_WGRAD_POINTWISE_ARCHS: Tuple[str, ...] = ("gfx950",)
# Arches whose register-prefetch forward kernels also get an ungrouped
# pointwise twin (see _fwd_pointwise_twin).
CACHE_FWD_POINTWISE_ARCHS: Tuple[str, ...] = ("gfx950",)
CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES: Tuple[
    Tuple[int, int, int, int, int, int], ...
] = (
    (32, 32, 64, 1, 2, 16),
    (32, 32, 64, 2, 2, 16),
    (32, 64, 32, 1, 4, 16),
    (32, 64, 64, 1, 4, 16),
    (32, 64, 64, 2, 4, 16),
    (32, 128, 64, 1, 4, 16),
    (32, 128, 64, 1, 4, 32),
    (32, 128, 64, 2, 4, 16),
    (32, 128, 64, 2, 8, 16),
    (32, 192, 64, 1, 4, 16),
    (32, 192, 64, 2, 4, 16),
    (64, 32, 64, 2, 2, 16),
    (64, 32, 64, 4, 1, 16),
    (64, 32, 64, 4, 2, 16),
    (64, 64, 32, 2, 2, 32),
    (64, 64, 32, 4, 1, 16),
    (64, 64, 64, 1, 4, 16),
    (64, 64, 64, 2, 1, 16),
    (64, 64, 64, 2, 2, 16),
    (64, 64, 64, 2, 2, 32),
    (64, 64, 64, 2, 4, 16),
    (64, 64, 64, 4, 1, 16),
    (64, 64, 64, 4, 2, 16),
    (64, 128, 64, 1, 4, 16),
    (64, 128, 64, 1, 4, 32),
    (64, 128, 64, 1, 8, 16),
    (64, 128, 64, 2, 2, 16),
    (64, 128, 64, 2, 4, 16),
    (64, 128, 64, 2, 8, 16),
    (64, 128, 64, 4, 2, 16),
    (64, 128, 64, 4, 4, 16),
    (64, 192, 64, 2, 4, 16),
    (64, 192, 64, 4, 2, 16),
    (64, 256, 64, 1, 4, 16),
    (64, 256, 64, 1, 4, 32),
    (64, 256, 64, 1, 8, 32),
    (64, 256, 64, 2, 2, 16),
    (64, 256, 64, 2, 4, 16),
    (64, 256, 64, 2, 8, 32),
    (128, 64, 64, 4, 1, 16),
    (128, 64, 64, 4, 2, 16),
    (128, 64, 64, 8, 2, 16),
    (128, 128, 64, 2, 2, 16),
    (128, 128, 64, 2, 4, 16),
    (128, 128, 64, 2, 8, 16),
    (128, 128, 64, 4, 2, 16),
    (128, 128, 64, 4, 4, 16),
    (128, 128, 64, 8, 2, 16),
    (128, 192, 64, 2, 2, 16),
    (128, 192, 64, 2, 4, 16),
    (128, 256, 64, 1, 4, 16),
    (128, 256, 64, 2, 4, 16),
    (128, 256, 64, 2, 8, 16),
    (128, 256, 64, 4, 2, 16),
    (128, 256, 64, 4, 4, 16),
    (144, 144, 32, 3, 3, 16),
    (144, 144, 64, 3, 3, 16),
    (144, 192, 64, 3, 4, 16),
    (192, 64, 64, 4, 2, 16),
    (192, 128, 64, 2, 4, 32),
    (192, 128, 64, 4, 2, 16),
    (192, 144, 64, 4, 3, 16),
    (192, 192, 64, 2, 6, 16),
    (192, 192, 64, 2, 6, 32),
    (192, 192, 64, 3, 4, 16),
    (192, 192, 64, 4, 3, 16),
    (192, 192, 64, 4, 4, 16),
    (192, 192, 64, 6, 2, 16),
    (192, 256, 64, 4, 2, 16),
    (192, 256, 64, 4, 4, 16),
    (256, 64, 64, 4, 2, 16),
    (256, 128, 32, 4, 1, 16),
    (256, 128, 32, 4, 2, 16),
    (256, 128, 64, 4, 1, 16),
    (256, 128, 64, 4, 2, 16),
    (256, 128, 64, 4, 4, 16),
    (256, 128, 64, 8, 2, 16),
    (256, 192, 64, 4, 2, 16),
    (256, 192, 64, 8, 1, 32),
    (256, 256, 32, 2, 4, 16),
    (256, 256, 32, 4, 4, 16),
    (256, 256, 64, 2, 4, 16),
    (256, 256, 64, 4, 2, 16),
    (256, 256, 64, 4, 4, 16),
)
CACHE_WGRAD_EXTRA_WARP_MN: Tuple[int, ...] = (3, 6)
# Deep-K WMMA wgrad geometries (gfx1250): (tile_m, tile_n, tile_k, warp_m,
# warp_n), "mem" pipeline, warp tile 16, cshuffle epilogue plus the cover's
# split-K / async variants. wgrad GEMMs are often small in M x N and long in
# K; a K tile of 128-512 with 16 waves cuts the barriers per WMMA that the
# 64-deep ladder pays, as CK's 512-thread, K=128..512 instances do on the
# same layers. These three are what is left of a wider set after dropping the
# geometries whose wins the others match.
CACHE_WGRAD_DEEPK_GEOMETRIES: Tuple[Tuple[int, int, int, int, int], ...] = (
    (64, 64, 256, 4, 4),
    (64, 64, 512, 4, 4),
    (128, 128, 128, 4, 4),
)
# Cap on the f32 accumulator registers each lane holds:
# (tile_m / warp_m) * (tile_n / warp_n) / wave_size. Above 256 the
# accumulators no longer fit the 256 AGPRs MFMA accumulates into, so the
# kernel spills -- it is not a contender, and those are the slowest kernels in
# the grid to compile (several seconds each, against a fraction of a second
# for the rest). Not a validity rule: the JIT sweep still builds them.
CACHE_MAX_ACC_REGS = 256
CACHE_VECS: Tuple[int, ...] = (1, 2, 4, 8)
CACHE_PIPELINES: Tuple[str, ...] = ("mem", "compv3", "compv4", "wavelet", "basic")
CACHE_EPILOGUES: Tuple[str, ...] = ("default", "cshuffle")

# Pipeline names that emit exactly the code of another one, so the AOT cache
# skips them (the JIT sweep shares CACHE_PIPELINES and still walks them).
#
# * "basic" in every direction: its K loop is the shared scf.for_iter body of
#   "mem" and its schedule policy is mem's (no hints, no setprio), so the
#   binary differs only in its name.
# * "wavelet" in wgrad: the wgrad builder has no load/math wave split, and the
#   wavelet schedule policy is mem's too. (fwd/dgrad have a real wavelet
#   kernel, gfx1250 WMMA only; their validators reject it elsewhere.)
_AOT_ALIAS_PIPELINES: Dict[str, Tuple[str, ...]] = {
    "fwd": ("basic",),
    "wgrad": ("basic", "wavelet"),
    "dgrad": ("basic",),
}

# ---- capability axes ------------------------------------------------------
# These are NOT tuning knobs: they change which problems a binary can serve.
# Grouped convolution takes a different code path in every direction (the
# contraction index only spans one group). An ungrouped binary gives wrong
# numbers -- not an error -- on a grouped problem, but the grouped binary
# computes groups == 1 correctly too (group index 0, cpg == C), so the cache
# builds the grouped one only and offers it to both; KernelCache keeps
# honouring ungrouped entries of older caches for ungrouped problems only.
#
# Implicit-GEMM dgrad reads its stride and dilation from the tilde sub-GEMM
# records at run time, so one tilde binary (stride/dilation recorded as 0,
# runtime) serves every stride and dilation within max_sub_gemms. A stride-1
# binary is a second capability: at stride 1 the kernel rebuilds its single
# sub-GEMM record from the kernargs instead of searching and loading the
# record buffer (DgradConvSpec.folds_sub_gemm_record), and with dilation 1 it
# also takes the unit-stride epilogue. Its identity records stride 1 and
# dilation 1, so the cache offers it to stride-1, dilation-1 problems only;
# the tilde binary of the same configuration still serves those too. The
# stride-1 capability is built with the tap-outer K loop only (see
# _dgrad_tap_outer_variants).
CACHE_GROUPED: Tuple[bool, ...] = (True,)
# Whether the stride-1 dgrad binaries are built next to the tilde ones.
CACHE_DGRAD_STRIDE1: tuple[bool, ...] = (False, True)
# dY halo binaries (DgradConvSpec.dy_halo): a capped sub-grid, not the
# geometry product. The tiles are the halo tiles of the gfx950 dgrad pick, as
# (tile_m, tile_n, tile_k, warp_m, warp_n, warp tile): 64x64 on 2x2 waves and
# 128x64 / 256x64 on 4x1 waves, 32x32 atoms. The filter is baked (the taps
# are unrolled), square 3, 5 and 7 (stride 1 and Ho == Hi fix the pad). The
# staged halo is tile_m + (Y-1)*halo_max_wo + (X-1) LDS rows, so a binary
# serves Wo <= halo_max_wo and a wider bucket costs LDS on a narrower image;
# that costs time only where the extra rows cross an LDS occupancy step. Powers
# of two keep the over-size under 2x, and 48 / 96 bound it at 1.5x between
# the wider ones, where the steps lie closest together. The loads are K-outer
# (B = D width > 1); A loads 8 wide, which every halo problem admits (kpg is a
# multiple of tile_k). dy_halo = 2 (the double-buffered B tile) only.
CACHE_DGRAD_HALO_TILES: tuple[tuple[int, ...], ...] = (
    (64, 64, 64, 2, 2, 32),
    (128, 64, 64, 4, 1, 32),
    (256, 64, 64, 4, 1, 32),
)
CACHE_DGRAD_HALO_FILTERS: tuple[int, ...] = (3, 5, 7)
CACHE_DGRAD_HALO_MAX_WO: tuple[int, ...] = (8, 16, 32, 48, 64, 96, 128)
CACHE_DGRAD_HALO_VEC_BC: tuple[int, ...] = (2, 4, 8)
CACHE_DGRAD_HALO_VEC_A = 8
CACHE_DGRAD_HALO_MODES: tuple[int, ...] = (2,)
# Sub-GEMM records an implicit-GEMM dgrad binary dispatches over (its tilde
# decomposition has stride_h * stride_w of them at most): 32x32, so the
# patch-embedding strides 14 and 16 of vision transformers fit. The CTA's
# search runs only as many steps as a problem's records need, so the bound
# costs the common stride-1 / stride-2 problems nothing.
CACHE_DGRAD_MAX_SUB_GEMMS = 1024
# The patch-embedding dgrad (DgradConvSpec.patch): one GEMM over the filter's
# (y, x, c) for stride >= filter and no padding. Built on these ungrouped
# cshuffle geometries only -- (tile_m, tile_n, tile_k, warp_m, warp_n, warp
# tile, pipeline), the ones that led a sweep of ViT/SigLIP/ConvNeXt stems --
# at every B/D width, since the X*C run of a stem is often odd or 2 mod 4.
CACHE_DGRAD_PATCH_GEOMETRIES: frozenset = frozenset(
    (tm, tn, tk, wm, wn, wt, pipe)
    for (tm, tn, tk, wm, wn, wt), pipes in (
        ((128, 256, 64, 1, 4, 16), ("compv3", "compv4")),
        ((128, 256, 64, 2, 4, 16), ("mem", "compv3", "compv4")),
        ((128, 256, 64, 2, 2, 16), ("compv3", "compv4")),
        ((256, 128, 64, 2, 2, 16), ("compv3", "compv4")),
        ((256, 128, 64, 4, 1, 16), ("compv3", "compv4")),
        ((256, 128, 32, 4, 2, 16), ("mem", "compv3")),
        ((128, 128, 64, 2, 2, 16), ("mem", "compv3", "compv4")),
        ((128, 128, 64, 2, 4, 16), ("mem",)),
        ((128, 128, 64, 1, 4, 32), ("mem",)),
        ((128, 128, 64, 2, 2, 32), ("mem", "compv3", "compv4")),
        ((128, 64, 64, 4, 1, 32), ("mem", "compv3", "compv4")),
        ((128, 64, 64, 4, 2, 32), ("compv4",)),
        ((64, 64, 64, 2, 2, 16), ("mem", "compv3", "compv4")),
    )
    for pipe in pipes
)
# wgrad group merging (WgradConvSpec.group_merge): Gm depthwise groups share
# one workgroup. The degree is baked in and the binary serves depthwise
# problems only (groups divisible by Gm, Y*X*Gm within the tile). Mirrors
# _GROUP_MERGE_DEGREES of the wgrad instance.
CACHE_WGRAD_GROUP_MERGES: Tuple[int, ...] = (2, 4, 8, 16, 32, 64)
# fwd group merging (ImplicitGemmConvSpec.group_merge): the same idea on the
# forward GEMM -- Gm depthwise groups fold onto GEMM-N and GEMM-K. Baked in;
# the binary serves depthwise problems with groups divisible by Gm and
# Gm <= tile_n. _GROUP_MERGE_DEGREES of the fwd instance minus Gm = 2, which
# was never the best merged degree on the depthwise shapes the merged path was
# tuned on. Depthwise problems whose group count is even but not divisible by
# 4 therefore get no merged binary and run the unmerged kernels.
CACHE_FWD_GROUP_MERGES: Tuple[int, ...] = (4, 8, 16, 32, 64)
# The merged fwd kernels are built on a subset of the shared tile geometry.
# The merged GEMM-N is exactly Gm <= 64, so a wider tile only adds idle
# N-lanes. tile_k = 16, warp_n = 4 and tile_m = 16 were never needed for the
# best merged kernel on the depthwise shapes the merged path was tuned on.
# Together these drop most of the merged binaries; unroll_k stays whole.
CACHE_FWD_GROUP_MERGE_MAX_TILE_N = 64
CACHE_FWD_GROUP_MERGE_EXCLUDED_TILE_K: Tuple[int, ...] = (16,)
CACHE_FWD_GROUP_MERGE_EXCLUDED_WARP_N: Tuple[int, ...] = (4,)
CACHE_FWD_GROUP_MERGE_EXCLUDED_TILE_M: Tuple[int, ...] = (16,)

# ---- wgrad split-K axis ---------------------------------------------------
# The split degree is never compiled in: it is passed as kernargs
# (``ks_count`` / ``ks``), so the one split-K binary -- any spec split_k > 1
# builds the same kernel -- handles every degree > 1 at launch time. The cache
# records it as split_k=2 ("splits"); the benchmark sweeps the real degrees.
#
# split_k=1 (direct store, no atomics) is a structurally different kernel
# (different epilogue, dW is writeonly, vec_c can be > 1), so it is a separate
# set of binaries. The JIT sweep builds it for every non-depthwise problem and
# it wins where the grid already fills the device without splitting K, so the
# cache carries it too. Group-merged (depthwise) kernels skip it, as the JIT
# sweep does: one workgroup per merged group cannot fill the device.
CACHE_WGRAD_SPLIT_KS: Tuple[int, ...] = (1, 2)

# dW width of the packed 16-bit split-K atomic (cshuffle) kernels, per arch.
# One <2 x dtype> pair per lane puts a wave's atomics on consecutive dwords,
# so each atomic instruction covers two cache lines instead of eight and the
# split CTAs of one tile contend on far fewer L2 atomic transactions.
# Unlisted arches keep dW tied to the X width.
CACHE_WGRAD_ATOMIC_VEC_C: Dict[str, int] = {"gfx950": 2}
# The same for an fp32 dW: one fp32 atomic per lane, a wave on consecutive
# dwords (at the X width a lane's run spreads a wave's atomics over many
# lines, each served in several passes).
CACHE_WGRAD_F32_ATOMIC_VEC_C: Dict[str, int] = {"gfx950": 1}

# Split-K forward (ImplicitGemmConvSpec.split_k): built for the small-M /
# deep-K layers it exists for, so only small output tiles, the two WMMA
# pipelines (or the MFMA subset below) and the cshuffle epilogue. Recorded as split_k = 2 with
# two_stage set: the degree is a kernarg, swept at launch.
CACHE_FWD_SPLIT_K_TILE_M: Tuple[int, ...] = (16, 32, 64)
CACHE_FWD_SPLIT_K_TILE_N: Tuple[int, ...] = (16, 32, 64, 128)
CACHE_FWD_SPLIT_K_TILE_K: Tuple[int, ...] = (32, 64)
CACHE_FWD_SPLIT_K_PIPELINES: Tuple[str, ...] = ("mem", "wavelet")
CACHE_FWD_SPLIT_K_VECS: Tuple[int, ...] = (4, 8)
# The MFMA (gfx950) split-K forward subset: the small-M / deep-K layers it is
# for (dilated and strided deep-channel rows, small batch) want few, small
# output tiles; the plain K-loop pipelines only (see fwd_split_k_reason) and
# 16-byte vectors.
CACHE_FWD_SPLIT_K_MFMA_TILE_M: Tuple[int, ...] = (32, 64, 128)
CACHE_FWD_SPLIT_K_MFMA_TILE_N: Tuple[int, ...] = (32, 64, 128)
CACHE_FWD_SPLIT_K_MFMA_PIPELINES: Tuple[str, ...] = ("mem", "compv3")
# 16-byte vectors only (8 lanes of a 16-bit dtype, 4 of fp32 / tf32): the
# layers it serves have deep, channel-aligned rows.
CACHE_FWD_SPLIT_K_MFMA_LOAD_BYTES = 16
# Extra output (Stage-1 slab) widths of an fp32-storage MFMA split-K forward
# kernel, next to the 16-byte one: K = 18 detection heads (and any K that is
# even but not a multiple of 4) cannot take the 4-wide store, and fall back to
# an unsplit kernel that leaves most CUs idle.
CACHE_FWD_SPLIT_K_MFMA_F32_EXTRA_VEC_C: Tuple[int, ...] = (2,)
# Tallest output tile a one-wave (1x1-warp) MFMA split-K kernel is built at.
# One wave holding 128 rows sits at the register ceiling, and the split adds
# the slice bounds and the slab base on top: those binaries spill (to scratch
# at 128x128, SGPRs at 128x32 and 128x64) where their unsplit twins mostly do
# not, so the 128-row tiles are built with 2 or more waves only.
CACHE_FWD_SPLIT_K_MFMA_ONE_WAVE_MAX_TILE_M = 64
# Single-launch cluster split-K forward (ImplicitGemmConvSpec.split_k_cluster):
# the S slices of one output tile form a (1, 1, S) workgroup cluster and fold
# their slabs after a cluster barrier, so there is no Stage 2 launch. The
# degree is baked (the cluster shape), so one binary per S, on the tiles
# (tile_m, tile_n, warp_m, warp_n) that win the small-output / deep-K layers
# it is for; mem pipeline, cshuffle, tile_k 64, 16-byte vectors.
CACHE_FWD_SPLIT_K_CLUSTER_DEGREES: Tuple[int, ...] = (4, 8, 12, 15)
CACHE_FWD_SPLIT_K_CLUSTER_TILES: Tuple[Tuple[int, int, int, int], ...] = (
    (16, 32, 1, 1),
    (32, 32, 2, 1),
    (64, 32, 2, 1),
    (64, 64, 2, 2),
    (128, 128, 2, 2),
)
CACHE_FWD_SPLIT_K_CLUSTER_TILE_K = 64
CACHE_FWD_SPLIT_K_CLUSTER_VEC = 8
# Targets the split-K forward kernels are cached for: the ones they were
# validated on, which are also the ones the conv split-K resolver splits a
# forward on (one tuple, so the cache and auto-deduction cannot drift). The
# cluster form also needs workgroup-cluster launch on the target and the LLVM
# flavor that lowers the cluster attribute and barrier.
CACHE_FWD_SPLIT_K_ARCHS: Tuple[str, ...] = FWD_SPLIT_K_ARCHS
CACHE_FWD_SPLIT_K_CLUSTER_FLAVORS: Tuple[str, ...] = ("llvm23",)

# ---- wgrad stream-K axis (opt-in) -------------------------------------------
# Stream-K (WgradConvSpec.streamk) bakes its launch mode and its partial-sum
# reduction into the kernel; the CTA pool -- and with it the whole iteration
# partition -- is a kernarg, so one binary per (mode, reduction) serves every
# shape and pool. It is off unless a caller asks for it (--streamk): it adds
# a default-epilogue kernel per (mode, reduction) to every wgrad geometry,
# which more than doubles the wgrad grid. "atomic" accumulates into dW with
# f32 atomics and the validator keeps it to fp32 dW only.
#
# Only a slice of the (mode, reduction) x vector-width grid is cached (see
# _wgrad_streamk_builds). Stream-K pays off where the shape loads at the
# widest vector width, so the requested variants are built there, minus
# "tree" ("linear" is the other deterministic fixup). Narrower widths are left
# to the split-K kernels, which are cached at every width and serve those
# shapes as well -- except for one case: large-filter depthwise layers, whose
# per-group reduction is long and whose GEMM is wide. They load scalar, and
# stream-K wins there, so a scalar dp_sk slice is kept on the wide tiles.
CACHE_WGRAD_STREAMK_MODES: Tuple[str, ...] = ("dp_sk", "persistent")
CACHE_WGRAD_STREAMK_REDUCTIONS: Tuple[str, ...] = (
    "linear",
    "tree",
    "workspace",
    "atomic",
)
# Bytes per stream-K operand load at the widest vector width: 8 elements for
# fp16/bf16, 4 for fp32.
CACHE_WGRAD_STREAMK_LOAD_BYTES = 16
# Reductions not cached at the widest vector widths.
CACHE_WGRAD_STREAMK_WIDE_EXCLUDED_REDUCTIONS: Tuple[str, ...] = ("tree",)
# The scalar (vector width 1) slice for large-filter depthwise layers.
CACHE_WGRAD_STREAMK_SCALAR_MODES: Tuple[str, ...] = ("dp_sk",)
CACHE_WGRAD_STREAMK_SCALAR_REDUCTIONS: Tuple[str, ...] = ("tree", "workspace")
CACHE_WGRAD_STREAMK_SCALAR_MIN_TILE_N = 128

# Private aliases for internal use -- the generators below refer to these.
# Spatial ranks the AOT grid can build. 2 is the default cache; 3 lifts the
# jobs that have a 3-D form to NDHWC (see _lift_3d).
CACHE_SPATIAL_DIMS: Tuple[int, ...] = (2,)
SUPPORTED_SPATIAL_DIMS: Tuple[int, ...] = (2, 3)
# Directions whose implicit-GEMM emitter has a 3-D form.
_3D_DIRECTIONS: Tuple[str, ...] = ("fwd", "wgrad", "dgrad")


_TILE_MN = CACHE_TILE_MN
_TILE_K = CACHE_TILE_K
_WARP_MN = CACHE_WARP_MN
_WGRAD_EXTRA_TILE_MN = CACHE_WGRAD_EXTRA_TILE_MN
_WGRAD_EXTRA_WARP_MN = CACHE_WGRAD_EXTRA_WARP_MN
_WARP_TILE_MN = CACHE_WARP_TILE_MN
_MAX_ACC_REGS = CACHE_MAX_ACC_REGS
_VECS = CACHE_VECS
_PIPELINES = CACHE_PIPELINES
_EPILOGUES = CACHE_EPILOGUES
_GROUPED = CACHE_GROUPED
_WGRAD_GROUP_MERGES = CACHE_WGRAD_GROUP_MERGES
_FWD_GROUP_MERGES = CACHE_FWD_GROUP_MERGES
_WGRAD_SPLIT_KS = CACHE_WGRAD_SPLIT_KS


@dataclass(frozen=True)
class BuildJob:
    """One kernel to build: an identity plus the spec kwargs that produce it."""

    identity: KernelIdentity
    direction: str
    spec_kwargs: dict
    # Capability axes this job is built for. They pick the probe problem
    # (see _probe_problem); they are not spec kwargs.
    caps: dict


# The benchmark/cache spelling of TF32: A and B are read as the logical
# ``tf32`` carrier, D stays fp32. Only the identity layer (KernelIdentity,
# labels, the early-stop key, the cache filter) uses it; a kernel spec gets
# fp32 storage plus ``mma_dtype="tf32"`` from :func:`conv_data_spec`.
TF32_TRIPLE: Tuple[str, str, str] = ("tf32", "tf32", "fp32")

# Logical dtype -> the dtype its tensors are stored in. Byte, vector-width,
# LDS and K-outer helpers must see this, never the logical ``"tf32"`` (which
# they would size as a 2-byte type).
_STORAGE_DTYPE = {"tf32": "fp32"}


def dtype_triple(dtype: str) -> Tuple[str, str, str]:
    """``(dtype_a, dtype_b, dtype_d)`` of a benchmark ``--dtype``."""
    return TF32_TRIPLE if dtype == "tf32" else (dtype, dtype, dtype)


def storage_dtype(dtype: str) -> str:
    """The dtype a logical (identity-layer) dtype is stored in."""
    return _STORAGE_DTYPE.get(dtype, dtype)


def conv_data_spec(dtype_a: str, dtype_b: Optional[str] = None, dtype_d=None):
    """The kernel ``ConvDataSpec`` for an identity-layer dtype (or triple).

    The one translation between the two layers: ``"tf32"`` operands become
    fp32 storage with ``mma_dtype="tf32"``; every other dtype passes through,
    so the spec of an existing identity is exactly what it was. A TF32 triple
    must be :data:`TF32_TRIPLE` exactly: TF32 is an operand mode, so the output
    is spelled ``fp32`` and any other spelling is refused, not rewritten.
    """
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    if dtype_b is None and dtype_d is None:
        dtype_a, dtype_b, dtype_d = dtype_triple(dtype_a)
    if "tf32" in (dtype_a, dtype_b, dtype_d):
        if (dtype_a, dtype_b, dtype_d) != TF32_TRIPLE:
            raise ValueError(
                f"a tf32 identity is {'/'.join(TF32_TRIPLE)}, got "
                f"{dtype_a}/{dtype_b}/{dtype_d}"
            )
        return ConvDataSpec(
            dtype_a="fp32",
            dtype_b="fp32",
            dtype_d="fp32",
            mma_dtype="tf32",
        )
    return ConvDataSpec(dtype_a=dtype_a, dtype_b=dtype_b, dtype_d=dtype_d)


def _grid_axes(direction: Optional[str]) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """``(tile_mn, warp_mn)`` for a direction, sorted so order is stable.

    ``None`` means the base grid, which is what a caller that walks an
    explicit geometry list already holds.
    """
    if direction != "wgrad":
        return _TILE_MN, _WARP_MN
    return (
        tuple(sorted(set(_TILE_MN) | set(_WGRAD_EXTRA_TILE_MN))),
        tuple(sorted(set(_WARP_MN) | set(_WGRAD_EXTRA_WARP_MN))),
    )


def _geometries(
    target,
    mma_family: str,
    da: str,
    db: str,
    direction: Optional[str] = None,
) -> Iterator[tuple]:
    """The tile/warp/atom geometries a direction's generator walks.

    Yields ``(tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue,
    atom)`` for each combination whose warp tiling fits the block tile, whose
    K tile is a multiple of the selected MMA atom, and whose per-lane
    accumulator stays within :data:`CACHE_MAX_ACC_REGS`. Shared by the
    generators and :func:`count_jobs`, so the progress total cannot drift from
    what the generators actually yield.

    ``direction`` selects the grid: wgrad gets the filter-shaped tile and warp
    extensions (see :data:`CACHE_WGRAD_EXTRA_TILE_MN`), everything else the
    base grid; WMMA wgrad then adds the
    :data:`CACHE_WGRAD_DEEPK_GEOMETRIES` after it; targets whose LDS cannot hold
    them (a 64x64x512 16-bit tile pair is 128 KB) are filtered by
    :func:`_spec_is_valid`, not by a per-arch list. It must be threaded through
    wherever a geometry list is built for a direction, or the chunk bounds stop matching the list the worker
    walks.
    """
    tile_mn, warp_mn = _grid_axes(direction)
    for (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        wt,
        pipeline,
        epilogue,
    ) in itertools.product(
        tile_mn,
        tile_mn,
        _TILE_K,
        warp_mn,
        warp_mn,
        _WARP_TILE_MN,
        _PIPELINES,
        _EPILOGUES,
    ):
        if warp_m * wt > tile_m or warp_n * wt > tile_n:
            continue
        if tile_m % (warp_m * wt) or tile_n % (warp_n * wt):
            continue
        acc_regs = (tile_m // warp_m) * (tile_n // warp_n) // target.wave_size
        if acc_regs > _MAX_ACC_REGS:
            continue
        atom = target.mma.select_largest_k(
            family=mma_family, a_dtype=da, b_dtype=db, c_dtype="fp32", m=wt, n=wt
        )
        if atom is None or tile_k % atom.k:
            continue
        yield tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom
    if direction == "wgrad" and mma_family == "wmma":
        atom = target.mma.select_largest_k(
            family=mma_family, a_dtype=da, b_dtype=db, c_dtype="fp32", m=16, n=16
        )
        if atom is not None:
            for tile_m, tile_n, tile_k, warp_m, warp_n in CACHE_WGRAD_DEEPK_GEOMETRIES:
                yield tile_m, tile_n, tile_k, warp_m, warp_n, 16, "mem", "cshuffle", atom


def _aot_pipeline(direction: str, pipeline: str) -> bool:
    """Whether the AOT cache builds ``pipeline`` for ``direction``."""
    return pipeline not in _AOT_ALIAS_PIPELINES[direction]


def _fwd_k_loops(pipeline: str) -> List[Tuple[bool, bool]]:
    """``(unroll_k, async_dma)`` K-loop drivers emitted per forward geometry.

    async_dma replaces the K-loop driver entirely and ignores the pipeline
    string, so it is only emitted once per geometry instead of as identical
    binaries under different pipeline labels.
    """
    k_loops = [(False, False), (True, False)]
    if pipeline == "mem":
        k_loops.append((False, True))
    return k_loops


def _wgrad_k_loops(
    wave_size: int, pipeline: str, two_stage: bool, target
) -> List[dict]:
    """K-loop variants built per wgrad configuration.

    The base loop always. On wave32 (WMMA) next to "mem", except under
    two-stage, and only on a target with ``global_load_async_to_lds``
    (gfx1250): the ``async_dma`` loop. :func:`_wgrad_jobs` and
    :func:`count_jobs` both take the variants from here, so the count stays
    the number of jobs the walk yields.
    """
    loops: List[dict] = [{}]
    if (
        wave_size == 32
        and pipeline == "mem"
        and not two_stage
        and target.memory.has_async_global_lds
    ):
        loops.append({"async_dma": True})
    return loops


def _wgrad_wmma_cover(mma_family: str, geometry: tuple) -> bool:
    """Whether a wgrad geometry gets the WMMA variants beyond the plain loop.

    True off WMMA (nothing is restricted there) and, on WMMA, for the
    :data:`CACHE_WGRAD_WMMA_GEOMETRIES` cover. Outside the cover a WMMA
    geometry builds only the synchronous default-epilogue kernels.
    """
    return mma_family != "wmma" or (
        tuple(geometry[:5]) in CACHE_WGRAD_WMMA_GEOMETRIES
        or tuple(geometry[:5]) in CACHE_WGRAD_DEEPK_GEOMETRIES
    )


def _wgrad_async_chunks(cfg: dict, dtypes, caps: dict, arch: str) -> Optional[dict]:
    """The gfx1250 async wgrad loaders' chunk widths, for the identity.

    ``{}`` for a synchronous loop; ``None`` when the async loop cannot serve
    this configuration (the job is skipped). Taken from the builder's own
    width choice (_wmma_async_vecs) on the probe problem, as the fwd chunks.
    """
    if not cfg.get("async_dma"):
        return {}
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec
    from kernels.common.conv_implicit_gemm_wgrad import (
        WgradConvSpec,
        _wmma_async_available,
        _wmma_async_vecs,
    )

    da, db, dd = dtypes
    try:
        spec = WgradConvSpec(
            problem=_probe_problem("wgrad", caps),
            data=ConvDataSpec(dtype_a=da, dtype_b=db, dtype_d=dd),
            **cfg,
        )
        ok, _ = _wmma_async_available(spec, arch)
        if not ok:
            return None
        a_vec, b_vec = _wmma_async_vecs(spec)
    except (ValueError, TypeError):
        return None
    return dict(async_chunk_a=a_vec, async_chunk_b=b_vec)


def _wgrad_vec_c(
    arch: str, dtype_d: str, epilogue: str, vec_bc: int, split_k: int, two_stage: bool
) -> int:
    """dW store width of a wgrad kernel (see ``CACHE_WGRAD_ATOMIC_VEC_C``).

    The default epilogue (and so every two-stage kernel) stores scalar; a
    cshuffle kernel stores at the X width, except a split-K atomic on an
    arch listed in ``CACHE_WGRAD_ATOMIC_VEC_C`` (packed 16-bit pairs) or
    ``CACHE_WGRAD_F32_ATOMIC_VEC_C`` (fp32).
    """
    if epilogue == "default":
        return 1
    if split_k > 1 and not two_stage:
        vc = (
            CACHE_WGRAD_ATOMIC_VEC_C.get(arch)
            if dtype_d in ("fp16", "bf16")
            else CACHE_WGRAD_F32_ATOMIC_VEC_C.get(arch) if dtype_d == "fp32" else None
        )
        if vc:
            return vc if vec_bc % vc == 0 else vec_bc
    return vec_bc


# Split-K dgrad (atomic dX, the degree baked), per arch: the small-M, deep-K
# shapes (a few image rows of a wide layer) that leave most CUs idle without a
# K split.
CACHE_DGRAD_SPLIT_K_ARCHS: Tuple[str, ...] = ("gfx950",)
# (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile, pipeline, split_k): the
# 8 / 8 cshuffle tilde kernels built with a split-K copy, and its degree. The
# smallest subset of a 2 / 4 / 8 / 16 x (mem, compv3) x (tiles up to 64 x 128)
# split-K grid that serves the measured dgrad layers as well as the full grid.
CACHE_DGRAD_SPLIT_K_GEOMETRIES: Tuple[
    Tuple[int, int, int, int, int, int, str, int], ...
] = (
    (32, 64, 64, 2, 4, 16, "mem", 16),
    (32, 128, 32, 2, 2, 16, "mem", 16),
    (32, 128, 64, 1, 8, 16, "mem", 8),
    (32, 128, 64, 1, 8, 16, "mem", 16),
    (64, 128, 32, 1, 4, 32, "mem", 8),
    (64, 128, 32, 1, 8, 16, "mem", 16),
    (64, 128, 32, 2, 4, 16, "mem", 16),
    (64, 128, 64, 2, 4, 32, "mem", 16),
    (64, 128, 64, 4, 2, 16, "mem", 8),
)


def _dgrad_split_ks(
    arch,
    wave_size,
    vec_a,
    vec_bc,
    pipeline,
    epilogue,
    caps,
    geometry,
    *,
    fp32_storage: bool = False,
) -> Tuple[int, ...]:
    """Split-K degrees a dgrad configuration is also built with.

    ``geometry`` is ``(tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile)``:
    wave64 MFMA, the runtime-stride (tilde) binary, the widest vectors and the
    cshuffle epilogue, on the ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover -- or,
    for fp32 storage (fp32 and TF32, widest vector 4), on the
    ``CACHE_DGRAD_SPLIT_K_GEOMETRIES_F32`` cover.
    """
    cover, widest = (
        (CACHE_DGRAD_SPLIT_K_GEOMETRIES_F32, (4, 4))
        if fp32_storage
        else (CACHE_DGRAD_SPLIT_K_GEOMETRIES, (8, 8))
    )
    if not (
        arch in CACHE_DGRAD_SPLIT_K_ARCHS
        and wave_size == 64
        and (vec_a, vec_bc) == widest
        and epilogue == "cshuffle"
        and not caps.get("stride", 0)
    ):
        return ()
    return tuple(
        g[7] for g in cover if tuple(g[:6]) == tuple(geometry) and g[6] == pipeline
    )


# The fp32-storage (fp32 / TF32, 4-wide loads) split-K dgrad cover, same
# format: the latency-bound layers (a few image rows of a wide layer, small
# batches) whose single-pass kernels leave most CUs idle. Chosen by a greedy
# cover of a sweep of every mem / compv3 / compv4 geometry up to 64 x 128 at
# degrees 4..32 over the fp32 and TF32 dgrad layers that split.
CACHE_DGRAD_SPLIT_K_GEOMETRIES_F32: Tuple[
    Tuple[int, int, int, int, int, int, str, int], ...
] = (
    (16, 32, 64, 1, 2, 16, "mem", 16),
    (16, 64, 64, 1, 4, 16, "mem", 8),
    (32, 16, 32, 2, 1, 16, "compv4", 16),
    (32, 32, 32, 2, 2, 16, "compv4", 16),
    (32, 32, 64, 2, 2, 16, "compv3", 16),
    (32, 32, 64, 2, 2, 16, "mem", 4),
    (32, 32, 64, 2, 2, 16, "mem", 8),
    (32, 64, 32, 2, 2, 16, "compv4", 8),
    (32, 64, 32, 2, 2, 16, "mem", 16),
    (32, 64, 64, 1, 4, 16, "compv4", 4),
    (32, 64, 64, 1, 4, 16, "mem", 4),
    (32, 64, 64, 1, 4, 16, "mem", 8),
    (32, 64, 64, 2, 2, 16, "compv3", 8),
    (32, 64, 64, 2, 2, 16, "compv4", 4),
    (32, 64, 64, 2, 4, 16, "compv4", 16),
    (64, 16, 32, 4, 1, 16, "compv4", 16),
    (64, 16, 64, 4, 1, 16, "compv4", 8),
    (64, 32, 64, 2, 2, 16, "compv3", 4),
    (64, 32, 64, 2, 2, 16, "mem", 8),
    (64, 32, 64, 4, 1, 16, "mem", 8),
    (64, 32, 64, 4, 2, 16, "compv4", 16),
    (64, 64, 32, 2, 2, 16, "compv3", 4),
    (64, 64, 32, 2, 2, 16, "compv3", 8),
    (64, 64, 32, 2, 2, 16, "compv4", 4),
    (64, 64, 64, 1, 4, 16, "compv4", 4),
    (64, 64, 64, 1, 4, 16, "compv4", 8),
    (64, 64, 64, 2, 2, 16, "compv3", 8),
    (64, 64, 64, 2, 2, 16, "mem", 4),
    (64, 64, 64, 2, 2, 32, "compv3", 4),
    (64, 64, 64, 2, 2, 32, "compv3", 8),
    (64, 64, 64, 2, 4, 16, "compv3", 4),
    (64, 64, 64, 2, 4, 16, "compv4", 8),
    (64, 64, 64, 2, 4, 16, "mem", 4),
    (64, 64, 64, 2, 4, 16, "mem", 8),
    (64, 64, 64, 4, 2, 16, "compv3", 4),
    (64, 128, 64, 1, 4, 32, "compv3", 8),
    (64, 128, 64, 1, 8, 16, "compv3", 4),
    (64, 128, 64, 1, 8, 16, "compv4", 8),
    (64, 128, 64, 2, 2, 16, "compv3", 8),
    (64, 128, 64, 2, 2, 16, "compv4", 8),
    (64, 128, 64, 2, 2, 32, "compv3", 8),
    (64, 128, 64, 2, 4, 16, "compv4", 4),
    (64, 128, 64, 2, 4, 32, "compv4", 4),
    (64, 128, 64, 2, 8, 16, "mem", 4),
    (64, 128, 64, 4, 1, 16, "compv3", 4),
)


# Split-slice launch-order twins of the fp32-storage (fp32 / TF32) split-K
# dgrad kernels (DgradConvSpec.split_order): the stride-1 (folded record)
# binary, so only the stride-1 capability serves them. Built for every
# geometry up to 64 x 128 (the tiles a split reduction can fill the device
# with) at each degree below; the slices of one tile run adjacent in launch
# order, so with a degree that is a multiple of the XCD count each XCD owns
# one slice.
CACHE_DGRAD_SPLIT_ORDER_DEGREES: Tuple[int, ...] = (2, 4, 8, 16)
CACHE_DGRAD_SPLIT_ORDER_MAX_TILE: Tuple[int, int] = (64, 128)


def _dgrad_split_order_ks(
    arch,
    wave_size,
    vec_a,
    vec_bc,
    pipeline,
    epilogue,
    caps,
    geometry,
    *,
    fp32_storage: bool = False,
) -> Tuple[int, ...]:
    """Split-K degrees a dgrad configuration is also built with in the
    split-slice launch order: the stride-1 binary of a geometry up to
    :data:`CACHE_DGRAD_SPLIT_ORDER_MAX_TILE` (fp32 storage, widest vectors,
    cshuffle, wave64 MFMA, no wavelet pipeline)."""
    tile_m, tile_n = geometry[0], geometry[1]
    if not (
        fp32_storage
        and arch in CACHE_DGRAD_SPLIT_K_ARCHS
        and wave_size == 64
        and (vec_a, vec_bc) == (4, 4)
        and epilogue == "cshuffle"
        and caps.get("stride", 0) == 1
        and tile_m <= CACHE_DGRAD_SPLIT_ORDER_MAX_TILE[0]
        and tile_n <= CACHE_DGRAD_SPLIT_ORDER_MAX_TILE[1]
    ):
        return ()
    return CACHE_DGRAD_SPLIT_ORDER_DEGREES


def _wgrad_two_stages(split_k: int) -> Tuple[bool, ...]:
    """Two-stage variants for a split-K degree.

    Two-stage applies whenever the reduction is split (split_k > 1). It is
    what reaches problems the packed 16-bit atomic cannot address (an odd dW
    row, e.g. a 3-channel stem conv).
    """
    return (False, True) if split_k > 1 else (False,)


def _layout_caps() -> List[dict]:
    """The grouped capability variants fwd and wgrad build."""
    return [dict(grouped=g) for g in _GROUPED]


def _dgrad_caps() -> List[dict]:
    """dgrad's capability variants: grouped x (tilde, stride 1 / dilation 1)."""
    return [
        (
            {"grouped": g, "stride": 1, "dilation": 1}
            if s1
            else {"grouped": g, "tilde": True}
        )
        for s1 in CACHE_DGRAD_STRIDE1
        for g in _GROUPED
    ]


def _dgrad_tap_outer_variants(
    caps: dict, wave_size: int, pipeline: str
) -> tuple[bool, ...]:
    """``tap_outer_k`` values built for one dgrad configuration.

    The tap-outer K loop (DgradConvSpec.tap_outer_k) is a stride-1,
    dilation-1 loop of the wave64 MFMA kernel, so only the stride-1
    capability gets it, and not under the wavelet pipeline (WMMA, its own K
    loop). The probe's kpg is a multiple of every cached tile_k; the cache
    checks kpg % tile_k on the problem.

    The stride-1 capability is built with that loop only, so it yields
    nothing where the loop does not apply: a stride-1 binary with the flat K
    loop only folds the sub-GEMM record, and the tilde binary of the same
    configuration (same K loop, record searched and loaded) serves the same
    problems at no measurable cost, so it would double the stride-1 slice of
    the catalog for nothing. The fold itself stays: the tap-outer (and dY
    halo) binaries are built on it.
    """
    stride1 = caps.get("stride") == 1 and caps.get("dilation") == 1
    if not stride1:
        return (False,)
    if wave_size == 64 and pipeline != "wavelet":
        return (True,)
    return ()


def _dgrad_halo_knobs(warp_n: int) -> tuple[tuple[int, int], ...]:
    """``(dy_halo_setprio, dy_halo_kouter_pad)`` pairs built per halo tile.

    The 4x1-wave tiles carry the wave priority and the wider K-outer B row
    pad as options (each with and without); the 2x2 tile neither.
    """
    if warp_n == 1:
        return tuple((prio, kpad) for prio in (0, 1) for kpad in (0, 32))
    return ((0, 0),)


def _dgrad_halo_jobs_for(
    arch: str, geometry: tuple, wave_size: int, db: str
) -> list[tuple[int, int, int, int, int, int, int]]:
    """The dY halo variants of one dgrad geometry, as ``(dy_halo, vec_bc,
    filter, halo_max_wo, setprio, kpad, vec_c)``; empty off the halo grid.

    Shared by :func:`_dgrad_jobs` and :func:`count_jobs`.
    """
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, _ = geometry
    if (tile_m, tile_n, tile_k, warp_m, warp_n, wt) not in CACHE_DGRAD_HALO_TILES:
        return []
    if pipeline != "mem" or wave_size != 64:
        return []
    out = []
    for vec_bc in CACHE_DGRAD_HALO_VEC_BC:
        if not DgradConvSpec.default_lds_k_outer(
            arch=arch,
            dtype_b=db,
            warp_tile_n=wt,
            cpg=vec_bc,
            wave_size=wave_size,
            pipeline=pipeline,
        ):
            continue
        vec_c = 1 if epilogue == "default" else vec_bc
        for mode, filt, max_wo, (prio, kpad) in itertools.product(
            CACHE_DGRAD_HALO_MODES,
            CACHE_DGRAD_HALO_FILTERS,
            CACHE_DGRAD_HALO_MAX_WO,
            _dgrad_halo_knobs(warp_n),
        ):
            out.append((mode, vec_bc, filt, max_wo, prio, kpad, vec_c))
    return out


def _is_patch_geometry(geometry: tuple) -> bool:
    """Is ``geometry`` (a :func:`_geometries` entry) one the patch dgrad builds?

    MFMA only: the patch store is not implemented for WMMA.
    """
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    return (
        atom.family == "mma"
        and epilogue == "cshuffle"
        and (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline)
        in CACHE_DGRAD_PATCH_GEOMETRIES
    )


def _job_flavor(llvm_flavor: Optional[str]) -> str:
    """The LLVM flavor recorded in every identity of one enumeration.

    Resolved once per walk instead of per identity: ``KernelIdentity`` would
    otherwise call :func:`current_llvm_flavor` from its ``default_factory`` for
    each of millions of candidates, and that lookup globs the filesystem for
    the comgr library every time -- it was most of the enumeration's runtime.
    The parallel enumeration resolves it in the parent and passes it down, so
    every worker records the same flavor the parent would.
    """
    return llvm_flavor if llvm_flavor is not None else current_llvm_flavor()


def _fwd_jobs(
    arch: str,
    dtype: str,
    wave_size: int,
    mma_family: str,
    target,
    *,
    geometries: Optional[Sequence[tuple]] = None,
    llvm_flavor: Optional[str] = None,
) -> Iterator[BuildJob]:
    """Every forward implicit-GEMM variant worth caching for this arch/dtype.

    ``geometries`` restricts the walk to a slice of :func:`_geometries` (the
    parallel enumeration hands each worker one); ``llvm_flavor`` pins the
    identity's flavor (see :func:`_job_flavor`).
    """
    da, db, dd = dtype_triple(dtype)
    flavor = _job_flavor(llvm_flavor)
    for (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        wt,
        pipeline,
        epilogue,
        atom,
    ) in (
        _geometries(target, mma_family, da, db, "fwd")
        if geometries is None
        else geometries
    ):
        if not _aot_pipeline("fwd", pipeline):
            continue
        # fwd's A (X) and B (W) are both contiguous along cpg, so they share
        # one width; D (Y) runs along kpg.
        for vec_ab, vec_c in itertools.product(_VECS, _VECS):
            for (unroll_k, async_dma), caps in itertools.product(
                _fwd_k_loops(pipeline), _layout_caps()
            ):
                grouped = caps["grouped"]
                cfg = dict(
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    warp_m=warp_m,
                    warp_n=warp_n,
                    warp_tile_m=wt,
                    warp_tile_n=wt,
                    warp_tile_k=atom.k,
                    pipeline=pipeline,
                    epilogue=epilogue,
                    wave_size=wave_size,
                    vector_size_a=vec_ab,
                    vector_size_b=vec_ab,
                    vector_size_c=vec_c,
                    unroll_k=unroll_k,
                    async_dma=async_dma,
                )
                yield BuildJob(
                    identity=KernelIdentity(
                        arch=arch,
                        direction="fwd",
                        algorithm="implicit_gemm",
                        llvm_flavor=flavor,
                        dtype_a=da,
                        dtype_b=db,
                        dtype_d=dd,
                        grouped=grouped,
                        **_async_chunks(cfg, (da, db, dd), caps, arch),
                        **cfg,
                    ),
                    direction="fwd",
                    spec_kwargs=cfg,
                    caps=caps,
                )
                for extra in _fwd_store_variants(
                    mma_family,
                    da,
                    epilogue,
                    vec_ab,
                    vec_c,
                    unroll_k,
                    async_dma,
                    (tile_m, tile_n, tile_k),
                    arch,
                ):
                    var_cfg = dict(cfg, **extra)
                    yield BuildJob(
                        identity=KernelIdentity(
                            arch=arch,
                            direction="fwd",
                            algorithm="implicit_gemm",
                            llvm_flavor=flavor,
                            dtype_a=da,
                            dtype_b=db,
                            dtype_d=dd,
                            grouped=grouped,
                            **var_cfg,
                        ),
                        direction="fwd",
                        spec_kwargs=var_cfg,
                        caps=caps,
                    )
                    if grouped and _fwd_pointwise_twin(arch, extra):
                        # The ungrouped pointwise twin: flat A / B addressing
                        # in place of the implicit-GEMM decode, served to
                        # 1x1 / stride 1 / pad 0 problems with one group.
                        yield BuildJob(
                            identity=KernelIdentity(
                                arch=arch,
                                direction="fwd",
                                algorithm="implicit_gemm",
                                llvm_flavor=flavor,
                                dtype_a=da,
                                dtype_b=db,
                                dtype_d=dd,
                                grouped=False,
                                is_pointwise=True,
                                **var_cfg,
                            ),
                            direction="fwd",
                            spec_kwargs=var_cfg,
                            caps={"pointwise": True},
                        )
        yield from _fwd_merged_jobs(
            arch,
            da,
            db,
            dd,
            flavor,
            wave_size,
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom),
        )
        if _fwd_split_target(arch):
            yield from _fwd_split_jobs(
                arch,
                da,
                db,
                dd,
                flavor,
                wave_size,
                (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom),
                cluster=_fwd_split_cluster_target(target, flavor),
            )


def _fwd_pgr(mma_family: str, dtype_a: str, epilogue: str, vec_ab: int) -> bool:
    """Whether the register-prefetch K loop (``prefetch_global_regs``) is
    built next to a forward kernel: fp32-storage data (fp32 or TF32 compute) on
    MFMA, the cshuffle epilogue and the 4-wide (16-byte) fp32 loads, whose next
    tile it keeps in flight in VGPRs under the current tile's MFMAs."""
    return (
        mma_family == "mma"
        and dtype_a in ("fp32", "tf32")
        and epilogue == "cshuffle"
        and vec_ab == 4
    )


def _fwd_pgr_unroll(dtype_a: str, tile: Tuple[int, int, int]) -> bool:
    """Whether the overlapped register-prefetch loop (``prefetch_global_regs``
    with ``unroll_k``) is built for a forward ``(tile_m, tile_n, tile_k)``:
    TF32 compute on the 128 x 256 and 256 x 128 tiles, 32 deep: the widest
    whose two pre-split LDS buffers fit next to the cshuffle tile."""
    tile_m, tile_n, tile_k = tile
    return dtype_a == "tf32" and tile_k == 32 and tile_m * tile_n == 128 * 256


# Arches whose TF32 forward kernels get TF32 global pre-split twins
# (``tf32_global_presplit_*``): the emulated BF16x3 atoms with pre-split tiles.
_FWD_GPS_ARCHS = frozenset({"gfx950"})
# The pre-split operand sets built: the filter alone. Its pre-pass is small
# (and cacheable across calls); the input's pre-pass costs about what skipping
# its split saves, so the both-operand twin is not built.
_FWD_GPS_TWINS = ({"tf32_global_presplit_b": True},)


def _fwd_gps(arch: str, dtype_a: str) -> bool:
    """Whether TF32 global pre-split twins are built for a forward kernel."""
    return arch in _FWD_GPS_ARCHS and dtype_a == "tf32"


def _fwd_gps_twins(variants: List[dict]) -> List[dict]:
    """The TF32 global pre-split twins of ``variants`` (extra spec keys)."""
    return [dict(v, **t) for v in variants for t in _FWD_GPS_TWINS]


def _fwd_wide_default(
    mma_family: str,
    dtype_a: str,
    epilogue: str,
    vec_ab: int,
    tile: Tuple[int, int, int],
    arch: str,
) -> bool:
    """Whether a forward kernel is a TF32 256 x 256 default-epilogue kernel
    that gets the filter pre-split twins: of the plain loop (plain, with the
    register-prefetch loop, and with that loop and the uniform reduction
    decode) and of the ``unroll_k`` loop (the overlapped register-prefetch
    loop, with and without the uniform decode).

    The 256 x 256 tiles have no cshuffle form (its C tile does not fit the
    LDS), so :func:`_fwd_store_variants` built no twins for them; on the
    largest 3x3 layers their pre-split twins beat the 128-wide cshuffle tiles.
    """
    tile_m, tile_n, _ = tile
    return (
        mma_family == "mma"
        and _fwd_gps(arch, dtype_a)
        and epilogue == "default"
        and vec_ab == 4
        and tile_m * tile_n == 256 * 256
    )


def _fwd_store_variants(
    mma_family: str,
    dtype_a: str,
    epilogue: str,
    vec_ab: int,
    vec_c: int,
    unroll_k: bool,
    async_dma: bool,
    tile: Tuple[int, int, int] = (0, 0, 0),
    arch: str = "",
) -> List[dict]:
    """Extra spec keys of the variants built next to a plain forward kernel.

    The register-prefetch loop (``_fwd_pgr``) next to each plain-loop kernel,
    and on the 16-byte (4 x fp32) cshuffle stores the non-temporal output
    store (``nontemporal_store``) next to both: it wins on memory-bound layers
    with large fp32 outputs and is not built where it cannot apply. On TF32
    the register-prefetch loop is also built next to the ``unroll_k`` kernels
    of the wide 32-deep tiles (``_fwd_pgr_unroll``): the overlapped loop that
    splits the next tile under the current tile's MFMAs. The TF32 256 x 256
    default-epilogue kernels get only the filter pre-split twins of the plain
    and the register-prefetch loops, with and without the uniform reduction
    decode (:func:`_fwd_wide_default`).
    """
    if async_dma:
        return []
    if _fwd_wide_default(mma_family, dtype_a, epilogue, vec_ab, tile, arch):
        pgr = [
            dict(prefetch_global_regs=True),
            dict(prefetch_global_regs=True, uniform_k_decode=True),
        ]
        return _fwd_gps_twins(pgr if unroll_k else [{}] + pgr)
    if not _fwd_pgr(mma_family, dtype_a, epilogue, vec_ab):
        return []
    out = []
    pgr = not unroll_k or _fwd_pgr_unroll(dtype_a, tile)
    if pgr:
        out.append(dict(prefetch_global_regs=True))
    if vec_c == 4:
        out.append(dict(nontemporal_store=True))
        if pgr:
            out.append(dict(prefetch_global_regs=True, nontemporal_store=True))
    # The per-tile uniform reduction decode (``uniform_k_decode``) next to the
    # register-prefetch variants above (it pays off mostly on that loop):
    # served to problems whose cpg is a multiple of tile_k.
    out += [
        dict(v, uniform_k_decode=True) for v in out if v.get("prefetch_global_regs")
    ]
    # TF32 global pre-split twins of the plain kernel and every variant: the
    # operands are read as pre-split images written by the pre-pass.
    if _fwd_gps(arch, dtype_a):
        out += _fwd_gps_twins([{}] + out)
    return out


def _fwd_pointwise_twin(arch: str, extra: dict) -> bool:
    """Whether the forward variant ``extra`` (spec keys of
    :func:`_fwd_store_variants`) also gets an ungrouped pointwise twin: the
    register-prefetch loop and its non-temporal-store and TF32 pre-split
    variants, with the flat A / B addressing a 1x1 / stride 1 / pad 0 problem
    allows. The uniform reduction decode has no pointwise form (the flat
    addressing is already uniform), so its twins are not mirrored.
    """
    return (
        arch in CACHE_FWD_POINTWISE_ARCHS
        and bool(extra.get("prefetch_global_regs"))
        and not extra.get("uniform_k_decode")
    )


def _fwd_split_target(arch: str) -> bool:
    """Whether split-K forward kernels are cached for ``arch`` at all."""
    return arch in CACHE_FWD_SPLIT_K_ARCHS


def _fwd_split_cluster_target(target, flavor: str) -> bool:
    """Whether cluster split-K forward kernels are cached for ``target`` and
    ``flavor``: workgroup-cluster launch and an LLVM that lowers it."""
    return (
        target.memory.has_cluster_launch and flavor in CACHE_FWD_SPLIT_K_CLUSTER_FLAVORS
    )


def _fwd_split_geometry(geometry: tuple) -> bool:
    """Whether split-K forward kernels are built for ``geometry``: the WMMA
    small tiles, or on MFMA the ``CACHE_FWD_SPLIT_K_MFMA_*`` subset."""
    tile_m, tile_n, tile_k, warp_m, warp_n, _wt, pipeline, epilogue, atom = geometry
    if atom.family != "wmma":
        return (
            epilogue == "cshuffle"
            and pipeline in CACHE_FWD_SPLIT_K_MFMA_PIPELINES
            and tile_m in CACHE_FWD_SPLIT_K_MFMA_TILE_M
            and tile_n in CACHE_FWD_SPLIT_K_MFMA_TILE_N
            and tile_k in CACHE_FWD_SPLIT_K_TILE_K
            and (
                warp_m * warp_n > 1
                or tile_m <= CACHE_FWD_SPLIT_K_MFMA_ONE_WAVE_MAX_TILE_M
            )
        )
    return (
        epilogue == "cshuffle"
        and pipeline in CACHE_FWD_SPLIT_K_PIPELINES
        and tile_m in CACHE_FWD_SPLIT_K_TILE_M
        and tile_n in CACHE_FWD_SPLIT_K_TILE_N
        and tile_k in CACHE_FWD_SPLIT_K_TILE_K
    )


def _fwd_split_vecs(atom, dtype_a: str) -> Tuple[int, ...]:
    """The load / store widths split-K forward kernels are built at: on MFMA
    the one 16-byte width of the ``dtype_a`` storage."""
    if atom.family != "wmma":
        return (
            CACHE_FWD_SPLIT_K_MFMA_LOAD_BYTES
            // {"fp16": 2, "bf16": 2, "fp32": 4}[storage_dtype(dtype_a)],
        )
    return CACHE_FWD_SPLIT_K_VECS


def _fwd_split_vecs_c(atom, dtype_a: str) -> Tuple[int, ...]:
    """The output widths split-K forward kernels are built at: the load widths
    (``_fwd_split_vecs``), plus ``CACHE_FWD_SPLIT_K_MFMA_F32_EXTRA_VEC_C`` for
    fp32-storage (fp32 / TF32) data on MFMA."""
    vecs = _fwd_split_vecs(atom, dtype_a)
    if atom.family != "wmma" and storage_dtype(dtype_a) == "fp32":
        return vecs + tuple(
            v for v in CACHE_FWD_SPLIT_K_MFMA_F32_EXTRA_VEC_C if v not in vecs
        )
    return vecs


def _fwd_split_cluster_geometry(geometry: tuple) -> bool:
    """Whether cluster split-K forward kernels are built for ``geometry``."""
    tile_m, tile_n, tile_k, warp_m, warp_n, _wt, pipeline, epilogue, atom = geometry
    return (
        atom.family == "wmma"
        and epilogue == "cshuffle"
        and pipeline == "mem"
        and tile_k == CACHE_FWD_SPLIT_K_CLUSTER_TILE_K
        and (tile_m, tile_n, warp_m, warp_n) in CACHE_FWD_SPLIT_K_CLUSTER_TILES
    )


def _fwd_split_jobs(
    arch: str,
    da: str,
    db: str,
    dd: str,
    flavor: str,
    wave_size: int,
    geometry: tuple,
    *,
    cluster: bool,
) -> Iterator[BuildJob]:
    """Split-K forward kernels for one geometry (see ``CACHE_FWD_SPLIT_K_*``).

    ``cluster`` adds the cluster binaries (see :func:`_fwd_split_cluster_target`).
    """
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    if cluster and _fwd_split_cluster_geometry(geometry):
        vec = CACHE_FWD_SPLIT_K_CLUSTER_VEC
        for degree in CACHE_FWD_SPLIT_K_CLUSTER_DEGREES:
            cfg = dict(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=atom.k,
                pipeline=pipeline,
                epilogue=epilogue,
                wave_size=wave_size,
                vector_size_a=vec,
                vector_size_b=vec,
                vector_size_c=vec,
                split_k=2,
                split_k_cluster=degree,
            )
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="fwd",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=True,
                    two_stage=True,
                    **cfg,
                ),
                direction="fwd",
                spec_kwargs=cfg,
                caps=dict(grouped=True),
            )
    if not _fwd_split_geometry(geometry):
        return
    vecs = _fwd_split_vecs(atom, da)
    for vec_ab, vec_c in itertools.product(vecs, _fwd_split_vecs_c(atom, da)):
        cfg = dict(
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_tile_m=wt,
            warp_tile_n=wt,
            warp_tile_k=atom.k,
            pipeline=pipeline,
            epilogue=epilogue,
            wave_size=wave_size,
            vector_size_a=vec_ab,
            vector_size_b=vec_ab,
            vector_size_c=vec_c,
            split_k=2,
        )
        yield BuildJob(
            identity=KernelIdentity(
                arch=arch,
                direction="fwd",
                algorithm="implicit_gemm",
                llvm_flavor=flavor,
                dtype_a=da,
                dtype_b=db,
                dtype_d=dd,
                grouped=True,
                two_stage=True,
                **cfg,
            ),
            direction="fwd",
            spec_kwargs=cfg,
            caps=dict(grouped=True),
        )
        variants = [{}]
        if _fwd_pgr(atom.family, da, epilogue, vec_ab):
            variants.append(dict(prefetch_global_regs=True))
            # The per-tile uniform reduction decode next to the
            # register-prefetch loop.
            variants.append(dict(prefetch_global_regs=True, uniform_k_decode=True))
            # TF32 global pre-split twins of each.
            if _fwd_gps(arch, da):
                variants += _fwd_gps_twins(list(variants))
        for extra in variants[1:]:
            var_cfg = dict(cfg, **extra)
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="fwd",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=True,
                    two_stage=True,
                    **var_cfg,
                ),
                direction="fwd",
                spec_kwargs=var_cfg,
                caps=dict(grouped=True),
            )


def _fwd_merged_k_loops() -> Tuple[bool, ...]:
    """``unroll_k`` values built for a group-merged forward geometry.

    async_dma is excluded: its chunk-granular predicate cannot carry the
    per-element diagonal mask of the merged B load, so the gate rejects it.
    """
    return (False, True)


def _fwd_merged_geometry(geometry: tuple) -> bool:
    """Whether group-merged forward kernels are built for ``geometry``.

    Only the cshuffle epilogue: the merged store runs Gm channels wide, which
    the default (scalar-store) epilogue rejects. On top of that the tile is
    restricted per the ``CACHE_FWD_GROUP_MERGE_*`` constants.
    """
    tile_m, tile_n, tile_k, _warp_m, warp_n, _wt, _pipeline, epilogue, _atom = geometry
    return (
        epilogue == "cshuffle"
        and tile_n <= CACHE_FWD_GROUP_MERGE_MAX_TILE_N
        and tile_k not in CACHE_FWD_GROUP_MERGE_EXCLUDED_TILE_K
        and warp_n not in CACHE_FWD_GROUP_MERGE_EXCLUDED_WARP_N
        and tile_m not in CACHE_FWD_GROUP_MERGE_EXCLUDED_TILE_M
    )


def _fwd_merged_jobs(
    arch: str,
    da: str,
    db: str,
    dd: str,
    flavor: str,
    wave_size: int,
    geometry: tuple,
) -> Iterator[BuildJob]:
    """Group-merged depthwise forward kernels for one geometry.

    Nothing is built for a geometry :func:`_fwd_merged_geometry` excludes.
    The vector widths are left to
    the builder: it derives them from the Gm-wide merged channel run -- exactly
    Gm for every problem the binary serves (cpg = kpg = 1) -- while an explicit
    width is validated against the per-group run of 1 and could only be 1.
    """
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    if not _fwd_merged_geometry(geometry):
        return
    for gm, unroll_k in itertools.product(_FWD_GROUP_MERGES, _fwd_merged_k_loops()):
        cfg = dict(
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_tile_m=wt,
            warp_tile_n=wt,
            warp_tile_k=atom.k,
            pipeline=pipeline,
            epilogue=epilogue,
            wave_size=wave_size,
            unroll_k=unroll_k,
            group_merge=gm,
        )
        yield BuildJob(
            identity=KernelIdentity(
                arch=arch,
                direction="fwd",
                algorithm="implicit_gemm",
                llvm_flavor=flavor,
                dtype_a=da,
                dtype_b=db,
                dtype_d=dd,
                grouped=True,
                # 0 = derived by the builder (from the Gm merged run).
                vector_size_a=0,
                vector_size_b=0,
                vector_size_c=0,
                **cfg,
            ),
            direction="fwd",
            spec_kwargs=cfg,
            caps=dict(grouped=True, group_merge=gm),
        )


def _async_chunks(cfg: dict, dtypes, caps: dict, arch: str) -> dict:
    """The fwd async loaders' chunk widths, for the identity.

    They are chosen from the build-time cpg -- the probe problem's -- so they
    are a capability of the binary and have to be recorded. Taken from the
    builder's own loader construction so the two cannot disagree. An invalid
    spec records 0; the job is dropped by the validity filter anyway.

    ``arch`` matters because the width is also capped by what the target's
    DRAM->LDS DMA can move per lane, so the same ``cfg`` records different
    chunk widths on gfx942 and gfx950.
    """
    if not cfg.get("async_dma"):
        return {}
    from kernels.common.conv_implicit_gemm import (
        ImplicitGemmConvSpec,
        async_tile_loaders,
    )

    da, db, dd = dtypes
    try:
        spec = ImplicitGemmConvSpec(
            problem=_probe_problem("fwd", caps),
            data=conv_data_spec(da, db, dd),
            **cfg,
        )
        a_loader, b_loader = async_tile_loaders(spec, arch)
    except ValueError:
        return {}
    return dict(
        async_chunk_a=a_loader.elems_per_chunk,
        async_chunk_b=b_loader.elems_per_chunk,
    )


def _wgrad_streamk_variants(
    epilogue: str,
    streamk_modes: Sequence[str],
    streamk_reductions: Sequence[str],
) -> List[Tuple[str, str]]:
    """``(mode, reduction)`` stream-K variants built per wgrad geometry.

    Stream-K runs its epilogue once per tile inside the stream-K tile loop and
    only the default epilogue supports that, so cshuffle geometries get none.
    """
    if epilogue != "default":
        return []
    return list(itertools.product(streamk_modes, streamk_reductions))


def _wgrad_streamk_builds(
    epilogue: str,
    tile_n: int,
    dtype: str,
    streamk_modes: Sequence[str],
    streamk_reductions: Sequence[str],
) -> List[Tuple[str, str, int, int]]:
    """``(mode, reduction, vector_size_a, vector_size_b)`` built per geometry.

    Of the requested variants: every one but the
    ``CACHE_WGRAD_STREAMK_WIDE_EXCLUDED_REDUCTIONS`` at the widest width W of
    the dtype on both operands, and at W on dY with a scalar X for the
    narrow-channel layers (C = 3 stems) that cannot load X wide; plus the
    ``CACHE_WGRAD_STREAMK_SCALAR_*`` slice, fully scalar, on tiles at least
    ``CACHE_WGRAD_STREAMK_SCALAR_MIN_TILE_N`` wide. Every other combination
    falls to the split-K kernels.
    """
    variants = _wgrad_streamk_variants(epilogue, streamk_modes, streamk_reductions)
    w = (
        CACHE_WGRAD_STREAMK_LOAD_BYTES
        // {"fp16": 2, "bf16": 2, "fp32": 4}[storage_dtype(dtype)]
    )
    builds = [
        (mode, reduction, vec_a, vec_b)
        for mode, reduction in variants
        if reduction not in CACHE_WGRAD_STREAMK_WIDE_EXCLUDED_REDUCTIONS
        for vec_a, vec_b in ((w, w), (w, 1))
    ]
    if tile_n >= CACHE_WGRAD_STREAMK_SCALAR_MIN_TILE_N:
        builds += [
            (mode, reduction, 1, 1)
            for mode, reduction in variants
            if mode in CACHE_WGRAD_STREAMK_SCALAR_MODES
            and reduction in CACHE_WGRAD_STREAMK_SCALAR_REDUCTIONS
        ]
    return builds


def _wgrad_jobs(
    arch,
    dtype,
    wave_size,
    mma_family,
    target,
    split_ks,
    *,
    geometries: Optional[Sequence[tuple]] = None,
    llvm_flavor: Optional[str] = None,
    streamk_modes: Sequence[str] = (),
    streamk_reductions: Sequence[str] = CACHE_WGRAD_STREAMK_REDUCTIONS,
    gps: bool = False,
) -> Iterator[BuildJob]:
    """The wgrad jobs of the (2-D) grid. ``gps`` adds the TF32 global
    pre-split twins (:func:`_wgrad_gps_twins`); :func:`_spatial_jobs` asks for
    them on the 3-D grid only."""
    from kernels.common.conv_implicit_gemm_wgrad import (
        _DEFAULT_WS_REPLICAS,
        WgradConvSpec,
    )

    da, db, dd = dtype_triple(dtype)
    flavor = _job_flavor(llvm_flavor)
    for (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        wt,
        pipeline,
        epilogue,
        atom,
    ) in (
        _geometries(target, mma_family, da, db, "wgrad")
        if geometries is None
        else geometries
    ):
        if not _aot_pipeline("wgrad", pipeline):
            continue
        in_cover = _wgrad_wmma_cover(
            mma_family, (tile_m, tile_n, tile_k, warp_m, warp_n)
        )
        if epilogue != "default" and not in_cover:
            continue
        # The K-outer LDS tile, picked per geometry by the predicate the JIT
        # sweep and dispatch use. It is a pure function of arch/dtype/atom, so
        # a shape-generic binary can carry it; leaving it at the spec default
        # (M-outer) caches only the slower layout on gfx950.
        lds_k_outer = WgradConvSpec.default_lds_k_outer(
            arch=arch,
            dtype_a=storage_dtype(da),
            dtype_b=storage_dtype(db),
            warp_tile_m=wt,
            warp_tile_n=wt,
            wave_size=wave_size,
            warp_tile_k=atom.k,
            tf32=dtype == "tf32",
        )
        # The row stride is the LDS bank-conflict lever on the M-outer tile.
        # Left unset the spec falls back to a flat pad of 8, which is not
        # conflict-free; derive it instead. This has to be told which layout
        # the geometry above settled on: a K-outer tile takes its stride from
        # the builder and rejects an explicit pad, so the derivation returns
        # None there -- as it does wherever else it does not apply (see
        # default_lds_k_pad). The key is then omitted so the spec and the
        # identity both keep their defaults.
        _k_pad = WgradConvSpec.default_lds_k_pad(
            arch=arch,
            tile_k=tile_k,
            dtype_a=storage_dtype(da),
            dtype_b=storage_dtype(db),
            lds_k_outer=lds_k_outer,
            wave_size=wave_size,
        )
        _pad_cfg = {} if _k_pad is None else {"lds_k_pad": _k_pad}
        # wgrad's B (X) and D (dW) are both contiguous along cpg, so they
        # share one width; A (dY) runs along kpg. The default epilogue (and so
        # every two-stage kernel) stores scalar, so there D is 1 and B takes
        # its own width -- tied to D it could only ever load scalar.
        for vec_a, vec_bc, split_k in itertools.product(_VECS, _VECS, split_ks):
            for two_stage, caps in itertools.product(
                _wgrad_two_stages(split_k), _layout_caps()
            ):
                if two_stage and not in_cover:
                    continue
                vec_c = _wgrad_vec_c(arch, dd, epilogue, vec_bc, split_k, two_stage)
                grouped = caps["grouped"]
                cfg = dict(
                    tile_m=tile_m,
                    tile_n=tile_n,
                    tile_k=tile_k,
                    warp_m=warp_m,
                    warp_n=warp_n,
                    warp_tile_m=wt,
                    warp_tile_n=wt,
                    warp_tile_k=atom.k,
                    pipeline=pipeline,
                    epilogue=epilogue,
                    wave_size=wave_size,
                    vector_size_a=vec_a,
                    vector_size_b=vec_bc,
                    vector_size_c=vec_c,
                    split_k=split_k,
                    two_stage=two_stage,
                    lds_k_outer=lds_k_outer,
                    **_pad_cfg,
                )
                if two_stage:
                    # Pinned in the spec and the identity alike, so the host
                    # sizes the scratch and Stage 2 from what was compiled.
                    cfg["ws_replicas"] = _DEFAULT_WS_REPLICAS
                k_loops = (
                    _wgrad_k_loops(wave_size, pipeline, two_stage, target)
                    if in_cover
                    else [{}]
                )
                for k_loop in k_loops:
                    kcfg = dict(cfg, **k_loop)
                    if k_loop.get("async_dma"):
                        # The async copy picks its own chunk width (recorded
                        # below), so A / B widths are left unset: built once
                        # per geometry, on the widest-vector iteration.
                        if (vec_a, vec_bc) != (_VECS[-1], _VECS[-1]):
                            continue
                        kcfg.update(vector_size_a=None, vector_size_b=None)
                    kcfg["prefetch_addr"] = _wgrad_prefetch_addr(arch, kcfg)
                    chunks = _wgrad_async_chunks(kcfg, (da, db, dd), caps, arch)
                    if chunks is None:
                        continue
                    kcfgs = [kcfg]
                    if _wgrad_prefetch_global_regs(arch, kcfg, dtype):
                        # The register-prefetch form of the plain K loop
                        # (WgradConvSpec.prefetch_global_regs), next to it. It
                        # replaces the carried-offset loop, so prefetch_addr
                        # is off.
                        kcfgs.append(
                            dict(kcfg, prefetch_addr=False, prefetch_global_regs=True)
                        )
                    if _wgrad_tf32_overlap(arch, kcfg, dtype):
                        # The overlapped register-prefetch loop
                        # (prefetch_global_regs + unroll_k), next to it: the
                        # next tile's BF16x3 split shares the issue with this
                        # tile's MFMAs. It replaces the carried-offset loop.
                        kcfgs.append(
                            dict(
                                kcfg,
                                prefetch_addr=False,
                                prefetch_global_regs=True,
                                unroll_k=True,
                            )
                        )
                    # The in-kernel dW clear twin of the plain loop: one launch
                    # instead of a memset plus the kernel.
                    if not k_loop and _wgrad_zero_flag_twin(arch, kcfg, dtype):
                        kcfgs.append(dict(kcfg, zero_flag=True))
                    # TF32 global pre-split twins: dY / X read as pre-split
                    # images written by the pre-pass.
                    if gps:
                        kcfgs += _wgrad_gps_twins(arch, kcfgs, dtype)
                    for kc in kcfgs:
                        yield BuildJob(
                            identity=KernelIdentity(
                                arch=arch,
                                direction="wgrad",
                                algorithm="implicit_gemm",
                                llvm_flavor=flavor,
                                dtype_a=da,
                                dtype_b=db,
                                dtype_d=dd,
                                grouped=grouped,
                                **kc,
                                **chunks,
                            ),
                            direction="wgrad",
                            spec_kwargs=kc,
                            caps=caps,
                        )
                        if (
                            grouped
                            and not kc.get("tf32_global_presplit_a")
                            and not kc.get("tf32_global_presplit_b")
                            and _wgrad_pointwise_copy(arch, kc, dtype)
                        ):
                            # The ungrouped pointwise twin: flat dY / X
                            # addressing in place of the implicit-GEMM
                            # decode, served to 1x1 / stride 1 / pad 0
                            # problems with one group only.
                            yield BuildJob(
                                identity=KernelIdentity(
                                    arch=arch,
                                    direction="wgrad",
                                    algorithm="implicit_gemm",
                                    llvm_flavor=flavor,
                                    dtype_a=da,
                                    dtype_b=db,
                                    dtype_d=dd,
                                    grouped=False,
                                    is_pointwise=True,
                                    **kc,
                                    **chunks,
                                ),
                                direction="wgrad",
                                spec_kwargs=kc,
                                caps={"pointwise": True},
                            )
        # Stream-K kernels (opt-in). Default epilogue only, so the store is
        # scalar and B takes its own width; split_k stays 1 (stream-K owns the
        # K partition). The workspace reduction reuses the two-stage scratch,
        # so its replica count is pinned exactly as for two-stage.
        for (mode, reduction, vec_a, vec_b), caps in itertools.product(
            _wgrad_streamk_builds(
                epilogue, tile_n, dtype, streamk_modes, streamk_reductions
            ),
            _layout_caps(),
        ):
            cfg = dict(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=atom.k,
                pipeline=pipeline,
                epilogue=epilogue,
                wave_size=wave_size,
                vector_size_a=vec_a,
                vector_size_b=vec_b,
                vector_size_c=1,
                streamk=mode,
                streamk_reduction=reduction,
                lds_k_outer=lds_k_outer,
                **_pad_cfg,
            )
            if reduction == "workspace":
                cfg["ws_replicas"] = _DEFAULT_WS_REPLICAS
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="wgrad",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=caps["grouped"],
                    **cfg,
                ),
                direction="wgrad",
                spec_kwargs=cfg,
                caps=caps,
            )
        # Group-merged depthwise kernels. Merged split-K must take the
        # two-stage path (the packed atomic cannot drop off-diagonal pairs).
        # The vector widths are left to the builder: it derives them from the
        # Gm-wide merged channel run -- exactly Gm for every problem the binary
        # serves (cpg = kpg = 1) -- while an explicit width is validated
        # against the per-group run of 1 and could only be 1.
        for gm, split_k in itertools.product(
            _WGRAD_GROUP_MERGES, [sk for sk in split_ks if sk > 1]
        ):
            cfg = dict(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=atom.k,
                pipeline=pipeline,
                epilogue=epilogue,
                wave_size=wave_size,
                split_k=split_k,
                two_stage=split_k > 1,
                group_merge=gm,
                lds_k_outer=lds_k_outer,
                **_pad_cfg,
            )
            if split_k > 1:
                cfg["ws_replicas"] = _DEFAULT_WS_REPLICAS
            cfg["prefetch_addr"] = _wgrad_prefetch_addr(arch, cfg)
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="wgrad",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=True,
                    # 0 = derived by the builder (from the Gm merged run).
                    vector_size_a=0,
                    vector_size_b=0,
                    vector_size_c=0,
                    **cfg,
                ),
                direction="wgrad",
                spec_kwargs=cfg,
                caps=dict(grouped=True, group_merge=gm),
            )


def _wgrad_prefetch_global_regs_geometry(arch: str, geometry: tuple) -> bool:
    """Whether a wgrad geometry is in the gfx950 register-prefetch cover.

    ``geometry`` is ``(tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile)``;
    see :data:`CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES`.
    """
    return (
        arch in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS
        and tuple(geometry) in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES
    )


def _wgrad_prefetch_global_regs_stage(
    epilogue: str, split_k: int, two_stage: bool
) -> bool:
    """Whether a (epilogue, split-K stage) gets the register-prefetch variant:
    the cshuffle epilogue (split_k = 1 and atomic split-K) and two-stage
    split-K. Shared by :func:`_wgrad_prefetch_global_regs` and :func:`count_jobs`."""
    if epilogue == "cshuffle":
        return not two_stage
    return split_k > 1 and two_stage


def _wgrad_prefetch_global_regs_fp32_stage(
    epilogue: str, split_k: int, two_stage: bool
) -> bool:
    """:func:`_wgrad_prefetch_global_regs_stage` for the fp32 K-outer cover,
    which also builds the default epilogue's atomic split-K kernels with the
    register-prefetch loop: the short-slice split-K kernels small-batch layers
    pick spend most of their K loop waiting on the next tile's loads, which
    the carried-offset loop issues behind the barrier. Shared by
    :func:`_wgrad_prefetch_global_regs` and :func:`count_jobs`."""
    if epilogue == "default" and split_k > 1 and not two_stage:
        return True
    return _wgrad_prefetch_global_regs_stage(epilogue, split_k, two_stage)


def _wgrad_prefetch_global_regs(arch: str, cfg: dict, dtype: str = "") -> bool:
    """Whether a wgrad job also gets the register-prefetch K loop.

    Built next to the plain synchronous loop of the widest-vector (8 / 8)
    configurations of the :data:`CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES` cover,
    and of every widest-vector (4 / 4) fp32 K-outer configuration (see
    :func:`_wgrad_prefetch_global_regs_fp32`); see
    WgradConvSpec.prefetch_global_regs.
    """
    if cfg.get("async_dma") or cfg.get("unroll_k"):
        return False
    if _wgrad_prefetch_global_regs_fp32(arch, cfg, dtype):
        return _wgrad_prefetch_global_regs_fp32_stage(
            cfg["epilogue"], cfg.get("split_k", 1), cfg.get("two_stage", False)
        )
    if (cfg.get("vector_size_a"), cfg.get("vector_size_b")) != (8, 8):
        return False
    geometry = (
        cfg["tile_m"],
        cfg["tile_n"],
        cfg["tile_k"],
        cfg["warp_m"],
        cfg["warp_n"],
        cfg["warp_tile_m"],
    )
    return _wgrad_prefetch_global_regs_geometry(
        arch, geometry
    ) and _wgrad_prefetch_global_regs_stage(
        cfg["epilogue"], cfg.get("split_k", 1), cfg.get("two_stage", False)
    )


def _wgrad_pointwise_geometry(target, dtype: str, geometry: tuple) -> bool:
    """Whether a wgrad geometry gets pointwise copies (for :func:`count_jobs`):
    a default-epilogue, fp32-storage K-outer geometry on
    :data:`CACHE_WGRAD_POINTWISE_ARCHS` (see :func:`_wgrad_pointwise_copy`)."""
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    return (
        target.gfx in CACHE_WGRAD_POINTWISE_ARCHS
        and storage_dtype(dtype) == "fp32"
        and geometry[7] == "default"
        and _wgrad_wmma_cover("wmma" if target.wave_size == 32 else "mma", geometry)
        and WgradConvSpec.default_lds_k_outer(
            arch=target.gfx,
            dtype_a="fp32",
            dtype_b="fp32",
            warp_tile_m=geometry[5],
            warp_tile_n=geometry[5],
            wave_size=target.wave_size,
            warp_tile_k=geometry[8].k,
            tf32=dtype == "tf32",
        )
    )


def _wgrad_kouter_fp32_geometry(target, dtype: str, geometry: tuple) -> bool:
    """Whether an fp32 wgrad geometry builds the K-outer tile, and so gets the
    fp32 register-prefetch kernels (for :func:`count_jobs`)."""
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    return (
        target.gfx in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS
        and dtype == "fp32"
        and WgradConvSpec.default_lds_k_outer(
            arch=target.gfx,
            dtype_a="fp32",
            dtype_b="fp32",
            warp_tile_m=geometry[5],
            warp_tile_n=geometry[5],
            wave_size=target.wave_size,
            warp_tile_k=geometry[8].k,
        )
    )


def _wgrad_kouter_tf32_geometry(target, dtype: str, geometry: tuple) -> bool:
    """Whether a TF32 wgrad geometry builds the K-outer (pre-split) tile, and
    so gets the overlapped register-prefetch kernels (for :func:`count_jobs`)."""
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    return (
        target.gfx in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS
        and dtype == "tf32"
        and target.wave_size == 64
        and WgradConvSpec.default_lds_k_outer(
            arch=target.gfx,
            dtype_a="fp32",
            dtype_b="fp32",
            warp_tile_m=geometry[5],
            warp_tile_n=geometry[5],
            wave_size=target.wave_size,
            warp_tile_k=geometry[8].k,
            tf32=True,
        )
    )


def _wgrad_tf32_overlap(arch: str, cfg: dict, dtype: str) -> bool:
    """Whether a TF32 wgrad job also gets the overlapped register-prefetch
    K loop (``prefetch_global_regs`` + ``unroll_k``).

    TF32 on the K-outer tile at the widest fp32 vectors (4 / 4), every
    geometry and split-K stage, on the gfx950 register-prefetch archs: the
    pre-split tiles split each element on the LDS store, and this loop places
    the next tile's split between the current tile's MFMAs instead of between
    two barriers. Its two LDS buffers keep it off the tiles that do not fit
    twice (the spec validity check rejects them).
    """
    return (
        arch in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS
        and dtype == "tf32"
        and bool(cfg.get("lds_k_outer"))
        and cfg.get("wave_size", 64) == 64
        and (cfg.get("vector_size_a"), cfg.get("vector_size_b")) == (4, 4)
        and not cfg.get("async_dma")
        and not cfg.get("unroll_k")
    )


# Arches whose TF32 wgrad kernels get TF32 global pre-split twins
# (``tf32_global_presplit_*``): the emulated BF16x3 atoms with pre-split
# K-outer tiles.
_WGRAD_GPS_ARCHS = frozenset({"gfx950"})
# The pre-split operand sets built (A = dY, B = X). Both wgrad operands are
# activations, so each pre-pass costs about one copy of its tensor (8 bytes of
# DRAM traffic per element), against one split per element per re-load in the
# kernel: X is re-split once per filter tap and M tile, dY once per N tile.
# That pays on the 3-D grid only (27 taps; the X image the most), where the
# kernels ranked X alone and both operands first; dY alone never led by more
# than noise. On 2-D layers (9 taps) the pre-pass costs about what it saves.
_WGRAD_GPS_TWINS = (
    {"tf32_global_presplit_b": True},
    {"tf32_global_presplit_a": True, "tf32_global_presplit_b": True},
)


def _wgrad_gps(arch: str, cfg: dict, dtype: str) -> bool:
    """Whether a wgrad job gets TF32 global pre-split twins: TF32 on the
    pre-split K-outer tile (``_wgrad_tf32_presplit``: register-staged, not the
    single-buffer register-prefetch loop) at the widest fp32 vectors (4 / 4),
    on the gfx950 arches."""
    return (
        arch in _WGRAD_GPS_ARCHS
        and dtype == "tf32"
        and bool(cfg.get("lds_k_outer"))
        and cfg.get("wave_size", 64) == 64
        and (cfg.get("vector_size_a"), cfg.get("vector_size_b")) == (4, 4)
        and not cfg.get("async_dma")
        and (not cfg.get("prefetch_global_regs") or bool(cfg.get("unroll_k")))
        and cfg.get("streamk", "off") == "off"
    )


def _wgrad_gps_twins(arch: str, kcfgs: List[dict], dtype: str) -> List[dict]:
    """The TF32 global pre-split twins of the wgrad configurations ``kcfgs``."""
    return [
        dict(kc, **t)
        for kc in kcfgs
        if _wgrad_gps(arch, kc, dtype)
        for t in _WGRAD_GPS_TWINS
    ]


def _wgrad_prefetch_global_regs_fp32(arch: str, cfg: dict, dtype: str) -> bool:
    """Whether an fp32 wgrad configuration is in the register-prefetch cover.

    fp32 (not TF32) on the K-outer tile at the widest fp32 vectors (4 / 4),
    on every geometry: the fp32 MFMA atoms are four times slower than the
    16-bit ones, so the next tile's loads always have a long MFMA phase to
    hide under, whatever the tile.
    """
    return (
        arch in CACHE_WGRAD_PREFETCH_GLOBAL_REGS_ARCHS
        and dtype == "fp32"
        and bool(cfg.get("lds_k_outer"))
        and (cfg.get("vector_size_a"), cfg.get("vector_size_b")) == (4, 4)
    )


# Workgroup tile heights whose atomic split-K wgrad kernels get the in-kernel
# dW clear twin (WgradConvSpec.zero_flag). The layers whose split-K launch is
# short enough for the clear's separate memset to matter have few output
# channels (detection heads: K of 2 to a few dozen), which run these tiles.
CACHE_WGRAD_ZERO_FLAG_TILE_M: Tuple[int, ...] = (16, 32, 64)


def _wgrad_zero_flag_geometry(target, dtype: str, geometry: tuple) -> bool:
    """Whether a wgrad geometry gets in-kernel dW clear twins (shared by
    :func:`_wgrad_zero_flag_twin` and :func:`count_jobs`)."""
    from kernels.common.conv_implicit_gemm_wgrad import _WGRAD_ZERO_FLAG_ARCHES

    return (
        target.gfx in _WGRAD_ZERO_FLAG_ARCHES
        and target.wave_size == 64
        and storage_dtype(dtype) == "fp32"
        and geometry[0] in CACHE_WGRAD_ZERO_FLAG_TILE_M
    )


def _wgrad_zero_flag_twin(arch: str, cfg: dict, dtype: str) -> bool:
    """Whether a wgrad job gets an in-kernel dW clear twin: the atomic
    split-K kernels (not two-stage) of the zero-flag geometries."""
    from rocke.core.arch import ArchTarget

    return (
        cfg.get("split_k", 1) > 1
        and not cfg.get("two_stage")
        and not cfg.get("async_dma")
        and _wgrad_zero_flag_geometry(
            ArchTarget.from_gfx(arch), dtype, (cfg["tile_m"],)
        )
    )


def _wgrad_pointwise_stage(epilogue: str, split_k: int) -> bool:
    """Whether a (epilogue, split-K) gets the pointwise copy: the default
    epilogue's split-K kernels, atomic and two-stage. Shared by
    :func:`_wgrad_pointwise_copy` and :func:`count_jobs`."""
    return epilogue == "default" and split_k > 1


def _wgrad_pointwise_copy(arch: str, cfg: dict, dtype: str) -> bool:
    """Whether a wgrad job also gets an ungrouped pointwise copy.

    fp32-storage math (fp32, TF32) on the K-outer tile at the widest fp32
    vectors (4 / 4), default-epilogue split-K (atomic and two-stage), on
    :data:`CACHE_WGRAD_POINTWISE_ARCHS`. The fp32 K loop has room for little
    besides its MFMAs, and the general X / dY decode (a magic division per
    loaded row) costs a share of it that the flat pointwise addressing does
    not; the split-K kernels are the ones 1x1 layers pick.
    """
    return (
        arch in CACHE_WGRAD_POINTWISE_ARCHS
        and storage_dtype(dtype) == "fp32"
        and bool(cfg.get("lds_k_outer"))
        and (cfg.get("vector_size_a"), cfg.get("vector_size_b")) == (4, 4)
        and not cfg.get("async_dma")
        and (not cfg.get("unroll_k") or _wgrad_tf32_overlap_kernel(cfg, dtype))
        and _wgrad_pointwise_stage(cfg["epilogue"], cfg.get("split_k", 1))
    )


def _wgrad_tf32_overlap_kernel(cfg: dict, dtype: str) -> bool:
    """Whether ``cfg`` is a TF32 overlapped register-prefetch kernel
    (``prefetch_global_regs`` + ``unroll_k``, see :func:`_wgrad_tf32_overlap`).

    Its default-epilogue split-K kernels get a pointwise copy too: on the
    small-batch 1x1 layers the overlapped loop and the flat pointwise
    addressing each take a share of the short K slice, and together they rank
    ahead of either alone.
    """
    return dtype == "tf32" and bool(cfg.get("prefetch_global_regs"))


def _wgrad_prefetch_addr(arch: str, cfg: dict) -> bool:
    """``prefetch_addr`` for a wgrad job, from the policy the JIT sweep uses.

    A pure function of the binary's own configuration, so a shape-generic
    kernel can carry it; the identity records it through ``cfg``.
    """
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    return WgradConvSpec.default_prefetch_addr(
        arch=arch,
        tile_m=cfg["tile_m"],
        tile_n=cfg["tile_n"],
        tile_k=cfg["tile_k"],
        lds_k_outer=cfg.get("lds_k_outer", False),
        wave_size=cfg["wave_size"],
        async_dma=cfg.get("async_dma", False),
        unroll_k=cfg.get("unroll_k", False),
    )


def _dgrad_zero_flag_twin(arch: str, wave_size: int, dtype_d: str) -> bool:
    """Whether the atomic split-K dgrad kernels get an in-kernel dX clear
    twin (DgradConvSpec.zero_flag): fp32 dX (fp32 / TF32) on its targets."""
    from kernels.common.conv_implicit_gemm_dgrad import _DGRAD_ZERO_FLAG_ARCHES

    return (
        arch in _DGRAD_ZERO_FLAG_ARCHES
        and wave_size == 64
        and storage_dtype(dtype_d) == "fp32"
    )


def _dgrad_m_outer_twin(dtype_b: str, lds_k_outer: bool) -> bool:
    """Whether an fp32 / TF32 dgrad kernel whose B tile defaults to K-outer
    also gets its M-outer (uniform-decode) twin."""
    return lds_k_outer and dtype_b in ("fp32", "tf32")


# Arches whose TF32 dgrad kernels get TF32 global pre-split twins
# (DgradConvSpec.tf32_global_presplit_*): the emulated BF16x3 atoms with the
# pre-split tiles.
_DGRAD_GPS_ARCHS = frozenset({"gfx950"})
# The load width (A and B) of the kernels that get the twins: the widest
# fp32 one, which every pre-split winner uses; the narrow-load kernels serve
# odd channel runs, where the twins would only add binaries.
_DGRAD_GPS_VEC = 4
# The pre-split operand sets built: the filter (B = W) alone. Its pre-pass is
# small; dY's costs about what skipping its split saves (dY is re-split once
# per filter tap row and N tile, too few times to pay for an 8 B / element
# pre-pass on these tiles), so the both-operand twin is not built.
_DGRAD_GPS_TWINS = ({"tf32_global_presplit_b": True},)


def _dgrad_gps(
    arch: str,
    dtype_b: str,
    wave_size: int,
    pipeline: str,
    tile_k: int,
    lds_k_outer: bool,
    k_pad: Optional[int],
) -> bool:
    """Whether a dgrad kernel gets TF32 global pre-split twins: it stages the
    pre-split tiles (_dgrad_tf32_presplit: TF32, K-outer B tile, wave64, not
    the wavelet loop, an A row stride that is a multiple of 8)."""
    from kernels.common.conv_implicit_gemm_dgrad import _default_lds_k_pad

    if arch not in _DGRAD_GPS_ARCHS or dtype_b != "tf32" or not lds_k_outer:
        return False
    if wave_size != 64 or pipeline == "wavelet":
        return False
    pad = _default_lds_k_pad(tile_k) if k_pad is None else k_pad
    return (tile_k + pad) % 8 == 0


def _dgrad_jobs(
    arch,
    dtype,
    wave_size,
    mma_family,
    target,
    max_sub_gemms,
    *,
    geometries: Optional[Sequence[tuple]] = None,
    llvm_flavor: Optional[str] = None,
) -> Iterator[BuildJob]:
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    da, db, dd = dtype_triple(dtype)
    flavor = _job_flavor(llvm_flavor)
    for (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        wt,
        pipeline,
        epilogue,
        atom,
    ) in (
        _geometries(target, mma_family, da, db, "dgrad")
        if geometries is None
        else geometries
    ):
        if not _aot_pipeline("dgrad", pipeline):
            continue
        # The tilde binary takes stride and dilation at run time (the tilde
        # records); its identity records them as 0. The stride-1 binary
        # records the stride and dilation it serves.
        # dgrad's B (W, KYXC) and D (dX) are both contiguous along cpg, so
        # they share one width; A (dY) runs along kpg. The default epilogue
        # stores scalar, so there D is 1 and B takes its own width.
        for vec_a, vec_bc, caps in itertools.product(_VECS, _VECS, _dgrad_caps()):
            vec_c = 1 if epilogue == "default" else vec_bc
            # The JIT sweep's B-tile layout. Its predicate keys on the parity
            # of cpg, which is runtime here; the B load width stands in for
            # it: a width > 1 only serves problems whose cpg it divides (an
            # even channel run), and width 1 is the odd-cpg kernel, where
            # K-outer has no scatter to remove.
            lds_k_outer = DgradConvSpec.default_lds_k_outer(
                arch=arch,
                dtype_b=storage_dtype(db),
                warp_tile_n=wt,
                cpg=vec_bc,
                wave_size=wave_size,
                pipeline=pipeline,
                tf32=db == "tf32",
                tile_n=tile_n,
            )
            # The M-outer row pad of the K-packed fp32 phase; None (the key
            # omitted) leaves spec and identity at their defaults.
            k_pad = DgradConvSpec.default_lds_k_pad(
                arch=arch,
                tile_k=tile_k,
                dtype_a=da,
                dtype_b=db,
                lds_k_outer=lds_k_outer,
                wave_size=wave_size,
                pipeline=pipeline,
            )
            grouped = caps["grouped"]
            cfg = dict(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=atom.k,
                pipeline=pipeline,
                epilogue=epilogue,
                wave_size=wave_size,
                vector_size_a=vec_a,
                vector_size_b=vec_bc,
                vector_size_c=vec_c,
                lds_k_outer=lds_k_outer,
                **({} if k_pad is None else {"lds_k_pad": k_pad}),
                max_sub_gemms=max_sub_gemms,
                # A pure function of the binary's own configuration (the
                # kernel picks between its two K loops from the kernargs), so
                # a shape-generic binary can carry it. The policy the JIT
                # sweep uses; the identity records it through cfg.
                uniform_k_decode=DgradConvSpec.default_uniform_k_decode(
                    arch=arch, wave_size=wave_size, pipeline=pipeline
                ),
            )
            # The stride-1 binary is the tap-outer K loop, which replaces the
            # uniform_k_decode loop and serves only problems whose kpg is a
            # multiple of tile_k (supports_problem).
            base_cfg = cfg
            # TF32 global pre-split twins of the kernels that stage pre-split
            # tiles: the operands are read as images the pre-pass writes.
            gps = vec_a == vec_bc == _DGRAD_GPS_VEC and _dgrad_gps(
                arch, db, wave_size, pipeline, tile_k, lds_k_outer, k_pad
            )
            gps_sets = ({},) + (_DGRAD_GPS_TWINS if gps else ())
            for tapk in _dgrad_tap_outer_variants(caps, wave_size, pipeline):
                if tapk:
                    cfg = {**cfg, "uniform_k_decode": False, "tap_outer_k": True}
                for gps_set in gps_sets:
                    gcfg = {**cfg, **gps_set}
                    yield BuildJob(
                        identity=KernelIdentity(
                            arch=arch,
                            direction="dgrad",
                            algorithm="implicit_gemm",
                            llvm_flavor=flavor,
                            dtype_a=da,
                            dtype_b=db,
                            dtype_d=dd,
                            grouped=grouped,
                            stride_h=caps.get("stride", 0),
                            stride_w=caps.get("stride", 0),
                            dilation_h=caps.get("dilation", 0),
                            dilation_w=caps.get("dilation", 0),
                            **gcfg,
                        ),
                        direction="dgrad",
                        spec_kwargs=gcfg,
                        caps=caps,
                    )
            if _dgrad_m_outer_twin(db, lds_k_outer):
                # The M-outer B tile next to the fp32 / TF32 K-outer default: the
                # wide-vector uniform-decode kernel still wins some small
                # problems, so fast-rank gets to choose.
                m_pad = DgradConvSpec.default_lds_k_pad(
                    arch=arch,
                    tile_k=tile_k,
                    dtype_a=da,
                    dtype_b=db,
                    lds_k_outer=False,
                    wave_size=wave_size,
                    pipeline=pipeline,
                )
                mcfg = {k: v for k, v in base_cfg.items() if k != "lds_k_pad"}
                mcfg["lds_k_outer"] = False
                if m_pad is not None:
                    mcfg["lds_k_pad"] = m_pad
                yield BuildJob(
                    identity=KernelIdentity(
                        arch=arch,
                        direction="dgrad",
                        algorithm="implicit_gemm",
                        llvm_flavor=flavor,
                        dtype_a=da,
                        dtype_b=db,
                        dtype_d=dd,
                        grouped=grouped,
                        stride_h=caps.get("stride", 0),
                        stride_w=caps.get("stride", 0),
                        dilation_h=caps.get("dilation", 0),
                        dilation_w=caps.get("dilation", 0),
                        **mcfg,
                    ),
                    direction="dgrad",
                    spec_kwargs=mcfg,
                    caps=caps,
                )
            for sk in _dgrad_split_ks(
                arch,
                wave_size,
                vec_a,
                vec_bc,
                pipeline,
                epilogue,
                caps,
                (tile_m, tile_n, tile_k, warp_m, warp_n, wt),
                fp32_storage=storage_dtype(db) == "fp32",
            ):
                # Split-K (atomic dX) for small-M, deep-K problems: one K
                # slice per CTA, the degree baked. A cshuffle split kernel
                # puts a wave's atomics on consecutive dX elements: packed
                # pairs (width 2) for a 16-bit dX, one element per lane
                # (width 1) for fp32. The fp32-storage kernels keep the
                # uniform-decode K loop; the 16-bit ones run the plain loop.
                f32_dx = storage_dtype(dd) == "fp32"
                skcfg = {
                    **base_cfg,
                    "uniform_k_decode": base_cfg["uniform_k_decode"] and f32_dx,
                    "split_k": sk,
                    "vector_size_c": (
                        (1 if f32_dx else 2) if epilogue == "cshuffle" else vec_c
                    ),
                }
                # The in-kernel dX clear twin (fp32 dX): one launch instead
                # of a memset plus the kernel.
                zf_sets = (
                    ({}, {"zero_flag": True})
                    if (_dgrad_zero_flag_twin(arch, wave_size, dd))
                    else ({},)
                )
                for gps_set, zf_set in itertools.product(gps_sets, zf_sets):
                    gcfg = {**skcfg, **gps_set, **zf_set}
                    yield BuildJob(
                        identity=KernelIdentity(
                            arch=arch,
                            direction="dgrad",
                            algorithm="implicit_gemm",
                            llvm_flavor=flavor,
                            dtype_a=da,
                            dtype_b=db,
                            dtype_d=dd,
                            grouped=grouped,
                            stride_h=0,
                            stride_w=0,
                            dilation_h=0,
                            dilation_w=0,
                            **gcfg,
                        ),
                        direction="dgrad",
                        spec_kwargs=gcfg,
                        caps=caps,
                    )

            # The split-slice launch-order twins (stride-1 binary).
            for sk in _dgrad_split_order_ks(
                arch,
                wave_size,
                vec_a,
                vec_bc,
                pipeline,
                epilogue,
                caps,
                (tile_m, tile_n, tile_k, warp_m, warp_n, wt),
                fp32_storage=storage_dtype(db) == "fp32",
            ):
                f32_dx = storage_dtype(dd) == "fp32"
                skocfg = {
                    **base_cfg,
                    "uniform_k_decode": base_cfg["uniform_k_decode"] and f32_dx,
                    "split_k": sk,
                    "split_order": True,
                    "vector_size_c": 1 if f32_dx else 2,
                }
                # No in-kernel dX clear twin: with the slices of a tile
                # adjacent, slice 0's clear and release serialise the tile's
                # other slices, and the one-launch kernel loses to the
                # memset plus the kernel.
                for gps_set in gps_sets:
                    gcfg = {**skocfg, **gps_set}
                    yield BuildJob(
                        identity=KernelIdentity(
                            arch=arch,
                            direction="dgrad",
                            algorithm="implicit_gemm",
                            llvm_flavor=flavor,
                            dtype_a=da,
                            dtype_b=db,
                            dtype_d=dd,
                            grouped=grouped,
                            stride_h=caps["stride"],
                            stride_w=caps["stride"],
                            dilation_h=caps["dilation"],
                            dilation_w=caps["dilation"],
                            **gcfg,
                        ),
                        direction="dgrad",
                        spec_kwargs=gcfg,
                        caps=caps,
                    )

        # The dY halo mode of the tap-outer loop (stride 1 / dilation 1, the
        # filter and the widest Wo baked), on the halo tiles only.
        geometry = (
            tile_m,
            tile_n,
            tile_k,
            warp_m,
            warp_n,
            wt,
            pipeline,
            epilogue,
            atom,
        )
        for mode, vec_bc, filt, max_wo, prio, kpad, vec_c in _dgrad_halo_jobs_for(
            arch, geometry, wave_size, db
        ):
            caps = {
                "grouped": True,
                "stride": 1,
                "dilation": 1,
                "halo_filter": filt,
                "halo_max_wo": max_wo,
            }
            cfg = {
                "tile_m": tile_m,
                "tile_n": tile_n,
                "tile_k": tile_k,
                "warp_m": warp_m,
                "warp_n": warp_n,
                "warp_tile_m": wt,
                "warp_tile_n": wt,
                "warp_tile_k": atom.k,
                "pipeline": pipeline,
                "epilogue": epilogue,
                "wave_size": wave_size,
                "vector_size_a": CACHE_DGRAD_HALO_VEC_A,
                "vector_size_b": vec_bc,
                "vector_size_c": vec_c,
                "lds_k_outer": True,
                "max_sub_gemms": max_sub_gemms,
                "uniform_k_decode": False,
                "tap_outer_k": True,
                "dy_halo": mode,
                "dy_halo_setprio": prio,
                "dy_halo_kouter_pad": kpad,
                "halo_max_wo": max_wo,
            }
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="dgrad",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=True,
                    stride_h=1,
                    stride_w=1,
                    dilation_h=1,
                    dilation_w=1,
                    filter_h=filt,
                    filter_w=filt,
                    **cfg,
                ),
                direction="dgrad",
                spec_kwargs=cfg,
                caps=caps,
            )

        # The patch-embedding GEMM (ungrouped, on the tilde record path) on its
        # geometries only, at every B/D width; A (dY) runs along K.
        if not _is_patch_geometry(
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom)
        ):
            continue
        caps = dict(grouped=False, tilde=True, patch=True)
        for vec_bc in _VECS:
            cfg = dict(
                tile_m=tile_m,
                tile_n=tile_n,
                tile_k=tile_k,
                warp_m=warp_m,
                warp_n=warp_n,
                warp_tile_m=wt,
                warp_tile_n=wt,
                warp_tile_k=atom.k,
                pipeline=pipeline,
                epilogue=epilogue,
                wave_size=wave_size,
                vector_size_a=8,
                vector_size_b=vec_bc,
                vector_size_c=vec_bc,
                lds_k_outer=DgradConvSpec.default_lds_k_outer(
                    arch=arch,
                    dtype_b=db,
                    warp_tile_n=wt,
                    cpg=vec_bc,
                    wave_size=wave_size,
                    pipeline=pipeline,
                ),
                max_sub_gemms=max_sub_gemms,
                uniform_k_decode=DgradConvSpec.default_uniform_k_decode(
                    arch=arch, wave_size=wave_size, pipeline=pipeline
                ),
                patch=True,
            )
            yield BuildJob(
                identity=KernelIdentity(
                    arch=arch,
                    direction="dgrad",
                    algorithm="implicit_gemm",
                    llvm_flavor=flavor,
                    dtype_a=da,
                    dtype_b=db,
                    dtype_d=dd,
                    grouped=False,
                    **cfg,
                ),
                direction="dgrad",
                spec_kwargs=cfg,
                caps=caps,
            )


def job_for_identity(identity: KernelIdentity) -> BuildJob:
    """The job ``--compile-all`` builds ``identity`` from.

    The inverse of the generators above, obtained by running them: the
    identity's geometry is fed to its direction's generator (with the
    identity's own split-K degree, sub-GEMM cap and LLVM flavor) and the job
    whose identity is equal is returned. So a rebuilt job is exactly the one
    the cache build made, never a reconstruction that could drift from it.

    Raises ``LookupError`` for an identity the generators of this checkout do
    not produce (a different grid, or a field they never set).
    """
    from rocke.core.arch import ArchTarget

    if identity.algorithm != "implicit_gemm" or identity.direction not in (
        "fwd",
        "wgrad",
        "dgrad",
    ):
        raise LookupError(
            f"not an implicit-GEMM conv identity: {identity.direction}/"
            f"{identity.algorithm}"
        )
    if (identity.dtype_a, identity.dtype_b, identity.dtype_d) != dtype_triple(
        identity.dtype_a
    ):
        raise LookupError(
            "the AOT grid builds A, B and D in one dtype (tf32: tf32/tf32/fp32)"
        )
    if identity.warp_tile_m != identity.warp_tile_n:
        raise LookupError("the AOT grid builds square warp tiles only")
    target = ArchTarget.from_gfx(identity.arch)
    if target.wave_size != identity.wave_size:
        raise LookupError(
            f"{identity.arch} runs wave{target.wave_size}, the identity records "
            f"wave{identity.wave_size}"
        )
    dtype = identity.dtype_a
    wt = identity.warp_tile_m
    mma_family = "wmma" if target.wave_size == 32 else "mma"
    atom = target.mma.select_largest_k(
        family=mma_family, a_dtype=dtype, b_dtype=dtype, c_dtype="fp32", m=wt, n=wt
    )
    if atom is None or atom.k != identity.warp_tile_k:
        raise LookupError(
            f"no {wt}x{wt}x{identity.warp_tile_k} {dtype} MMA atom on {identity.arch}"
        )
    geometry = (
        identity.tile_m,
        identity.tile_n,
        identity.tile_k,
        identity.warp_m,
        identity.warp_n,
        wt,
        identity.pipeline,
        identity.epilogue,
        atom,
    )
    want = identity.stable_hash()
    streamk = (
        {
            "streamk_modes": (identity.streamk,),
            "streamk_reductions": (identity.streamk_reduction,),
        }
        if identity.direction == "wgrad" and identity.streamk != "off"
        else {}
    )
    for job in _spatial_jobs(
        identity.direction,
        identity.arch,
        dtype,
        target,
        (identity.split_k,),
        identity.max_sub_gemms,
        spatial_dim=3 if identity.is_3d else 2,
        geometries=[geometry],
        llvm_flavor=identity.llvm_flavor,
        **streamk,
    ):
        if job.identity.stable_hash() == want:
            return job
    raise LookupError(
        f"{identity.label()} is not produced by this checkout's "
        f"{identity.direction} generator (another grid, or a field it never sets)"
    )


# Forward LDS budget per arch for the AOT grid, below the arch's capacity.
# gfx1250 has 320 KB of LDS per workgroup; its catalog value was a 160 KB
# placeholder until the WMMA direct dgrad. The forward configurations between
# the two (256x256 wavelet/cshuffle tiles) have not been run with --verify on
# gfx1250 yet, so its forward grid stays at the old budget until they have.
_AOT_FWD_LDS_BUDGET = {"gfx1250": 160 * 1024}

# Configurations that validate but are left out of the AOT grid, per
# (arch, direction): each entry is matched against the job's spec_kwargs.
_AOT_EXCLUDED = {
    # Fails --verify on the C=3 stem dgrad rows: the pre-existing
    # vector_size_a=8 C=3 implicit-GEMM dgrad bug. The 320 KB gfx1250 LDS
    # admits this tile; the bug's other configurations predate it.
    ("gfx1250", "dgrad"): (
        dict(
            tile_m=256,
            tile_n=256,
            tile_k=64,
            warp_m=1,
            warp_n=8,
            pipeline="wavelet",
            epilogue="cshuffle",
            vector_size_a=8,
            vector_size_b=1,
            vector_size_c=1,
        ),
    ),
}


def _aot_excluded(job: BuildJob, arch: str) -> bool:
    return any(
        all(job.spec_kwargs.get(k) == v for k, v in entry.items())
        for entry in _AOT_EXCLUDED.get((arch, job.direction), ())
    )


def _spec_is_valid(job: BuildJob, arch: str, dtype: str) -> bool:
    """Would this configuration build at all?

    The grid is deliberately over-generated, and the per-direction validators
    reject most of it on LDS budget, fragment widths, atomic pairing rules and
    so on. Running that check here costs microseconds; discovering it inside
    ``compile_kernel`` costs an LLVM invocation, so the prefilter is the
    difference between a cache build that finishes and one that does not.

    It also applies the grid's own limits on top of spec validity
    (:data:`_AOT_FWD_LDS_BUDGET`, :data:`_AOT_EXCLUDED`).
    """
    if _aot_excluded(job, arch):
        return False
    data = conv_data_spec(dtype)
    problem = _probe_problem(job.direction, job.caps)
    try:
        if job.direction == "fwd":
            from kernels.common.conv_implicit_gemm import (
                ImplicitGemmConvSpec,
                implicit_gemm_lds_bytes,
                is_valid_spec,
            )

            spec = ImplicitGemmConvSpec(problem=problem, data=data, **job.spec_kwargs)
            spec.validate()
            budget = _AOT_FWD_LDS_BUDGET.get(arch)
            if budget is not None and implicit_gemm_lds_bytes(spec)[0] > budget:
                return False
            return is_valid_spec(spec, arch=arch)[0]
        if job.direction == "wgrad":
            from kernels.common.conv_implicit_gemm_wgrad import (
                WgradConvSpec,
                is_valid_wgrad_spec,
            )

            spec = WgradConvSpec(problem=problem, data=data, **job.spec_kwargs)
            spec.validate()
            return is_valid_wgrad_spec(spec, arch=arch)[0]
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        spec = DgradConvSpec(problem=problem, data=data, **job.spec_kwargs)
        spec.validate()
        return is_valid_dgrad_spec(spec, arch=arch)[0]
    except Exception:  # noqa: BLE001 - an invalid combination, not an error
        return False


def count_jobs(
    *,
    dtype: str,
    target,
    directions: Sequence[str],
    split_ks: Sequence[int] = CACHE_WGRAD_SPLIT_KS,
    streamk_modes: Sequence[str] = (),
    streamk_reductions: Sequence[str] = CACHE_WGRAD_STREAMK_REDUCTIONS,
    llvm_flavor: Optional[str] = None,
    spatial_dims: Sequence[int] = CACHE_SPATIAL_DIMS,
) -> int:
    """Raw candidate count ``kernel_sweep.enumerate_jobs`` walks, before
    dedup/validation.

    With 3 in ``spatial_dims`` each direction's count is taken once more: an
    upper bound on the 3-D copies, since only part of the grid has a 3-D form
    (see :func:`_lift_3d`).

    ``llvm_flavor`` is the flavor the enumeration records (see
    :func:`_job_flavor`); it gates the cluster split-K forward jobs.

    Cheap: it runs only the geometry filter and multiplies out the inner axes,
    without building a single identity -- which is where enumeration spends
    its time. Used as the denominator of the enumeration progress.

    Counted per direction rather than once over a shared grid: wgrad walks a
    wider one (see :func:`_grid_axes`).
    """
    da, db, dd = dtype_triple(dtype)
    mma_family = "wmma" if target.wave_size == 32 else "mma"
    vecs = len(_VECS) * len(_VECS)
    layouts = len(_layout_caps())
    merged = sum(1 for sk in split_ks if sk > 1) * len(_WGRAD_GROUP_MERGES)
    wave_size = target.wave_size
    fwd_split = _fwd_split_target(target.gfx)
    fwd_cluster = fwd_split and _fwd_split_cluster_target(
        target, _job_flavor(llvm_flavor)
    )
    total = 0
    for direction in directions:
        if direction not in _AOT_ALIAS_PIPELINES:
            continue
        before = total
        gps_total = 0
        halo_total = 0
        for geo in _geometries(target, mma_family, da, db, direction):
            pipeline = geo[6]
            if not _aot_pipeline(direction, pipeline):
                continue
            if direction == "fwd":
                total += vecs * len(_fwd_k_loops(pipeline)) * layouts
                # The register-prefetch and non-temporal-store variants.
                total += (
                    sum(
                        len(
                            _fwd_store_variants(
                                mma_family,
                                da,
                                geo[7],
                                va,
                                vc,
                                unroll_k,
                                async_dma,
                                geo[:3],
                                target.gfx,
                            )
                        )
                        for va in _VECS
                        for vc in _VECS
                        for unroll_k, async_dma in _fwd_k_loops(pipeline)
                    )
                    * layouts
                )
                # The ungrouped pointwise twins of the register-prefetch
                # variants (one per variant, built with the grouped layout).
                if True in _GROUPED:
                    total += sum(
                        _fwd_pointwise_twin(target.gfx, extra)
                        for va in _VECS
                        for vc in _VECS
                        for unroll_k, async_dma in _fwd_k_loops(pipeline)
                        for extra in _fwd_store_variants(
                            mma_family,
                            da,
                            geo[7],
                            va,
                            vc,
                            unroll_k,
                            async_dma,
                            geo[:3],
                            target.gfx,
                        )
                    )
                if _fwd_merged_geometry(geo):
                    total += len(_FWD_GROUP_MERGES) * len(_fwd_merged_k_loops())
                if fwd_split and _fwd_split_geometry(geo):
                    split_vecs = _fwd_split_vecs(geo[8], da)
                    split_vecs_c = len(_fwd_split_vecs_c(geo[8], da))
                    total += len(split_vecs) * split_vecs_c
                    # The register-prefetch kernel and its uniform-decode
                    # twin.
                    # With TF32 global pre-split twins of all three.
                    per_pgr = 2 + (
                        3 * len(_FWD_GPS_TWINS) if _fwd_gps(target.gfx, da) else 0
                    )
                    total += (
                        per_pgr
                        * sum(
                            _fwd_pgr(geo[8].family, da, geo[7], v) for v in split_vecs
                        )
                        * split_vecs_c
                    )
                if fwd_cluster and _fwd_split_cluster_geometry(geo):
                    total += len(CACHE_FWD_SPLIT_K_CLUSTER_DEGREES)
            elif direction == "wgrad":
                in_cover = _wgrad_wmma_cover(mma_family, geo)
                if geo[7] != "default" and not in_cover:
                    continue
                if in_cover:
                    stages = sum(len(_wgrad_two_stages(sk)) for sk in split_ks)
                    # The async loop: once per non-two-stage configuration.
                    asyncs = len(split_ks) * (
                        len(_wgrad_k_loops(wave_size, pipeline, False, target)) - 1
                    )
                else:
                    stages, asyncs = len(split_ks), 0
                total += vecs * stages * layouts + asyncs * layouts
                kouter_fp32 = 4 in _VECS and _wgrad_kouter_fp32_geometry(
                    target, dtype, geo
                )
                if (
                    8 in _VECS
                    and _wgrad_prefetch_global_regs_geometry(target.gfx, geo[:6])
                ) or kouter_fp32:
                    # The register-prefetch variants of the (8, 8) kernel, and
                    # of the (4, 4) fp32 K-outer kernel.
                    pgr_stage = (
                        _wgrad_prefetch_global_regs_fp32_stage
                        if kouter_fp32
                        else _wgrad_prefetch_global_regs_stage
                    )
                    pgr_n = layouts * sum(
                        pgr_stage(geo[7], sk, ts)
                        for sk in split_ks
                        for ts in _wgrad_two_stages(sk)
                    )
                    total += pgr_n
                    if kouter_fp32 and target.gfx in _WGRAD_GPS_ARCHS:
                        # The zero-halo X image twins (3-D grid only) of the
                        # fp32 register-prefetch kernels, each counted once.
                        halo_total += pgr_n
                if 4 in _VECS and _wgrad_kouter_tf32_geometry(target, dtype, geo):
                    # The overlapped register-prefetch twins of the (4, 4)
                    # TF32 kernels, every stage.
                    total += layouts * stages
                    if target.gfx in _WGRAD_GPS_ARCHS:
                        # The TF32 global pre-split twins of the plain and
                        # the overlapped (4, 4) kernels (3-D grid only).
                        gps_total += layouts * stages * 2 * len(_WGRAD_GPS_TWINS)
                        # ... and the zero-halo X image copies of the
                        # uniform-decode twins of those.
                        halo_total += layouts * stages * 2 * len(_WGRAD_GPS_TWINS)
                if 4 in _VECS and _wgrad_pointwise_geometry(target, dtype, geo):
                    # The ungrouped pointwise twins of the (4, 4) default-
                    # epilogue split-K kernels, register-prefetch loop included.
                    pgr = _wgrad_kouter_fp32_geometry(target, dtype, geo)
                    # TF32: the copy of the overlapped register-prefetch twin.
                    ov = _wgrad_kouter_tf32_geometry(target, dtype, geo)
                    total += sum(1 for c in _layout_caps() if c["grouped"]) * sum(
                        1
                        + (
                            pgr
                            and _wgrad_prefetch_global_regs_fp32_stage(geo[7], sk, ts)
                        )
                        + ov
                        for sk in split_ks
                        for ts in _wgrad_two_stages(sk)
                        if _wgrad_pointwise_stage(geo[7], sk)
                    )
                if _wgrad_zero_flag_geometry(target, dtype, geo):
                    # The in-kernel dW clear twins of the atomic split-K
                    # kernels, and the pointwise copies of the (4, 4) ones.
                    n_atomic = sum(1 for sk in split_ks if sk > 1)
                    total += vecs * n_atomic * layouts
                    if (
                        4 in _VECS
                        and target.gfx in _WGRAD_GPS_ARCHS
                        and _wgrad_kouter_tf32_geometry(target, dtype, geo)
                    ):
                        # The X pre-split copies of the (4, 4) zero_flag
                        # kernels get zero-halo twins too (3-D grid only).
                        halo_total += n_atomic * layouts * len(_WGRAD_GPS_TWINS)
                    if 4 in _VECS and _wgrad_pointwise_geometry(target, dtype, geo):
                        total += (
                            sum(1 for c in _layout_caps() if c["grouped"]) * n_atomic
                        )
                total += merged
                total += layouts * len(
                    _wgrad_streamk_builds(
                        geo[7], geo[1], dtype, streamk_modes, streamk_reductions
                    )
                )
            elif direction == "dgrad":
                from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

                def _gps_n(vec_bc):
                    # The TF32 global pre-split twins (_dgrad_gps) of a
                    # kernel at load width vec_bc (= vec_a).
                    if vec_bc != _DGRAD_GPS_VEC:
                        return 0
                    kouter = DgradConvSpec.default_lds_k_outer(
                        arch=target.gfx,
                        dtype_b=storage_dtype(db),
                        warp_tile_n=geo[5],
                        cpg=vec_bc,
                        wave_size=wave_size,
                        pipeline=pipeline,
                        tf32=db == "tf32",
                        tile_n=geo[1],
                    )
                    k_pad = DgradConvSpec.default_lds_k_pad(
                        arch=target.gfx,
                        tile_k=geo[2],
                        dtype_a=da,
                        dtype_b=db,
                        lds_k_outer=kouter,
                        wave_size=wave_size,
                        pipeline=pipeline,
                    )
                    gps = _dgrad_gps(
                        target.gfx, db, wave_size, pipeline, geo[2], kouter, k_pad
                    )
                    return len(_DGRAD_GPS_TWINS) if gps else 0

                total += (vecs + _gps_n(_DGRAD_GPS_VEC)) * sum(
                    len(_dgrad_tap_outer_variants(caps, wave_size, pipeline))
                    for caps in _dgrad_caps()
                )
                total += len(_dgrad_caps()) * sum(
                    _dgrad_m_outer_twin(
                        db,
                        DgradConvSpec.default_lds_k_outer(
                            arch=target.gfx,
                            dtype_b=storage_dtype(db),
                            warp_tile_n=geo[5],
                            cpg=vec_bc,
                            wave_size=wave_size,
                            pipeline=pipeline,
                            tf32=db == "tf32",
                            tile_n=geo[1],
                        ),
                    )
                    for vec_a in _VECS
                    for vec_bc in _VECS
                )
                total += len(_dgrad_halo_jobs_for(target.gfx, geo, wave_size, db))
                f32s = storage_dtype(db) == "fp32"
                if (4 if f32s else 8) in _VECS:
                    # The split-K (atomic dX) variants of the widest kernel.
                    w = 4 if f32s else 8
                    zf = 2 if _dgrad_zero_flag_twin(target.gfx, wave_size, dd) else 1
                    total += (
                        (1 + _gps_n(w))
                        * zf
                        * sum(
                            len(
                                _dgrad_split_ks(
                                    target.gfx,
                                    wave_size,
                                    w,
                                    w,
                                    pipeline,
                                    geo[7],
                                    caps,
                                    geo[:6],
                                    fp32_storage=f32s,
                                )
                            )
                            for caps in _dgrad_caps()
                        )
                    )
                    total += (1 + _gps_n(w)) * sum(
                        len(
                            _dgrad_split_order_ks(
                                target.gfx,
                                wave_size,
                                w,
                                w,
                                pipeline,
                                geo[7],
                                caps,
                                geo[:6],
                                fp32_storage=f32s,
                            )
                        )
                        for caps in _dgrad_caps()
                    )
                if _is_patch_geometry(geo):
                    total += len(_VECS)
        # A 3-D wgrad job also gets its uniform_k_decode twin
        # (_wgrad_ukd_twin), so its 3-D copies count twice.
        ranks = (2 in spatial_dims) + (
            3 in spatial_dims and direction in _3D_DIRECTIONS
        ) * (2 if direction == "wgrad" else 1)
        total = before + (total - before) * ranks
        # The 3-D wgrad grid's TF32 global pre-split twins, each with its
        # uniform_k_decode twin.
        total += gps_total * 2 * (3 in spatial_dims)
        total += halo_total * (3 in spatial_dims)
    return total


def _direction_jobs(
    direction: str,
    arch: str,
    dtype: str,
    target,
    split_ks: Sequence[int],
    max_sub_gemms: int,
    *,
    streamk_modes: Sequence[str] = (),
    streamk_reductions: Sequence[str] = CACHE_WGRAD_STREAMK_REDUCTIONS,
    **kw,
) -> Iterator[BuildJob]:
    wave_size = target.wave_size
    mma_family = "wmma" if wave_size == 32 else "mma"
    if direction == "fwd":
        return _fwd_jobs(arch, dtype, wave_size, mma_family, target, **kw)
    if direction == "wgrad":
        return _wgrad_jobs(
            arch,
            dtype,
            wave_size,
            mma_family,
            target,
            split_ks,
            streamk_modes=streamk_modes,
            streamk_reductions=streamk_reductions,
            **kw,
        )
    if direction == "dgrad":
        return _dgrad_jobs(
            arch, dtype, wave_size, mma_family, target, max_sub_gemms, **kw
        )
    raise ValueError(f"unknown direction {direction!r}")


def _lift_3d(job: BuildJob, arch: str) -> Optional[BuildJob]:
    """The 3-D (NDHWC) copy of a 2-D job, or ``None`` if it has none.

    The spec kwargs are the 2-D job's: the emitted code differs only through
    the probe problem, which :func:`_probe_problem` gives a depth axis when
    ``caps["is_3d"]`` is set. ``is_3d`` is a capability of the identity, so the
    copy hashes apart from its 2-D twin and serves 3-D problems only. The async
    loaders' chunk widths are taken from the probe, so they are re-derived on
    the 3-D one rather than copied.
    """
    if job.direction not in _3D_DIRECTIONS:
        return None
    if job.caps.get("group_merge", 1) > 1:
        # Group merging is 2-D only (the merged channel decode lives in the
        # 2-D split address form).
        return None
    if job.caps.get("pointwise"):
        # The flat pointwise addressing is 2-D only.
        return None
    if job.direction == "dgrad" and (
        not job.caps.get("tilde")
        or job.caps.get("patch")
        or job.caps.get("halo_filter")
        or job.identity.split_k > 1
    ):
        # 3-D dgrad is the tilde binary alone (DgradConvSpec's 3-D rules):
        # it serves every stride, and the stride-1, patch, dY-halo and
        # split-K variants are 2-D decompositions.
        return None
    caps = dict(job.caps, is_3d=True)
    ident = job.identity
    chunks: Dict[str, int] = {}
    if ident.async_dma:
        dtypes = (ident.dtype_a, ident.dtype_b, ident.dtype_d)
        if job.direction == "fwd":
            got = _async_chunks(job.spec_kwargs, dtypes, caps, arch)
        else:
            got = _wgrad_async_chunks(job.spec_kwargs, dtypes, caps, arch)
            if got is None:
                return None
        chunks = dict(
            async_chunk_a=got.get("async_chunk_a", 0),
            async_chunk_b=got.get("async_chunk_b", 0),
        )
    return BuildJob(
        identity=replace(ident, is_3d=True, **chunks),
        direction=job.direction,
        spec_kwargs=job.spec_kwargs,
        caps=caps,
    )


def _spatial_jobs(
    direction: str,
    arch: str,
    dtype: str,
    target,
    split_ks: Sequence[int],
    max_sub_gemms: int,
    spatial_dim: int = 2,
    **kw,
) -> Iterator[BuildJob]:
    """:func:`_direction_jobs` for one spatial rank (2: NHWC, 3: NDHWC)."""
    if spatial_dim not in SUPPORTED_SPATIAL_DIMS:
        raise ValueError(
            f"spatial_dim {spatial_dim}: the AOT grid builds "
            f"{'/'.join(map(str, SUPPORTED_SPATIAL_DIMS))}-D convolution"
        )
    if spatial_dim == 2:
        yield from _direction_jobs(
            direction, arch, dtype, target, split_ks, max_sub_gemms, **kw
        )
        return
    if direction not in _3D_DIRECTIONS:
        return
    if direction == "wgrad":
        kw = dict(kw, gps=True)
    for job in _direction_jobs(
        direction, arch, dtype, target, split_ks, max_sub_gemms, **kw
    ):
        lifted = _lift_3d(job, arch)
        if lifted is not None:
            yield lifted
            twin = _wgrad_ukd_twin(lifted)
            if twin is not None:
                yield twin
                halo = _wgrad_halo_twin(twin, arch, dtype)
                if halo is not None:
                    yield halo


def _wgrad_ukd_twin(job: BuildJob) -> Optional[BuildJob]:
    """The ``uniform_k_decode`` copy of a 3-D wgrad job, or ``None``.

    WgradConvSpec.uniform_k_decode decodes the reduction index once per K
    tile instead of once per loaded row, which takes the per-row divisions
    and vector multiplies out of the 3-D K loop; the binary serves problems
    with Wo >= tile_k (identity_supports_problem). Where the target has one
    the twin also walks its tiles XCD-contiguous (xcd_tile_order). Built
    next to the plain kernel so the sweep ranks the two per problem:
    synchronous wave64 loaders, not stream-K, not group-merged.
    """
    from kernels.common.conv_implicit_gemm_wgrad import _WGRAD_XCD_TILE_ORDER_ARCHES

    ident = job.identity
    if (
        job.direction != "wgrad"
        or not ident.is_3d
        or ident.is_pointwise
        or ident.wave_size != 64
        or ident.async_dma
        or ident.streamk != "off"
        or ident.group_merge > 1
        or ident.uniform_k_decode
    ):
        return None
    # On the targets with an XCD-contiguous tile walk the twin takes it too:
    # the split-K grid's N tiles of one K slice share their dY and X rows.
    xcd = ident.arch in _WGRAD_XCD_TILE_ORDER_ARCHES and not ident.chiplet_swizzle
    return BuildJob(
        identity=replace(ident, uniform_k_decode=True, xcd_tile_order=xcd),
        direction=job.direction,
        spec_kwargs=dict(job.spec_kwargs, uniform_k_decode=True, xcd_tile_order=xcd),
        caps=dict(job.caps, ukd=True),
    )


def _wgrad_halo_twin(job: BuildJob, arch: str, dtype: str) -> Optional[BuildJob]:
    """The zero-halo X image copy (``WgradConvSpec.x_halo_image``) of a 3-D
    uniform-decode wgrad job, or ``None``.

    The halo pre-pass pads X once per launch so the loader drops its
    per-element bounds masks. TF32 builds it on the X pre-split twins only (the
    pre-pass splits on the way, one pass over the tensor either way); fp32 on
    the register-prefetch K loop (``prefetch_global_regs``), the loop the fp32
    winners use. Built next to the plain twin so the sweep ranks them per
    problem; gfx950 only.
    """
    ident = job.identity
    if (
        arch not in _WGRAD_GPS_ARCHS
        or not ident.uniform_k_decode
        or ident.x_halo_image
        or (ident.vector_size_a, ident.vector_size_b) != (4, 4)
        or not (
            ident.tf32_global_presplit_b
            if dtype == "tf32"
            else dtype == "fp32" and ident.prefetch_global_regs
        )
    ):
        return None
    return BuildJob(
        identity=replace(ident, x_halo_image=True),
        direction=job.direction,
        spec_kwargs=dict(job.spec_kwargs, x_halo_image=True),
        caps=job.caps,
    )


def _geometry_list(target, dtype: str, direction: Optional[str] = None) -> List[tuple]:
    mma_family = "wmma" if target.wave_size == 32 else "mma"
    da, db, _ = dtype_triple(dtype)
    return list(_geometries(target, mma_family, da, db, direction))


# ---------------------------------------------------------------------
# building one job
# ---------------------------------------------------------------------
#
# A build needs a ConvProblem because the spec dataclasses still carry one for
# validation and grid sizing. The *emitted IR does not depend on it* -- that is
# what test_conv_abi.py's shape-invariance cases assert -- so any problem
# that satisfies the spec's own validity rules produces the cacheable binary.
# We use a small canonical one.


# Probe width of the uniform_k_decode wgrad kernels: Wo >= every tile_k.
_UKD_PROBE_WI = 160


def _probe_problem(direction: str, caps: Optional[dict] = None):
    """A canonical problem to build against.

    The emitted IR no longer depends on the extents, so any shape produces the
    same binary -- but it *does* depend on the capability axes, so the probe
    has to match the ones this job is being built for. Getting that wrong is
    not a build error: it silently produces a binary that the cache then
    offers for shapes it cannot compute.
    """
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    caps = caps or {}
    if caps.get("ukd"):
        # The per-tile wgrad decode needs Wo >= tile_k: a wide probe.
        flat = _probe_problem(direction, {k: v for k, v in caps.items() if k != "ukd"})
        return replace(flat, Wi=_UKD_PROBE_WI)
    if caps.get("is_3d"):
        # The 3-D binary: the same probe with a depth axis that mirrors H.
        flat = _probe_problem(
            direction, {k: v for k, v in caps.items() if k != "is_3d"}
        )
        return replace(flat, Di=flat.Hi, Z=flat.Y, sD=flat.sH, pD=flat.pH, dD=flat.dH)
    if caps.get("patch"):
        # The patch dgrad's record is the patch embedding's own.
        return ConvProblem(N=1, Hi=16, Wi=16, C=64, K=64, Y=2, X=2, sH=2, sW=2)
    groups = 2 if caps.get("grouped") else 1
    # The tilde dgrad kernel is the strided one: any stride > 1 selects its
    # code path, and the binary then serves every stride at run time.
    stride = 2 if caps.get("tilde") else int(caps.get("stride", 1))
    dilation = int(caps.get("dilation", 1))
    # Keep the dilated filter inside the image so Ho/Wo stay positive.
    extent = 16 + 2 * (dilation - 1)
    channels = 64
    if caps.get("halo_filter"):
        # A dY halo binary bakes its filter and is sized for halo_max_wo: the
        # probe is a same-size output (pad (F-1)/2) that wide.
        f = int(caps["halo_filter"])
        return ConvProblem(
            N=1,
            Hi=max(f, 8),
            Wi=int(caps["halo_max_wo"]),
            C=channels * 2,
            K=channels * 2,
            Y=f,
            X=f,
            pH=(f - 1) // 2,
            pW=(f - 1) // 2,
            groups=2,
        )
    if caps.get("group_merge", 1) > 1:
        # Merging is depthwise only: cpg = kpg = 1, and 64 groups divide by
        # every merge degree.
        groups, channels = 64, 1
    if caps.get("pointwise"):
        # The pointwise (1x1, stride 1, pad 0, ungrouped) kernel: its flat
        # addressing is selected by the problem, so the probe must be one.
        return ConvProblem(N=1, Hi=extent, Wi=extent, C=channels, K=channels, Y=1, X=1)
    return ConvProblem(
        N=1,
        Hi=extent,
        Wi=extent,
        C=channels * groups,
        K=channels * groups,
        Y=3,
        X=3,
        sH=stride,
        sW=stride,
        dH=dilation,
        dW=dilation,
        pH=dilation,
        pW=dilation,
        groups=groups,
    )


def spec_for_job(job: BuildJob, dtype: str):
    """The kernel spec ``job`` builds (its direction's implicit-GEMM spec at
    the canonical probe problem); nothing is built. Raises like the spec's
    constructor on an invalid configuration."""
    data = conv_data_spec(dtype)
    problem = _probe_problem(job.direction, job.caps)
    if job.direction == "fwd":
        from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec as Spec
    elif job.direction == "wgrad":
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec as Spec
    elif job.direction == "dgrad":
        from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec as Spec
    else:
        raise ValueError(f"unknown direction {job.direction!r}")
    return Spec(problem=problem, data=data, **job.spec_kwargs)


def spec_launch_block_size(spec) -> int:
    """Workgroup size of ``spec``'s kernel: ``launch_block_size`` where a
    pipeline appends extra waves (wavelet); wgrad has no such pipeline and
    exposes ``block_size`` alone."""
    return getattr(spec, "launch_block_size", spec.block_size)


def kernel_for_job(job: BuildJob, arch: str, dtype: str):
    """Build one job's kernel IR. Returns ``(kernel, meta)``; nothing compiled.

    Raises on an invalid configuration; the caller counts those as skipped
    rather than failed -- the grid is deliberately over-generated and most
    rejections are ordinary spec-validity rules.
    """
    spec = spec_for_job(job, dtype)
    if job.direction == "fwd":
        from kernels.common.conv_implicit_gemm import build_implicit_gemm_conv as build
    elif job.direction == "wgrad":
        from kernels.common.conv_implicit_gemm_wgrad import (
            build_implicit_gemm_conv_wgrad as build,
        )
    else:
        from kernels.common.conv_implicit_gemm_dgrad import (
            build_implicit_gemm_conv_dgrad as build,
        )
    kernel = build(spec, arch=arch)
    meta = {
        "spec_kernel_name": spec.kernel_name(),
        "block_size": spec_launch_block_size(spec),
    }
    return kernel, meta
