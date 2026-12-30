# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The implicit-GEMM convolution AOT grid: which kernels the cache builds, and
how one of them is built.

A :class:`BuildJob` is one kernel: a :class:`KernelIdentity` plus the spec
kwargs and capability axes that produce it. The generators below walk the
grid (``CACHE_*``) and yield jobs; :func:`job_for_identity` inverts them for one
identity (:func:`rebuild_job_for_identity` also builds one the grid does not
walk) and :func:`kernel_for_job` turns a job into kernel IR. Nothing here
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
  geometry, under pipeline "mem", since it ignores the pipeline); on the
  :data:`CACHE_FWD_KLOOP_ARCHS` targets' wave64 MFMA pipelines also
  ``reg_prefetch`` 1 / 2 (register-prefetch loop, one / two LDS buffers),
  ``uniform_k_decode`` (per-tile filter-tap decode with the plain loop as
  its fallback) and the two together; the ``uniform_k_decode`` +
  ``reg_prefetch`` = 1 loop also in the XCD-contiguous tile orders of
  :data:`CACHE_FWD_XCD_REMAP` (``xcd_remap``) and on XOR-swizzled unpadded
  LDS tiles (``lds_xor``, tile_k >= 32). There the plain and ``unroll_k``
  loops are also built with ``prefetch_regs`` (register-staged prefetch);
  the single-tile ones (plain, ``prefetch_regs``) on the cshuffle epilogue
  also as the split-K binary (``split_k`` recorded as 2, degree swept at
  launch), and the 3-D sync-load ones also with
  ``split_addr_k_decode`` (per-tile decode, cpg % tile_k == 0 only). Plus
  group-merged depthwise kernels (``group_merge`` in 4..64, cshuffle, plain
  and ``unroll_k`` loops, load widths derived by the builder, on the tile
  subset the ``CACHE_FWD_GROUP_MERGE_*`` constants allow), served only to
  depthwise problems whose merged GEMM-N fits the tile. Plus, on the
  ``CACHE_FWD_SPLIT_K_ARCHS`` targets, the split-K kernel (``split_k`` > 1,
  recorded as 2 with ``two_stage``; fp32 workspace slabs + the Stage 2 fold,
  the degree a kernarg swept at launch) on the small tiles, pipelines and
  widths of ``CACHE_FWD_SPLIT_K_*`` (on MFMA the ``CACHE_FWD_SPLIT_K_MFMA_*``
  subset), and its cluster form where the target launches workgroup clusters
  and the flavor lowers them. On gfx950 (fp16 / bf16) the register-prefetch
  K loop (``prefetch_global_regs``) is built next to the plain loop of the
  8 / 8 / 8 cshuffle mem / compv3 / compv4 kernels on the
  ``CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES`` cover, and the 16-element LDS
  K-row pad (``lds_k_pad`` = 16), alone and with that loop, on the
  ``CACHE_FWD_WIDE_LDS_K_PAD*_GEOMETRIES`` covers.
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
  wide kernels on the ``CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES`` cover, with
  the cshuffle epilogue (split_k = 1 and atomic split-K) and two-stage
  split-K. On wave32 (WMMA, gfx1250) the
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
  dtype, atom and pipeline allow it and the B load is wider than one element,
  M-outer otherwise. ``uniform_k_decode`` follows
  ``DgradConvSpec.default_uniform_k_decode``. On gfx950
  (``CACHE_DGRAD_SPLIT_K_ARCHS``) the a = b = 8 cshuffle tilde kernels of the
  ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover also get a split-K copy (atomic dX
  through the cshuffle epilogue, c = 2, the plain K loop, the degree baked);
  the launch zeroes dX first.

Every direction builds the grouped kernel only: it serves groups == 1 as well
(``CACHE_GROUPED``), so there is no separate ungrouped binary.

Not swept (spec defaults): fwd ``lds_k_outer`` (off), wgrad ``async_dma``,
``chiplet_swizzle``, ``lds_layout``, ``waves_per_eu``, accumulator epilogues,
``cshuffle_no_alias``, the pointwise fast path (1x1 problems run the general
kernels) and 3-D convolution. The direct-conv cache sweeps its own grid: see
:mod:`benchmarks.common.direct_kernel_sweep`.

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

import functools
import itertools
import re
from dataclasses import dataclass, replace as _dc_replace
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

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
# Forward split-K (ImplicitGemmConvSpec.split_k): 1 is the classic kernel, 2
# marks the split binary (the degree is a kernarg, swept at launch). Built on
# the cshuffle epilogue and the single-tile K loops only (plain and
# prefetch_regs), which is what the split binary supports.
CACHE_FWD_SPLIT_KS: Tuple[int, ...] = (1, 2)
# Forward per-tile reduction decode of the split-addressing path
# (ImplicitGemmConvSpec.split_addr_k_decode), 3-D sync-load binaries only.
CACHE_FWD_SPLIT_ADDR_K_DECODE: Tuple[bool, ...] = (False, True)
# Forward K-loop register prefetch (ImplicitGemmConvSpec.prefetch_regs): both
# values are built, on the plain and the unroll_k sync drivers, so the cache
# offers the prefetching loop next to the classic one.
CACHE_FWD_PREFETCH_REGS: Tuple[bool, ...] = (False, True)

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
# Spatial rank of the cached binaries: False = 2-D (NHWC), True = 3-D (NDHWC).
# The 3-D kernels decode a depth axis, so they are distinct binaries. Only 2-D
# is built by default; ROCKE_AOT_SPATIAL=3d (or 2d,3d) adds the 3-D grid.
import os as _os
import re as _re

CACHE_SPATIAL_3D: Tuple[bool, ...] = tuple(
    {"2d": False, "3d": True}[v.strip()]
    for v in _os.environ.get("ROCKE_AOT_SPATIAL", "2d").split(",")
    if v.strip()
)
# Software pipelining of the stride-1 tap-outer dgrad loop
# (DgradConvSpec.tapk_prefetch) built per tap-outer configuration: 0 = the
# plain loop, 1 = register prefetch, 2 = LDS ping-pong. ROCKE_AOT_DGRAD_TPF
# (e.g. "0,1,2") overrides it.
CACHE_DGRAD_TAPK_PREFETCH: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_DGRAD_TPF", "0").split(",") if v.strip()
)
# The x-halo mode of the stride-1 tap-outer dgrad loop
# (DgradConvSpec.tapk_xhalo; filter width baked, pW == 0 served) next to the
# plain tap-outer binary, one per tapk_prefetch value listed in
# ROCKE_AOT_DGRAD_XH (e.g. "0,1,3"; unset = none). Built for the probe's
# 3-wide filter.
CACHE_DGRAD_XHALO_TPF: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_DGRAD_XH", "").split(",") if v.strip()
)
# k values per B (W) LDS write of the stride-1 tap-outer dgrad binaries
# (DgradConvSpec.b_kpack; 0 = the element-wise transpose-on-store), built per
# tap-outer variant where the tile admits it. ROCKE_AOT_DGRAD_BKP (e.g.
# "0,2,4") overrides it.
CACHE_DGRAD_B_KPACK: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_DGRAD_BKP", "0").split(",") if v.strip()
)


# Knob sets of the x-halo dgrad binaries (tapk_xhalo), each built per x-halo
# variant it applies to: ROCKE_AOT_DGRAD_XHK is a ";"-separated list of
# ","-separated key=value sets over ilv (DgradConvSpec.tapk_ilv), lda
# (tapk_lds_ahead), lsb (tapk_lds_barrier), sp (tapk_setprio) -- those four
# on tpf 1/3 only --, xhx (xhalo_exact), xcd (xcd_remap), kpad (lds_k_pad),
# lxor (lds_xor, with lds_k_pad 0), mch (cshuffle_m_chunks; cshuffle only),
# wpe (waves_per_eu), sk (split_k; cshuffle tpf 1/3 only, serves
# groups == 1), bw (xh_b_wide), bpad (xh_b_kpad), ak4 (xh_a_k4, with lxor),
# xo (xh_order bits) and xdf (xh_defer; xo and xdf on tpf 1/3 only), e.g. "ilv=4,xhx=1,xcd=6;ilv=8,xhx=1,xcd=6". An item
# "@<regex>" gives its set its own scope (see ROCKE_AOT_DGRAD_XHK_SCOPE). An
# empty set is the plain binary; unset = that alone.
def _parse_dgrad_xh_knobs(text: str) -> Tuple[Tuple[Tuple[str, int], ...], ...]:
    keys = {
        "ilv",
        "xhx",
        "xcd",
        "kpad",
        "mch",
        "sk",
        "lda",
        "wpe",
        "lsb",
        "sp",
        "lxor",
        "bw",
        "bpad",
        "ak4",
        "xo",
        "xdf",
        "xfa",
        "xep",
        "xhp",
        "mb",
        "xsm",
        "nag",
        "xdl",
        "xel",
        "elb",
        "xtr",
        "xyr",
        "zt",
        "xwm",
    }
    out = []
    for part in text.split(";"):
        kv = []
        for item in part.split(","):
            item = item.strip()
            if not item:
                continue
            if item.startswith("@"):
                # This set's own scope (overrides ROCKE_AOT_DGRAD_XHK_SCOPE).
                kv.append(("@", item[1:]))
                continue
            k, _, v = item.partition("=")
            if k not in keys:
                raise ValueError(f"ROCKE_AOT_DGRAD_XHK: unknown knob {k!r}")
            kv.append((k, int(v)))
        out.append(tuple(sorted(kv)))
    # The plain binary is always built; the sets add to it.
    return tuple(dict.fromkeys([(), *out]))


CACHE_DGRAD_XHALO_KNOBS = _parse_dgrad_xh_knobs(
    _os.environ.get("ROCKE_AOT_DGRAD_XHK", "")
)
# The x-halo binaries the non-empty knob sets apply to: a regular expression
# searched in the plain binary's label (ROCKE_AOT_DGRAD_XHK_SCOPE; unset =
# every x-halo binary), so a cache can carry the knobs where they pay only.
CACHE_DGRAD_XHALO_KNOB_SCOPE = _os.environ.get("ROCKE_AOT_DGRAD_XHK_SCOPE", "")


def _dgrad_xh_knob_cfg(knobs, *, tpf: int, grouped: bool, epilogue: str):
    """The spec kwargs of one CACHE_DGRAD_XHALO_KNOBS set on an x-halo
    variant, or None where the set does not apply."""
    d = dict(knobs)
    d.pop("@", None)
    cfg = {}
    if d.get("ilv"):
        if tpf not in (1, 3):
            return None
        cfg["tapk_ilv"] = d["ilv"]
    if d.get("lda"):
        if tpf not in (1, 3):
            return None
        cfg["tapk_lds_ahead"] = d["lda"]
    if d.get("lsb"):
        if tpf not in (1, 3):
            return None
        cfg["tapk_lds_barrier"] = True
    if d.get("bpad"):
        cfg["xh_b_kpad"] = d["bpad"]
    if d.get("ak4"):
        cfg["xh_a_k4"] = True
    if d.get("xo"):
        if tpf not in (1, 3):
            return None
        cfg["xh_order"] = d["xo"]
    if d.get("xdf"):
        if tpf not in (1, 3):
            return None
        cfg["xh_defer"] = d["xdf"]
    if d.get("xfa"):
        cfg["xh_fast_a"] = d["xfa"]
    if d.get("xhp"):
        cfg["xh_persist"] = d["xhp"]
    if d.get("xep"):
        if epilogue != "cshuffle":
            return None
        cfg["xh_epi"] = d["xep"]
    if d.get("bw"):
        if tpf not in (1, 3):
            return None
        cfg["xh_b_wide"] = True
    if d.get("lxor"):
        # Swizzled instead of padded rows.
        cfg["lds_xor"] = True
        cfg["lds_k_pad"] = 0
    if d.get("sp"):
        if tpf not in (1, 3):
            return None
        cfg["tapk_setprio"] = d["sp"]
    if d.get("xhx"):
        cfg["xhalo_exact"] = True
    if d.get("xcd"):
        cfg["xcd_remap"] = d["xcd"]
    if d.get("mb"):
        cfg["m_band"] = d["mb"]
    if d.get("xsm"):
        cfg["xh_stride_m"] = True
    if d.get("xdl"):
        cfg["xh_dlds"] = d["xdl"]
    if d.get("xel"):
        cfg["xh_epi_lin"] = True
    if d.get("elb"):
        cfg["epi_lds_barriers"] = True
    if d.get("xtr"):
        cfg["xh_tap_rsrc"] = True
    if d.get("xwm"):
        # x-halo dX W-column store mask (DgradConvSpec.xh_dx_wmask).
        cfg["xh_dx_wmask"] = True
    if d.get("xyr"):
        if tpf != 3:
            return None
        cfg["xh_yring"] = d["xyr"]
    if d.get("zt"):
        cfg["tapk_ztrim"] = d["zt"]
    if d.get("nag"):
        cfg["no_agpr"] = True
    if d.get("kpad"):
        cfg["lds_k_pad"] = d["kpad"]
    if d.get("wpe"):
        cfg["waves_per_eu"] = d["wpe"]
    if d.get("mch", 1) > 1:
        if epilogue != "cshuffle":
            return None
        cfg["cshuffle_m_chunks"] = d["mch"]
    if d.get("sk", 1) > 1:
        if epilogue != "cshuffle" or tpf not in (1, 3):
            return None
        cfg["split_k"] = d["sk"]
    return cfg


# Knob sets of the plain (not x-halo) tapk_prefetch=1 dgrad binaries:
# ROCKE_AOT_DGRAD_PPK, same syntax as ROCKE_AOT_DGRAD_XHK, keys bpp
# (DgradConvSpec.tapk_pingpong), pps (tapk_pp_sched), xcd, kpad, lxor, mch, wpe; every set needs
# an "@<regex>" scope on the plain binary's label (unscoped sets are
# ignored, so the plain grid never grows by accident). Unset = none.
def _parse_dgrad_pp_knobs(text: str):
    keys = {
        "bpp",
        "pps",
        "ppe",
        "ppp",
        "ppx",
        "zt",
        "pbs",
        "xcd",
        "kpad",
        "lxor",
        "mch",
        "wpe",
        "sk",
        "sapl",
        "mb",
        "psk",
        "pskm",
        "pzs",
        "pbx",
        "pbc",
        "pbo",
        "pbd",
        "xel",
        "elb",
    }
    out = []
    for part in text.split(";"):
        kv = []
        for item in part.split(","):
            item = item.strip()
            if not item:
                continue
            if item.startswith("@"):
                kv.append(("@", item[1:]))
                continue
            k, _, v = item.partition("=")
            if k not in keys:
                raise ValueError(f"ROCKE_AOT_DGRAD_PPK: unknown knob {k!r}")
            kv.append((k, int(v)))
        if kv and dict(kv).get("@"):
            out.append(tuple(sorted(kv)))
    return tuple(dict.fromkeys([(), *out]))


CACHE_DGRAD_PLAIN_KNOBS = _parse_dgrad_pp_knobs(
    _os.environ.get("ROCKE_AOT_DGRAD_PPK", "")
)


def _dgrad_pbx8_twins(sets):
    """ROCKE_AOT_DGRAD_PBX8=1 (ADD): every pixel-list PPK set (pbx 7 / 77,
    no pzs) also with pbx=8 -- the makespan-planned records (conv_dgrad_box_plan);
    same binary code, host-side plan."""
    out = list(sets)
    # ROCKE_AOT_DGRAD_PBX8_PBC=<c>[,<c>...]: each pbx=8 twin also at those CU
    # budgets (pbc, e.g. multiples of the device's CU count; the planner may
    # pick multi-round plans there).
    pbcs = [
        int(t)
        for t in _os.environ.get("ROCKE_AOT_DGRAD_PBX8_PBC", "").split(",")
        if t.strip()
    ]
    for kv in sets:
        d = dict(kv)
        if d.get("pbx") in (7, 77) and not d.get("pzs"):
            d["pbx"] = 8
            out.append(tuple(sorted(d.items())))
            if d.get("sk", 1) > 1:
                for c in pbcs:
                    out.append(tuple(sorted(dict(d, pbc=c).items())))
    return tuple(dict.fromkeys(out))


if _os.environ.get("ROCKE_AOT_DGRAD_PBX8", "0") not in ("", "0"):
    CACHE_DGRAD_PLAIN_KNOBS = _dgrad_pbx8_twins(CACHE_DGRAD_PLAIN_KNOBS)


# Interior-only dX twins (KernelIdentity.dx_interior, a launch-time field:
# the twin is the base binary): ROCKE_AOT_DGRAD_DXI lists the modes (1 skip,
# 2 zero-fill; unset = none), added to every x-halo / pp_boxes dgrad job that
# can take them whose label matches ROCKE_AOT_DGRAD_DXI_SCOPE (regex; unset =
# all). ADD mode: the base jobs are unchanged.
CACHE_DGRAD_DXI: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_DGRAD_DXI", "").split(",") if v.strip()
)
CACHE_DGRAD_DXI_SCOPE = _os.environ.get("ROCKE_AOT_DGRAD_DXI_SCOPE", "")
# The dx_interior_axes values of those twins (ROCKE_AOT_DGRAD_DXA, bit masks
# 1 W / 2 H / 4 D; unset = 0, all axes), e.g. "0,3" adds H/W-only twins too.
CACHE_DGRAD_DXA: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_DGRAD_DXA", "0").split(",") if v.strip()
)


def _dxi_applies(ident) -> bool:
    if not ident.tap_outer_k:
        return False
    if ident.split_k > 1 and not (ident.pp_boxes and ident.pp_box_det):
        return False
    if ident.pp_streamk or ident.tapk_pp_persist == 2:
        return False
    return not CACHE_DGRAD_DXI_SCOPE or bool(
        _re.search(CACHE_DGRAD_DXI_SCOPE, ident.label())
    )


# Extra dgrad tile extents (e.g. "512") built ONLY as ROCKE_AOT_DGRAD_PPK
# variants of the plain tpf1 tap-outer binary (no base binary, no other loop):
# ROCKE_AOT_DGRAD_PP_TILE_MN. Unset = none.
CACHE_DGRAD_PP_EXTRA_TILE_MN: Tuple[int, ...] = tuple(
    int(v)
    for v in _os.environ.get("ROCKE_AOT_DGRAD_PP_TILE_MN", "").split(",")
    if v.strip()
)


def _dgrad_pp_knob_cfg(knobs, *, epilogue: str):
    """The spec kwargs of one CACHE_DGRAD_PLAIN_KNOBS set, or None."""
    d = dict(knobs)
    d.pop("@", None)
    cfg = {}
    if d.get("bpp"):
        cfg["tapk_pingpong"] = d["bpp"]
    if d.get("pps"):
        cfg["tapk_pp_sched"] = d["pps"]
    if d.get("ppe"):
        cfg["tapk_pp_epi"] = d["ppe"]
    if d.get("ppp"):
        cfg["tapk_pp_persist"] = d["ppp"]
    if d.get("ppx"):
        cfg["tapk_pp_xhalo"] = d["ppx"]
    if d.get("zt"):
        cfg["tapk_ztrim"] = d["zt"]
    if d.get("pbs"):
        cfg["tapk_pp_bslab"] = d["pbs"]
    if d.get("lxor"):
        cfg["lds_xor"] = True
        cfg["lds_k_pad"] = 0
    if d.get("kpad"):
        cfg["lds_k_pad"] = d["kpad"]
    if d.get("xcd"):
        cfg["xcd_remap"] = d["xcd"]
    if d.get("mb"):
        cfg["m_band"] = d["mb"]
    if d.get("wpe"):
        cfg["waves_per_eu"] = d["wpe"]
    if d.get("mch", 1) > 1:
        if epilogue != "cshuffle":
            return None
        cfg["cshuffle_m_chunks"] = d["mch"]
    if d.get("sk", 1) > 1:
        if epilogue != "cshuffle" or not d.get("bpp"):
            return None
        cfg["split_k"] = d["sk"]
        if d.get("sapl"):
            # lane-contiguous split-K atomic pairs (DgradConvSpec.split_atomic_pairs)
            cfg["split_atomic_pairs"] = True
    if d.get("pbx"):
        if not d.get("bpp") or epilogue != "cshuffle":
            return None
        cfg["pp_boxes"] = d["pbx"]
        if d.get("pbc"):
            cfg["pp_box_cus"] = d["pbc"]
        if d.get("pbo"):
            cfg["pp_box_order"] = d["pbo"]
    if d.get("pbd"):
        # Deterministic box split-K (DgradConvSpec.pp_box_det).
        if not d.get("pbx") or d.get("sk", 1) <= 1:
            return None
        cfg["pp_box_det"] = d["pbd"]
    if d.get("pzs"):
        if not d.get("bpp"):
            return None
        cfg["pp_zskip"] = True
    if d.get("xel"):
        # Linear dX store offsets on the dense pp epilogue.
        cfg["xh_epi_lin"] = True
    if d.get("elb"):
        # LDS-only epilogue barriers (DgradConvSpec.epi_lds_barriers): dense,
        # pp_boxes and split-K ping-pong cshuffle epilogues.
        cfg["epi_lds_barriers"] = True
    if d.get("psk"):
        # Stream-K persistent grid (DgradConvSpec.pp_streamk).
        if epilogue != "cshuffle" or not d.get("bpp"):
            return None
        cfg["pp_streamk"] = d["psk"]
        if d.get("pskm"):
            cfg["pp_sk_mode"] = d["pskm"]
    return cfg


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
# gfx950 (fp16 / bf16) implicit dgrad: the geometries that carry the variants
# beyond T's plain kernels (register-prefetch loop, 16-element A row pad, XCD
# grouped tile order, DMA-staged loop, patch split-K, tile_k 128), each with
# (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile, pipeline). They are the
# geometries whose twin won a corpus row; a patch one outside
# CACHE_DGRAD_PATCH_GEOMETRIES is built at vector width 8 only, and the
# tile_k 128 ones are added to the dgrad geometry walk by :func:`_geometries`.
CACHE_DGRAD_VARIANT_ARCHS: frozenset = frozenset({"gfx950"})
CACHE_DGRAD_VARIANT_DTYPES: Tuple[str, ...] = ("fp16", "bf16")
CACHE_DGRAD_VARIANT_GEOMETRIES: frozenset = frozenset(
    (
        (32, 64, 128, 2, 2, 16, "mem"),
        (64, 32, 128, 4, 2, 16, "mem"),
        (64, 128, 64, 2, 2, 16, "compv4"),
        (64, 128, 64, 4, 2, 16, "compv4"),
        (128, 128, 64, 2, 2, 16, "mem"),
        (128, 128, 64, 2, 2, 16, "compv4"),
        (128, 128, 64, 2, 4, 32, "compv3"),
        (128, 256, 64, 1, 4, 16, "compv4"),
        (128, 256, 64, 2, 4, 16, "compv4"),
        (128, 256, 64, 2, 8, 16, "mem"),
        (128, 256, 128, 2, 8, 16, "compv3"),
        (256, 256, 64, 4, 4, 16, "mem"),
    )
)
#: The variant geometries outside CACHE_DGRAD_PATCH_GEOMETRIES: their patch
#: dgrad is built at vector width 8 only (see :func:`_patch_vecs`).
CACHE_DGRAD_PATCH_GEOMETRIES_V8: frozenset = (
    CACHE_DGRAD_VARIANT_GEOMETRIES - CACHE_DGRAD_PATCH_GEOMETRIES
)
# Outside the variant cells (other architectures and dtypes) the patch dgrad
# keeps the base grid's width-8 geometries.
CACHE_DGRAD_PATCH_GEOMETRIES_V8_OTHER: frozenset = frozenset(
    (
        (64, 64, 64, 2, 2, 32, "compv3"),
        (64, 64, 64, 4, 2, 16, "mem"),
        (64, 128, 64, 4, 2, 16, "compv4"),
        (64, 256, 64, 1, 4, 16, "mem"),
        (64, 256, 64, 2, 2, 16, "compv3"),
        (128, 64, 64, 2, 2, 32, "mem"),
        (128, 128, 64, 4, 1, 16, "mem"),
        (128, 128, 64, 4, 2, 16, "mem"),
        (128, 256, 64, 1, 4, 16, "mem"),
    )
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
# 16-byte vectors only: the layers it serves have deep, 8-aligned channels.
CACHE_FWD_SPLIT_K_MFMA_VECS: Tuple[int, ...] = (8,)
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
# ---- wgrad K-loop variants (per arch) ----------------------------------------
# Built next to every plain (synchronous, M-outer) wgrad kernel, as extra
# binaries the benchmark ranks like any other: WgradConvSpec.prefetch_regs
# (register-prefetch K loop), lds_kpack (packed transpose-on-store) and
# sep_addr=2 (operand addresses carried across the K loop). Together they are
# the gfx942 answer to what lds_k_outer / async_dma do on gfx950, which need
# the LDS transpose read gfx942 lacks: kp2 replaces the bank-conflicting
# ds_write_b16 transpose-on-store, the prefetch overlaps a workgroup's own
# global reads with its MFMAs, and the carried addressing takes the address
# decode (magic division, stride multiplies) out of the loop.
CACHE_WGRAD_KLOOP_VARIANTS: Dict[str, Tuple[dict, ...]] = {
    "gfx942": ({"prefetch_regs": 1, "lds_kpack": 2, "sep_addr": 2},),
}
# Unsplit kernels also get the two-tiles-ahead prefetch (prefetch_regs=3):
# their K loop runs the whole reduction, long enough for a second tile in
# flight to pay for its registers. The split-K slices are short, and there
# the deeper queue only adds VGPRs.
CACHE_WGRAD_KLOOP_UNSPLIT_VARIANTS: Dict[str, Tuple[dict, ...]] = {
    "gfx942": ({"prefetch_regs": 3, "lds_kpack": 2, "sep_addr": 2},),
}
# ROCKE_AOT_WGRAD_XCD=<n> additionally builds each split-K variant with
# WgradConvSpec.xcd_remap=n (the whole-grid XCD remap), for a cache scoped to
# a device with n XCDs. The XCD count is a property of the part, not of the
# arch (gfx942 ships with 6 and with 8), so it is opt-in per cache build.
_WGRAD_XCD = int(_os.environ.get("ROCKE_AOT_WGRAD_XCD", "0") or 0)
# ROCKE_AOT_WGRAD_PFS=<list> (e.g. "1,4") additionally builds each
# register-prefetch variant (of a split-K kernel the xcd ones only, when
# ROCKE_AOT_WGRAD_XCD is set) with WgradConvSpec.pfr_sched=<v>: 1 = early issue of the next tile's
# reads, N > 1 = reads interleaved with N MFMAs each (mem pipeline only).
# The right one depends on the kernel and the shape, so it is opt-in and swept.
_WGRAD_PFS: Tuple[int, ...] = tuple(
    int(v) for v in _os.environ.get("ROCKE_AOT_WGRAD_PFS", "").split(",") if v.strip()
)
# ROCKE_AOT_WGRAD_PFS_MIN_MN=<v> limits the pfr_sched variants to tile_m >= v,
# tile_n >= v and tile_k >= 32 (the large 1-2 wave/SIMD tiles, whose MFMA
# phases are long enough to hide the interleaved reads; the M=64 tiles are not).
_WGRAD_PFS_MIN_MN = int(_os.environ.get("ROCKE_AOT_WGRAD_PFS_MIN_MN", "0") or 0)
# ROCKE_AOT_WGRAD_BSWZ=1 additionally builds each register-prefetch variant
# above (pfr_sched ones included) with WgradConvSpec.lds_bswz=1 (pad-free
# XOR-swizzled B tile; the validator rejects tiles it does not cover).
# ROCKE_AOT_WGRAD_BSWZ_MAX_M=<m> limits it to tile_m <= m: the pad it saves is
# what moves the M=64 tiles over an LDS occupancy step.
# ROCKE_AOT_WGRAD_KPL=8 doubles every k-packed register-prefetch variant above
# (pfr_sched ones included) with WgradConvSpec.kp_line=8 (line-major decode of
# the packed global reads); applied before the lds_bswz axis, so it stacks.
_WGRAD_KPL = int(_os.environ.get("ROCKE_AOT_WGRAD_KPL", "0") or 0)
# ROCKE_AOT_WGRAD_KPL_MAX_M=<m> limits it to tile_m <= m (it targets the
# M=64, C=64 wgrad tiles, whose global reads are the narrowest).
_WGRAD_KPL_MAX_M = int(_os.environ.get("ROCKE_AOT_WGRAD_KPL_MAX_M", "0") or 0)
# ROCKE_AOT_WGRAD_M64_MIN_N=<n> further limits the kp_line and lds_bswz axes
# to tile_n >= n (the M=64 problems are served by 64 x 256 tiles).
_WGRAD_M64_MIN_N = int(_os.environ.get("ROCKE_AOT_WGRAD_M64_MIN_N", "0") or 0)
# ROCKE_AOT_WGRAD_M64_MIN_M=<m>: and tile_m >= m; ROCKE_AOT_WGRAD_M64_SPLIT_ONLY=1:
# and split-K binaries only (the M=64 problems have huge reductions).
_WGRAD_M64_MIN_M = int(_os.environ.get("ROCKE_AOT_WGRAD_M64_MIN_M", "0") or 0)
_WGRAD_M64_SPLIT_ONLY = int(_os.environ.get("ROCKE_AOT_WGRAD_M64_SPLIT_ONLY", "0") or 0)
_WGRAD_BSWZ = int(_os.environ.get("ROCKE_AOT_WGRAD_BSWZ", "0") or 0)
_WGRAD_BSWZ_MAX_M = int(_os.environ.get("ROCKE_AOT_WGRAD_BSWZ_MAX_M", "0") or 0)
# ROCKE_AOT_WGRAD_BSWZ_WPE=<n> also builds each tile_k=32 lds_bswz variant with
# waves_per_eu=<n>: the pad-free tile fits 3 workgroups per CU by LDS, and the
# 16x16 kernels need the VGPR cap (<= 168) to fit them by registers too.
_WGRAD_BSWZ_WPE = int(_os.environ.get("ROCKE_AOT_WGRAD_BSWZ_WPE", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN=<X> (the filter width, 3) builds an X-window twin
# (WgradConvSpec.xwin=X, sep_addr=0) of every k-packed prefetch_regs=1 split-K
# two-stage variant above (pfr_sched ones included; xcd_remap ones only when
# ROCKE_AOT_WGRAD_XCD is set) of the tiles whose tile_n is X channel blocks.
# ROCKE_AOT_WGRAD_XWIN_TK=<k>: only tile_k == k (e.g. 32, so the sweep skips
# the 16 and 64 twins). ROCKE_AOT_WGRAD_XWIN_N384_MIN_M=<m>: also a tile_n=384 twin of the
# tile_n=256 jobs with tile_m >= m (the 256-row tiles of the C >= 256
# problems). ROCKE_AOT_WGRAD_XWIN_WPE=<n>[,<n>...] with
# ROCKE_AOT_WGRAD_XWIN_WPE_MAX_M=<m>: also a waves_per_eu=<n> copy of the twins
# with tile_m <= m (the 16x16x16 twins of the 64/128-row tiles need the VGPR
# cap for 2-3 waves/SIMD).
_WGRAD_XWIN = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN", "0") or 0)
_WGRAD_XWIN_TK = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_TK", "0") or 0)
_WGRAD_XWIN_N384_MIN_M = int(
    _os.environ.get("ROCKE_AOT_WGRAD_XWIN_N384_MIN_M", "0") or 0
)
_WGRAD_XWIN_WPE: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_WPE", "") or "").split(",")
    if v
)
_WGRAD_XWIN_WPE_MAX_M = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_WPE_MAX_M", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN_M=<m>[,<m>...]: only these tile_m;
# ROCKE_AOT_WGRAD_XWIN_CB=<c>: only channel blocks (tile_n / X) that are
# multiples of c (64: the blocks that divide the power-of-two channel counts);
# ROCKE_AOT_WGRAD_XWIN_N384_WT=<w>: the tile_n=384 twins only with
# warp_tile_m == w (32: the 16x16 ones spill at 256 rows).
_WGRAD_XWIN_M: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_M", "") or "").split(",")
    if v
)
_WGRAD_XWIN_N384_WT = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_N384_WT", "0") or 0)
_WGRAD_XWIN_CB = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_CB", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN_WSR=<r>[,<r>...] with ROCKE_AOT_WGRAD_XWIN_WSR_MIN_M=<m>:
# also a ws_replicas=<r> copy of the X-window twins (after the WPE copies)
# with tile_m >= m. Their Stage 1 atomics go to fewer scratch slabs, so the
# per-launch scratch clear and the Stage 2 fold touch r instead of 8
# dW-sized f32 slabs -- what the medium shapes (dW of 0.4-3.5 M elements at
# split 6-48) pay outside Stage 1. Default unset: no extra jobs.
_WGRAD_XWIN_WSR: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_WSR", "") or "").split(",")
    if v
)
_WGRAD_XWIN_WSR_MIN_M = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_WSR_MIN_M", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN_TK2=<k> with ROCKE_AOT_WGRAD_XWIN_TK2_MIN_M=<m> and
# ROCKE_AOT_WGRAD_XWIN_TK2_WSR=<r>: also the X-window twins at tile_k == k
# (16: one K tile per output row of a Wo=16 problem) with tile_m >= m, only
# as their waves_per_eu copies (ROCKE_AOT_WGRAD_XWIN_WPE) with ws_replicas=r.
_WGRAD_XWIN_TK2 = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_TK2", "0") or 0)
_WGRAD_XWIN_TK2_MIN_M = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_TK2_MIN_M", "0") or 0)
_WGRAD_XWIN_TK2_WSR = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_TK2_WSR", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN_MROW=<n>[,<n>...] with ROCKE_AOT_WGRAD_XWIN_MROW_MIN_M=<m>
# and ROCKE_AOT_WGRAD_XWIN_MROW_WSR=<r>: also xwin_mrow=<n> copies (K tile = n
# output rows of Wo = tile_k / n: the Wo 16 / 8 shapes) of the X-window
# twins with tile_m >= m, only of their waves_per_eu copies, with
# ws_replicas=r. Unset: no jobs.
_WGRAD_XWIN_MROW: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_MROW", "") or "").split(",")
    if v
)
_WGRAD_XWIN_MROW_MIN_M = int(
    _os.environ.get("ROCKE_AOT_WGRAD_XWIN_MROW_MIN_M", "0") or 0
)
_WGRAD_XWIN_MROW_WSR = int(_os.environ.get("ROCKE_AOT_WGRAD_XWIN_MROW_WSR", "0") or 0)
# ROCKE_AOT_WGRAD_XWIN_PP=<n>[,<n>...]: also an 8-wave block ping-pong copy
# (xwin_groups=8/waves, xwin_pp=<n>, waves_per_eu=2) of the 2-wave 64-row
# (w1x2), 4-wave 128-row and 8-wave 256-row (w4x2, one tile) xwin twins on
# 16x16 atoms (plain "mem" pipeline, no pfr_sched). Launch degrees must be
# multiples of xwin_groups (4 / 2 / 1).
# Unset: no jobs.
_WGRAD_XWIN_PP: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_PP", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_WSF=1: also a ws_fuse=1 copy (split-K reduction in the
# Stage 1 epilogue: no scratch clear, no Stage 2) of every ws_replicas=1
# one-tile-per-workgroup xwin twin made above (the WSR=1 and TK2 copies).
# Unset: no jobs.
_WGRAD_WSF = int(_os.environ.get("ROCKE_AOT_WGRAD_WSF", "0") or 0)
_WGRAD_MB_PP: Tuple[int, ...] = tuple(
    int(v) for v in (_os.environ.get("ROCKE_AOT_WGRAD_MB_PP", "") or "").split(",") if v
)
# ROCKE_AOT_WGRAD_XWIN_BQ=<v>[,<v>...]: xwin_bq=<v> twins (X window
# staged in quads, b64 transposed stores) of the xwin ping-pong copies.
_WGRAD_XWIN_BQ: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_BQ", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_XWIN_PPS=<v>[,...]: xwin_pps=<v> twins (ping-pong
# schedule variants) of the xwin ping-pong copies.
_WGRAD_XWIN_PPS: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_PPS", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_XWIN_ROT=1: xwin_rot=1 twins (plane-rotated slice
# order) of the xwin ping-pong copies (and of their BQ/AQ/PPS twins).
_WGRAD_XWIN_ROT: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_ROT", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_XWIN_KORD=1: xwin_kord=1 twins (row-fastest K order)
# of the xwin ping-pong copies (and of their BQ/AQ/PPS/ROT twins).
_WGRAD_XWIN_KORD: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_KORD", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_XWIN_TWIN_MAX_M=<m>: the BQ/AQ/PPS/ROT/KORD twins only
# for xwin ping-pong copies with tile_m <= m (default: all).
_WGRAD_XWIN_TWIN_MAX_M = int(
    _os.environ.get("ROCKE_AOT_WGRAD_XWIN_TWIN_MAX_M", "0") or 0
)
# ROCKE_AOT_WGRAD_XWIN_AQ=1: xwin_aq=1 twins (leader-only dY stores) of
# the xwin_gn=2 ping-pong copies (and of their xwin_bq twins).
_WGRAD_XWIN_AQ: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_AQ", "") or "").split(",")
    if v
)
# ROCKE_AOT_WGRAD_XWIN_KBAND=<n>[,<n>...]: also an xwin_kband=<n> copy (K
# order banded by n output rows: a split-K slice runs one band through the
# depth planes) of the multi-group ping-pong xwin copies (ROCKE_AOT_WGRAD_XWIN_PP).
_WGRAD_XWIN_KBAND: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_XWIN_KBAND", "") or "").split(",")
    if v
)


# ROCKE_AOT_WGRAD_WSS=<r>[,<r>...]: also ws_store=1 copies with ws_replicas=r
# (per-slice slabs written with plain stores: split_k <= r) of the same
# ws_replicas=1 one-tile xwin twins. Unset: no jobs.
# ROCKE_AOT_WGRAD_WSS_TILE_K=<k>: only of the twins with tile_k == k.
_WGRAD_WSS: Tuple[int, ...] = tuple(
    int(v) for v in (_os.environ.get("ROCKE_AOT_WGRAD_WSS", "") or "").split(",") if v
)
_WGRAD_WSS_TILE_K = int(_os.environ.get("ROCKE_AOT_WGRAD_WSS_TILE_K", "0") or 0)


def _wgrad_wsf_twins(variants: tuple, tile_k: int = 0) -> tuple:
    base = tuple(
        v
        for v in variants
        if v.get("ws_replicas") == 1
        and v.get("xwin_groups", 1) == 1
        and not v.get("ws_fuse")
        and not v.get("ws_store")
    )
    out = ()
    if _WGRAD_WSF:
        out = out + tuple(dict(v, ws_fuse=_WGRAD_WSF) for v in base)
    out = out + tuple(
        dict(v, ws_store=1, ws_replicas=r)
        for r in _WGRAD_WSS
        for v in base
        if not _WGRAD_WSS_TILE_K or v.get("tile_k", tile_k) == _WGRAD_WSS_TILE_K
    )
    return out


# ---- forward K-loop variants (gfx950) ---------------------------------------
# Extra forward kernels built next to the plain synchronous loop of the
# widest-vector (8 / 8 / 8) cshuffle kernels, each on its own cover of
# (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile) geometries, for every
# cached mem / compv3 / compv4 pipeline. Profiling the forward layers of the
# reference corpora with the variant built on every such configuration, each
# geometry of a cover carried the fastest kernel of at least one layer; the
# rest never did.
#
# The register-prefetch K loop (ImplicitGemmConvSpec.prefetch_global_regs).
CACHE_FWD_LOOP_VARIANT_ARCHS: Tuple[str, ...] = ("gfx950",)
CACHE_FWD_LOOP_VARIANT_DTYPES: Tuple[str, ...] = ("fp16", "bf16")
CACHE_FWD_LOOP_VARIANT_PIPELINES: Tuple[str, ...] = ("mem", "compv3", "compv4")
CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES: Tuple[
    Tuple[int, int, int, int, int, int], ...
] = (
    (16, 64, 64, 1, 2, 16),
    (32, 32, 32, 2, 1, 16),
    (32, 32, 64, 2, 2, 16),
    (64, 32, 32, 1, 2, 16),
    (64, 32, 32, 2, 1, 32),
    (64, 32, 64, 2, 1, 32),
    (64, 64, 16, 2, 1, 32),
    (64, 64, 64, 2, 2, 32),
    (64, 64, 64, 2, 4, 16),
    (64, 64, 64, 4, 2, 16),
    (64, 128, 64, 1, 4, 32),
    (64, 128, 64, 2, 2, 32),
    (64, 128, 64, 2, 4, 16),
    (64, 128, 64, 2, 4, 32),
    (64, 256, 64, 1, 4, 32),
    (64, 256, 64, 1, 8, 32),
    (128, 32, 32, 2, 1, 32),
    (128, 64, 64, 4, 1, 32),
    (128, 64, 64, 4, 2, 16),
    (128, 64, 64, 4, 2, 32),
    (128, 128, 16, 2, 2, 32),
    (128, 128, 32, 4, 2, 32),
    (128, 128, 64, 4, 2, 16),
    (128, 128, 64, 4, 2, 32),
    (128, 128, 64, 4, 4, 32),
    (128, 256, 64, 2, 8, 32),
    (128, 256, 64, 4, 4, 32),
    (256, 64, 64, 4, 2, 32),
    (256, 64, 64, 8, 1, 32),
    (256, 128, 64, 4, 1, 32),
    (256, 128, 64, 8, 2, 32),
    (256, 256, 64, 4, 4, 32),
    (256, 256, 64, 8, 2, 32),
)

# The 16-element LDS K-row pad (lds_k_pad = CACHE_FWD_WIDE_LDS_K_PAD) instead of
# the default 8: on a tile_k = 64 row the default stride bank-conflicts on the
# MFMA fragment reads. Alone, and together with the register-prefetch loop.
CACHE_FWD_WIDE_LDS_K_PAD = 16

# gfx950: the forward patch-embedding GEMM (ImplicitGemmConvSpec.patch,
# tagged ``patch``) with the XCD-grouped tile order (chiplet_swizzle), plain
# and register-prefetch loops, on these (tile_m, tile_n, tile_k, warp_m,
# warp_n, warp_tile) geometries, mem / compv4 with the cshuffle epilogue,
# vector widths 8, ungrouped: the cells that won a k == s forward row.
CACHE_FWD_PATCH_GEOMETRIES: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (16, 16, 64, 1, 1, 16),
    (32, 32, 64, 2, 2, 16),
    (32, 64, 64, 1, 4, 16),
    (64, 64, 64, 2, 2, 32),
    (64, 128, 64, 1, 4, 16),
    (128, 128, 64, 2, 2, 16),
    (128, 128, 64, 4, 4, 32),
)
CACHE_FWD_PATCH_PIPELINES: Tuple[str, ...] = ("mem", "compv4")
# gfx950: patch geometries that also get the DMA-staged two-stage K loop
# (ImplicitGemmConvSpec.dtl, mem pipeline only).
CACHE_FWD_PATCH_DTL_GEOMETRIES: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (32, 32, 64, 2, 2, 16),
    (64, 64, 64, 2, 2, 32),
    (64, 128, 64, 1, 4, 16),
)
CACHE_FWD_WIDE_LDS_K_PAD_GEOMETRIES: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (32, 64, 64, 1, 4, 16),
    (64, 64, 64, 2, 2, 16),
    (64, 64, 64, 2, 4, 16),
    (64, 64, 64, 4, 2, 16),
    (64, 256, 64, 1, 8, 16),
    (64, 256, 64, 2, 4, 16),
    (128, 32, 64, 4, 1, 16),
    (128, 64, 64, 2, 2, 16),
    (128, 64, 64, 4, 1, 16),
    (128, 64, 64, 4, 1, 32),
    (128, 64, 64, 4, 2, 16),
    (128, 128, 64, 1, 4, 16),
    (128, 128, 64, 2, 2, 16),
    (128, 128, 64, 2, 4, 16),
    (128, 128, 64, 4, 2, 16),
    (128, 256, 64, 1, 4, 16),
    (128, 256, 64, 2, 2, 16),
    (128, 256, 64, 2, 4, 16),
    (256, 64, 64, 4, 1, 16),
    (256, 64, 64, 8, 1, 16),
    (256, 128, 64, 4, 2, 16),
)
CACHE_FWD_WIDE_LDS_K_PAD_PREFETCH_GLOBAL_REGS_GEOMETRIES: Tuple[
    Tuple[int, int, int, int, int, int], ...
] = (
    (16, 16, 64, 1, 1, 16),
    (32, 32, 64, 2, 2, 16),
    (32, 64, 64, 2, 2, 16),
    (64, 32, 64, 2, 2, 16),
    (64, 32, 64, 4, 1, 16),
    (64, 64, 64, 2, 2, 16),
    (64, 64, 64, 2, 4, 16),
    (64, 64, 64, 4, 1, 16),
    (64, 64, 64, 4, 2, 16),
    (64, 128, 64, 1, 4, 16),
    (64, 128, 64, 2, 4, 16),
    (64, 128, 64, 2, 4, 32),
    (128, 64, 64, 2, 2, 16),
    (128, 64, 64, 2, 4, 16),
    (128, 64, 64, 4, 1, 16),
    (128, 64, 64, 4, 2, 16),
    (128, 64, 64, 4, 2, 32),
    (128, 64, 64, 8, 1, 16),
    (128, 128, 64, 1, 4, 16),
    (128, 128, 64, 2, 2, 16),
    (128, 128, 64, 2, 4, 16),
    (128, 128, 64, 2, 8, 16),
    (128, 128, 64, 4, 2, 16),
    (128, 128, 64, 8, 2, 16),
    (128, 256, 64, 2, 4, 16),
    (128, 256, 64, 2, 8, 16),
    (128, 256, 64, 4, 4, 16),
    (256, 64, 64, 2, 1, 16),
    (256, 64, 64, 4, 2, 16),
    (256, 64, 64, 8, 1, 16),
    (256, 128, 64, 4, 2, 16),
    (256, 128, 64, 4, 4, 16),
    (256, 128, 64, 8, 1, 16),
    (256, 256, 64, 2, 4, 16),
    (256, 256, 64, 2, 8, 16),
    (256, 256, 64, 4, 4, 16),
)

# (gfx950): deep-K forward geometries (tile_k 256 / 512, the third field) of the
# register-prefetch loop with the 16-element LDS K-row pad. A small-M GEMM (a patch
# embedding: a few hundred output rows, K = Y*X*C in the thousands) runs its K loop as a
# chain of global load round trips with few CTAs; a tile_k 256 / 512 trip carries four /
# eight times the bytes of a tile_k 64 trip for the same latency, so the chain is four /
# eight times shorter. Reached through the label path (job_for_identity) only: the sweep grid
# (_geometries) does not walk them.
CACHE_FWD_DEEP_K_GEOMETRIES: Tuple[Tuple[int, int, int, int, int, int], ...] = (
    (64, 64, 256, 2, 4, 16),
    (64, 64, 512, 4, 4, 16),
)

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
_TILE_MN = CACHE_TILE_MN
_TILE_K = CACHE_TILE_K
_WARP_MN = CACHE_WARP_MN
_WGRAD_EXTRA_TILE_MN = CACHE_WGRAD_EXTRA_TILE_MN
_WGRAD_EXTRA_WARP_MN = CACHE_WGRAD_EXTRA_WARP_MN
_WARP_TILE_MN = CACHE_WARP_TILE_MN
_MAX_ACC_REGS = CACHE_MAX_ACC_REGS
# ROCKE_AOT_VECS (e.g. "8") narrows the vector widths a scoped cache builds:
# --run-from-cache only offers the widest widths a problem admits unless
# --all-vector-sizes, so a cache for known shapes needs no narrower ones.
_VECS = (
    tuple(int(v) for v in _os.environ.get("ROCKE_AOT_VECS", "").split(",") if v.strip())
    or CACHE_VECS
)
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
    if direction == "dgrad" and CACHE_DGRAD_PP_EXTRA_TILE_MN:
        return (
            tuple(sorted(set(_TILE_MN) | set(CACHE_DGRAD_PP_EXTRA_TILE_MN))),
            _WARP_MN,
        )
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
    if direction == "dgrad" and mma_family == "mma" and da == db:
        # The tile_k 128 variant geometries (half the K-loop barriers on
        # small-M strided / patch dgrads), outside the tile_k grid.
        for key in sorted(CACHE_DGRAD_VARIANT_GEOMETRIES):
            tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline = key
            if tile_k == 128 and _is_variant_geometry(key, target.gfx, da):
                atom = target.mma.select_largest_k(
                    family=mma_family,
                    a_dtype=da,
                    b_dtype=db,
                    c_dtype="fp32",
                    m=wt,
                    n=wt,
                )
                if atom is not None and tile_k % atom.k == 0:
                    yield tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, "cshuffle", atom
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


# XCD-contiguous tile orders (ImplicitGemmConvSpec.xcd_remap) built per arch:
# the XCD count is baked into the binary, and one gfx target spans parts with
# different counts (gfx942 parts have 6 or 8 XCDs), so each
# count is its own binary and the sweep picks one per device. Built only on
# the uniform_k_decode + reg_prefetch=1 loop -- the loop the large-spatial 3-D
# shapes use -- so the grid grows by two kernels per geometry rather than
# doubling.
CACHE_FWD_XCD_REMAP: Dict[str, Tuple[int, ...]] = {"gfx942": (6, 8)}

# Archs whose 3-D forward grid takes the K-loop variants below (prefetch_regs,
# reg_prefetch, uniform_k_decode, lds_xor, xcd_remap, uk_tap_fast and the opt-in
# scheduling and ping-pong loops). Every other arch, and the 2-D grid of every
# arch, builds the plain, unroll_k and (on "mem") async_dma loops only, the grid
# the packaged AOT forward instances model (builders/common/convolution_forward.py).
CACHE_FWD_KLOOP_ARCHS: Tuple[str, ...] = ("gfx942",)


def _fwd_k_loops(
    pipeline: str, arch: Optional[str] = None, is_3d: bool = True
) -> List[dict]:
    """K-loop driver kwargs emitted per forward geometry.

    async_dma replaces the K-loop driver entirely and ignores the pipeline
    string, so it is only emitted once per geometry instead of as identical
    binaries under different pipeline labels.

    The register-staged prefetch loop (``prefetch_regs``,
    :data:`CACHE_FWD_PREFETCH_REGS`) is built on both sync drivers:
    single-buffered and, with ``unroll_k``, ping-pong. These and the plain
    loops also get the split-K and ``split_addr_k_decode`` variants
    (:func:`_fwd_small_spatial_variants`).

    ``reg_prefetch`` (the next tile's global reads in flight across the
    MFMAs; one or two LDS buffers) and ``uniform_k_decode`` (per-tile filter-tap
    decode, with the plain loop kept as the fallback for cpg % tile_k != 0)
    are built on the wave64 MFMA pipelines, alone and together.

    Only for 3-D capabilities (``is_3d``) on :data:`CACHE_FWD_KLOOP_ARCHS`;
    other archs and 2-D capabilities get the plain and ``unroll_k`` loops and,
    on "mem", ``async_dma``.
    """
    if arch not in CACHE_FWD_KLOOP_ARCHS or not is_3d:
        base = [dict(unroll_k=unroll, async_dma=False) for unroll in (False, True)]
        if pipeline == "mem":
            base.append(dict(unroll_k=False, async_dma=True))
        return base
    k_loops = [
        dict(
            unroll_k=unroll,
            async_dma=False,
            **({"prefetch_regs": True} if pfr else {}),
        )
        for pfr in CACHE_FWD_PREFETCH_REGS
        for unroll in (False, True)
    ]
    if pipeline == "mem":
        k_loops.append(dict(unroll_k=False, async_dma=True))
    if pipeline != "wavelet":
        for ukd, rpf in ((False, 1), (False, 2), (True, 0), (True, 1), (True, 2)):
            k_loops.append(
                dict(
                    unroll_k=False,
                    async_dma=False,
                    uniform_k_decode=ukd,
                    reg_prefetch=rpf,
                )
            )
        # The same loop on XOR-swizzled, unpadded A/B LDS tiles (lds_xor;
        # the validator drops tile_k < 32): the saved pad is what lets a
        # 128x128x64 tile run two workgroups per CU.
        k_loops.append(
            dict(
                unroll_k=False,
                async_dma=False,
                uniform_k_decode=True,
                reg_prefetch=1,
                lds_xor=True,
            )
        )
        for xcds in CACHE_FWD_XCD_REMAP.get(arch, ()):
            for lx in (False, True):
                k_loops.append(
                    dict(
                        unroll_k=False,
                        async_dma=False,
                        uniform_k_decode=True,
                        reg_prefetch=1,
                        xcd_remap=xcds,
                        lds_xor=lx,
                    )
                )
        # The tap-fastest order of the same loops (uk_tap_fast; 3-D only, the
        # validator drops it for 2-D): lds_xor, launch and XCD orders.
        for xcds in (0,) + tuple(CACHE_FWD_XCD_REMAP.get(arch, ())):
            k_loops.append(
                dict(
                    unroll_k=False,
                    async_dma=False,
                    uniform_k_decode=True,
                    reg_prefetch=1,
                    xcd_remap=xcds,
                    lds_xor=True,
                    uk_tap_fast=True,
                )
            )
        # Opt-in (ROCKE_AOT_FWD_ADIR=1): the same loop with the A operand
        # loaded straight into the MFMA registers (a_direct), on padded and
        # XOR-swizzled B tiles, in launch and XCD-contiguous orders.
        if _os.environ.get("ROCKE_AOT_FWD_ADIR", "0") not in ("", "0"):
            for xcds in (0,) + tuple(CACHE_FWD_XCD_REMAP.get(arch, ())):
                for lx in (False, True):
                    k_loops.append(
                        dict(
                            unroll_k=False,
                            async_dma=False,
                            uniform_k_decode=True,
                            reg_prefetch=1,
                            lds_xor=lx,
                            xcd_remap=xcds,
                            a_direct=True,
                        )
                    )
    return _fwd_sched_k_loops(k_loops) + _fwd_pingpong_k_loops(k_loops, pipeline)


# Opt-in 8-wave block ping-pong K loops (ImplicitGemmConvSpec.rpf_pingpong),
# ROCKE_AOT_FWD_PP="p<mode>[m<pre>][s<prio>][v<vmi>][w<wpe>][b],..." (e.g. "p4,p5v4b"; b = pp_b_double):
# each token is built on every plain uniform_k_decode + reg_prefetch=1 lds_xor
# loop (any tap order / XCD order / split) with k-packed reads and without the
# per-tap bounds checks (lds_kpack_read + uk_nopad), pp_pre_mfma <pre>,
# rpf_setprio <prio>, vmem_interleave <vmi> (pp5) and waves_per_eu <wpe>, on the pipelines of
# ROCKE_AOT_FWD_PP_PIPES (default "mem": the loop emits no scheduler hints, so
# compv3/compv4 would only rebuild it) and only on the geometries of
# ROCKE_AOT_FWD_PP_SCOPE ("<M>x<N>x<K>[w<wm>x<wn>][a<atom>],...", required).
_FWD_PP_RE = re.compile(r"^p([145])(?:m(\d+))?(?:s([0-3]))?(?:v(\d))?(?:w(\d))?(b)?$")
_FWD_PP_PLAIN_OFF = (
    "lds_ahead",
    "defer_mfma",
    "vmem_interleave",
    "rpf_fetch_late",
    "rpf_lds_barrier",
    "a_direct",
    "uk_xhalo",
    "uk_chunk_group",
    "lds_kpack_read",
    "uk_nopad",
    "rpf_setprio",
    "waves_per_eu",
    "defer_mfma_per_write",
    "xh_dpp",
)


def _fwd_pp_variants() -> Tuple[dict, ...]:
    out = []
    for tok in _os.environ.get("ROCKE_AOT_FWD_PP", "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = _FWD_PP_RE.match(tok)
        if m is None:
            raise ValueError(
                f"ROCKE_AOT_FWD_PP: {tok!r} is not p<1|4|5>[m<n>][s<0-3>][v<n>][w<n>][b]"
            )
        v = dict(rpf_pingpong=int(m.group(1)), lds_kpack_read=True, uk_nopad=True)
        if m.group(2) and int(m.group(2)):
            v["pp_pre_mfma"] = int(m.group(2))
        if m.group(3) and int(m.group(3)):
            v["rpf_setprio"] = int(m.group(3))
        if m.group(4):
            v["vmem_interleave"] = int(m.group(4))
        if m.group(5):
            v["waves_per_eu"] = int(m.group(5))
        if m.group(6):
            v["pp_b_double"] = True
        if v not in out:
            out.append(v)
    return tuple(out)


def _fwd_pp_scope() -> List[Tuple[int, ...]]:
    raw = _os.environ.get("ROCKE_AOT_FWD_PP_SCOPE", "").strip()
    out = []
    for tok in (t.strip() for t in raw.split(",")):
        if not tok:
            continue
        m = _FWD_KLOOP_SCOPE_RE.match(tok)
        if m is None:
            raise ValueError(f"ROCKE_AOT_FWD_PP_SCOPE: {tok!r} is not MxNxK[wAxB][aT]")
        out.append(tuple(int(g) if g else 0 for g in m.groups()))
    return out


def _fwd_pp_geometry_in_scope(
    tm: int, tn: int, tk: int, wm: int, wn: int, wt: int
) -> bool:
    for m_, n_, k_, wm_, wn_, a_ in _fwd_pp_scope():
        if (
            (m_, n_, k_) == (tm, tn, tk)
            and (not wm_ or (wm_, wn_) == (wm, wn))
            and (not a_ or a_ == wt)
        ):
            return True
    return False


def _fwd_pingpong_k_loops(k_loops: List[dict], pipeline: str) -> List[dict]:
    variants = _fwd_pp_variants()
    pipes = _os.environ.get("ROCKE_AOT_FWD_PP_PIPES", "mem").split(",")
    if not variants or pipeline not in pipes:
        return []
    out = []
    for kl in k_loops:
        if not (
            kl.get("uniform_k_decode")
            and kl.get("reg_prefetch") == 1
            and kl.get("lds_xor")
        ) or any(kl.get(k) for k in _FWD_PP_PLAIN_OFF):
            continue
        for v in variants:
            d = dict(kl, **v)
            if d not in out:
                out.append(d)
    # ROCKE_AOT_FWD_PP_MCH=2[,4]: the ping-pong loops also with the C tile
    # staged in m-chunks (cshuffle_m_chunks; built only where the C tile
    # does not fit the LDS, see _fwd_kloop_in_scope), with the row-keyed
    # swizzle when ROCKE_AOT_FWD_PP_MCH_LXRK=1.
    _mch = [
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_PP_MCH", "").split(",")
        if t.strip()
    ]
    _mx = _os.environ.get("ROCKE_AOT_FWD_PP_MCH_LXRK", "0") not in ("", "0")
    out = out + [
        dict(d, cshuffle_m_chunks=m, **({"lds_xor_rowkey": True} if _mx else {}))
        for m in _mch
        for d in out
        if not d.get("pp_b_double")
    ]
    # ROCKE_AOT_FWD_ESF=1: the ping-pong loops also with the constant-step
    # in-bounds cshuffle store (epi_store_fast).
    if _os.environ.get("ROCKE_AOT_FWD_ESF", "0") not in ("", "0"):
        out = out + [
            dict(d, epi_store_fast=True) for d in out if not d.get("cshuffle_m_chunks")
        ]
    # ROCKE_AOT_FWD_PP_CG=2[,4]: the tap-fastest ping-pong loops also with the
    # channel chunks grouped (uk_chunk_group; split binaries need uk_nopad).
    for g in (
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_PP_CG", "").split(",")
        if t.strip()
    ):
        out = out + [
            dict(d, uk_chunk_group=g)
            for d in out
            if d.get("uk_tap_fast")
            and not d.get("uk_chunk_group")
            and not d.get("uk_xhalo")
        ]
    # ROCKE_AOT_FWD_PSF=3[,4]: the pp5 loops also with their global reads
    # split between [mem A] and [compute B] (pp_split_fetch).
    for n in (
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_PSF", "").split(",") if t.strip()
    ):
        out = out + [
            dict(d, pp_split_fetch=n)
            for d in out
            if d.get("rpf_pingpong") == 5
            and not d.get("uk_xhalo")
            and not d.get("pp_split_fetch")
        ]
    # ROCKE_AOT_FWD_FBSE=1: the variants the two axes above add
    # (pp_split_fetch / uk_chunk_group) skip the empty fallback loop's
    # prologue (fb_skip_empty).
    if _os.environ.get("ROCKE_AOT_FWD_FBSE", "0") not in ("", "0"):
        out = [
            (
                dict(d, fb_skip_empty=True)
                if d.get("pp_split_fetch") or d.get("uk_chunk_group")
                else d
            )
            for d in out
        ]
    # ROCKE_AOT_FWD_ELB=1: ... and LDS-only epilogue barriers (epi_lds_barriers).
    if _os.environ.get("ROCKE_AOT_FWD_ELB", "0") not in ("", "0"):
        out = [
            (
                dict(d, epi_lds_barriers=True)
                if d.get("pp_split_fetch") or d.get("uk_chunk_group")
                else d
            )
            for d in out
        ]
    # ROCKE_AOT_FWD_XSUB=32[,..]: the pp5 loops (no pp_b_double) also as the
    # x-halo sub-tile ping-pong (xh_subtile) staging tile_m + n pixels.
    for n in (
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_XSUB", "").split(",")
        if t.strip()
    ):
        out = out + [
            dict(d, uk_xhalo=n, uk_nopad=False, xh_subtile=True)
            for d in out
            if d.get("rpf_pingpong") == 5
            and not d.get("pp_b_double")
            and not d.get("uk_xhalo")
        ]
    return out


# Opt-in forward K-loop scheduling variants (ImplicitGemmConvSpec.lds_ahead /
# defer_mfma / vmem_interleave / rpf_setprio), as
# comma-separated ``a<ahead>d<defer>v<interleave>[p<prio>]`` tokens (ahead: 0
# off, 1 lds_ahead), e.g. ``ROCKE_AOT_FWD_SCHED=a1d1v2,a1d1v4p1``: each
# triple is built, besides the unscheduled loop, on every reg_prefetch=1 loop
# and (when it defers nothing) every single-buffer prefetch_regs and
# uniform_k_decode + reg_prefetch=2 (ping-pong) loop; the
# validator drops the combinations a loop or pipeline does not implement
# (vmem_interleave needs compv3/compv4). Unset: none (the default grid).
# ROCKE_AOT_FWD_LXOR=1 adds the XOR-swizzled unpadded LDS tiles (lds_xor) to
# the single-buffer prefetch_regs loops (the small-spatial split-K family)
# and the uniform_k_decode ping-pong loop (two 16 KB tile_k=32 buffers).
_FWD_SCHED_RE = re.compile(r"^a([01])d(\d+)v(\d+)(?:p([0-3]))?$")


def _fwd_sched_variants() -> Tuple[dict, ...]:
    out = []
    for tok in _os.environ.get("ROCKE_AOT_FWD_SCHED", "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        m = _FWD_SCHED_RE.match(tok)
        if m is None:
            raise ValueError(
                f"ROCKE_AOT_FWD_SCHED: {tok!r} is not a<0|1>d<n>v<n>[p<1-3>] "
                f"(e.g. a1d1v2, a1d1v4p1)"
            )
        lah, dfr, vmi = int(m.group(1)), int(m.group(2)), int(m.group(3))
        prio = int(m.group(4) or 0)
        v = {}
        if lah == 1:
            v["lds_ahead"] = True
        if prio:
            v["rpf_setprio"] = prio
        if dfr:
            v["defer_mfma"] = dfr
        if vmi:
            v["vmem_interleave"] = vmi
        if v and v not in out:
            out.append(v)
    return tuple(out)


# The opt-in K-loop knobs below (x-halo, k-packed reads, chunk groups, LDS-only
# barriers, late fetch, DPP shift, occupancy target): with
# ROCKE_AOT_FWD_KLOOP_SCOPE="<M>x<N>x<K>[w<wm>x<wn>][a<atom>],..." (e.g.
# "256x64x32w4x1a16") a K loop carrying any of them is only built on those
# geometries, and with ROCKE_AOT_FWD_KLOOP_XCD="6" only in those tile orders, so a
# cache can carry them on chosen geometries without multiplying the whole grid.
_FWD_KLOOP_KNOBS = (
    "uk_xhalo",
    "lds_kpack_read",
    "uk_chunk_group",
    "rpf_lds_barrier",
    "rpf_fetch_late",
    "xh_dpp",
    "waves_per_eu",
    "rpf_setprio",
    "xh_wait_smem",
    "lds_xor_rowkey",
    "epi_quad_xpose",
    "no_agpr",
    "m_band",
    "xh_stride_m",
    "fxh_dma",
    "xh_yring",
    "xh_pad",
)
_FWD_KLOOP_SCOPE_RE = re.compile(r"^(\d+)x(\d+)x(\d+)(?:w(\d+)x(\d+))?(?:a(\d+))?$")


def _fwd_kloop_scope() -> Optional[List[Tuple[int, ...]]]:
    raw = _os.environ.get("ROCKE_AOT_FWD_KLOOP_SCOPE", "").strip()
    if not raw:
        return None
    out = []
    for tok in raw.split(","):
        m = _FWD_KLOOP_SCOPE_RE.match(tok.strip())
        if m is None:
            raise ValueError(
                f"ROCKE_AOT_FWD_KLOOP_SCOPE: {tok!r} is not MxNxK[wAxB][aT]"
            )
        out.append(tuple(int(g) if g else 0 for g in m.groups()))
    return out


# The opt-in K-loop knobs ROCKE_AOT_FWD_KLOOP_SCOPE confines: the _FWD_KLOOP_KNOBS, plus
# the scheduling knobs (ROCKE_AOT_FWD_SCHED) and uk_nopad. (ukd split-K and
# split_tail are confined by _fwd_job_variants on the same scope.)
_FWD_SCOPED_KNOBS = _FWD_KLOOP_KNOBS + (
    "lds_ahead",
    "defer_mfma",
    "vmem_interleave",
    "uk_nopad",
    "defer_mfma_per_write",
)


def _fwd_kloop_in_scope(
    kloop: dict, tm: int, tn: int, tk: int, wm: int, wn: int, wt: int
) -> bool:
    if kloop.get("cshuffle_m_chunks", 1) > 1 and tm * tn * 2 <= 65536:
        # (ROCKE_AOT_FWD_PP_MCH) m-chunks only where the bf16 C tile does not
        # fit the LDS.
        return False
    if kloop.get("rpf_pingpong"):
        # The ping-pong loops have their own scope (ROCKE_AOT_FWD_PP_SCOPE).
        return _fwd_pp_geometry_in_scope(tm, tn, tk, wm, wn, wt)
    if not _os.environ.get("ROCKE_AOT_FWD_KLOOP_SCOPE", "").strip():
        # No scope set: every geometry is in it.
        return True
    if not any(kloop.get(k) for k in _FWD_SCOPED_KNOBS):
        return True
    return _fwd_kloop_geometry_in_scope(tm, tn, tk, wm, wn, wt)


def _fwd_kloop_geometry_in_scope(
    tm: int, tn: int, tk: int, wm: int, wn: int, wt: int
) -> bool:
    """Whether a geometry is in ROCKE_AOT_FWD_KLOOP_SCOPE (unset: every one)."""
    scope = _fwd_kloop_scope()
    if scope is None:
        return True
    for m_, n_, k_, wm_, wn_, a_ in scope:
        if (
            (m_, n_, k_) == (tm, tn, tk)
            and (not wm_ or (wm_, wn_) == (wm, wn))
            and (not a_ or a_ == wt)
        ):
            return True
    return False


def _fwd_sched_k_loops(k_loops: List[dict]) -> List[dict]:
    """``k_loops`` plus the opt-in lds_xor and scheduling variants (see
    :func:`_fwd_sched_variants`)."""

    def pfr_single(kl: dict) -> bool:
        return bool(kl.get("prefetch_regs")) and not kl.get("unroll_k")

    def ukd_rpf2(kl: dict) -> bool:
        return bool(kl.get("uniform_k_decode")) and kl.get("reg_prefetch") == 2

    if _os.environ.get("ROCKE_AOT_FWD_LXOR", "0") not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, lds_xor=True)
            for kl in k_loops
            if (pfr_single(kl) or ukd_rpf2(kl)) and not kl.get("lds_xor")
        ]
    # ROCKE_AOT_FWD_CG=2[,4]: the tap-fastest loops with the channel chunks
    # grouped (uk_chunk_group).
    for g in (
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_CG", "").split(",") if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, uk_chunk_group=g)
            for kl in k_loops
            if kl.get("uk_tap_fast") and not kl.get("uk_chunk_group")
        ]
    # ROCKE_AOT_FWD_LBAR=1: LDS-only barriers (rpf_lds_barrier) on the
    # reg_prefetch=1 loops.
    if _os.environ.get("ROCKE_AOT_FWD_LBAR", "0") not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, rpf_lds_barrier=True)
            for kl in k_loops
            if kl.get("reg_prefetch") == 1
        ]
    # ROCKE_AOT_FWD_FLATE=1: the next tile's global reads behind the first LDS
    # fragment reads (rpf_fetch_late) on the reg_prefetch=1 loops.
    if _os.environ.get("ROCKE_AOT_FWD_FLATE", "0") not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, rpf_fetch_late=True)
            for kl in k_loops
            if kl.get("reg_prefetch") == 1
        ]
    # ROCKE_AOT_FWD_XHALO=4[,8]: the x-halo input reuse (uk_xhalo = the
    # staged range's rows past tile_m) on the 3-D lds_xor uniform_k_decode +
    # reg_prefetch=1 loops.
    for xh in (
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_XHALO", "").split(",")
        if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, uk_xhalo=xh)
            for kl in k_loops
            if kl.get("lds_xor")
            and kl.get("uniform_k_decode")
            and kl.get("reg_prefetch") == 1
            and not kl.get("a_direct")
            and not kl.get("uk_xhalo")
            and not kl.get("rpf_fetch_late")
        ]
    # ROCKE_AOT_FWD_XWS=1: every x-halo loop with the scalar loads retired
    # before it (xh_wait_smem; partial lgkmcnt waits in its body).
    # ROCKE_AOT_FWD_XWS=only: in place of the loops without it.
    _xws = _os.environ.get("ROCKE_AOT_FWD_XWS", "0")
    if _xws == "only":
        k_loops = [
            dict(kl, xh_wait_smem=True) if kl.get("uk_xhalo") else kl for kl in k_loops
        ]
    elif _xws not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, xh_wait_smem=True) for kl in k_loops if kl.get("uk_xhalo")
        ]
    # ROCKE_AOT_FWD_EQX=<n>[n][,...]: the x-halo loops also with the register-only
    # epi_quad_xpose=<n> store, a trailing "n" adding no_agpr (accumulators in
    # arch VGPRs) (=only:...: in place of the cshuffle store); jobs the store
    # does not apply to (split-K, 32x32 atom) are rejected.
    _eqx = _os.environ.get("ROCKE_AOT_FWD_EQX", "").strip()
    if _eqx:
        _only = _eqx.startswith("only:")
        _toks = [t.strip() for t in _eqx.split(":")[-1].split(",") if t.strip()]
        _vs = [
            dict(
                epi_quad_xpose=int(t.rstrip("n")),
                **({"no_agpr": True} if t.endswith("n") else {}),
            )
            for t in _toks
        ]
        _xh = [dict(kl, **v) for kl in k_loops if kl.get("uk_xhalo") for v in _vs]
        k_loops = (
            [kl for kl in k_loops if not kl.get("uk_xhalo")] if _only else k_loops
        ) + _xh
    # ROCKE_AOT_FWD_MB=<n>[,...]: those register-store (epi_quad_xpose) x-halo
    # loops also with the output-plane band tile order m_band=<n> (needs
    # xcd_remap; the jobs without it are rejected).
    for _mb in (
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_MB", "").split(",") if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, m_band=_mb)
            for kl in k_loops
            if kl.get("uk_xhalo") and kl.get("epi_quad_xpose") and not kl.get("m_band")
        ]
    # ROCKE_AOT_FWD_XSM=1: those register-store (epi_quad_xpose 3/4) x-halo
    # loops also with M-strided wave rows (xh_stride_m).
    if _os.environ.get("ROCKE_AOT_FWD_XSM", "").strip() == "1":
        k_loops = k_loops + [
            dict(kl, xh_stride_m=True)
            for kl in k_loops
            if kl.get("uk_xhalo")
            and kl.get("epi_quad_xpose") in (3, 4)
            and not kl.get("xh_dpp")
            and not kl.get("xh_stride_m")
        ]
    # ROCKE_AOT_FWD_XH_VMI=2[,4]: those (xh_wait_smem) x-halo loops also with
    # the next tile's global reads spread over the first tap's MFMAs
    # (vmem_interleave, any pipeline).
    for vi in (
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_XH_VMI", "").split(",")
        if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, vmem_interleave=vi)
            for kl in k_loops
            if kl.get("xh_wait_smem") and not kl.get("vmem_interleave")
        ]
    # ROCKE_AOT_FWD_XDPP=1: the x-halo loops with DPP-shifted A fragments
    # (xh_dpp).
    if _os.environ.get("ROCKE_AOT_FWD_XDPP", "0") not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, xh_dpp=True) for kl in k_loops if kl.get("uk_xhalo")
        ]
    # ROCKE_AOT_FWD_PRIO=1[,2]: s_setprio over the load issue + MFMA phase of
    # the reg_prefetch=1 loops (rpf_setprio).
    for pr in (
        int(t)
        for t in _os.environ.get("ROCKE_AOT_FWD_PRIO", "").split(",")
        if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, rpf_setprio=pr)
            for kl in k_loops
            if kl.get("reg_prefetch") == 1
            and not kl.get("rpf_setprio")
            and not kl.get("a_direct")
        ]
    # ROCKE_AOT_FWD_KPRD=1: k-packed 16-byte LDS fragment reads
    # (lds_kpack_read) on every lds_xor uniform_k_decode / reg_prefetch loop.
    if _os.environ.get("ROCKE_AOT_FWD_KPRD", "0") not in ("", "0"):
        k_loops = k_loops + [
            dict(kl, lds_kpack_read=True)
            for kl in k_loops
            if kl.get("lds_xor")
            and (kl.get("uniform_k_decode") or kl.get("reg_prefetch"))
            and not kl.get("a_direct")
        ]
    # ROCKE_AOT_FWD_LXRK=1|only: the k-packed x-halo loops also (only) with the
    # row-keyed LDS swizzle (lds_xor_rowkey; the x-halo geometries are tile_k 32).
    _lxrk = _os.environ.get("ROCKE_AOT_FWD_LXRK", "0")
    if _lxrk not in ("", "0"):
        _xk = [
            dict(kl, lds_xor_rowkey=True)
            for kl in k_loops
            if kl.get("uk_xhalo") and kl.get("lds_kpack_read")
        ]
        if _lxrk == "only":
            k_loops = [
                kl
                for kl in k_loops
                if not (kl.get("uk_xhalo") and kl.get("lds_kpack_read"))
            ]
        k_loops = k_loops + _xk
    # ROCKE_AOT_FWD_WPE=3[,4]: the reg_prefetch=1 lds_xor loops with an
    # occupancy target (waves_per_eu), e.g. to hold a 126-VGPR 8-wave tile
    # at 4 waves/SIMD once k-packed reads add registers.
    for w in (
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_WPE", "").split(",") if t.strip()
    ):
        k_loops = k_loops + [
            dict(kl, waves_per_eu=w)
            for kl in k_loops
            if kl.get("reg_prefetch") == 1
            and kl.get("lds_xor")
            and not kl.get("waves_per_eu")
        ]
    xcds = _os.environ.get("ROCKE_AOT_FWD_KLOOP_XCD", "").strip()
    if xcds:
        keep = {int(t) for t in xcds.split(",") if t.strip()}
        k_loops = [
            kl
            for kl in k_loops
            if not any(kl.get(k) for k in _FWD_KLOOP_KNOBS)
            or kl.get("xcd_remap", 0) in keep
        ]
    sched = _fwd_sched_variants()
    if not sched:
        return _fwd_xpd_k_loops(_fwd_fxd_k_loops(_fwd_nopad_k_loops(k_loops)))
    extra = []
    for kl in k_loops:
        rpf1 = kl.get("reg_prefetch") == 1
        if not (rpf1 or pfr_single(kl) or ukd_rpf2(kl)):
            continue
        for v in sched:
            if v.get("defer_mfma") and not rpf1:
                continue
            # vmem_interleave on the x-halo loop is its own axis
            # (ROCKE_AOT_FWD_XH_VMI), so the sched sets keep their grid.
            if v.get("vmem_interleave") and kl.get("uk_xhalo"):
                continue
            extra.append(dict(kl, **v))
    # ROCKE_AOT_FWD_DPW=1[,3]: the defer_mfma loops also with that many MFMAs
    # per deferred ds_write (defer_mfma_per_write; rpf1, not x-halo).
    for dpw in (
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_DPW", "").split(",") if t.strip()
    ):
        extra = extra + [
            dict(kl, defer_mfma_per_write=dpw)
            for kl in extra
            if kl.get("defer_mfma")
            and kl.get("reg_prefetch") == 1
            and not kl.get("uk_xhalo")
            and not kl.get("defer_mfma_per_write")
        ]
    return _fwd_xpd_k_loops(
        _fwd_xyr_k_loops(_fwd_fxd_k_loops(_fwd_nopad_k_loops(k_loops + extra)))
    )


def _fwd_fxd_k_loops(k_loops: List[dict]) -> List[dict]:
    """``ROCKE_AOT_FWD_FXD=<n>[,...]``: every xh_stride_m k-packed x-halo loop
    also with direct-to-LDS staging ``fxh_dma=<n>`` (its own schedule: no
    defer_mfma / vmem_interleave twins). Adds variants only."""
    vals = [
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_FXD", "").split(",") if t.strip()
    ]
    if not vals:
        return k_loops
    seen = {tuple(sorted(kl.items())) for kl in k_loops}
    out = list(k_loops)
    for kl in k_loops:
        # Scoped to the x-halo variants' knob set (xh_wait_smem, row-keyed
        # lds_xor, eqx4); lds_ahead / uk_nopad twins would build identical loops.
        if not (
            kl.get("uk_xhalo")
            and kl.get("xh_stride_m")
            and kl.get("lds_kpack_read")
            and kl.get("xh_wait_smem")
            and kl.get("lds_xor_rowkey")
            and kl.get("epi_quad_xpose") == 4
            and not kl.get("lds_ahead")
            and not kl.get("uk_nopad")
            and not kl.get("fxh_dma")
        ):
            continue
        for v in vals:
            nk = dict(kl, fxh_dma=v, defer_mfma=0, vmem_interleave=0)
            key = tuple(sorted(nk.items()))
            if key not in seen:
                seen.add(key)
                out.append(nk)
    return out


def _fwd_xyr_k_loops(k_loops: List[dict]) -> List[dict]:
    """``ROCKE_AOT_FWD_XYR=<n>[,...]``: every wave-private fxd x-halo loop
    (fxh_dma >= 1000) also as the tapf input-row ring ``xh_yring=<n>``
    (uk_tap_fast, no chunk groups). Adds variants only."""
    vals = [
        int(t) for t in _os.environ.get("ROCKE_AOT_FWD_XYR", "").split(",") if t.strip()
    ]
    if not vals:
        return k_loops
    seen = {tuple(sorted(kl.items())) for kl in k_loops}
    out = list(k_loops)
    for kl in k_loops:
        if not (kl.get("fxh_dma", 0) >= 1000 and not kl.get("xh_yring")):
            continue
        for v in vals:
            nk = dict(kl, xh_yring=v, uk_tap_fast=True)
            nk.pop("uk_chunk_group", None)
            key = tuple(sorted(nk.items()))
            if key not in seen:
                seen.add(key)
                out.append(nk)
    return out


def _fwd_xpd_k_loops(k_loops: List[dict]) -> List[dict]:
    """``ROCKE_AOT_FWD_XPD=1``: every wave-private fxd x-halo loop (fxh_dma >=
    1000, incl. the xh_yring ones) also with the padded-input masking
    ``xh_pad`` (serves padded problems in the x-halo loop). Adds variants only."""
    if _os.environ.get("ROCKE_AOT_FWD_XPD", "0") in ("", "0"):
        return k_loops
    seen = {tuple(sorted(kl.items())) for kl in k_loops}
    out = list(k_loops)
    for kl in k_loops:
        if not (kl.get("fxh_dma", 0) >= 1000 and not kl.get("xh_pad")):
            continue
        nk = dict(kl, xh_pad=True)
        key = tuple(sorted(nk.items()))
        if key not in seen:
            seen.add(key)
            out.append(nk)
    return out


def _fwd_nopad_k_loops(k_loops: List[dict]) -> List[dict]:
    """``ROCKE_AOT_FWD_NOPAD=1``: every uniform_k_decode loop also without
    its per-tap bounds checks (``uk_nopad``; serves unpadded problems)."""
    if _os.environ.get("ROCKE_AOT_FWD_NOPAD", "0") in ("", "0"):
        return k_loops
    return k_loops + [
        dict(kl, uk_nopad=True)
        for kl in k_loops
        if kl.get("uniform_k_decode") and not kl.get("a_direct")
    ]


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
    cshuffle kernel stores at the X width, except a packed 16-bit split-K
    atomic on an arch listed in ``CACHE_WGRAD_ATOMIC_VEC_C``.
    """
    if epilogue == "default":
        return 1
    vc = CACHE_WGRAD_ATOMIC_VEC_C.get(arch)
    if vc and split_k > 1 and not two_stage and dtype_d in ("fp16", "bf16"):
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
    arch, wave_size, vec_a, vec_bc, pipeline, epilogue, caps, geometry
) -> Tuple[int, ...]:
    """Split-K degrees a dgrad configuration is also built with.

    ``geometry`` is ``(tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile)``:
    wave64 MFMA, the runtime-stride (tilde) binary, the widest vectors and the
    cshuffle epilogue, on the ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover. 2-D
    problems only: the split-K copy's identity carries no ``is_3d``, so a 3-D
    capability (``ROCKE_AOT_SPATIAL``) would relabel it as the 2-D kernel.
    """
    if not (
        arch in CACHE_DGRAD_SPLIT_K_ARCHS
        and wave_size == 64
        and (vec_a, vec_bc) == (8, 8)
        and epilogue == "cshuffle"
        and not caps.get("stride", 0)
        and not caps.get("is_3d", False)
    ):
        return ()
    return tuple(
        g[7]
        for g in CACHE_DGRAD_SPLIT_K_GEOMETRIES
        if tuple(g[:6]) == tuple(geometry) and g[6] == pipeline
    )


def _fwd_split_addr_k_decodes(caps: dict, async_dma: bool) -> Tuple[bool, ...]:
    """Forward ``split_addr_k_decode`` values built for one variant: both on
    the 3-D sync-load binaries (the per-tile decode serves only problems with
    cpg % tile_k == 0, so the per-element binary stays for the rest), the
    per-element decode alone elsewhere."""
    if caps.get("is_3d", False) and not async_dma:
        return CACHE_FWD_SPLIT_ADDR_K_DECODE
    return (False,)


def _fwd_small_spatial_variants(
    kloop: dict, epilogue: str, caps: dict, wave_size: int = 64
) -> List[Tuple[int, bool]]:
    """``(split_k, split_addr_k_decode)`` pairs built on one forward K loop.

    The plain and ``prefetch_regs`` loops take both. The ``uniform_k_decode``
    + ``reg_prefetch=1`` loop also takes split-K when
    ``ROCKE_AOT_FWD_UKD_SPLIT=1`` (opt-in: the small-spatial grids that need
    it, a few output tiles per image, are a corner of the problem space); the other
    ``uniform_k_decode`` / ``reg_prefetch`` loops take neither.
    """
    if kloop.get("uniform_k_decode") or kloop.get("reg_prefetch"):
        if (
            kloop.get("uniform_k_decode")
            and kloop.get("reg_prefetch") == 1
            and not kloop.get("a_direct")
            and _os.environ.get("ROCKE_AOT_FWD_UKD_SPLIT", "0") not in ("", "0")
        ):
            return [
                (sk, False)
                for sk in _fwd_split_ks(
                    epilogue, False, False, wave_size, caps.get("is_3d", False)
                )
            ]
        return [(1, False)]
    unroll_k = kloop.get("unroll_k", False)
    async_dma = kloop.get("async_dma", False)
    return list(
        itertools.product(
            _fwd_split_ks(
                epilogue, unroll_k, async_dma, wave_size, caps.get("is_3d", False)
            ),
            _fwd_split_addr_k_decodes(caps, async_dma),
        )
    )


def _fwd_job_variants(
    kloop: dict,
    geo: Tuple[int, ...],
    epilogue: str,
    caps: dict,
    wave_size: int = 64,
) -> List[Tuple[int, bool, bool]]:
    """``(split_k, split_addr_k_decode, split_tail)`` built on one forward K
    loop of one geometry ``(tile_m, tile_n, tile_k, warp_m, warp_n,
    warp_tile)``; split-K on the uniform_k_decode loops and split_tail only
    on the geometries of ``ROCKE_AOT_FWD_KLOOP_SCOPE`` (when set)."""
    scope: List[bool] = []

    def in_scope() -> bool:
        # Parsed once per call, and only where a variant asks.
        if not scope:
            scope.append(
                _fwd_kloop_geometry_in_scope(*geo)
                or (bool(kloop.get("rpf_pingpong")) and _fwd_pp_geometry_in_scope(*geo))
            )
        return scope[0]

    ukd = bool(kloop.get("uniform_k_decode") or kloop.get("reg_prefetch"))
    out = []
    for sk, sd in _fwd_small_spatial_variants(kloop, epilogue, caps, wave_size):
        if sk > 1 and ukd and not in_scope():
            continue
        for spt in _fwd_split_tails(kloop, sk):
            if spt and not in_scope():
                continue
            out.append((sk, sd, spt))
    return out


_FWD_SAA_TOKENS = {
    "a": dict(split_atomic_agent=True),
    "p": dict(split_atomic_pairs=True),
    "ap": dict(split_atomic_agent=True, split_atomic_pairs=True),
    "pf": dict(split_atomic_pairs=True, split_atomic_fast=True),
}


def _fwd_split_atomic_variants(kloop: dict, variant: tuple) -> Tuple[dict, ...]:
    """Split-K store/order variants built for one forward split variant
    ``(split_k, split_addr_k_decode, split_tail)``: ``{}`` plus, on the
    ping-pong split binaries, with ``ROCKE_AOT_FWD_SAA="a,p,ap"``
    device-scope atomics (a = split_atomic_agent), lane-contiguous pairs
    (p = split_atomic_pairs) or both (ap); with ``ROCKE_AOT_FWD_SKX=6`` each
    of those also with the slice-major XCD remap (split_xcd_remap) where the
    loop has no xcd_remap and the variant no split tail; with
    ``ROCKE_AOT_FWD_FSK=1`` (same condition) each also as stream-K
    (split_streamk)."""
    split_k = variant[0]
    out = [{}]
    if split_k > 1 and kloop.get("rpf_pingpong"):
        for tok in _os.environ.get("ROCKE_AOT_FWD_SAA", "").split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok not in _FWD_SAA_TOKENS:
                raise ValueError(
                    f"ROCKE_AOT_FWD_SAA: {tok!r} is not one of a, p, ap, pf"
                )
            if _FWD_SAA_TOKENS[tok] not in out:
                out.append(_FWD_SAA_TOKENS[tok])
        # ROCKE_AOT_FWD_SFS=1: each also with the flag-ordered split store
        # (split_flag_store: slice 0 stores, no zeroed D).
        if _os.environ.get("ROCKE_AOT_FWD_SFS", "0") not in ("", "0"):
            out = out + [dict(v, split_flag_store=True) for v in out]
        # ROCKE_AOT_FWD_SZF=1: each also zeroing its own D tile (split_zero_first).
        if _os.environ.get("ROCKE_AOT_FWD_SZF", "0") not in ("", "0"):
            out = out + [
                dict(v, split_zero_first=True)
                for v in out
                if not v.get("split_flag_store")
            ]
        flat = not variant[2] and not kloop.get("xcd_remap")
        # ROCKE_AOT_FWD_FSK=1: each also as a stream-K binary (split_streamk).
        fsk = _os.environ.get("ROCKE_AOT_FWD_FSK", "0") not in ("", "0")
        skx = [
            int(t)
            for t in _os.environ.get("ROCKE_AOT_FWD_SKX", "").split(",")
            if t.strip()
        ]
        base = list(out)
        base = [
            v
            for v in base
            if not v.get("split_flag_store") and not v.get("split_zero_first")
        ]
        if fsk and flat:
            out = out + [dict(v, split_streamk=True) for v in base]
        # ROCKE_AOT_FWD_SHY=24[,32,..]: each also as a split_hybrid binary
        # (aligned slices + whole-tile remainders on the stream-K grid).
        shy = [
            int(t)
            for t in _os.environ.get("ROCKE_AOT_FWD_SHY", "").split(",")
            if t.strip()
        ]
        if shy and flat:
            out = out + [dict(v, split_hybrid=e) for e in shy for v in base]
        if skx and flat:
            out = out + [dict(v, split_xcd_remap=n) for n in skx for v in base]
        # ROCKE_AOT_FWD_SHY_SKX=1: the split_hybrid binaries also with that
        # slice-major XCD remap (an XCD runs whole aligned slices of every
        # tile, so it reads only its slices' weights: less cross-XCD traffic).
        if (
            shy
            and skx
            and flat
            and _os.environ.get("ROCKE_AOT_FWD_SHY_SKX", "0") not in ("", "0")
        ):
            out = out + [
                dict(v, split_hybrid=e, split_xcd_remap=n)
                for e in shy
                for n in skx
                for v in base
            ]
        # ROCKE_AOT_FWD_SDET=2[,1]: each (but the flag-store / zero-first /
        # stream-K ones) also as the deterministic split-K binary of that mode
        # (split_det: owner-ordered f32 partial fold, no atomics into D). ADD.
        for m in (
            int(t)
            for t in _os.environ.get("ROCKE_AOT_FWD_SDET", "").split(",")
            if t.strip()
        ):
            out = out + [
                dict(v, split_det=m)
                for v in out
                if not v.get("split_flag_store")
                and not v.get("split_zero_first")
                and not v.get("split_streamk")
                and not (
                    m in (1, 2)
                    and v.get("split_xcd_remap")
                    and not v.get("split_hybrid")
                )
            ]
    return tuple(out)


def _fwd_split_tails(kloop: dict, split_k: int) -> Tuple[bool, ...]:
    """``split_tail`` values built for one forward split variant: the
    tail-only split (ImplicitGemmConvSpec.split_tail) is opt-in
    (``ROCKE_AOT_FWD_SPLIT_TAIL=1``), on the uniform_k_decode + reg_prefetch=1
    split binaries -- the loop the few-wave grids run on."""
    if (
        split_k > 1
        and kloop.get("uniform_k_decode")
        and kloop.get("reg_prefetch") == 1
        and _os.environ.get("ROCKE_AOT_FWD_SPLIT_TAIL", "0") not in ("", "0")
    ):
        return (False, True)
    return (False,)


def _fwd_split_ks(
    epilogue: str,
    unroll_k: bool,
    async_dma: bool,
    wave_size: int = 64,
    is_3d: bool = False,
) -> Tuple[int, ...]:
    """Forward split-K values built for one K-loop driver (see
    :data:`CACHE_FWD_SPLIT_KS`). The atomic split binary is the wave64 MFMA
    one on 3-D problems (ImplicitGemmConvSpec.split_atomic); the two-stage
    workspace split (2-D problems: WMMA, and MFMA on gfx950) has its own axis
    (:data:`CACHE_FWD_SPLIT_K_ARCHS`)."""
    if epilogue != "cshuffle" or unroll_k or async_dma or wave_size != 64:
        return (1,)
    if not is_3d:
        return (1,)
    return CACHE_FWD_SPLIT_KS


def _wgrad_two_stages(split_k: int) -> Tuple[bool, ...]:
    """Two-stage variants for a split-K degree.

    Two-stage applies whenever the reduction is split (split_k > 1). It is
    what reaches problems the packed 16-bit atomic cannot address (an odd dW
    row, e.g. a 3-channel stem conv).
    """
    return (False, True) if split_k > 1 else (False,)


def _layout_caps() -> List[dict]:
    """The grouped capability variants fwd and wgrad build."""
    return [dict(grouped=g, is_3d=d) for d in CACHE_SPATIAL_3D for g in _GROUPED]


def _fwd_kloop_caps(pipeline: str, arch: Optional[str]) -> List[Tuple[dict, dict]]:
    """The (K loop, capability) pairs the forward grid builds per geometry,
    K loop outer: every :func:`_fwd_k_loops` loop on the 3-D capabilities,
    the 2-D loops only on the 2-D ones."""
    flat = _fwd_k_loops(pipeline, arch, is_3d=False)
    return [
        (kloop, caps)
        for kloop in _fwd_k_loops(pipeline, arch)
        for caps in _layout_caps()
        if caps["is_3d"] or kloop in flat
    ]


def _dgrad_caps() -> List[dict]:
    """dgrad's capability variants: grouped x (tilde, stride 1 / dilation 1)."""
    return [
        (
            {"grouped": g, "stride": 1, "dilation": 1, "is_3d": d}
            if s1
            else {"grouped": g, "tilde": True, "is_3d": d}
        )
        for d in CACHE_SPATIAL_3D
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


def _is_patch_geometry(geometry: tuple, arch: str = "", dtype: str = "") -> bool:
    """Is ``geometry`` (a :func:`_geometries` entry) one the patch dgrad builds?

    MFMA only: the patch store is not implemented for WMMA. On gfx950
    fp16 / bf16 the :data:`CACHE_DGRAD_VARIANT_GEOMETRIES` are patch
    geometries too.
    """
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    key = (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline)
    return (
        atom.family == "mma"
        and epilogue == "cshuffle"
        and (
            key in CACHE_DGRAD_PATCH_GEOMETRIES
            or _is_variant_geometry(key, arch, dtype)
            or (
                not _is_variant_cell(arch, dtype)
                and key in CACHE_DGRAD_PATCH_GEOMETRIES_V8_OTHER
            )
        )
    )


def _is_variant_cell(arch: str, dtype: str) -> bool:
    """Whether ``(arch, dtype)`` builds the dgrad variants of
    :data:`CACHE_DGRAD_VARIANT_GEOMETRIES` (else the base grid's twins)."""
    return arch in CACHE_DGRAD_VARIANT_ARCHS and dtype in CACHE_DGRAD_VARIANT_DTYPES


def _is_variant_geometry(key: tuple, arch: str, dtype: str) -> bool:
    """Whether the dgrad variants (see :data:`CACHE_DGRAD_VARIANT_GEOMETRIES`)
    are built on ``key`` = ``(tile_m, ..., warp_tile, pipeline)``."""
    return (
        _is_variant_cell(arch, dtype)
        and tuple(key[:7]) in CACHE_DGRAD_VARIANT_GEOMETRIES
    )


def _patch_vecs(geometry: tuple) -> Tuple[int, ...]:
    """B/D widths the patch dgrad builds on ``geometry``: every width on
    :data:`CACHE_DGRAD_PATCH_GEOMETRIES`, 8 only on the variant additions."""
    if tuple(geometry[:7]) in CACHE_DGRAD_PATCH_GEOMETRIES:
        return tuple(_VECS)
    return (8,)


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


def _fwd_loop_variants(
    arch: str, dtype: str, geometry: tuple, pipeline: str, epilogue: str
) -> Tuple[dict, ...]:
    """The extra spec fields of the forward K-loop variants built next to a
    plain-loop (8 / 8 / 8) kernel; empty off the gfx950 covers.

    ``geometry`` is ``(tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile)``;
    see :data:`CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES`. Shared by
    :func:`_fwd_jobs` and :func:`count_jobs`.
    """
    if (
        arch not in CACHE_FWD_LOOP_VARIANT_ARCHS
        or dtype not in CACHE_FWD_LOOP_VARIANT_DTYPES
        or pipeline not in CACHE_FWD_LOOP_VARIANT_PIPELINES
        or epilogue != "cshuffle"
    ):
        return ()
    geometry = tuple(geometry)
    variants = []
    if geometry in CACHE_FWD_PREFETCH_GLOBAL_REGS_GEOMETRIES:
        variants.append(dict(prefetch_global_regs=True))
    if geometry in CACHE_FWD_WIDE_LDS_K_PAD_GEOMETRIES:
        variants.append(dict(lds_k_pad=CACHE_FWD_WIDE_LDS_K_PAD))
    if (
        geometry in CACHE_FWD_WIDE_LDS_K_PAD_PREFETCH_GLOBAL_REGS_GEOMETRIES
        or geometry in CACHE_FWD_DEEP_K_GEOMETRIES
    ):
        variants.append(
            dict(lds_k_pad=CACHE_FWD_WIDE_LDS_K_PAD, prefetch_global_regs=True)
        )
    return tuple(variants)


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
        # one width; D (Y) runs along kpg. The default epilogue stores scalar
        # (c = 1 is its only width), so a cache narrowed by ROCKE_AOT_VECS
        # still builds it at c = 1 -- on the lds_xor loops only, where dropping
        # the cshuffle C tile is what lets a tile run one more workgroup per CU
        # (e.g. 256x64x32: 20 KB instead of the 32 KB C tile -> 3 WG/CU).
        narrowed = 1 not in _VECS
        vec_cs = (1,) if (epilogue == "default" and narrowed) else _VECS
        for vec_ab, vec_c in itertools.product(_VECS, vec_cs):
            for kloop, caps in _fwd_kloop_caps(pipeline, arch):
                if narrowed and epilogue == "default" and not kloop.get("lds_xor"):
                    continue
                if not _fwd_kloop_in_scope(
                    kloop, tile_m, tile_n, tile_k, warp_m, warp_n, wt
                ):
                    continue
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
                    **kloop,
                )
                cfgs = [cfg]
                if (
                    (vec_ab, vec_c) == (8, 8)
                    and set(kloop) <= {"unroll_k", "async_dma"}
                    and not (kloop["unroll_k"] or kloop["async_dma"])
                ):
                    # The K-loop variants of the plain loop, next to it.
                    cfgs += [
                        dict(cfg, **extra)
                        for extra in _fwd_loop_variants(
                            arch,
                            dtype,
                            (tile_m, tile_n, tile_k, warp_m, warp_n, wt),
                            pipeline,
                            epilogue,
                        )
                    ]
                for kc in cfgs:
                    for (split_k, sakd, spt), saa in (
                        (v, saa)
                        for v in _fwd_job_variants(
                            kloop,
                            (tile_m, tile_n, tile_k, warp_m, warp_n, wt),
                            epilogue,
                            caps,
                            wave_size,
                        )
                        for saa in _fwd_split_atomic_variants(kloop, v)
                    ):
                        job_cfg = dict(kc, split_k=split_k) if split_k > 1 else kc
                        if sakd:
                            job_cfg = dict(job_cfg, split_addr_k_decode=True)
                        if spt:
                            job_cfg = dict(job_cfg, split_tail=True)
                        if saa:
                            job_cfg = dict(job_cfg, **saa)
                        # The identity's prefetch_regs is an int shared with
                        # wgrad (fwd's bool True is 1).
                        id_cfg = (
                            dict(job_cfg, prefetch_regs=1)
                            if job_cfg.get("prefetch_regs")
                            else job_cfg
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
                                is_3d=caps.get("is_3d", False),
                                **_async_chunks(job_cfg, (da, db, dd), caps, arch),
                                **id_cfg,
                            ),
                            direction="fwd",
                            spec_kwargs=job_cfg,
                            caps=caps,
                        )
        yield from _fwd_patch_jobs(
            arch,
            da,
            db,
            dd,
            flavor,
            wave_size,
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom),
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


def _fwd_patch_variants(arch: str, dtype: str, geometry: tuple) -> Tuple[dict, ...]:
    """Spec fields of the forward patch kernels built on ``geometry`` (a
    :func:`_geometries` entry); empty off :data:`CACHE_FWD_PATCH_GEOMETRIES`."""
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, _ = geometry
    if (
        arch not in CACHE_FWD_LOOP_VARIANT_ARCHS
        or dtype not in CACHE_FWD_LOOP_VARIANT_DTYPES
        or pipeline not in CACHE_FWD_PATCH_PIPELINES
        or epilogue != "cshuffle"
        or (tile_m, tile_n, tile_k, warp_m, warp_n, wt)
        not in CACHE_FWD_PATCH_GEOMETRIES
    ):
        return ()
    extra = ()
    if (
        pipeline == "mem"
        and (tile_m, tile_n, tile_k, warp_m, warp_n, wt)
        in CACHE_FWD_PATCH_DTL_GEOMETRIES
    ):
        extra = (dict(chiplet_swizzle=True, dtl=True),)
    return (
        dict(chiplet_swizzle=True),
        dict(chiplet_swizzle=True, prefetch_global_regs=True),
    ) + extra


def _fwd_patch_jobs(
    arch: str, da: str, db: str, dd: str, flavor: str, wave_size: int, geometry: tuple
) -> Iterator[BuildJob]:
    """The forward patch-embedding GEMMs (ImplicitGemmConvSpec.patch) of one
    geometry; see :data:`CACHE_FWD_PATCH_GEOMETRIES`."""
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    caps = dict(grouped=False, patch=True)
    for extra in _fwd_patch_variants(arch, da, geometry):
        kc = dict(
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
            vector_size_b=8,
            vector_size_c=8,
            unroll_k=False,
            patch=True,
            **{"async_dma": False, **extra},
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
                grouped=False,
                **_async_chunks(kc, (da, db, dd), caps, arch),
                **kc,
            ),
            direction="fwd",
            spec_kwargs=kc,
            caps=caps,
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


def _fwd_split_vecs(atom) -> Tuple[int, ...]:
    """The load / store widths split-K forward kernels are built at."""
    if atom.family != "wmma":
        return CACHE_FWD_SPLIT_K_MFMA_VECS
    return CACHE_FWD_SPLIT_K_VECS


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
    vecs = _fwd_split_vecs(atom)
    for vec_ab, vec_c in itertools.product(vecs, vecs):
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
) -> Iterator[BuildJob]:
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
                    if _wgrad_prefetch_global_regs(arch, kcfg):
                        # The register-prefetch form of the plain K loop
                        # (WgradConvSpec.prefetch_global_regs), next to it. It
                        # replaces the carried-offset loop, so prefetch_addr
                        # is off.
                        kcfgs.append(
                            dict(kcfg, prefetch_addr=False, prefetch_global_regs=True)
                        )
                    # The per-arch K-loop variants of the plain synchronous
                    # loop (CACHE_WGRAD_KLOOP_VARIANTS), next to it, on the 3-D
                    # capabilities only: the 2-D grid is the one it always was.
                    if caps.get("is_3d", False):
                        kcfgs += [
                            dict(kcfg, **v) for v in _wgrad_kloop_variants(arch, kcfg)
                        ]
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
                                is_3d=caps.get("is_3d", False),
                                **kc,
                                **chunks,
                            ),
                            direction="wgrad",
                            spec_kwargs=kc,
                            caps=caps,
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
                    is_3d=caps.get("is_3d", False),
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


def _wgrad_prefetch_global_regs(arch: str, cfg: dict) -> bool:
    """Whether a wgrad job also gets the register-prefetch K loop.

    Built next to the plain synchronous loop of the widest-vector (8 / 8)
    configurations of the :data:`CACHE_WGRAD_PREFETCH_GLOBAL_REGS_GEOMETRIES` cover;
    see WgradConvSpec.prefetch_global_regs.
    """
    if cfg.get("async_dma") or cfg.get("unroll_k"):
        return False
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


# ROCKE_AOT_WGRAD_EQX=1 with ROCKE_AOT_WGRAD_EQX_MIN_MN=<n>: also an
# epi_quad_xpose=1 copy (quad-transposed 8-byte dW stores) of the unsplit
# default-epilogue 16x16x16 jobs and their K-loop variants with
# tile_m * tile_n >= n. Unset: no jobs.
# ROCKE_AOT_WGRAD_PPP=<1,2> with ROCKE_AOT_WGRAD_PPP_MIN_MN=<n>: also a
# plain_pp=<v> copy (block ping-pong of the plain register-prefetch loop) of
# the 8-wave "mem" prefetch_regs=1 variants with tile_m * tile_n >= n (before
# the EQX copies, so those get one too). Unset: no jobs.
# ROCKE_AOT_WGRAD_PPP_WSS=1: the two-stage plain_pp copies also get a
# ws_store=1 twin (per-slice slabs, plain stores, no scratch clear).
_WGRAD_PPP_WSS = int(_os.environ.get("ROCKE_AOT_WGRAD_PPP_WSS", "0") or 0)
# ROCKE_AOT_WGRAD_PPP_WSB=1: the two-stage plain_pp copies also get a
# ws_store=2 twin (bf16 per-slice slabs, folded in f32 by Stage 2).
_WGRAD_PPP_WSB = int(_os.environ.get("ROCKE_AOT_WGRAD_PPP_WSB", "0") or 0)
# ROCKE_AOT_WGRAD_PPP_KPL=8: kp_line=8 twins (line-major lane decode of
# the k-packed global reads: 8 lanes per 128-byte line) of the plain_pp copies
# (after the ws_store twins, so those get one too).
_WGRAD_PPP_KPL = int(_os.environ.get("ROCKE_AOT_WGRAD_PPP_KPL", "0") or 0)
_WGRAD_PPP = tuple(
    int(x)
    for x in (_os.environ.get("ROCKE_AOT_WGRAD_PPP", "") or "").split(",")
    if x.strip() and int(x)
)
_WGRAD_PPP_MIN_MN = int(_os.environ.get("ROCKE_AOT_WGRAD_PPP_MIN_MN", "0") or 0)
_WGRAD_EQX = int(_os.environ.get("ROCKE_AOT_WGRAD_EQX", "0") or 0)
# ROCKE_AOT_WGRAD_ESF=1 with ROCKE_AOT_WGRAD_ESF_MIN_MN=<n>: also an
# epi_store_fast copy (in-bounds dense-dW store, no per-element bounds or
# address decode) of the plain_pp variants of the unsplit default-epilogue
# 16x16x16 jobs with tile_m * tile_n >= n.
# Unset: no jobs.
_WGRAD_ESF = int(_os.environ.get("ROCKE_AOT_WGRAD_ESF", "0") or 0)
_WGRAD_ESF_MIN_MN = int(_os.environ.get("ROCKE_AOT_WGRAD_ESF_MIN_MN", "0") or 0)

_WGRAD_EQX_MIN_MN = int(_os.environ.get("ROCKE_AOT_WGRAD_EQX_MIN_MN", "0") or 0)


# ROCKE_AOT_WGRAD_DET_WSS=<r>: deterministic twins of the
# two-stage xwin variants -- ws_store=<m> (one plain-stored scratch slab per
# split-K slice, folded in slab order by Stage 2) with ws_replicas=<r>, so a
# launch may split up to r ways. ROCKE_AOT_WGRAD_DET_WSS_MODE=<m>[,<m>]
# (default 1; 2 = bf16 slabs); ROCKE_AOT_WGRAD_DET_WSS_TILES=<MxN>[,<MxN>]
# limits them to those block tiles. Twins of variants with ws_fuse / ws_lc /
# ws_gred / ws_store are not made. Unset: no jobs.
_WGRAD_DET_WSS = int(_os.environ.get("ROCKE_AOT_WGRAD_DET_WSS", "0") or 0)
_WGRAD_DET_WSS_MODE: Tuple[int, ...] = tuple(
    int(v)
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_DET_WSS_MODE", "1") or "1").split(",")
    if v
)
_WGRAD_DET_WSS_TILES: Tuple[str, ...] = tuple(
    v.strip()
    for v in (_os.environ.get("ROCKE_AOT_WGRAD_DET_WSS_TILES", "") or "").split(",")
    if v.strip()
)


def _wgrad_det_wss_twins(cfg: dict, variants: tuple) -> tuple:
    if not _WGRAD_DET_WSS or not cfg.get("two_stage"):
        return ()
    if (
        _WGRAD_DET_WSS_TILES
        and f"{cfg.get('tile_m')}x{cfg.get('tile_n')}" not in _WGRAD_DET_WSS_TILES
    ):
        return ()
    out, seen = [], set()
    for v in variants:
        if not v.get("xwin") or any(
            v.get(k) for k in ("ws_fuse", "ws_lc", "ws_gred", "ws_store", "group_merge")
        ):
            continue
        for m in _WGRAD_DET_WSS_MODE:
            t = dict(v, ws_store=m, ws_replicas=_WGRAD_DET_WSS)
            key = repr(sorted(t.items()))
            if key not in seen:
                seen.add(key)
                out.append(t)
    return tuple(out)


def _wgrad_kloop_variants(arch: str, cfg: dict) -> Tuple[dict, ...]:
    """:func:`_wgrad_kloop_variants_base` plus the ROCKE_AOT_WGRAD_EQX copies
    (and the ROCKE_AOT_WGRAD_DET_WSS deterministic twins)."""
    variants = _wgrad_kloop_variants_core(arch, cfg)
    return variants + _wgrad_det_wss_twins(cfg, variants)


def _wgrad_kloop_variants_core(arch: str, cfg: dict) -> Tuple[dict, ...]:
    variants = _wgrad_kloop_variants_base(arch, cfg)
    if (
        _WGRAD_PPP
        and cfg.get("warp_m", 0) * cfg.get("warp_n", 0) == 8
        and cfg.get("tile_m", 0) * cfg.get("tile_n", 0) >= _WGRAD_PPP_MIN_MN
        and cfg.get("pipeline") == "mem"
    ):
        _pp = tuple(
            dict(v, plain_pp=pp)
            for pp in _WGRAD_PPP
            for v in variants
            if v.get("prefetch_regs") == 1
            and not v.get("xwin")
            and not v.get("pfr_sched")
            and not v.get("lds_bswz")
            and not v.get("waves_per_eu")
        )
        _pp0 = _pp
        if _WGRAD_PPP_WSS and cfg.get("two_stage"):
            _pp = _pp + tuple(dict(v, ws_store=1) for v in _pp0)
        if _WGRAD_PPP_WSB and cfg.get("two_stage"):
            _pp = _pp + tuple(dict(v, ws_store=2) for v in _pp0)
        if _WGRAD_PPP_KPL and cfg.get("tile_k", 0) >= 32:
            # (tile_k >= 32 only: at tile_k 16 the
            # k-packed loader has no line-major form, so the twins would be the
            # same binaries under a kpl8 label. Two-stage and ws_store copies
            # are kept: a kpl8 wss2 twin is among the shipped kernels)
            _pp = _pp + tuple(
                dict(v, kp_line=_WGRAD_PPP_KPL) for v in _pp if not v.get("kp_line")
            )
        variants = variants + _pp
    if (
        _WGRAD_EQX
        and cfg.get("split_k", 1) == 1
        and not cfg.get("two_stage")
        and cfg.get("epilogue") == "default"
        and cfg.get("warp_tile_m") == 16
        and cfg.get("warp_tile_k") == 16
        and cfg.get("tile_m", 0) * cfg.get("tile_n", 0) >= _WGRAD_EQX_MIN_MN
    ):
        variants = (
            variants
            + ({"epi_quad_xpose": _WGRAD_EQX},)
            + tuple(
                dict(v, epi_quad_xpose=_WGRAD_EQX)
                for v in variants
                if not v.get("xwin")
            )
        )
    if (
        _WGRAD_ESF
        and cfg.get("split_k", 1) == 1
        and not cfg.get("two_stage")
        and cfg.get("epilogue") == "default"
        and cfg.get("warp_tile_m") == 16
        and cfg.get("warp_tile_k") == 16
        and cfg.get("tile_m", 0) * cfg.get("tile_n", 0) >= _WGRAD_ESF_MIN_MN
    ):
        variants = variants + tuple(
            dict(v, epi_store_fast=True)
            for v in variants
            if v.get("plain_pp") and not v.get("xwin") and not v.get("epi_quad_xpose")
        )
    return variants


def _wgrad_kloop_variants_base(arch: str, cfg: dict) -> Tuple[dict, ...]:
    """Extra K-loop variants built next to each plain wgrad job.

    ``CACHE_WGRAD_KLOOP_VARIANTS[arch]``, minus what cannot apply to the
    job: the register-prefetch loop and the packed transpose-on-store both
    rewrite the synchronous M-outer K loop, so a K-outer, async or
    prefetch_addr job gets none. (A variant the tile does not admit is
    rejected by the spec validator like any other grid point.)
    """
    if cfg.get("lds_k_outer") or cfg.get("async_dma") or cfg.get("unroll_k"):
        return ()
    if cfg.get("prefetch_addr"):
        return ()
    variants = CACHE_WGRAD_KLOOP_VARIANTS.get(arch, ())
    if cfg.get("split_k", 1) == 1:
        variants = variants + CACHE_WGRAD_KLOOP_UNSPLIT_VARIANTS.get(arch, ())
    if _WGRAD_XCD > 1 and cfg.get("split_k", 1) > 1:
        variants = variants + tuple(dict(v, xcd_remap=_WGRAD_XCD) for v in variants)
    if _WGRAD_PFS and (
        not _WGRAD_PFS_MIN_MN
        or (
            cfg.get("tile_m", 0) >= _WGRAD_PFS_MIN_MN
            and cfg.get("tile_n", 0) >= _WGRAD_PFS_MIN_MN
            and cfg.get("tile_k", 0) >= 32
        )
    ):
        split = cfg.get("split_k", 1) > 1
        variants = variants + tuple(
            dict(v, pfr_sched=p)
            for v in variants
            for p in _WGRAD_PFS
            if v.get("prefetch_regs") in (1, 3)
            and (_WGRAD_XCD <= 1 or not split or v.get("xcd_remap"))
            and (p == 1 or cfg.get("pipeline") == "mem")
        )
    _n_ok = (
        cfg.get("tile_n", 0) >= _WGRAD_M64_MIN_N
        and cfg.get("tile_m", 0) >= _WGRAD_M64_MIN_M
        and (not _WGRAD_M64_SPLIT_ONLY or cfg.get("split_k", 1) > 1)
    )
    if (
        _WGRAD_KPL
        and _n_ok
        and (not _WGRAD_KPL_MAX_M or cfg.get("tile_m", 0) <= _WGRAD_KPL_MAX_M)
    ):
        split = cfg.get("split_k", 1) > 1
        variants = variants + tuple(
            dict(v, kp_line=_WGRAD_KPL)
            for v in variants
            if v.get("prefetch_regs") in (1, 3)
            and v.get("lds_kpack", 1) > 1
            and (_WGRAD_XCD <= 1 or not split or v.get("xcd_remap"))
        )
    if (
        _WGRAD_BSWZ
        and _n_ok
        and (not _WGRAD_BSWZ_MAX_M or cfg.get("tile_m", 0) <= _WGRAD_BSWZ_MAX_M)
    ):
        split = cfg.get("split_k", 1) > 1
        bswz = tuple(
            dict(v, lds_bswz=_WGRAD_BSWZ)
            for v in variants
            if v.get("prefetch_regs") in (1, 3)
            and (_WGRAD_XCD <= 1 or not split or v.get("xcd_remap"))
        )
        if _WGRAD_BSWZ_WPE and cfg.get("tile_k") == 32:
            bswz = bswz + tuple(dict(v, waves_per_eu=_WGRAD_BSWZ_WPE) for v in bswz)
        variants = variants + bswz
    _tk2 = bool(
        _WGRAD_XWIN_TK2
        and cfg.get("tile_k") == _WGRAD_XWIN_TK2
        and cfg.get("tile_m", 0) >= _WGRAD_XWIN_TK2_MIN_M
        and _WGRAD_XWIN_TK2_WSR
        and _WGRAD_XWIN_WPE
    )
    if (
        _WGRAD_XWIN
        and cfg.get("split_k", 1) > 1
        and cfg.get("two_stage")
        and (not _WGRAD_XWIN_TK or cfg.get("tile_k") == _WGRAD_XWIN_TK or _tk2)
        and (not _WGRAD_XWIN_M or cfg.get("tile_m", 0) in _WGRAD_XWIN_M)
    ):
        tn = cfg.get("tile_n", 0)
        over = None
        if tn % _WGRAD_XWIN == 0 and (
            not _WGRAD_XWIN_CB or (tn // _WGRAD_XWIN) % _WGRAD_XWIN_CB == 0
        ):
            over = {}
        elif (
            tn == 256
            and _WGRAD_XWIN_N384_MIN_M
            and cfg.get("tile_m", 0) >= _WGRAD_XWIN_N384_MIN_M
            and (
                not _WGRAD_XWIN_N384_WT or cfg.get("warp_tile_m") == _WGRAD_XWIN_N384_WT
            )
        ):
            over = {"tile_n": 384}
        if over is not None:
            xw = tuple(
                dict(v, xwin=_WGRAD_XWIN, sep_addr=0, **over)
                for v in variants
                if v.get("prefetch_regs") == 1
                and v.get("lds_kpack", 1) == 2
                and not v.get("kp_line")
                and not v.get("lds_bswz")
                and not v.get("waves_per_eu")
                and (_WGRAD_XCD <= 1 or v.get("xcd_remap"))
            )
            if _WGRAD_XWIN_WPE and cfg.get("tile_m", 0) <= _WGRAD_XWIN_WPE_MAX_M:
                xw = xw + tuple(
                    dict(v, waves_per_eu=w) for w in _WGRAD_XWIN_WPE for v in xw
                )
            if _tk2 and not (_WGRAD_XWIN_TK and cfg.get("tile_k") == _WGRAD_XWIN_TK):
                xw = tuple(
                    dict(v, ws_replicas=_WGRAD_XWIN_TK2_WSR)
                    for v in xw
                    if v.get("waves_per_eu")
                )
                variants = variants + xw + _wgrad_wsf_twins(xw, cfg.get("tile_k", 0))
                return variants
            # The m_band axis covers only these plain xwin variants (the ones
            # built and checked), not the PP/MROW/WSR twins added below.
            mb = _wgrad_m_band_variants(cfg, xw)[len(xw) :]
            _nw = cfg.get("warp_m", 0) * cfg.get("warp_n", 0)
            if (
                _WGRAD_XWIN_PP
                and (
                    (cfg.get("tile_m") == 64 and cfg.get("warp_m") == 1 and _nw == 2)
                    or (cfg.get("tile_m") == 128 and _nw == 4)
                    or (
                        cfg.get("tile_m") == 256 and cfg.get("warp_m") == 4 and _nw == 8
                    )
                )
                and cfg.get("warp_tile_m") == 16
                and cfg.get("pipeline") == "mem"
            ):
                _pp = tuple(
                    (
                        dict(v, xwin_groups=8 // _nw, xwin_pp=n, waves_per_eu=2)
                        if _nw < 8
                        else dict(v, xwin_pp=n, waves_per_eu=2)
                    )
                    for n in _WGRAD_XWIN_PP
                    for v in xw
                    if not v.get("pfr_sched") and not v.get("waves_per_eu")
                )
                # + the groups-over-consecutive-tiles twins of the multi-group
                # ones (xwin_gn 1; 2 = with the dY tile shared in LDS)
                _pp = _pp + tuple(
                    dict(v, xwin_gn=gn)
                    for gn in (1, 2)
                    for v in _pp
                    if v.get("xwin_groups", 1) > 1
                )
                _pp = _pp + tuple(
                    dict(v, xwin_kband=kb)
                    for kb in _WGRAD_XWIN_KBAND
                    for v in _pp
                    if v.get("xwin_groups", 1) > 1
                )
                # ROCKE_AOT_WGRAD_MB_PP=<n>[,...]: m_band=<n> twins of the
                # multi-group xwin_gn ping-pong copies (slice band order: the
                # concurrent slices of an XCD one output plane apart).
                _pp = _pp + tuple(
                    dict(v, m_band=m)
                    for m in _WGRAD_MB_PP
                    for v in _pp
                    if v.get("xwin_gn")
                    and not v.get("m_band")
                    and not v.get("xwin_kband")
                )
                _twin_ok = (
                    not _WGRAD_XWIN_TWIN_MAX_M
                    or cfg.get("tile_m", 0) <= _WGRAD_XWIN_TWIN_MAX_M
                )
                _pp = _pp + tuple(
                    dict(v, xwin_bq=q)
                    for q in _WGRAD_XWIN_BQ
                    for v in _pp
                    if _twin_ok and not v.get("m_band") and not v.get("xwin_kband")
                )
                _pp = _pp + tuple(
                    dict(v, xwin_aq=q)
                    for q in _WGRAD_XWIN_AQ
                    for v in _pp
                    if _twin_ok
                    and v.get("xwin_gn") == 2
                    and not v.get("m_band")
                    and not v.get("xwin_kband")
                )
                _pp = _pp + tuple(
                    dict(v, xwin_pps=q)
                    for q in _WGRAD_XWIN_PPS
                    for v in _pp
                    if _twin_ok and not v.get("m_band") and not v.get("xwin_kband")
                )
                _pp = _pp + tuple(
                    dict(v, xwin_rot=q)
                    for q in _WGRAD_XWIN_ROT
                    for v in _pp
                    if _twin_ok and not v.get("m_band") and not v.get("xwin_kband")
                )
                _pp = _pp + tuple(
                    dict(v, xwin_kord=q)
                    for q in _WGRAD_XWIN_KORD
                    for v in _pp
                    if _twin_ok and not v.get("m_band") and not v.get("xwin_kband")
                )
                xw = xw + _pp
            if _WGRAD_XWIN_MROW and cfg.get("tile_m", 0) >= _WGRAD_XWIN_MROW_MIN_M:
                mrow = tuple(
                    dict(
                        v,
                        xwin_mrow=n,
                        **(
                            {"ws_replicas": _WGRAD_XWIN_MROW_WSR}
                            if _WGRAD_XWIN_MROW_WSR
                            else {}
                        ),
                    )
                    for n in _WGRAD_XWIN_MROW
                    for v in xw
                    if v.get("waves_per_eu")
                    and not v.get("xwin_pp")
                    and cfg.get("tile_k", 0) % n == 0
                    and (cfg.get("tile_k", 0) // n) % 4 == 0
                )
            else:
                mrow = ()
            if _WGRAD_XWIN_WSR and cfg.get("tile_m", 0) >= _WGRAD_XWIN_WSR_MIN_M:
                xw = xw + tuple(
                    dict(v, ws_replicas=r)
                    for r in _WGRAD_XWIN_WSR
                    if r != cfg.get("ws_replicas")
                    for v in xw
                )
            variants = (
                variants + xw + mrow + mb + _wgrad_wsf_twins(xw, cfg.get("tile_k", 0))
            )
    return variants


def _wgrad_m_band_variants(cfg: dict, variants: tuple) -> tuple:
    """ROCKE_AOT_WGRAD_MB=<n>[,...]: the split-K xwin variants with xcd_remap
    also with the split-K slice band order m_band=<n> (WgradConvSpec.m_band)."""
    _wmb = [
        int(t)
        for t in _os.environ.get("ROCKE_AOT_WGRAD_MB", "").split(",")
        if t.strip()
    ]
    if _wmb and cfg.get("split_k", 1) > 1:
        variants = variants + tuple(
            dict(v, m_band=m)
            for m in _wmb
            for v in variants
            if v.get("xwin") and v.get("xcd_remap", 0) > 1 and not v.get("m_band")
        )
    return variants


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


#: On a :data:`CACHE_DGRAD_VARIANT_GEOMETRIES` geometry every uniform_k_decode
#: dgrad job at B / D vector width 8 also gets its register-prefetch twin
#: (DgradConvSpec.prefetch_global_regs, tagged ``pgr``).
#: The one variant geometry whose unpatched (grouped included) kernels get
#: twins too; the others take them on the patch GEMM only.
CACHE_DGRAD_PLAIN_TWIN_GEOMETRIES: frozenset = frozenset(
    ((128, 128, 64, 2, 4, 32, "compv3"),)
)
#: A (dY) row pads of the gfx950 dgrad twins: 16 = 160-byte rows for
#: tile_k 64 (24 and 32 measured: as many bank conflicts as the default 8).
CACHE_DGRAD_A_PADS = (16,)
#: Patch dgrad geometries that also get a chiplet_swizzle twin
#: (tile_m, tile_n, tile_k, warp_m, warp_n, warp_tile, pipeline).
CACHE_DGRAD_PATCH_CHIP_GEOMETRIES: frozenset = frozenset(
    (
        (32, 64, 128, 2, 2, 16, "mem"),
        (64, 32, 128, 4, 2, 16, "mem"),
        (64, 128, 64, 4, 2, 16, "compv4"),
        (128, 128, 64, 2, 2, 16, "mem"),
        (128, 128, 64, 2, 2, 16, "compv4"),
        (128, 256, 64, 1, 4, 16, "compv4"),
        (128, 256, 64, 2, 4, 16, "compv4"),
    )
)
#: gfx950 dgrad cells outside :func:`_is_variant_cell` (fp32 / TF32): every
#: uniform_k_decode job gets its register-prefetch / A-pad twins.
CACHE_DGRAD_PGR_ARCHS: frozenset = frozenset({"gfx950"})


def _dgrad_pgr_twins(arch: str, dtype: str, cfg: dict) -> List[dict]:
    """The fields each register-prefetch / A-pad twin of the dgrad job ``cfg``
    of a cell outside :func:`_is_variant_cell` overrides (none outside
    :data:`CACHE_DGRAD_PGR_ARCHS`). Shared by :func:`_dgrad_jobs` and
    :func:`count_jobs`."""
    if (
        arch not in CACHE_DGRAD_PGR_ARCHS
        or _is_variant_cell(arch, dtype)
        or not cfg.get("uniform_k_decode")
        or cfg.get("async_dma")
        or cfg.get("pipeline") == "wavelet"
    ):
        return []
    twins = [dict(prefetch_global_regs=True)]
    if cfg.get("tile_k") in (64, 128) and cfg.get("lds_k_pad") is None:
        twins += [
            dict(prefetch_global_regs=pgr, lds_k_pad=pad)
            for pgr, pad in itertools.product((False, True), CACHE_DGRAD_A_PADS)
        ]
    return twins


#: Patch dgrad geometries that also get the DMA-staged two-stage K loop
#: (DgradConvSpec.dtl, XCD-grouped order, vector width 8).
CACHE_DGRAD_PATCH_DTL_GEOMETRIES: frozenset = frozenset(
    (
        (32, 64, 128, 2, 2, 16, "mem"),
        (128, 128, 64, 2, 2, 16, "mem"),
    )
)


def _dgrad_jobs(
    arch, dtype, wave_size, mma_family, target, max_sub_gemms, **kw
) -> Iterator[BuildJob]:
    from dataclasses import replace

    for job in _dgrad_jobs_base(
        arch, dtype, wave_size, mma_family, target, max_sub_gemms, **kw
    ):
        yield job
        for twin in _dgrad_pgr_twins(arch, dtype, job.spec_kwargs):
            yield replace(
                job,
                identity=replace(job.identity, **twin),
                spec_kwargs={**job.spec_kwargs, **twin},
            )
        kw_ = job.spec_kwargs
        geo = (
            kw_["tile_m"],
            kw_["tile_n"],
            kw_["tile_k"],
            kw_["warp_m"],
            kw_["warp_n"],
            kw_["warp_tile_m"],
            kw_["pipeline"],
        )
        if not _is_variant_geometry(geo, arch, dtype) or not (
            kw_.get("patch") or geo in CACHE_DGRAD_PLAIN_TWIN_GEOMETRIES
        ):
            continue
        if (
            kw_.get("patch")
            and kw_.get("uniform_k_decode")
            and kw_.get("lds_k_outer")
            and kw_.get("vector_size_b") == 8
            and kw_.get("split_k", 1) == 1
            and not kw_.get("chiplet_swizzle")
            and geo in CACHE_DGRAD_PATCH_DTL_GEOMETRIES
        ):
            # The DMA-staged two-stage K loop on the patch GEMM.
            cfg = {
                **kw_,
                "uniform_k_decode": False,
                "chiplet_swizzle": True,
                "dtl": True,
            }
            yield replace(
                job,
                identity=replace(
                    job.identity, uniform_k_decode=False, chiplet_swizzle=True, dtl=True
                ),
                spec_kwargs=cfg,
            )
        if (
            kw_.get("uniform_k_decode")
            and (
                kw_.get("vector_size_a"),
                kw_.get("vector_size_b"),
                kw_.get("vector_size_c"),
            )
            == (8, 8, 8)
            and not kw_.get("async_dma")
            and kw_.get("pipeline") != "wavelet"
        ):
            cfg = {**kw_, "prefetch_global_regs": True}
            yield replace(
                job,
                identity=replace(job.identity, prefetch_global_regs=True),
                spec_kwargs=cfg,
            )
            if kw_.get("tile_k") in (64, 128) and kw_.get("lds_k_pad") is None:
                # A 160-byte A row (pad 16) instead of 144 bytes (pad 8),
                # which conflicts on gfx950's LDS banks.
                for pgr, pad in itertools.product((False, True), CACHE_DGRAD_A_PADS):
                    cfg = {**kw_, "prefetch_global_regs": pgr, "lds_k_pad": pad}
                    yield replace(
                        job,
                        identity=replace(
                            job.identity, prefetch_global_regs=pgr, lds_k_pad=pad
                        ),
                        spec_kwargs=cfg,
                    )


def _dgrad_jobs_base(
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
        plain = (
            itertools.product(_VECS, _VECS, _dgrad_caps())
            # The variant geometries outside the tile_k grid build the patch
            # GEMM only.
            if tile_k in _TILE_K
            else ()
        )
        for vec_a, vec_bc, caps in plain:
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
            for tapk, tpf, bkp in (
                (t, f, k)
                for t in _dgrad_tap_outer_variants(caps, wave_size, pipeline)
                for f in (
                    (
                        CACHE_DGRAD_TAPK_PREFETCH
                        + tuple(("xh", x) for x in CACHE_DGRAD_XHALO_TPF)
                    )
                    if t
                    else (0,)
                )
                for k in (CACHE_DGRAD_B_KPACK if t else (0,))
            ):
                # Extra (ping-pong only) tile extents: the PPK sets of the
                # plain tpf1 binary alone.
                pp_only = tile_m not in _TILE_MN or tile_n not in _TILE_MN
                if pp_only and not (tapk and tpf == 1):
                    continue
                filt = {}
                job_caps = caps
                if tapk:
                    cfg = {
                        **cfg,
                        "uniform_k_decode": False,
                        "tap_outer_k": True,
                        "tapk_prefetch": tpf[1] if isinstance(tpf, tuple) else tpf,
                        "tapk_xhalo": isinstance(tpf, tuple),
                    }
                    if not cfg["tapk_prefetch"]:
                        del cfg["tapk_prefetch"]
                    if not cfg["tapk_xhalo"]:
                        del cfg["tapk_xhalo"]
                    else:
                        # The x taps are unrolled: the probe's filter is baked,
                        # and its W pad is 0 (the problems the binary serves).
                        filt = {"filter_w": 3}
                        job_caps = {**caps, "xhalo": True}
                    if bkp:
                        cfg["b_kpack"] = bkp
                    else:
                        cfg.pop("b_kpack", None)
                knob_sets = (
                    ((),)
                    if not (tapk and isinstance(tpf, tuple))
                    else CACHE_DGRAD_XHALO_KNOBS
                )
                knob_cfgs = [
                    (kc, dict(k).get("@", CACHE_DGRAD_XHALO_KNOB_SCOPE))
                    for kc, k in (
                        (
                            _dgrad_xh_knob_cfg(
                                k,
                                tpf=tpf[1] if isinstance(tpf, tuple) else tpf,
                                grouped=grouped,
                                epilogue=epilogue,
                            ),
                            k,
                        )
                        for k in knob_sets
                    )
                    if kc is not None
                ]
                if pp_only:
                    knob_cfgs = []
                if tapk and tpf == 1:
                    # The plain loop's knob sets (ROCKE_AOT_DGRAD_PPK).
                    knob_cfgs += [
                        (kc, dict(k)["@"])
                        for kc, k in (
                            (_dgrad_pp_knob_cfg(k, epilogue=epilogue), k)
                            for k in CACHE_DGRAD_PLAIN_KNOBS
                            if k
                        )
                        if kc is not None
                    ]
                for kcfg, kscope in knob_cfgs:
                    jcfg = {**cfg, **kcfg}
                    # The x-halo ping-pong (ppx) bakes the filter width and
                    # serves pW == 0, as the x-halo loop does.
                    _ppx = bool(kcfg.get("tapk_pp_xhalo"))
                    ident = KernelIdentity(
                        arch=arch,
                        direction="dgrad",
                        algorithm="implicit_gemm",
                        llvm_flavor=flavor,
                        dtype_a=da,
                        dtype_b=db,
                        dtype_d=dd,
                        grouped=grouped,
                        is_3d=caps.get("is_3d", False),
                        stride_h=caps.get("stride", 0),
                        stride_w=caps.get("stride", 0),
                        dilation_h=caps.get("dilation", 0),
                        dilation_w=caps.get("dilation", 0),
                        **({**filt, "filter_w": 3} if _ppx else filt),
                        **jcfg,
                    )
                    if kcfg and kscope:
                        base_label = KernelIdentity(
                            **{
                                **ident.to_dict(),
                                **{
                                    k: KernelIdentity.__dataclass_fields__[k].default
                                    for k in kcfg
                                },
                                **(
                                    {"filter_w": filt.get("filter_w", 0)}
                                    if _ppx
                                    else {}
                                ),
                            }
                        ).label()
                        if not _re.search(kscope, base_label):
                            continue
                    yield BuildJob(
                        identity=ident,
                        direction="dgrad",
                        spec_kwargs=jcfg,
                        caps={**job_caps, "xhalo": True} if _ppx else job_caps,
                    )
                    # dx_interior twins (ROCKE_AOT_DGRAD_DXI): the same
                    # binary under a launch-time identity field.
                    if CACHE_DGRAD_DXI and _dxi_applies(ident):
                        for _v, _a in itertools.product(
                            CACHE_DGRAD_DXI, CACHE_DGRAD_DXA
                        ):
                            if _a and ident.xh_dx_wmask and not _a & 1:
                                continue
                            yield BuildJob(
                                identity=_dc_replace(
                                    ident, dx_interior=_v, dx_interior_axes=_a
                                ),
                                direction="dgrad",
                                spec_kwargs=jcfg,
                                caps={**job_caps, "xhalo": True} if _ppx else job_caps,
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
            ):
                # Split-K (atomic dX) for small-M, deep-K problems: the plain
                # loop over one K slice, the degree baked. A cshuffle split
                # kernel pairs its atomics lane-contiguous (dX width 2).
                skcfg = {
                    **base_cfg,
                    "uniform_k_decode": False,
                    "split_k": sk,
                    "vector_size_c": 2 if epilogue == "cshuffle" else vec_c,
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
                        grouped=grouped,
                        stride_h=0,
                        stride_w=0,
                        dilation_h=0,
                        dilation_w=0,
                        **skcfg,
                    ),
                    direction="dgrad",
                    spec_kwargs=skcfg,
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
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom),
            arch,
            dtype,
        ):
            continue
        caps = dict(grouped=False, tilde=True, patch=True)
        for vec_bc in _patch_vecs(
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline)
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
            # The XCD-grouped tile order on the patch GEMM.
            if (
                _is_variant_geometry(
                    (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline),
                    arch,
                    dtype,
                )
                and epilogue == "cshuffle"
                and vec_bc == 8
                and (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline)
                in CACHE_DGRAD_PATCH_CHIP_GEOMETRIES
            ):
                chipcfg = {**cfg, "chiplet_swizzle": True}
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
                        **chipcfg,
                    ),
                    direction="dgrad",
                    spec_kwargs=chipcfg,
                    caps=caps,
                )


def job_for_identity(identity: KernelIdentity) -> BuildJob:
    """The job ``--compile-all`` builds ``identity`` from.

    The inverse of the generators above, obtained by running them: the
    identity's geometry is fed to its direction's generator (with the
    identity's own split-K degree, sub-GEMM cap and LLVM flavor) and the job
    whose identity is equal is returned. So a rebuilt job is exactly the one
    the cache build made, never a reconstruction that could drift from it.

    Raises ``LookupError`` for an identity the generators of this process do
    not produce (a different grid, a rank or width the ``ROCKE_AOT_*``
    scoping variables leave out, or a field they never set). Callers use that
    as the test of whether the sweep builds an identity; to rebuild a kernel
    from its label whatever the grid, use :func:`rebuild_job_for_identity`.
    """
    return _grid_job_for_identity(identity)


def rebuild_job_for_identity(identity: KernelIdentity) -> BuildJob:
    """The job that builds ``identity``, on the sweep's grid or off it.

    :func:`job_for_identity` first, so an identity the grid walks gets
    exactly the job ``--compile-all`` builds. An identity this process's grid
    does not walk -- an opt-in knob set, a rank or width the ``ROCKE_AOT_*``
    scoping variables leave out, as in the shipped pin and route tables -- is
    read off its own fields by :func:`job_from_identity`, which builds the
    same job for every identity the grid does walk. So a label alone rebuilds
    its kernel, whatever the environment. This is not a test of whether the
    sweep builds ``identity``.

    Raises ``LookupError`` for an identity no job produces (a field no spec
    has, or a configuration its spec validator refuses).
    """
    # The grid walk of an identity it does not contain costs a full pass over
    # the direction's generators, so the answer is kept per identity. The grid
    # follows the ``ROCKE_AOT_*`` scoping variables, so they key the entry.
    env = tuple(
        sorted((k, v) for k, v in _os.environ.items() if k.startswith("ROCKE_AOT_"))
    )
    return _rebuild_job_cached(identity, env)


@functools.lru_cache(maxsize=4096)
def _rebuild_job_cached(identity: KernelIdentity, env: tuple) -> BuildJob:
    try:
        return _grid_job_for_identity(identity)
    except LookupError as grid_miss:
        try:
            return job_from_identity(identity)
        except LookupError as e:
            raise LookupError(f"{grid_miss}; read off its fields: {e}") from None


def _grid_job_for_identity(identity: KernelIdentity) -> BuildJob:
    """:func:`job_for_identity`: run this process's generators."""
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
    if identity.is_3d not in CACHE_SPATIAL_3D:
        raise LookupError(
            f"{identity.label()}: ROCKE_AOT_SPATIAL leaves "
            f"{'3-D' if identity.is_3d else '2-D'} kernels out of this grid"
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
    for job in _direction_jobs(
        identity.direction,
        identity.arch,
        dtype,
        target,
        (identity.split_k,),
        identity.max_sub_gemms,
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


# Identity fields that are not spec kwargs, per direction, and what
# job_from_identity does with them: they become the job's capability axes or
# its data spec, are recomputed and compared (the async chunk widths), or are
# launch-time fields of the same binary (dgrad dx_interior). Any other
# identity-only field must sit at its default.
_IDENTITY_BASE_FIELDS = frozenset(
    (
        "arch",
        "direction",
        "algorithm",
        "dtype_a",
        "dtype_b",
        "dtype_d",
        "llvm_flavor",
        "grouped",
        "is_3d",
    )
)
_IDENTITY_ONLY_FIELDS = {
    "fwd": frozenset(("two_stage", "async_chunk_a", "async_chunk_b")),
    "wgrad": frozenset(("async_chunk_a", "async_chunk_b")),
    "dgrad": frozenset(
        (
            "stride_h",
            "stride_w",
            "dilation_h",
            "dilation_w",
            "filter_h",
            "filter_w",
            "dx_interior",
            "dx_interior_axes",
        )
    ),
}


def _spec_class(direction: str):
    if direction == "fwd":
        from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec as Spec
    elif direction == "wgrad":
        from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec as Spec
    elif direction == "dgrad":
        from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec as Spec
    else:
        raise ValueError(f"unknown direction {direction!r}")
    return Spec


def _identity_spec_kwargs(identity: KernelIdentity) -> dict:
    """The spec kwargs an identity records, as the generators pass them.

    Every spec field the identity carries maps 1:1, except the few whose
    identity default ("not set") differs from the spec default: those are
    passed only when set, so the spec keeps its own default exactly where
    the generators leave the key out.
    """
    import dataclasses

    spec_fields = {f.name for f in dataclasses.fields(_spec_class(identity.direction))}
    id_fields = {f.name: f for f in dataclasses.fields(KernelIdentity)}
    d = identity.direction
    kw = {}
    for name, fld in id_fields.items():
        if name not in spec_fields or name in _IDENTITY_BASE_FIELDS:
            continue
        value = getattr(identity, name)
        default = fld.default
        if name == "acc_epilogue":
            if value != default:
                raise LookupError(
                    f"accumulator epilogue {value!r} is not built from an identity"
                )
            continue
        if name in ("lds_layout", "num_load_waves", "streamk_reduction"):
            # Unset in the identity = the spec's own default.
            if value != default:
                kw[name] = value
            continue
        if name == "ws_replicas":
            if value:
                kw[name] = value
            continue
        if name == "lds_k_pad":
            # 0 is also the explicit pad of the XOR-swizzled (unpadded) dgrad
            # tile; elsewhere it means "unset" (the spec derives a pad).
            if value or (d == "dgrad" and identity.lds_xor):
                kw[name] = value
            elif d == "wgrad":
                derived = _wgrad_default_lds_k_pad(identity)
                if derived is not None:
                    kw[name] = derived
            continue
        if name in ("vector_size_a", "vector_size_b", "vector_size_c"):
            # 0 = derived by the builder (the group-merged kernels).
            if value != 0:
                kw[name] = value
            continue
        if d == "fwd" and name == "prefetch_regs":
            # The identity's int is shared with wgrad; fwd's spec takes a bool.
            if value:
                kw[name] = True
            continue
        if d == "dgrad" and name == "max_sub_gemms":
            kw[name] = value
            continue
        if value != default or name in _ALWAYS_SET_SPEC_FIELDS:
            kw[name] = value
    return kw


# Spec fields every generator passes, even at the identity's default.
_ALWAYS_SET_SPEC_FIELDS = frozenset(
    (
        "tile_m",
        "tile_n",
        "tile_k",
        "warp_m",
        "warp_n",
        "warp_tile_m",
        "warp_tile_n",
        "warp_tile_k",
        "pipeline",
        "epilogue",
        "wave_size",
    )
)


def _wgrad_default_lds_k_pad(identity: KernelIdentity):
    """The row pad the wgrad generator derives for ``identity``'s geometry."""
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    return WgradConvSpec.default_lds_k_pad(
        arch=identity.arch,
        tile_k=identity.tile_k,
        dtype_a=storage_dtype(identity.dtype_a),
        dtype_b=storage_dtype(identity.dtype_b),
        lds_k_outer=identity.lds_k_outer,
        wave_size=identity.wave_size,
    )


def _identity_caps(identity: KernelIdentity) -> dict:
    """The capability axes (probe problem) a job of ``identity`` is built for,
    spelled as the generators spell them."""
    d = identity.direction
    if d in ("fwd", "wgrad"):
        if identity.group_merge > 1:
            return dict(grouped=True, group_merge=identity.group_merge)
        if d == "fwd" and identity.two_stage:
            return dict(grouped=True)
        return dict(grouped=identity.grouped, is_3d=identity.is_3d)
    if identity.dy_halo:
        return {
            "grouped": True,
            "stride": 1,
            "dilation": 1,
            "halo_filter": identity.filter_h,
            "halo_max_wo": identity.halo_max_wo,
        }
    if identity.patch:
        return dict(grouped=False, tilde=True, patch=True)
    if identity.stride_h == 0:
        return {"grouped": identity.grouped, "tilde": True, "is_3d": identity.is_3d}
    caps = {
        "grouped": identity.grouped,
        "stride": identity.stride_h,
        "dilation": identity.dilation_h,
        "is_3d": identity.is_3d,
    }
    if identity.tapk_xhalo or identity.tapk_pp_xhalo:
        caps["xhalo"] = True
    return caps


def _generator_identity(identity: KernelIdentity, kw: dict, caps: dict):
    """The identity a generator records for ``(kw, caps)``: the inverse's
    check that every field of ``identity`` came from the job."""
    d = identity.direction
    dtypes = (identity.dtype_a, identity.dtype_b, identity.dtype_d)
    fields = dict(
        arch=identity.arch,
        direction=d,
        algorithm="implicit_gemm",
        llvm_flavor=identity.llvm_flavor,
        dtype_a=dtypes[0],
        dtype_b=dtypes[1],
        dtype_d=dtypes[2],
        grouped=caps.get("grouped", False),
        is_3d=caps.get("is_3d", False),
    )
    id_cfg = dict(kw)
    if d == "fwd" and id_cfg.get("prefetch_regs"):
        id_cfg["prefetch_regs"] = 1
    if caps.get("group_merge", 1) > 1:
        fields.update(vector_size_a=0, vector_size_b=0, vector_size_c=0)
    if d == "fwd":
        fields["two_stage"] = identity.two_stage
        fields.update(_async_chunks(kw, dtypes, caps, identity.arch))
    elif d == "wgrad":
        chunks = _wgrad_async_chunks(kw, dtypes, caps, identity.arch)
        if chunks is None:
            raise LookupError(
                f"{identity.label()}: the async wgrad loop cannot serve this "
                "configuration"
            )
        fields.update(chunks)
    else:
        for name in _IDENTITY_ONLY_FIELDS["dgrad"]:
            fields[name] = getattr(identity, name)
    fields.update(id_cfg)
    try:
        return KernelIdentity(**fields)
    except TypeError as e:  # a spec kwarg the identity does not record
        raise LookupError(f"{identity.label()}: {e}") from None


def job_from_identity(identity: KernelIdentity, *, validate: bool = True) -> BuildJob:
    """The job of ``identity`` read off its own fields, without the grid.

    The identity records every spec field that changes the emitted ISA, so
    the spec kwargs map 1:1 from it and the capability axes follow from its
    capability fields. This builds kernels the default grid does not walk
    -- a pinned table's opt-in knob sets, or a grid narrowed by the
    ``ROCKE_AOT_*`` scoping variables -- from the identity alone. The job's
    identity is rebuilt the way the generators record it and must equal
    ``identity``; for every identity the generators produce the job is the
    one they build (tests/test_aot_jobs_from_identity.py).

    Raises ``LookupError`` for an identity no job can produce: a field the
    spec does not have, one that is not a spec field and not a capability
    the job can take, or (``validate``) a configuration its direction's spec
    validator refuses on the identity's arch.
    """
    import dataclasses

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
            "the AOT jobs build A, B and D in one dtype (tf32: tf32/tf32/fp32)"
        )
    if identity.warp_tile_m != identity.warp_tile_n:
        raise LookupError("the AOT jobs build square warp tiles only")
    target = ArchTarget.from_gfx(identity.arch)
    if target.wave_size != identity.wave_size:
        raise LookupError(
            f"{identity.arch} runs wave{target.wave_size}, the identity records "
            f"wave{identity.wave_size}"
        )
    wt = identity.warp_tile_m
    atom = target.mma.select_largest_k(
        family="wmma" if target.wave_size == 32 else "mma",
        a_dtype=identity.dtype_a,
        b_dtype=identity.dtype_a,
        c_dtype="fp32",
        m=wt,
        n=wt,
    )
    if atom is None or atom.k != identity.warp_tile_k:
        raise LookupError(
            f"no {wt}x{wt}x{identity.warp_tile_k} {identity.dtype_a} MMA atom on "
            f"{identity.arch}"
        )
    d = identity.direction
    spec_fields = {f.name for f in dataclasses.fields(_spec_class(d))}
    allowed = _IDENTITY_BASE_FIELDS | _IDENTITY_ONLY_FIELDS[d]
    for fld in dataclasses.fields(KernelIdentity):
        name = fld.name
        if name in spec_fields or name in allowed:
            continue
        if name == "group_merge" or (d == "dgrad" and name in ("halo_max_wo",)):
            continue
        if getattr(identity, name) != fld.default:
            raise LookupError(
                f"{identity.label()}: {name}={getattr(identity, name)!r} is not "
                f"a {d} spec field or capability"
            )
    kw = _identity_spec_kwargs(identity)
    caps = _identity_caps(identity)
    rebuilt = _generator_identity(identity, kw, caps)
    if rebuilt != identity:
        diff = {
            f.name: (getattr(identity, f.name), getattr(rebuilt, f.name))
            for f in dataclasses.fields(KernelIdentity)
            if getattr(identity, f.name) != getattr(rebuilt, f.name)
        }
        raise LookupError(
            f"{identity.label()}: no job records this identity "
            f"(identity vs job: {diff})"
        )
    job = BuildJob(identity=identity, direction=d, spec_kwargs=kw, caps=caps)
    if validate:
        why = _spec_invalid_reason(job, identity.arch, identity.dtype_a)
        if why:
            raise LookupError(f"{identity.label()}: not a valid {d} spec: {why}")
    return job


def _spec_invalid_reason(job: BuildJob, arch: str, dtype: str) -> Optional[str]:
    """Why ``job``'s spec does not build on ``arch`` (its direction's
    validator), or ``None``. The grid's own limits are not applied."""
    try:
        spec = spec_for_job(job, dtype)
        spec.validate()
        if job.direction == "fwd":
            from kernels.common.conv_implicit_gemm import is_valid_spec as valid
        elif job.direction == "wgrad":
            from kernels.common.conv_implicit_gemm_wgrad import (
                is_valid_wgrad_spec as valid,
            )
        else:
            from kernels.common.conv_implicit_gemm_dgrad import (
                is_valid_dgrad_spec as valid,
            )
        ok, why = valid(spec, arch=arch)
    except (ValueError, TypeError) as e:
        return str(e) or type(e).__name__
    return None if ok else (why or "rejected")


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
) -> int:
    """Raw candidate count ``kernel_sweep.enumerate_jobs`` walks, before
    dedup/validation.

    ``llvm_flavor`` is the flavor the enumeration records (see
    :func:`_job_flavor`); it gates the cluster split-K forward jobs.

    Cheap: it runs only the geometry filter and multiplies out the inner axes,
    without building a single identity -- which is where enumeration spends
    its time. Used as the denominator of the enumeration progress. The dgrad
    grid of :data:`CACHE_DGRAD_PGR_ARCHS` is the exception: it is walked.

    Counted per direction rather than once over a shared grid: wgrad walks a
    wider one (see :func:`_grid_axes`).
    """
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    da, db, _ = dtype_triple(dtype)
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
        if direction == "dgrad" and target.gfx in CACHE_DGRAD_PGR_ARCHS:
            # The register-prefetch / A-pad twins and the tile_k 128
            # geometries of :func:`_dgrad_jobs` (WIP) are counted by walking
            # it: their rules are per job, not products of the axes below.
            total += sum(
                1
                for _ in _dgrad_jobs(
                    target.gfx,
                    dtype,
                    wave_size,
                    mma_family,
                    target,
                    CACHE_DGRAD_MAX_SUB_GEMMS,
                )
            )
            continue
        for geo in _geometries(target, mma_family, da, db, direction):
            pipeline = geo[6]
            if not _aot_pipeline(direction, pipeline):
                continue
            if direction == "fwd":
                # As _fwd_jobs: a narrowed cache builds the default epilogue
                # at c = 1, on the lds_xor loops only.
                lean = geo[7] == "default" and 1 not in _VECS
                g6 = geo[:6]
                total += (len(_VECS) if lean else vecs) * sum(
                    sum(
                        len(_fwd_split_atomic_variants(kl, v))
                        for v in _fwd_job_variants(kl, g6, geo[7], caps, wave_size)
                    )
                    for kl, caps in _fwd_kloop_caps(pipeline, target.gfx)
                    if (not lean or kl.get("lds_xor")) and _fwd_kloop_in_scope(kl, *g6)
                )
                if 8 in _VECS:
                    # The K-loop variants of the (8, 8, 8) plain-loop kernel.
                    total += layouts * len(
                        _fwd_loop_variants(target.gfx, dtype, geo[:6], pipeline, geo[7])
                    )
                total += len(_fwd_patch_variants(target.gfx, dtype, geo))
                if _fwd_merged_geometry(geo):
                    total += len(_FWD_GROUP_MERGES) * len(_fwd_merged_k_loops())
                if fwd_split and _fwd_split_geometry(geo):
                    total += len(_fwd_split_vecs(geo[8])) ** 2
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
                if 8 in _VECS and _wgrad_prefetch_global_regs_geometry(
                    target.gfx, geo[:6]
                ):
                    # The register-prefetch variants of the (8, 8) kernel.
                    total += layouts * sum(
                        _wgrad_prefetch_global_regs_stage(geo[7], sk, ts)
                        for sk in split_ks
                        for ts in _wgrad_two_stages(sk)
                    )
                total += merged
                total += layouts * len(
                    _wgrad_streamk_builds(
                        geo[7], geo[1], dtype, streamk_modes, streamk_reductions
                    )
                )
            elif direction == "dgrad":
                if _is_variant_geometry(geo[:7], target.gfx, dtype):
                    # The variants (twins, tile_k 128) are counted by walking
                    # the geometry: the few of them make that cheap.
                    total += sum(
                        1
                        for _ in _dgrad_jobs(
                            target.gfx,
                            dtype,
                            wave_size,
                            mma_family,
                            target,
                            CACHE_DGRAD_MAX_SUB_GEMMS,
                            geometries=[geo],
                        )
                    )
                    continue
                ukd = DgradConvSpec.default_uniform_k_decode(
                    arch=target.gfx, wave_size=wave_size, pipeline=pipeline
                )
                # each job and its register-prefetch / A-pad twins
                total += vecs * sum(
                    (
                        (
                            len(CACHE_DGRAD_TAPK_PREFETCH)
                            + len(CACHE_DGRAD_XHALO_TPF) * len(CACHE_DGRAD_XHALO_KNOBS)
                        )
                        * len(CACHE_DGRAD_B_KPACK)
                        if t
                        else 1
                        + len(
                            _dgrad_pgr_twins(
                                target.gfx,
                                dtype,
                                dict(
                                    uniform_k_decode=ukd,
                                    pipeline=pipeline,
                                    tile_k=geo[2],
                                ),
                            )
                        )
                    )
                    for caps in _dgrad_caps()
                    for t in _dgrad_tap_outer_variants(caps, wave_size, pipeline)
                )
                total += len(_dgrad_halo_jobs_for(target.gfx, geo, wave_size, db))
                if 8 in _VECS:
                    # The split-K (atomic dX) variants of the (8, 8) kernel.
                    total += sum(
                        len(
                            _dgrad_split_ks(
                                target.gfx,
                                wave_size,
                                8,
                                8,
                                pipeline,
                                geo[7],
                                caps,
                                geo[:6],
                            )
                        )
                        for caps in _dgrad_caps()
                    )
                if _is_patch_geometry(geo, target.gfx, dtype):
                    total += len(_patch_vecs(geo)) * (
                        1
                        + len(
                            _dgrad_pgr_twins(
                                target.gfx,
                                dtype,
                                {
                                    "uniform_k_decode": ukd,
                                    "pipeline": pipeline,
                                    "tile_k": geo[2],
                                },
                            )
                        )
                    )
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
    jobs = _direction_jobs_all(
        direction,
        arch,
        dtype,
        target,
        split_ks,
        max_sub_gemms,
        streamk_modes=streamk_modes,
        streamk_reductions=streamk_reductions,
        **kw,
    )
    # The group-merged, stream-K, halo and patch generators build 2-D
    # kernels only; drop whatever rank CACHE_SPATIAL_3D did not ask for.
    jobs = (j for j in jobs if j.identity.is_3d in CACHE_SPATIAL_3D)
    if direction in ("fwd", "dgrad") and arch in CACHE_OUT_NCHW_ARCHS:
        return _with_out_nchw_twins(jobs)
    return jobs


#: WIP (gfx950): NCHW-output twins (ImplicitGemmConvSpec.out_nchw /
#: DgradConvSpec.out_nchw) of the listed fwd / dgrad labels only, at the store
#: widths listed per label (kernels/conv/out_nchw_cells.py).
CACHE_OUT_NCHW_ARCHS = frozenset({"gfx950"})


def _flavorless(label: str) -> str:
    """``label`` without its trailing LLVM flavor token (``-llvm24``)."""
    head, _, last = label.rpartition("-")
    return head if last.startswith("llvm") else label


def out_nchw_widths() -> Dict[str, Tuple[int, ...]]:
    """The out_nchw cells keyed on their flavor-less labels: a flavor bump
    keeps the twins of the same kernels instead of silently matching none."""
    from kernels.conv.out_nchw_cells import OUT_NCHW_CELLS

    return {_flavorless(label): widths for label, widths in OUT_NCHW_CELLS.items()}


def _with_out_nchw_twins(jobs: Iterable[BuildJob]) -> Iterator[BuildJob]:
    from dataclasses import replace

    cells = out_nchw_widths()
    for job in jobs:
        yield job
        for v in cells.get(_flavorless(job.identity.label()), ()):
            yield replace(
                job,
                identity=replace(job.identity, out_nchw=v),
                spec_kwargs={**job.spec_kwargs, "out_nchw": v},
            )


def _direction_jobs_all(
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
    if caps.get("patch"):
        if direction == "fwd":
            # The forward patch GEMM runs the width-folded problem (X == 1).
            return ConvProblem(N=1, Hi=16, Wi=8, C=128, K=64, Y=2, X=1, sH=2, sW=1)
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
    depth = {}
    if caps.get("is_3d"):
        # NDHWC: same rules along depth, so the binary decodes a real D axis.
        depth = dict(Di=extent, Z=3, sD=stride, dD=dilation, pD=dilation)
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
        # An x-halo dgrad binary serves pW == 0 only.
        pW=0 if caps.get("xhalo") else dilation,
        groups=groups,
        **depth,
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
