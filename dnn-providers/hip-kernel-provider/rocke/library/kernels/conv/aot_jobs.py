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
  On the RDNA4 targets (``CACHE_RDNA4_ARCHS``) the M-outer loader keeps
  its split-K kernels two-stage only, and every default-epilogue M-outer
  geometry also gets the register-transpose kernels (``reg_transpose``) at a, b in
  ``CACHE_REGT_VECS`` with their twins: the stepped address decode
  (``regt_addr_step``), the register-prefetch K loop (``regt_prefetch``
  mode 3 on ``CACHE_REGT_PREFETCH_KV_TILES``), the paired-lane atomic
  epilogue of the 16-bit atomic split-K kernels (``wmma_atomic_pair``) and
  the ungrouped filter-row X run (``x_run``), limited to the configurations
  listed in ``CACHE_WGRAD_REGT_KERNELS``.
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
from dataclasses import dataclass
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
# ---- RDNA deep-K tiles -------------------------------------------------------
# The gfx12 RDNA targets (gfx1200 / gfx1201 and their generic target) also
# build the forward geometries and the wgrad register-transpose geometries above
# at tile_k 128, the gfx11 generic target the forward ones only: few-wave tiles
# over a deep reduction (small grids, wide channels) halve their K-loop barriers
# there and lead those rows. Appended after the base product (see
# :func:`_geometries`), so the geometry order and the enumeration chunks of every
# other target are unchanged.
CACHE_RDNA4_ARCHS: Tuple[str, ...] = ("gfx1200", "gfx1201", "gfx12-generic")
CACHE_RDNA3_ARCHS: Tuple[str, ...] = ("gfx11-generic",)
CACHE_RDNA_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS + CACHE_RDNA3_ARCHS
CACHE_RDNA_EXTRA_TILE_K: Tuple[int, ...] = (128,)
# The directions that walk that axis, each building only its listed, GPU-verified
# kernels there: forward the deep-K and knob rows of the target's family
# (_fwd_rdna_deep_k_rows, _fwd_rdna_knob_rows), wgrad (gfx12 RDNA only) the
# register-transpose rows (CACHE_WGRAD_REGT_KERNELS: the register-transpose /
# two-stage / x_run kernels); wgrad's M-outer kernels stay off it. dgrad's
# tile_k 128 kernels are not verified, so the axis stays off there.
CACHE_RDNA4_EXTRA_TILE_K_DIRECTIONS: Tuple[str, ...] = ("fwd", "wgrad")
CACHE_RDNA3_EXTRA_TILE_K_DIRECTIONS: Tuple[str, ...] = ("fwd",)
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
# Two-stage (f32 workspace) split-K on the RDNA4 targets: built on the cover
# above and on these (tile_m, tile_n, tile_k, warp_m, warp_n), the geometries
# of the gfx1201 wgrad rows a two-stage kernel won (M-outer loader: small
# tiles over a deep reduction; register-transpose loader: the wide tiles).
# The cshuffle epilogue and the async loop keep the cover above.
CACHE_WGRAD_WMMA_TWO_STAGE_RDNA4_GEOMETRIES: Tuple[
    Tuple[int, int, int, int, int], ...
] = (
    (16, 16, 32, 1, 1),
    (32, 16, 32, 2, 1),
    (32, 32, 32, 2, 2),
    (32, 32, 64, 2, 2),
    (64, 64, 16, 1, 4),
    (64, 64, 16, 2, 2),
    (64, 192, 16, 4, 2),
    (16, 128, 128, 1, 4),
    (64, 192, 128, 4, 4),
    (128, 192, 64, 4, 2),
    (128, 256, 64, 2, 8),
    (192, 192, 64, 2, 4),
    (256, 192, 64, 2, 4),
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

# ---- RDNA4 wgrad: register-transpose kernels (WgradConvSpec.reg_transpose) --
# The WMMA targets have no LDS transpose read, so the K-outer tile that
# removes wgrad's per-element transpose-on-store on gfx950 / gfx1250 is not
# available there. The register-transpose load is their alternative:
# 8(K) x v(free) micro-tiles, transposed in VGPRs, one 16-byte LDS store per
# row. Built next to (never instead of) the M-outer kernels, on every
# geometry of the wgrad grid of these targets, at the free-axis widths below:
# the width is exact in this mode (a tile that cannot be split 8 x v per
# thread is rejected), so each width is its own binary. Width 1 (scalar
# loads, wide stores) is left to the M-outer kernels, which load scalar the
# same way.
CACHE_REGT_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS
CACHE_REGT_VECS: Tuple[int, ...] = (2, 4, 8)
# The register-transpose kernels without the prefetch loop (and with mode 3)
# are built with the stepped micro-tile address decode (regt_addr_step): it
# measured faster on the stride-1 rows and takes the per-column decode itself
# where the step does not apply. The plain decode is kept next to it on block
# tiles up to 128 x 128, where it measured faster on the stride-2 and 2x2 rows.
CACHE_REGT_ADDR_STEP = True
CACHE_WGRAD_REGT_PLAIN_DECODE_MAX_TILE = 128
# Mode 3 of the register-prefetch K loop (LDS-only in-loop barriers, the
# prefetch pinned ahead of the MMAs and branch-guarded reads; see
# WgradConvSpec.regt_prefetch), built as a twin of the plain register-
# transpose kernel (with the same regt_addr_step choice) on these (tile_m,
# tile_n, tile_k, warp_m, warp_n, warp tile) wgrad geometries only: the
# small-accumulator tiles of 1-16 waves that each won a measured gfx1201 row.
# Not built: the big-accumulator tiles (the prefetch registers cost occupancy
# or spill) and the tiles that were slower on their rows.
CACHE_REGT_PREFETCH_KV_TILES: Tuple[Tuple[int, ...], ...] = (
    (64, 64, 128, 2, 2, 16),
    (64, 64, 128, 4, 1, 16),
    (64, 64, 128, 1, 4, 16),
    (64, 64, 64, 1, 2, 16),
    (128, 64, 128, 4, 1, 16),
    (128, 64, 128, 2, 2, 16),
    (128, 64, 128, 1, 4, 16),
    (128, 64, 64, 4, 1, 16),
    (64, 128, 128, 1, 4, 16),
    (64, 128, 128, 2, 2, 16),
    (64, 128, 128, 2, 4, 16),
    (64, 128, 128, 4, 2, 16),
    (64, 128, 128, 4, 4, 16),
    (64, 128, 128, 2, 8, 16),
    (32, 64, 128, 2, 2, 16),
    (32, 64, 128, 2, 4, 16),
    (64, 32, 128, 1, 2, 16),
    (64, 32, 128, 2, 1, 16),
    (64, 32, 128, 2, 2, 16),
    (64, 32, 128, 4, 1, 16),
    (64, 32, 128, 4, 2, 16),
    (128, 128, 64, 2, 2, 16),
    (128, 128, 64, 4, 1, 16),
    (32, 128, 128, 2, 4, 16),
    (128, 32, 64, 4, 1, 16),
)
# Packed-atomic split-K kernels (split_k > 1, not two-stage) are cached on the
# register-transpose loader only: on gfx1201 the atomic won only on regt
# geometries, so the M-outer loader keeps its two-stage split-K kernels alone.
CACHE_WGRAD_ATOMIC_REGT_ONLY_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS
# The paired-lane WMMA split-K atomic epilogue (WgradConvSpec.wmma_atomic_pair,
# tag "apr"): a twin of every register-transpose atomic split-K (16-bit dW)
# kernel. One full packed atomic per two accumulator rows instead of one
# zero-partner atomic per element.
CACHE_WGRAD_ATOMIC_PAIR_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS
# The (x, c) filter-row X run (WgradConvSpec.x_run, tag "xrun"): an ungrouped
# twin of the register-prefetch regt jobs, for the small-C patch stems (C = 3,
# stride == filter, no padding) whose per-channel run otherwise forces scalar
# X loads. Unsplit / paired-atomic split-K, 16-byte dY loads, tiles of at
# least 64 x 64 (the stem GEMMs are large in M and N).
CACHE_WGRAD_XRUN_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS
CACHE_WGRAD_XRUN_VECS: Tuple[int, ...] = (4, 8)
# The register-transpose configurations above span every geometry and twin;
# these targets build only the ones in CACHE_WGRAD_REGT_KERNELS
# (kernels/conv/rdna4_wgrad_regt_kernels.py): the kernels that won, or were
# finalists for, a row of the RDNA4 wgrad benchmark corpus.
CACHE_WGRAD_REGT_KERNEL_ARCHS: Tuple[str, ...] = CACHE_RDNA4_ARCHS


def _wgrad_regt_addr_steps(arch: str, tile_m: int, tile_n: int) -> Tuple[bool, ...]:
    """``regt_addr_step`` values built for a wgrad register-transpose kernel:
    the stepped decode, plus the plain one on block tiles up to
    CACHE_WGRAD_REGT_PLAIN_DECODE_MAX_TILE."""
    if not CACHE_REGT_ADDR_STEP:
        return (False,)
    if max(tile_m, tile_n) <= CACHE_WGRAD_REGT_PLAIN_DECODE_MAX_TILE:
        return (True, False)
    return (True,)


def _regt_prefetch_modes(geometry: Tuple[int, ...]) -> Tuple[int, ...]:
    """``regt_prefetch`` values built for a wgrad register-transpose geometry
    ((tile_m, tile_n, tile_k, warp_m, warp_n, warp tile)): 0 always, and mode 3
    where it is in CACHE_REGT_PREFETCH_KV_TILES."""
    if tuple(geometry[:6]) in CACHE_REGT_PREFETCH_KV_TILES:
        return (0, 3)
    return (0,)


def _wgrad_atomic_pairs(
    arch: str, split_k: int, two_stage: bool, dtype_d: str
) -> Tuple[bool, ...]:
    """``wmma_atomic_pair`` values built for a register-transpose wgrad job."""
    if (
        arch in CACHE_WGRAD_ATOMIC_PAIR_ARCHS
        and split_k > 1
        and not two_stage
        and dtype_d in ("fp16", "bf16")
    ):
        return (False, True)
    return (False,)


def _wgrad_x_run_split(split_k: int, two_stage: bool, apr: bool) -> bool:
    """The split-K reductions an x_run twin is built for: unsplit, and the
    paired-lane atomic split-K (the stem rows with the smallest grids)."""
    return split_k == 1 or (not two_stage and apr)


def _wgrad_x_run(cfg: dict, arch: str) -> bool:
    """Whether a register-transpose wgrad job ``cfg`` gets an ungrouped
    ``x_run`` twin."""
    return (
        arch in CACHE_WGRAD_XRUN_ARCHS
        and _wgrad_x_run_split(
            cfg.get("split_k", 1),
            bool(cfg.get("two_stage")),
            bool(cfg.get("wmma_atomic_pair")),
        )
        and cfg.get("regt_prefetch", 0) > 0
        and cfg.get("vector_size_a") == 8
        and cfg.get("vector_size_b") in CACHE_WGRAD_XRUN_VECS
        and cfg["tile_m"] >= 64
        and cfg["tile_n"] >= 64
    )


def _wgrad_split_reductions(arch: str, split_k: int, regt: bool) -> Tuple[bool, ...]:
    """The ``two_stage`` values built for one wgrad loader at ``split_k``."""
    stages = _wgrad_two_stages(split_k)
    if split_k > 1 and not regt and arch in CACHE_WGRAD_ATOMIC_REGT_ONLY_ARCHS:
        return tuple(t for t in stages if t)
    return stages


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

# ---- RDNA forward rows -------------------------------------------------------
# What the RDNA targets (CACHE_RDNA_ARCHS) add to the forward grid is listed
# kernel by kernel: the tile_k 128 kernels of the base grid
# (CACHE_RDNA_EXTRA_TILE_K) and the knob kernels are built only where a row
# below names them. The rows are the configurations that led a forward corpus
# row on these targets or were among its finalists; the rest of the tile_k 128
# product and of the knob twins is left out to bound the cache. Every listed
# kernel is grouped, with 16x16 WMMA warp tiles and the cshuffle epilogue; the
# other targets build none of them.
CACHE_FWD_RDNA_VEC = 8
# tile_k 128 kernels without a knob: (tile_m, tile_n, warp_m, warp_n,
# pipeline, group_merge). group_merge 0 is the plain kernel with
# CACHE_FWD_RDNA_VEC-wide vectors and the plain K loop; Gm > 1 the
# group-merged kernel of CACHE_FWD_GROUP_MERGES (vector widths derived by the
# builder), plain K loop.
CACHE_FWD_RDNA4_DEEP_K_ROWS: Tuple[tuple, ...] = (
    (16, 16, 1, 1, "mem", 0),
    (16, 16, 1, 1, "wavelet", 0),
    (16, 32, 1, 1, "wavelet", 0),
    (16, 32, 1, 2, "mem", 0),
    (16, 32, 1, 2, "wavelet", 0),
    (16, 64, 1, 1, "wavelet", 0),
    (16, 64, 1, 2, "wavelet", 0),
    (16, 64, 1, 4, "mem", 0),
    (16, 64, 1, 4, "wavelet", 0),
    (16, 128, 1, 2, "wavelet", 0),
    (16, 128, 1, 4, "wavelet", 0),
    (32, 16, 1, 1, "wavelet", 0),
    (32, 16, 2, 1, "mem", 8),
    (32, 16, 2, 1, "mem", 16),
    (32, 16, 2, 1, "wavelet", 0),
    (32, 16, 2, 1, "wavelet", 16),
    (32, 32, 1, 1, "wavelet", 0),
    (32, 32, 1, 2, "wavelet", 0),
    (32, 32, 2, 1, "mem", 0),
    (32, 32, 2, 1, "wavelet", 0),
    (32, 32, 2, 2, "mem", 0),
    (32, 32, 2, 2, "mem", 8),
    (32, 32, 2, 2, "mem", 16),
    (32, 32, 2, 2, "wavelet", 0),
    (32, 64, 1, 2, "wavelet", 0),
    (32, 64, 1, 4, "mem", 0),
    (32, 64, 1, 4, "wavelet", 0),
    (32, 64, 2, 1, "wavelet", 0),
    (32, 64, 2, 2, "mem", 0),
    (32, 64, 2, 2, "wavelet", 0),
    (32, 64, 2, 4, "mem", 0),
    (32, 64, 2, 4, "wavelet", 0),
    (32, 128, 1, 2, "wavelet", 0),
    (32, 128, 1, 4, "wavelet", 0),
    (32, 128, 1, 8, "wavelet", 0),
    (32, 128, 2, 1, "wavelet", 0),
    (32, 128, 2, 2, "wavelet", 0),
    (32, 128, 2, 4, "wavelet", 0),
    (32, 128, 2, 8, "wavelet", 0),
    (64, 16, 2, 1, "wavelet", 0),
    (64, 16, 4, 1, "mem", 8),
    (64, 16, 4, 1, "mem", 16),
    (64, 16, 4, 1, "wavelet", 8),
    (64, 16, 4, 1, "wavelet", 16),
    (64, 32, 1, 2, "wavelet", 0),
    (64, 32, 2, 1, "wavelet", 0),
    (64, 32, 2, 2, "wavelet", 0),
    (64, 32, 4, 1, "wavelet", 0),
    (64, 32, 4, 2, "mem", 0),
    (64, 32, 4, 2, "mem", 8),
    (64, 32, 4, 2, "mem", 16),
    (64, 32, 4, 2, "mem", 32),
    (64, 32, 4, 2, "wavelet", 0),
    (64, 32, 4, 2, "wavelet", 16),
    (64, 64, 1, 2, "wavelet", 0),
    (64, 64, 1, 4, "wavelet", 0),
    (64, 64, 2, 1, "wavelet", 0),
    (64, 64, 2, 2, "mem", 0),
    (64, 64, 2, 2, "wavelet", 0),
    (64, 64, 2, 4, "mem", 0),
    (64, 64, 2, 4, "wavelet", 0),
    (64, 64, 4, 1, "mem", 0),
    (64, 64, 4, 1, "wavelet", 0),
    (64, 64, 4, 2, "mem", 0),
    (64, 64, 4, 2, "wavelet", 0),
    (64, 64, 4, 4, "mem", 0),
    (64, 128, 1, 8, "mem", 0),
    (64, 128, 2, 4, "mem", 0),
    (64, 128, 4, 2, "mem", 0),
    (128, 16, 4, 1, "mem", 16),
    (128, 16, 8, 1, "mem", 8),
    (128, 16, 8, 1, "mem", 16),
    (128, 64, 4, 2, "mem", 0),
    (128, 64, 4, 4, "mem", 0),
    (128, 64, 8, 2, "mem", 0),
)
# Knob kernels (ImplicitGemmConvSpec uniform_k_decode "ukd", lds_swizzle
# "lxs", regt_prefetch "rtp1", group_fast_raster "gfr"; mem pipeline,
# CACHE_FWD_RDNA_VEC-wide vectors): (tile_m, tile_n, tile_k, warp_m, warp_n,
# uniform_k_decode, lds_swizzle, regt_prefetch, group_fast_raster). The
# group-fast raster kernels serve grouped problems only
# (identity_supports_problem).
CACHE_FWD_RDNA4_KNOB_ROWS: Tuple[Tuple[int, ...], ...] = (
    (16, 16, 32, 1, 1, 1, 0, 0, 0),
    (16, 16, 64, 1, 1, 1, 0, 0, 0),
    (16, 32, 32, 1, 1, 1, 1, 0, 0),
    (16, 32, 32, 1, 2, 1, 0, 0, 0),
    (16, 32, 32, 1, 2, 1, 1, 0, 0),
    (16, 32, 64, 1, 1, 1, 0, 0, 0),
    (16, 32, 64, 1, 1, 1, 1, 0, 0),
    (16, 32, 64, 1, 2, 1, 0, 0, 0),
    (16, 32, 64, 1, 2, 1, 1, 0, 0),
    (16, 32, 128, 1, 2, 1, 0, 0, 0),
    (16, 32, 128, 1, 2, 1, 1, 0, 0),
    (16, 64, 64, 1, 2, 1, 1, 0, 0),
    (16, 64, 64, 1, 4, 1, 0, 0, 0),
    (16, 64, 64, 1, 4, 1, 1, 0, 0),
    (16, 64, 64, 1, 4, 1, 1, 1, 0),
    (16, 64, 128, 1, 4, 1, 0, 0, 0),
    (16, 64, 128, 1, 4, 1, 1, 0, 0),
    (16, 64, 128, 1, 4, 1, 1, 1, 0),
    (16, 128, 64, 1, 4, 1, 1, 0, 0),
    (16, 128, 128, 1, 8, 1, 1, 1, 0),
    (32, 16, 32, 2, 1, 1, 0, 0, 0),
    (32, 16, 32, 2, 1, 1, 1, 0, 0),
    (32, 16, 32, 2, 1, 1, 1, 0, 1),
    (32, 32, 16, 1, 1, 1, 0, 0, 0),
    (32, 32, 16, 1, 2, 1, 1, 0, 0),
    (32, 32, 16, 2, 1, 1, 1, 0, 0),
    (32, 32, 32, 1, 1, 1, 0, 0, 0),
    (32, 32, 32, 1, 1, 1, 1, 0, 0),
    (32, 32, 32, 1, 2, 1, 1, 0, 0),
    (32, 32, 32, 2, 1, 1, 1, 0, 0),
    (32, 32, 32, 2, 2, 1, 0, 0, 0),
    (32, 32, 32, 2, 2, 1, 1, 0, 0),
    (32, 32, 32, 2, 2, 1, 1, 1, 0),
    (32, 32, 64, 1, 1, 1, 0, 0, 0),
    (32, 32, 64, 1, 1, 1, 1, 0, 0),
    (32, 32, 64, 1, 2, 1, 0, 0, 0),
    (32, 32, 64, 1, 2, 1, 1, 0, 0),
    (32, 32, 64, 2, 1, 1, 0, 0, 0),
    (32, 32, 64, 2, 1, 1, 1, 0, 0),
    (32, 32, 64, 2, 2, 1, 0, 0, 0),
    (32, 32, 64, 2, 2, 1, 1, 0, 0),
    (32, 32, 64, 2, 2, 1, 1, 1, 0),
    (32, 32, 128, 2, 1, 1, 1, 0, 0),
    (32, 32, 128, 2, 2, 1, 0, 0, 0),
    (32, 32, 128, 2, 2, 1, 1, 0, 0),
    (32, 32, 128, 2, 2, 1, 1, 1, 0),
    (32, 64, 32, 1, 1, 1, 1, 0, 0),
    (32, 64, 32, 1, 4, 1, 1, 0, 0),
    (32, 64, 32, 2, 2, 1, 1, 0, 0),
    (32, 64, 64, 1, 2, 1, 0, 0, 0),
    (32, 64, 64, 1, 4, 1, 0, 0, 0),
    (32, 64, 64, 1, 4, 1, 1, 0, 0),
    (32, 64, 64, 1, 4, 1, 1, 1, 0),
    (32, 64, 64, 2, 1, 1, 1, 0, 0),
    (32, 64, 64, 2, 2, 1, 0, 0, 0),
    (32, 64, 64, 2, 2, 1, 1, 0, 0),
    (32, 64, 64, 2, 2, 1, 1, 1, 0),
    (32, 64, 64, 2, 4, 1, 0, 0, 0),
    (32, 64, 64, 2, 4, 1, 1, 0, 0),
    (32, 64, 64, 2, 4, 1, 1, 1, 0),
    (32, 64, 128, 1, 2, 1, 1, 0, 0),
    (32, 64, 128, 1, 4, 1, 0, 0, 0),
    (32, 64, 128, 1, 4, 1, 1, 1, 0),
    (32, 64, 128, 2, 1, 1, 1, 0, 0),
    (32, 64, 128, 2, 2, 1, 1, 0, 0),
    (32, 64, 128, 2, 2, 1, 1, 1, 0),
    (32, 64, 128, 2, 4, 1, 0, 0, 0),
    (32, 64, 128, 2, 4, 1, 1, 0, 0),
    (32, 64, 128, 2, 4, 1, 1, 1, 0),
    (32, 128, 32, 1, 1, 1, 1, 0, 0),
    (32, 128, 32, 1, 4, 1, 1, 0, 0),
    (32, 128, 32, 2, 2, 1, 1, 1, 0),
    (32, 128, 64, 1, 4, 1, 0, 0, 0),
    (32, 128, 64, 1, 4, 1, 1, 0, 0),
    (32, 128, 128, 1, 4, 1, 1, 0, 0),
    (32, 128, 128, 1, 4, 1, 1, 1, 0),
    (32, 128, 128, 1, 8, 1, 0, 0, 0),
    (32, 128, 128, 1, 8, 1, 1, 0, 0),
    (32, 128, 128, 1, 8, 1, 1, 1, 0),
    (32, 128, 128, 2, 4, 1, 0, 0, 0),
    (32, 128, 128, 2, 4, 1, 1, 1, 0),
    (32, 256, 64, 1, 4, 1, 0, 0, 0),
    (32, 256, 64, 1, 8, 1, 0, 0, 0),
    (64, 16, 32, 2, 1, 1, 1, 0, 0),
    (64, 16, 64, 2, 1, 1, 0, 0, 0),
    (64, 16, 64, 2, 1, 1, 1, 0, 0),
    (64, 16, 64, 4, 1, 1, 0, 0, 0),
    (64, 16, 64, 4, 1, 1, 1, 0, 0),
    (64, 16, 128, 4, 1, 1, 0, 0, 0),
    (64, 32, 16, 1, 1, 1, 0, 0, 0),
    (64, 32, 16, 1, 1, 1, 1, 0, 0),
    (64, 32, 16, 1, 2, 1, 1, 0, 0),
    (64, 32, 16, 2, 1, 1, 0, 0, 0),
    (64, 32, 16, 2, 1, 1, 1, 0, 0),
    (64, 32, 32, 1, 1, 1, 1, 0, 0),
    (64, 32, 32, 1, 2, 1, 1, 0, 0),
    (64, 32, 32, 2, 1, 1, 1, 0, 0),
    (64, 32, 32, 2, 2, 1, 0, 0, 0),
    (64, 32, 32, 2, 2, 1, 1, 0, 0),
    (64, 32, 32, 2, 2, 1, 1, 1, 0),
    (64, 32, 32, 4, 1, 1, 0, 0, 0),
    (64, 32, 32, 4, 1, 1, 1, 0, 0),
    (64, 32, 32, 4, 1, 1, 1, 1, 0),
    (64, 32, 64, 1, 1, 1, 1, 0, 0),
    (64, 32, 64, 2, 1, 1, 0, 0, 0),
    (64, 32, 64, 2, 1, 1, 1, 0, 0),
    (64, 32, 64, 2, 1, 1, 1, 1, 1),
    (64, 32, 64, 2, 2, 1, 0, 0, 0),
    (64, 32, 64, 2, 2, 1, 1, 0, 0),
    (64, 32, 64, 2, 2, 1, 1, 1, 0),
    (64, 32, 64, 4, 1, 0, 0, 0, 1),
    (64, 32, 64, 4, 1, 1, 0, 0, 0),
    (64, 32, 64, 4, 1, 1, 1, 0, 0),
    (64, 32, 64, 4, 1, 1, 1, 1, 0),
    (64, 32, 64, 4, 1, 1, 1, 1, 1),
    (64, 32, 64, 4, 2, 1, 0, 0, 0),
    (64, 32, 64, 4, 2, 1, 1, 0, 0),
    (64, 32, 64, 4, 2, 1, 1, 1, 0),
    (64, 32, 128, 2, 2, 1, 0, 0, 0),
    (64, 32, 128, 2, 2, 1, 1, 0, 0),
    (64, 32, 128, 2, 2, 1, 1, 1, 0),
    (64, 32, 128, 4, 1, 1, 1, 0, 0),
    (64, 32, 128, 4, 1, 1, 1, 1, 0),
    (64, 32, 128, 4, 2, 1, 0, 0, 0),
    (64, 32, 128, 4, 2, 1, 1, 0, 0),
    (64, 32, 128, 4, 2, 1, 1, 1, 0),
    (64, 64, 16, 1, 4, 1, 1, 0, 0),
    (64, 64, 16, 4, 1, 1, 1, 0, 0),
    (64, 64, 32, 1, 2, 1, 1, 0, 0),
    (64, 64, 32, 1, 4, 1, 0, 0, 0),
    (64, 64, 32, 1, 4, 1, 1, 0, 0),
    (64, 64, 32, 1, 4, 1, 1, 1, 0),
    (64, 64, 32, 2, 1, 1, 0, 0, 0),
    (64, 64, 32, 2, 1, 1, 1, 0, 0),
    (64, 64, 32, 2, 2, 1, 1, 0, 0),
    (64, 64, 32, 2, 2, 1, 1, 1, 0),
    (64, 64, 32, 4, 1, 1, 1, 0, 0),
    (64, 64, 32, 4, 1, 1, 1, 1, 0),
    (64, 64, 32, 4, 2, 1, 1, 0, 0),
    (64, 64, 64, 1, 2, 1, 0, 0, 0),
    (64, 64, 64, 1, 2, 1, 1, 0, 0),
    (64, 64, 64, 1, 4, 1, 0, 0, 0),
    (64, 64, 64, 1, 4, 1, 1, 0, 0),
    (64, 64, 64, 1, 4, 1, 1, 1, 0),
    (64, 64, 64, 2, 1, 0, 0, 0, 1),
    (64, 64, 64, 2, 1, 1, 0, 0, 0),
    (64, 64, 64, 2, 1, 1, 1, 0, 0),
    (64, 64, 64, 2, 1, 1, 1, 0, 1),
    (64, 64, 64, 2, 2, 0, 0, 0, 1),
    (64, 64, 64, 2, 2, 1, 0, 0, 0),
    (64, 64, 64, 2, 2, 1, 1, 0, 0),
    (64, 64, 64, 2, 2, 1, 1, 0, 1),
    (64, 64, 64, 2, 2, 1, 1, 1, 0),
    (64, 64, 64, 2, 4, 1, 1, 1, 0),
    (64, 64, 64, 4, 1, 1, 0, 0, 0),
    (64, 64, 64, 4, 1, 1, 1, 0, 0),
    (64, 64, 64, 4, 1, 1, 1, 1, 0),
    (64, 64, 64, 4, 2, 0, 0, 0, 1),
    (64, 64, 64, 4, 2, 1, 0, 0, 0),
    (64, 64, 64, 4, 2, 1, 1, 0, 0),
    (64, 64, 64, 4, 2, 1, 1, 1, 0),
    (64, 64, 128, 1, 4, 1, 1, 0, 0),
    (64, 64, 128, 1, 4, 1, 1, 1, 0),
    (64, 64, 128, 2, 2, 1, 0, 0, 0),
    (64, 64, 128, 2, 2, 1, 1, 0, 0),
    (64, 64, 128, 2, 2, 1, 1, 0, 1),
    (64, 64, 128, 2, 2, 1, 1, 1, 0),
    (64, 64, 128, 2, 4, 0, 0, 0, 1),
    (64, 64, 128, 2, 4, 1, 0, 0, 0),
    (64, 64, 128, 2, 4, 1, 1, 0, 0),
    (64, 64, 128, 2, 4, 1, 1, 0, 1),
    (64, 64, 128, 2, 4, 1, 1, 1, 0),
    (64, 64, 128, 4, 1, 1, 0, 0, 0),
    (64, 64, 128, 4, 1, 1, 1, 0, 0),
    (64, 64, 128, 4, 1, 1, 1, 1, 0),
    (64, 64, 128, 4, 2, 1, 0, 0, 0),
    (64, 64, 128, 4, 2, 1, 1, 0, 0),
    (64, 64, 128, 4, 2, 1, 1, 1, 0),
    (64, 64, 128, 4, 4, 1, 0, 0, 0),
    (64, 64, 128, 4, 4, 1, 1, 0, 0),
    (64, 64, 128, 4, 4, 1, 1, 0, 1),
    (64, 64, 128, 4, 4, 1, 1, 1, 0),
    (64, 128, 16, 1, 2, 1, 0, 0, 0),
    (64, 128, 16, 1, 4, 1, 1, 0, 0),
    (64, 128, 16, 1, 4, 1, 1, 1, 0),
    (64, 128, 16, 2, 2, 1, 1, 0, 0),
    (64, 128, 16, 2, 2, 1, 1, 1, 0),
    (64, 128, 32, 1, 4, 1, 0, 0, 0),
    (64, 128, 32, 1, 4, 1, 1, 0, 0),
    (64, 128, 32, 1, 4, 1, 1, 1, 0),
    (64, 128, 32, 1, 8, 1, 0, 0, 0),
    (64, 128, 32, 2, 2, 1, 1, 0, 0),
    (64, 128, 32, 2, 2, 1, 1, 1, 0),
    (64, 128, 32, 2, 4, 1, 0, 0, 0),
    (64, 128, 32, 2, 4, 1, 1, 0, 0),
    (64, 128, 32, 2, 4, 1, 1, 1, 0),
    (64, 128, 32, 4, 1, 1, 0, 0, 0),
    (64, 128, 64, 1, 4, 0, 0, 1, 0),
    (64, 128, 64, 1, 4, 1, 0, 0, 0),
    (64, 128, 64, 1, 4, 1, 1, 0, 0),
    (64, 128, 64, 1, 4, 1, 1, 1, 0),
    (64, 128, 64, 1, 8, 1, 0, 0, 0),
    (64, 128, 64, 1, 8, 1, 1, 0, 0),
    (64, 128, 64, 1, 8, 1, 1, 1, 0),
    (64, 128, 64, 2, 2, 1, 0, 0, 0),
    (64, 128, 64, 2, 2, 1, 1, 0, 0),
    (64, 128, 64, 2, 2, 1, 1, 1, 0),
    (64, 128, 64, 2, 4, 1, 0, 0, 0),
    (64, 128, 64, 2, 4, 1, 1, 0, 0),
    (64, 128, 64, 2, 4, 1, 1, 1, 0),
    (64, 128, 64, 4, 2, 1, 0, 0, 0),
    (64, 128, 64, 4, 2, 1, 1, 0, 0),
    (64, 128, 64, 4, 2, 1, 1, 1, 0),
    (64, 128, 128, 1, 4, 1, 0, 0, 0),
    (64, 128, 128, 1, 4, 1, 1, 0, 0),
    (64, 128, 128, 1, 8, 1, 1, 1, 0),
    (64, 128, 128, 2, 2, 1, 0, 0, 0),
    (64, 128, 128, 2, 2, 1, 1, 1, 0),
    (64, 128, 128, 2, 4, 1, 0, 0, 0),
    (64, 128, 128, 2, 4, 1, 1, 0, 0),
    (64, 128, 128, 2, 4, 1, 1, 1, 0),
    (64, 128, 128, 2, 8, 1, 1, 0, 0),
    (64, 128, 128, 4, 2, 1, 0, 0, 0),
    (64, 128, 128, 4, 2, 1, 1, 1, 0),
    (64, 128, 128, 4, 4, 1, 0, 0, 0),
    (64, 128, 128, 4, 4, 1, 1, 1, 0),
    (64, 256, 16, 1, 4, 1, 1, 0, 0),
    (64, 256, 32, 1, 4, 1, 1, 0, 0),
    (64, 256, 32, 1, 4, 1, 1, 1, 0),
    (64, 256, 32, 1, 8, 1, 1, 1, 0),
    (64, 256, 32, 2, 2, 1, 1, 1, 0),
    (64, 256, 64, 1, 8, 1, 0, 0, 0),
    (64, 256, 64, 1, 8, 1, 1, 0, 0),
    (64, 256, 64, 1, 8, 1, 1, 1, 0),
    (64, 256, 64, 2, 4, 1, 0, 0, 0),
    (64, 256, 64, 2, 4, 1, 1, 0, 0),
    (64, 256, 64, 2, 4, 1, 1, 1, 0),
    (64, 256, 64, 2, 8, 1, 1, 1, 0),
    (64, 256, 64, 4, 2, 1, 1, 1, 0),
    (64, 256, 64, 4, 4, 1, 1, 1, 0),
    (128, 16, 32, 2, 1, 1, 1, 0, 0),
    (128, 32, 16, 1, 1, 1, 1, 0, 0),
    (128, 32, 16, 1, 2, 1, 1, 0, 0),
    (128, 32, 16, 2, 1, 1, 0, 0, 0),
    (128, 32, 16, 2, 1, 1, 1, 0, 0),
    (128, 32, 32, 1, 2, 1, 1, 0, 0),
    (128, 32, 32, 2, 1, 1, 0, 0, 0),
    (128, 32, 32, 2, 1, 1, 1, 0, 0),
    (128, 32, 32, 2, 2, 1, 0, 0, 0),
    (128, 32, 32, 2, 2, 1, 1, 0, 0),
    (128, 32, 32, 2, 2, 1, 1, 0, 1),
    (128, 32, 32, 2, 2, 1, 1, 1, 0),
    (128, 32, 32, 4, 1, 1, 0, 0, 0),
    (128, 32, 32, 4, 1, 1, 0, 0, 1),
    (128, 32, 32, 4, 1, 1, 1, 0, 0),
    (128, 32, 32, 4, 1, 1, 1, 1, 0),
    (128, 32, 64, 2, 2, 1, 0, 0, 0),
    (128, 32, 64, 2, 2, 1, 1, 0, 0),
    (128, 32, 64, 2, 2, 1, 1, 1, 0),
    (128, 32, 64, 4, 1, 1, 0, 0, 0),
    (128, 32, 64, 4, 1, 1, 1, 0, 0),
    (128, 32, 64, 4, 1, 1, 1, 1, 0),
    (128, 32, 64, 4, 1, 1, 1, 1, 1),
    (128, 32, 64, 4, 2, 1, 1, 0, 0),
    (128, 32, 64, 8, 1, 1, 1, 0, 0),
    (128, 32, 64, 8, 1, 1, 1, 1, 0),
    (128, 32, 128, 4, 1, 1, 1, 0, 0),
    (128, 32, 128, 4, 2, 1, 0, 0, 0),
    (128, 32, 128, 4, 2, 1, 1, 1, 0),
    (128, 32, 128, 8, 1, 1, 1, 0, 0),
    (128, 32, 128, 8, 2, 1, 1, 1, 0),
    (128, 64, 16, 1, 4, 1, 1, 0, 0),
    (128, 64, 16, 2, 2, 1, 1, 0, 0),
    (128, 64, 16, 4, 1, 1, 1, 0, 0),
    (128, 64, 32, 1, 4, 1, 1, 0, 0),
    (128, 64, 32, 1, 4, 1, 1, 1, 0),
    (128, 64, 32, 2, 1, 1, 1, 0, 0),
    (128, 64, 32, 2, 2, 1, 0, 0, 0),
    (128, 64, 32, 2, 2, 1, 1, 0, 0),
    (128, 64, 32, 2, 2, 1, 1, 1, 0),
    (128, 64, 32, 2, 4, 1, 1, 0, 0),
    (128, 64, 32, 4, 1, 1, 0, 0, 0),
    (128, 64, 32, 4, 1, 1, 1, 0, 0),
    (128, 64, 32, 4, 1, 1, 1, 1, 0),
    (128, 64, 32, 4, 2, 1, 0, 0, 0),
    (128, 64, 32, 4, 2, 1, 1, 0, 0),
    (128, 64, 32, 4, 2, 1, 1, 1, 0),
    (128, 64, 32, 8, 1, 1, 0, 0, 1),
    (128, 64, 32, 8, 1, 1, 1, 0, 0),
    (128, 64, 64, 1, 4, 1, 0, 0, 0),
    (128, 64, 64, 1, 4, 1, 1, 1, 0),
    (128, 64, 64, 2, 2, 1, 0, 0, 0),
    (128, 64, 64, 2, 2, 1, 1, 0, 0),
    (128, 64, 64, 2, 2, 1, 1, 0, 1),
    (128, 64, 64, 2, 2, 1, 1, 1, 0),
    (128, 64, 64, 2, 2, 1, 1, 1, 1),
    (128, 64, 64, 2, 4, 1, 0, 0, 0),
    (128, 64, 64, 2, 4, 1, 1, 1, 0),
    (128, 64, 64, 4, 1, 1, 0, 0, 0),
    (128, 64, 64, 4, 1, 1, 1, 0, 0),
    (128, 64, 64, 4, 1, 1, 1, 1, 0),
    (128, 64, 64, 4, 1, 1, 1, 1, 1),
    (128, 64, 64, 4, 2, 0, 0, 1, 1),
    (128, 64, 64, 4, 2, 1, 0, 0, 0),
    (128, 64, 64, 4, 2, 1, 0, 0, 1),
    (128, 64, 64, 4, 2, 1, 1, 0, 0),
    (128, 64, 64, 4, 2, 1, 1, 1, 0),
    (128, 64, 64, 4, 2, 1, 1, 1, 1),
    (128, 64, 64, 4, 4, 1, 0, 0, 0),
    (128, 64, 64, 4, 4, 1, 1, 1, 0),
    (128, 64, 64, 8, 1, 1, 0, 0, 0),
    (128, 64, 64, 8, 1, 1, 1, 0, 0),
    (128, 64, 64, 8, 1, 1, 1, 1, 0),
    (128, 64, 64, 8, 2, 1, 0, 0, 0),
    (128, 64, 64, 8, 2, 1, 1, 1, 0),
    (128, 64, 128, 2, 4, 1, 0, 0, 0),
    (128, 64, 128, 2, 4, 1, 1, 0, 0),
    (128, 64, 128, 2, 4, 1, 1, 1, 0),
    (128, 64, 128, 4, 2, 1, 0, 0, 0),
    (128, 64, 128, 4, 2, 1, 1, 0, 0),
    (128, 64, 128, 4, 2, 1, 1, 1, 0),
    (128, 64, 128, 4, 4, 1, 0, 0, 0),
    (128, 64, 128, 4, 4, 1, 1, 0, 0),
    (128, 64, 128, 4, 4, 1, 1, 1, 0),
    (128, 64, 128, 8, 1, 1, 0, 0, 0),
    (128, 64, 128, 8, 1, 1, 1, 1, 0),
    (128, 64, 128, 8, 2, 1, 0, 0, 0),
    (128, 64, 128, 8, 4, 1, 1, 1, 0),
    (128, 128, 16, 1, 4, 1, 0, 0, 0),
    (128, 128, 16, 1, 4, 1, 1, 1, 0),
    (128, 128, 16, 2, 2, 1, 0, 0, 0),
    (128, 128, 16, 2, 2, 1, 1, 1, 0),
    (128, 128, 32, 1, 4, 1, 0, 0, 0),
    (128, 128, 32, 1, 4, 1, 1, 0, 0),
    (128, 128, 32, 1, 4, 1, 1, 1, 0),
    (128, 128, 32, 1, 8, 1, 1, 1, 0),
    (128, 128, 32, 2, 2, 1, 0, 0, 0),
    (128, 128, 32, 2, 2, 1, 1, 0, 0),
    (128, 128, 32, 2, 2, 1, 1, 1, 0),
    (128, 128, 32, 2, 4, 1, 1, 0, 0),
    (128, 128, 32, 2, 4, 1, 1, 1, 0),
    (128, 128, 32, 4, 1, 1, 1, 0, 0),
    (128, 128, 32, 4, 1, 1, 1, 1, 0),
    (128, 128, 32, 4, 2, 1, 0, 0, 0),
    (128, 128, 32, 4, 2, 1, 1, 0, 0),
    (128, 128, 32, 4, 2, 1, 1, 1, 0),
    (128, 128, 32, 4, 4, 1, 1, 0, 0),
    (128, 128, 32, 4, 4, 1, 1, 1, 0),
    (128, 128, 32, 8, 1, 1, 1, 1, 0),
    (128, 128, 32, 8, 2, 1, 1, 1, 0),
    (128, 128, 64, 1, 4, 1, 0, 0, 0),
    (128, 128, 64, 1, 4, 1, 1, 1, 0),
    (128, 128, 64, 1, 8, 1, 1, 0, 0),
    (128, 128, 64, 1, 8, 1, 1, 1, 0),
    (128, 128, 64, 2, 4, 1, 0, 0, 0),
    (128, 128, 64, 2, 4, 1, 1, 0, 0),
    (128, 128, 64, 2, 4, 1, 1, 1, 0),
    (128, 128, 64, 2, 8, 1, 1, 1, 0),
    (128, 128, 64, 4, 2, 1, 0, 0, 0),
    (128, 128, 64, 4, 2, 1, 1, 0, 0),
    (128, 128, 64, 4, 2, 1, 1, 1, 0),
    (128, 128, 64, 4, 4, 1, 0, 0, 0),
    (128, 128, 64, 4, 4, 1, 1, 0, 0),
    (128, 128, 64, 4, 4, 1, 1, 1, 0),
    (128, 128, 64, 8, 1, 1, 0, 0, 0),
    (128, 128, 64, 8, 1, 1, 1, 0, 0),
    (128, 128, 64, 8, 1, 1, 1, 1, 0),
    (128, 128, 64, 8, 2, 1, 1, 0, 0),
    (128, 128, 64, 8, 2, 1, 1, 1, 0),
    (128, 128, 128, 1, 8, 1, 1, 0, 0),
    (128, 128, 128, 1, 8, 1, 1, 1, 0),
    (128, 128, 128, 2, 4, 1, 1, 0, 0),
    (128, 128, 128, 2, 4, 1, 1, 1, 0),
    (128, 128, 128, 2, 8, 1, 1, 0, 0),
    (128, 128, 128, 2, 8, 1, 1, 1, 0),
    (128, 128, 128, 4, 2, 1, 1, 1, 0),
    (128, 128, 128, 4, 4, 1, 1, 0, 0),
    (128, 128, 128, 4, 4, 1, 1, 1, 0),
    (128, 128, 128, 4, 8, 1, 1, 1, 0),
    (128, 128, 128, 8, 1, 1, 1, 0, 0),
    (128, 128, 128, 8, 1, 1, 1, 1, 0),
    (128, 128, 128, 8, 2, 1, 1, 0, 0),
    (128, 128, 128, 8, 2, 1, 1, 1, 0),
    (128, 256, 16, 1, 8, 1, 1, 0, 0),
    (128, 256, 16, 1, 8, 1, 1, 1, 0),
    (128, 256, 16, 2, 4, 1, 1, 1, 0),
    (128, 256, 32, 1, 8, 1, 0, 0, 0),
    (128, 256, 32, 1, 8, 1, 1, 0, 0),
    (128, 256, 32, 1, 8, 1, 1, 1, 0),
    (128, 256, 32, 2, 4, 1, 0, 0, 0),
    (128, 256, 32, 2, 4, 1, 1, 0, 0),
    (128, 256, 32, 2, 4, 1, 1, 1, 0),
    (128, 256, 32, 2, 8, 1, 0, 0, 0),
    (128, 256, 32, 2, 8, 1, 1, 0, 0),
    (128, 256, 32, 2, 8, 1, 1, 1, 0),
    (128, 256, 32, 4, 2, 1, 0, 0, 0),
    (128, 256, 32, 4, 2, 1, 1, 0, 0),
    (128, 256, 32, 4, 2, 1, 1, 1, 0),
    (128, 256, 64, 1, 8, 1, 0, 0, 0),
    (128, 256, 64, 1, 8, 1, 1, 0, 0),
    (128, 256, 64, 1, 8, 1, 1, 1, 0),
    (128, 256, 64, 2, 4, 0, 0, 1, 0),
    (128, 256, 64, 2, 4, 1, 0, 0, 0),
    (128, 256, 64, 2, 4, 1, 0, 1, 0),
    (128, 256, 64, 2, 4, 1, 1, 0, 0),
    (128, 256, 64, 2, 4, 1, 1, 1, 0),
    (128, 256, 64, 2, 8, 1, 0, 0, 0),
    (128, 256, 64, 2, 8, 1, 1, 0, 0),
    (128, 256, 64, 2, 8, 1, 1, 1, 0),
    (128, 256, 64, 4, 2, 1, 0, 0, 0),
    (128, 256, 64, 4, 2, 1, 1, 0, 0),
    (128, 256, 64, 4, 2, 1, 1, 1, 0),
    (128, 256, 64, 4, 4, 1, 0, 0, 0),
    (128, 256, 64, 4, 4, 1, 1, 0, 0),
    (128, 256, 64, 4, 4, 1, 1, 1, 0),
    (128, 256, 64, 4, 8, 1, 1, 1, 0),
    (256, 32, 16, 1, 2, 1, 1, 0, 0),
    (256, 32, 16, 2, 1, 1, 1, 0, 0),
    (256, 32, 32, 2, 2, 1, 0, 0, 0),
    (256, 32, 32, 2, 2, 1, 1, 0, 0),
    (256, 32, 32, 2, 2, 1, 1, 1, 0),
    (256, 32, 32, 4, 1, 1, 0, 0, 0),
    (256, 32, 32, 4, 1, 1, 1, 0, 0),
    (256, 32, 32, 4, 1, 1, 1, 1, 0),
    (256, 32, 64, 4, 1, 1, 0, 0, 0),
    (256, 32, 64, 4, 1, 1, 1, 0, 0),
    (256, 32, 64, 4, 1, 1, 1, 1, 0),
    (256, 32, 64, 4, 2, 1, 0, 0, 0),
    (256, 32, 64, 4, 2, 1, 1, 0, 0),
    (256, 32, 64, 4, 2, 1, 1, 1, 0),
    (256, 32, 64, 8, 1, 1, 0, 0, 0),
    (256, 32, 64, 8, 1, 1, 1, 0, 0),
    (256, 32, 64, 8, 1, 1, 1, 1, 0),
    (256, 64, 16, 4, 1, 1, 1, 0, 0),
    (256, 64, 32, 2, 2, 1, 1, 0, 0),
    (256, 64, 32, 2, 2, 1, 1, 0, 1),
    (256, 64, 32, 2, 2, 1, 1, 1, 0),
    (256, 64, 32, 2, 4, 1, 1, 0, 0),
    (256, 64, 32, 4, 1, 1, 0, 0, 0),
    (256, 64, 32, 4, 1, 1, 1, 0, 0),
    (256, 64, 32, 4, 1, 1, 1, 1, 0),
    (256, 64, 32, 4, 2, 1, 0, 0, 0),
    (256, 64, 32, 4, 2, 1, 0, 0, 1),
    (256, 64, 32, 4, 2, 1, 1, 0, 0),
    (256, 64, 32, 4, 2, 1, 1, 1, 0),
    (256, 64, 32, 8, 1, 1, 0, 0, 0),
    (256, 64, 32, 8, 1, 1, 1, 0, 0),
    (256, 64, 32, 8, 1, 1, 1, 1, 0),
    (256, 64, 64, 2, 4, 1, 1, 0, 0),
    (256, 64, 64, 4, 2, 1, 0, 0, 0),
    (256, 64, 64, 4, 2, 1, 1, 0, 0),
    (256, 64, 64, 4, 2, 1, 1, 1, 0),
    (256, 64, 64, 4, 2, 1, 1, 1, 1),
    (256, 64, 64, 8, 1, 1, 0, 0, 0),
    (256, 64, 64, 8, 1, 1, 1, 0, 0),
    (256, 64, 64, 8, 1, 1, 1, 1, 0),
    (256, 64, 64, 8, 2, 1, 0, 0, 0),
    (256, 64, 64, 8, 2, 1, 0, 0, 1),
    (256, 64, 64, 8, 2, 1, 1, 0, 0),
    (256, 64, 64, 8, 2, 1, 1, 1, 0),
    (256, 128, 16, 2, 4, 1, 1, 0, 0),
    (256, 128, 16, 4, 2, 1, 0, 0, 0),
    (256, 128, 16, 4, 2, 1, 1, 0, 0),
    (256, 128, 16, 4, 2, 1, 1, 1, 0),
    (256, 128, 32, 2, 4, 1, 0, 0, 0),
    (256, 128, 32, 2, 4, 1, 1, 0, 0),
    (256, 128, 32, 2, 4, 1, 1, 1, 0),
    (256, 128, 32, 4, 2, 1, 0, 0, 0),
    (256, 128, 32, 4, 2, 1, 1, 0, 0),
    (256, 128, 32, 4, 2, 1, 1, 1, 0),
    (256, 128, 32, 4, 4, 1, 0, 0, 0),
    (256, 128, 32, 4, 4, 1, 1, 0, 0),
    (256, 128, 32, 4, 4, 1, 1, 1, 0),
    (256, 128, 32, 8, 1, 1, 0, 0, 0),
    (256, 128, 32, 8, 1, 1, 1, 0, 0),
    (256, 128, 32, 8, 1, 1, 1, 1, 0),
    (256, 128, 32, 8, 2, 1, 1, 0, 0),
    (256, 128, 64, 2, 4, 1, 1, 1, 0),
    (256, 128, 64, 4, 2, 1, 0, 0, 0),
    (256, 128, 64, 4, 2, 1, 1, 1, 0),
    (256, 128, 64, 4, 4, 1, 0, 0, 0),
    (256, 128, 64, 4, 4, 1, 1, 0, 0),
    (256, 128, 64, 4, 4, 1, 1, 1, 0),
    (256, 128, 64, 8, 1, 1, 0, 0, 0),
    (256, 128, 64, 8, 1, 1, 1, 1, 0),
    (256, 128, 64, 8, 2, 1, 0, 0, 0),
    (256, 128, 64, 8, 2, 1, 1, 0, 0),
    (256, 128, 64, 8, 2, 1, 1, 1, 0),
    (256, 128, 64, 8, 4, 1, 1, 1, 0),
)
# The gfx11 generic target (:data:`CACHE_RDNA3_ARCHS`: gfx1100, gfx1101,
# gfx1102 and gfx1151 load its code object) builds the same two row shapes from
# its own lists: the configurations that led a forward corpus row on a gfx1100
# card or were among its finalists. Each target family reads its own list.
# Tile_n 96 / 192 geometries are not on this grid, so no row names them.
CACHE_FWD_RDNA3_DEEP_K_ROWS: Tuple[tuple, ...] = (
    (16, 16, 1, 1, "wavelet", 0),
    (16, 32, 1, 1, "wavelet", 0),
    (16, 32, 1, 2, "wavelet", 0),
    (16, 64, 1, 4, "wavelet", 0),
    (16, 128, 1, 1, "wavelet", 0),
    (16, 128, 1, 2, "wavelet", 0),
    (16, 128, 1, 4, "mem", 0),
    (16, 128, 1, 4, "wavelet", 0),
    (16, 128, 1, 8, "mem", 0),
    (16, 128, 1, 8, "wavelet", 0),
    (32, 16, 2, 1, "mem", 8),
    (32, 16, 2, 1, "wavelet", 0),
    (32, 32, 1, 2, "wavelet", 0),
    (32, 32, 2, 1, "wavelet", 0),
    (32, 32, 2, 2, "mem", 8),
    (32, 32, 2, 2, "wavelet", 0),
    (32, 64, 1, 4, "wavelet", 0),
    (32, 128, 1, 2, "wavelet", 0),
    (32, 128, 1, 4, "wavelet", 0),
    (32, 128, 1, 8, "wavelet", 0),
    (32, 128, 2, 1, "wavelet", 0),
    (32, 128, 2, 2, "wavelet", 0),
    (32, 128, 2, 4, "wavelet", 0),
    (32, 128, 2, 8, "wavelet", 0),
    (64, 16, 1, 1, "wavelet", 0),
    (64, 16, 2, 1, "wavelet", 0),
    (64, 16, 4, 1, "mem", 8),
    (64, 16, 4, 1, "wavelet", 0),
    (64, 16, 4, 1, "wavelet", 8),
    (64, 32, 2, 2, "wavelet", 0),
    (64, 32, 4, 1, "wavelet", 0),
    (64, 32, 4, 2, "wavelet", 0),
    (64, 64, 1, 2, "wavelet", 0),
    (64, 64, 1, 4, "wavelet", 0),
    (64, 64, 2, 1, "wavelet", 0),
    (64, 64, 2, 2, "wavelet", 0),
    (64, 64, 4, 1, "wavelet", 0),
    (128, 16, 2, 1, "wavelet", 0),
    (128, 16, 4, 1, "wavelet", 0),
    (128, 16, 8, 1, "mem", 0),
    (128, 16, 8, 1, "wavelet", 0),
    (128, 32, 8, 2, "wavelet", 0),
    (128, 64, 8, 1, "mem", 0),
)
CACHE_FWD_RDNA3_KNOB_ROWS: Tuple[Tuple[int, ...], ...] = (
    (16, 16, 32, 1, 1, 1, 0, 0, 0),
    (16, 16, 32, 1, 1, 1, 1, 0, 0),
    (16, 16, 32, 1, 1, 1, 1, 1, 0),
    (16, 16, 64, 1, 1, 1, 0, 0, 0),
    (16, 16, 64, 1, 1, 1, 1, 0, 0),
    (16, 16, 64, 1, 1, 1, 1, 1, 0),
    (16, 16, 128, 1, 1, 1, 0, 0, 0),
    (16, 16, 128, 1, 1, 1, 1, 0, 0),
    (16, 32, 32, 1, 1, 0, 1, 0, 0),
    (16, 32, 32, 1, 1, 1, 1, 1, 0),
    (16, 32, 64, 1, 1, 1, 0, 0, 0),
    (16, 32, 64, 1, 1, 1, 1, 0, 0),
    (16, 32, 64, 1, 1, 1, 1, 1, 0),
    (16, 32, 64, 1, 2, 1, 0, 0, 0),
    (16, 32, 64, 1, 2, 1, 1, 0, 0),
    (16, 32, 64, 1, 2, 1, 1, 1, 0),
    (16, 32, 128, 1, 1, 1, 0, 0, 0),
    (16, 32, 128, 1, 2, 1, 0, 0, 0),
    (16, 32, 128, 1, 2, 1, 1, 0, 0),
    (16, 64, 32, 1, 1, 1, 0, 0, 0),
    (16, 64, 32, 1, 2, 1, 1, 1, 0),
    (16, 64, 64, 1, 1, 1, 1, 1, 0),
    (16, 64, 64, 1, 2, 1, 0, 0, 0),
    (16, 64, 64, 1, 2, 1, 1, 1, 0),
    (16, 64, 64, 1, 4, 0, 1, 0, 0),
    (16, 64, 64, 1, 4, 1, 1, 0, 0),
    (16, 64, 64, 1, 4, 1, 1, 1, 0),
    (16, 64, 128, 1, 2, 1, 0, 0, 0),
    (16, 64, 128, 1, 2, 1, 1, 0, 0),
    (16, 64, 128, 1, 4, 0, 1, 1, 0),
    (16, 64, 128, 1, 4, 1, 0, 0, 0),
    (16, 64, 128, 1, 4, 1, 1, 0, 0),
    (16, 64, 128, 1, 4, 1, 1, 1, 0),
    (16, 128, 64, 1, 4, 0, 1, 1, 0),
    (16, 128, 64, 1, 4, 1, 0, 0, 0),
    (16, 128, 64, 1, 4, 1, 1, 1, 0),
    (16, 128, 128, 1, 4, 1, 0, 0, 0),
    (16, 128, 128, 1, 4, 1, 1, 0, 0),
    (16, 128, 128, 1, 4, 1, 1, 1, 0),
    (16, 128, 128, 1, 8, 1, 1, 1, 0),
    (16, 256, 64, 1, 4, 1, 0, 0, 0),
    (16, 256, 64, 1, 4, 1, 1, 0, 0),
    (16, 256, 64, 1, 4, 1, 1, 1, 0),
    (32, 16, 16, 1, 1, 1, 0, 0, 0),
    (32, 16, 16, 1, 1, 1, 1, 0, 0),
    (32, 16, 32, 1, 1, 1, 0, 0, 0),
    (32, 16, 32, 1, 1, 1, 1, 0, 0),
    (32, 16, 32, 2, 1, 1, 0, 0, 0),
    (32, 16, 32, 2, 1, 1, 1, 0, 0),
    (32, 16, 32, 2, 1, 1, 1, 0, 1),
    (32, 16, 64, 1, 1, 1, 0, 0, 0),
    (32, 16, 64, 1, 1, 1, 1, 0, 0),
    (32, 16, 64, 2, 1, 1, 0, 0, 0),
    (32, 32, 16, 2, 1, 1, 1, 0, 0),
    (32, 32, 32, 1, 1, 1, 1, 0, 0),
    (32, 32, 32, 1, 1, 1, 1, 1, 0),
    (32, 32, 32, 1, 2, 1, 1, 0, 0),
    (32, 32, 32, 2, 1, 1, 1, 0, 0),
    (32, 32, 32, 2, 2, 1, 0, 0, 0),
    (32, 32, 32, 2, 2, 1, 1, 0, 0),
    (32, 32, 32, 2, 2, 1, 1, 1, 0),
    (32, 32, 64, 1, 1, 1, 0, 0, 0),
    (32, 32, 64, 1, 1, 1, 1, 0, 0),
    (32, 32, 64, 1, 1, 1, 1, 1, 0),
    (32, 32, 64, 1, 2, 1, 1, 0, 0),
    (32, 32, 64, 2, 1, 1, 0, 0, 0),
    (32, 32, 64, 2, 2, 0, 1, 1, 0),
    (32, 32, 64, 2, 2, 1, 0, 0, 0),
    (32, 32, 64, 2, 2, 1, 1, 0, 0),
    (32, 32, 64, 2, 2, 1, 1, 1, 0),
    (32, 32, 128, 1, 2, 1, 0, 0, 0),
    (32, 32, 128, 1, 2, 1, 1, 0, 0),
    (32, 32, 128, 2, 1, 1, 0, 0, 0),
    (32, 32, 128, 2, 1, 1, 1, 0, 0),
    (32, 32, 128, 2, 2, 0, 1, 1, 0),
    (32, 32, 128, 2, 2, 1, 0, 0, 0),
    (32, 32, 128, 2, 2, 1, 1, 0, 0),
    (32, 32, 128, 2, 2, 1, 1, 1, 0),
    (32, 64, 32, 1, 1, 1, 1, 1, 0),
    (32, 64, 32, 1, 2, 0, 1, 0, 0),
    (32, 64, 32, 1, 4, 1, 1, 1, 0),
    (32, 64, 64, 1, 2, 1, 1, 1, 0),
    (32, 64, 64, 1, 4, 0, 1, 1, 0),
    (32, 64, 64, 1, 4, 1, 1, 1, 0),
    (32, 64, 64, 2, 1, 1, 1, 1, 0),
    (32, 64, 64, 2, 2, 0, 1, 1, 0),
    (32, 64, 64, 2, 2, 1, 0, 0, 0),
    (32, 64, 64, 2, 2, 1, 1, 0, 0),
    (32, 64, 64, 2, 2, 1, 1, 1, 0),
    (32, 64, 64, 2, 4, 0, 1, 1, 0),
    (32, 64, 64, 2, 4, 1, 1, 1, 0),
    (32, 64, 128, 1, 4, 1, 0, 0, 0),
    (32, 64, 128, 1, 4, 1, 1, 0, 0),
    (32, 64, 128, 1, 4, 1, 1, 1, 0),
    (32, 64, 128, 2, 2, 1, 0, 0, 0),
    (32, 64, 128, 2, 2, 1, 1, 0, 0),
    (32, 64, 128, 2, 2, 1, 1, 1, 0),
    (32, 64, 128, 2, 4, 1, 1, 0, 0),
    (32, 64, 128, 2, 4, 1, 1, 1, 0),
    (32, 128, 32, 1, 4, 1, 1, 1, 0),
    (32, 128, 32, 2, 1, 1, 1, 1, 0),
    (32, 128, 32, 2, 2, 0, 1, 0, 0),
    (32, 128, 32, 2, 2, 1, 1, 1, 0),
    (32, 128, 64, 1, 4, 0, 1, 0, 0),
    (32, 128, 64, 1, 4, 1, 1, 0, 0),
    (32, 128, 64, 1, 4, 1, 1, 1, 0),
    (32, 128, 64, 2, 2, 1, 1, 1, 0),
    (32, 128, 64, 2, 4, 0, 1, 1, 0),
    (32, 128, 64, 2, 4, 1, 1, 1, 0),
    (32, 128, 128, 1, 4, 1, 1, 0, 0),
    (32, 128, 128, 1, 4, 1, 1, 1, 0),
    (32, 128, 128, 1, 8, 1, 0, 0, 0),
    (32, 128, 128, 1, 8, 1, 1, 1, 0),
    (32, 128, 128, 2, 4, 0, 1, 1, 0),
    (32, 128, 128, 2, 4, 1, 0, 0, 0),
    (32, 128, 128, 2, 4, 1, 1, 1, 0),
    (32, 256, 32, 1, 4, 1, 1, 0, 0),
    (32, 256, 64, 1, 4, 1, 1, 1, 0),
    (32, 256, 64, 1, 8, 1, 0, 0, 0),
    (32, 256, 64, 1, 8, 1, 1, 1, 0),
    (64, 16, 16, 1, 1, 1, 0, 0, 0),
    (64, 16, 16, 1, 1, 1, 1, 0, 0),
    (64, 16, 32, 1, 1, 1, 0, 0, 0),
    (64, 16, 32, 1, 1, 1, 1, 0, 0),
    (64, 16, 32, 1, 1, 1, 1, 1, 0),
    (64, 16, 32, 2, 1, 1, 0, 0, 0),
    (64, 16, 64, 1, 1, 1, 0, 0, 0),
    (64, 16, 64, 4, 1, 0, 1, 1, 0),
    (64, 16, 64, 4, 1, 1, 1, 0, 0),
    (64, 16, 64, 4, 1, 1, 1, 1, 0),
    (64, 16, 128, 2, 1, 1, 0, 0, 0),
    (64, 16, 128, 2, 1, 1, 1, 0, 0),
    (64, 16, 128, 4, 1, 0, 1, 1, 0),
    (64, 16, 128, 4, 1, 1, 0, 0, 0),
    (64, 16, 128, 4, 1, 1, 1, 0, 0),
    (64, 16, 128, 4, 1, 1, 1, 1, 0),
    (64, 32, 16, 1, 1, 1, 0, 0, 0),
    (64, 32, 16, 1, 1, 1, 1, 0, 0),
    (64, 32, 16, 1, 2, 0, 1, 0, 0),
    (64, 32, 16, 2, 1, 1, 1, 0, 0),
    (64, 32, 32, 1, 1, 1, 0, 0, 0),
    (64, 32, 32, 1, 1, 1, 1, 0, 0),
    (64, 32, 32, 1, 2, 1, 1, 0, 0),
    (64, 32, 32, 2, 1, 0, 1, 0, 0),
    (64, 32, 32, 2, 1, 1, 0, 0, 0),
    (64, 32, 32, 2, 1, 1, 1, 0, 0),
    (64, 32, 32, 2, 2, 0, 1, 0, 0),
    (64, 32, 32, 2, 2, 1, 0, 0, 0),
    (64, 32, 32, 2, 2, 1, 1, 0, 0),
    (64, 32, 32, 2, 2, 1, 1, 1, 0),
    (64, 32, 32, 4, 1, 0, 1, 0, 0),
    (64, 32, 32, 4, 1, 1, 1, 0, 0),
    (64, 32, 32, 4, 1, 1, 1, 1, 0),
    (64, 32, 64, 1, 2, 1, 1, 1, 0),
    (64, 32, 64, 2, 1, 1, 0, 0, 0),
    (64, 32, 64, 2, 1, 1, 1, 1, 0),
    (64, 32, 64, 2, 1, 1, 1, 1, 1),
    (64, 32, 64, 2, 2, 1, 0, 0, 0),
    (64, 32, 64, 2, 2, 1, 1, 0, 0),
    (64, 32, 64, 2, 2, 1, 1, 1, 0),
    (64, 32, 64, 4, 1, 0, 0, 0, 1),
    (64, 32, 64, 4, 1, 0, 1, 1, 0),
    (64, 32, 64, 4, 1, 1, 0, 0, 0),
    (64, 32, 64, 4, 1, 1, 1, 0, 0),
    (64, 32, 64, 4, 1, 1, 1, 1, 0),
    (64, 32, 64, 4, 1, 1, 1, 1, 1),
    (64, 32, 64, 4, 2, 1, 1, 1, 0),
    (64, 32, 128, 2, 2, 0, 1, 1, 0),
    (64, 32, 128, 2, 2, 1, 0, 0, 0),
    (64, 32, 128, 2, 2, 1, 1, 0, 0),
    (64, 32, 128, 2, 2, 1, 1, 1, 0),
    (64, 32, 128, 4, 1, 0, 1, 1, 0),
    (64, 32, 128, 4, 1, 1, 0, 0, 0),
    (64, 32, 128, 4, 1, 1, 1, 0, 0),
    (64, 32, 128, 4, 1, 1, 1, 1, 0),
    (64, 32, 128, 4, 2, 0, 1, 1, 0),
    (64, 32, 128, 4, 2, 1, 0, 0, 0),
    (64, 32, 128, 4, 2, 1, 1, 1, 0),
    (64, 64, 16, 1, 2, 1, 1, 0, 0),
    (64, 64, 16, 2, 2, 0, 1, 0, 0),
    (64, 64, 16, 2, 2, 0, 1, 1, 0),
    (64, 64, 16, 2, 2, 1, 0, 0, 0),
    (64, 64, 16, 2, 2, 1, 1, 0, 0),
    (64, 64, 32, 1, 2, 1, 1, 0, 0),
    (64, 64, 32, 1, 2, 1, 1, 1, 0),
    (64, 64, 32, 1, 4, 1, 1, 0, 0),
    (64, 64, 32, 2, 1, 1, 1, 0, 0),
    (64, 64, 32, 2, 1, 1, 1, 1, 0),
    (64, 64, 32, 2, 2, 1, 0, 0, 0),
    (64, 64, 32, 2, 2, 1, 0, 1, 0),
    (64, 64, 32, 2, 2, 1, 1, 0, 0),
    (64, 64, 32, 2, 2, 1, 1, 1, 0),
    (64, 64, 32, 2, 4, 1, 1, 0, 0),
    (64, 64, 32, 2, 4, 1, 1, 1, 0),
    (64, 64, 32, 4, 2, 1, 1, 1, 0),
    (64, 64, 64, 1, 2, 1, 1, 1, 0),
    (64, 64, 64, 1, 4, 1, 0, 0, 0),
    (64, 64, 64, 1, 4, 1, 1, 0, 0),
    (64, 64, 64, 1, 4, 1, 1, 1, 0),
    (64, 64, 64, 2, 1, 1, 1, 1, 0),
    (64, 64, 64, 2, 2, 0, 0, 0, 1),
    (64, 64, 64, 2, 2, 0, 0, 1, 0),
    (64, 64, 64, 2, 2, 0, 1, 1, 0),
    (64, 64, 64, 2, 2, 1, 0, 0, 0),
    (64, 64, 64, 2, 2, 1, 0, 1, 0),
    (64, 64, 64, 2, 2, 1, 1, 0, 0),
    (64, 64, 64, 2, 2, 1, 1, 0, 1),
    (64, 64, 64, 2, 2, 1, 1, 1, 0),
    (64, 64, 64, 2, 4, 0, 1, 1, 0),
    (64, 64, 64, 2, 4, 1, 1, 0, 0),
    (64, 64, 64, 2, 4, 1, 1, 1, 0),
    (64, 64, 64, 4, 1, 0, 0, 1, 0),
    (64, 64, 64, 4, 1, 0, 1, 0, 0),
    (64, 64, 64, 4, 1, 1, 1, 0, 0),
    (64, 64, 64, 4, 1, 1, 1, 1, 0),
    (64, 64, 64, 4, 2, 0, 0, 0, 1),
    (64, 64, 64, 4, 2, 0, 1, 1, 0),
    (64, 64, 64, 4, 2, 1, 0, 0, 0),
    (64, 64, 64, 4, 2, 1, 1, 0, 0),
    (64, 64, 64, 4, 2, 1, 1, 1, 0),
    (64, 64, 64, 4, 4, 0, 0, 1, 0),
    (64, 64, 64, 4, 4, 1, 0, 1, 0),
    (64, 64, 128, 1, 4, 1, 1, 1, 0),
    (64, 64, 128, 2, 2, 1, 1, 0, 1),
    (64, 64, 128, 2, 2, 1, 1, 1, 0),
    (64, 64, 128, 2, 4, 0, 0, 0, 1),
    (64, 64, 128, 2, 4, 0, 1, 1, 0),
    (64, 64, 128, 2, 4, 1, 0, 0, 0),
    (64, 64, 128, 2, 4, 1, 1, 0, 0),
    (64, 64, 128, 2, 4, 1, 1, 0, 1),
    (64, 64, 128, 2, 4, 1, 1, 1, 0),
    (64, 64, 128, 4, 1, 1, 1, 1, 0),
    (64, 64, 128, 4, 2, 1, 0, 0, 0),
    (64, 64, 128, 4, 2, 1, 1, 0, 0),
    (64, 64, 128, 4, 2, 1, 1, 1, 0),
    (64, 128, 16, 1, 2, 1, 1, 0, 0),
    (64, 128, 16, 1, 4, 0, 1, 0, 0),
    (64, 128, 16, 1, 4, 0, 1, 1, 0),
    (64, 128, 16, 1, 4, 1, 0, 0, 0),
    (64, 128, 16, 1, 4, 1, 0, 1, 0),
    (64, 128, 16, 1, 4, 1, 1, 0, 0),
    (64, 128, 16, 1, 4, 1, 1, 1, 0),
    (64, 128, 32, 1, 2, 1, 0, 0, 0),
    (64, 128, 32, 1, 2, 1, 1, 0, 0),
    (64, 128, 32, 1, 2, 1, 1, 1, 0),
    (64, 128, 32, 1, 4, 0, 1, 0, 0),
    (64, 128, 32, 1, 4, 0, 1, 1, 0),
    (64, 128, 32, 1, 4, 1, 0, 0, 0),
    (64, 128, 32, 1, 4, 1, 0, 1, 0),
    (64, 128, 32, 1, 4, 1, 1, 0, 0),
    (64, 128, 32, 1, 4, 1, 1, 1, 0),
    (64, 128, 32, 1, 8, 1, 1, 1, 0),
    (64, 128, 32, 2, 1, 1, 1, 0, 0),
    (64, 128, 32, 2, 2, 1, 0, 0, 0),
    (64, 128, 32, 2, 2, 1, 1, 0, 0),
    (64, 128, 32, 2, 2, 1, 1, 1, 0),
    (64, 128, 32, 4, 1, 1, 1, 1, 0),
    (64, 128, 64, 1, 4, 0, 0, 1, 0),
    (64, 128, 64, 1, 4, 0, 1, 0, 0),
    (64, 128, 64, 1, 4, 0, 1, 1, 0),
    (64, 128, 64, 1, 4, 1, 0, 0, 0),
    (64, 128, 64, 1, 4, 1, 0, 1, 0),
    (64, 128, 64, 1, 4, 1, 1, 0, 0),
    (64, 128, 64, 1, 4, 1, 1, 1, 0),
    (64, 128, 64, 1, 8, 1, 1, 1, 0),
    (64, 128, 64, 2, 2, 0, 0, 1, 0),
    (64, 128, 64, 2, 2, 0, 1, 1, 0),
    (64, 128, 64, 2, 2, 1, 0, 1, 0),
    (64, 128, 64, 2, 2, 1, 1, 0, 0),
    (64, 128, 64, 2, 2, 1, 1, 1, 0),
    (64, 128, 64, 2, 4, 0, 1, 1, 0),
    (64, 128, 64, 2, 4, 1, 0, 1, 0),
    (64, 128, 64, 2, 4, 1, 1, 1, 0),
    (64, 128, 64, 4, 1, 1, 1, 1, 0),
    (64, 128, 64, 4, 2, 1, 1, 1, 0),
    (64, 128, 128, 1, 4, 1, 0, 0, 0),
    (64, 128, 128, 2, 2, 1, 0, 0, 0),
    (64, 128, 128, 2, 4, 1, 1, 1, 0),
    (64, 256, 16, 1, 4, 1, 1, 0, 0),
    (64, 256, 32, 1, 4, 0, 1, 1, 0),
    (64, 256, 32, 1, 4, 1, 0, 0, 0),
    (64, 256, 32, 1, 4, 1, 1, 0, 0),
    (64, 256, 32, 1, 4, 1, 1, 1, 0),
    (64, 256, 32, 1, 8, 0, 1, 1, 0),
    (64, 256, 32, 1, 8, 1, 0, 0, 0),
    (64, 256, 32, 1, 8, 1, 0, 1, 0),
    (64, 256, 32, 1, 8, 1, 1, 1, 0),
    (64, 256, 32, 2, 2, 1, 1, 0, 0),
    (64, 256, 32, 2, 4, 1, 0, 1, 0),
    (64, 256, 32, 2, 4, 1, 1, 1, 0),
    (64, 256, 64, 1, 8, 0, 1, 1, 0),
    (64, 256, 64, 1, 8, 1, 0, 1, 0),
    (64, 256, 64, 1, 8, 1, 1, 1, 0),
    (64, 256, 64, 2, 4, 1, 1, 0, 0),
    (64, 256, 64, 2, 4, 1, 1, 1, 0),
    (64, 256, 64, 2, 8, 1, 1, 1, 0),
    (128, 16, 16, 1, 1, 1, 0, 0, 0),
    (128, 16, 16, 1, 1, 1, 1, 0, 0),
    (128, 16, 32, 2, 1, 1, 0, 0, 0),
    (128, 16, 64, 4, 1, 0, 1, 0, 0),
    (128, 16, 128, 4, 1, 1, 0, 0, 0),
    (128, 16, 128, 4, 1, 1, 1, 0, 0),
    (128, 16, 128, 4, 1, 1, 1, 1, 0),
    (128, 16, 128, 8, 1, 1, 0, 0, 0),
    (128, 16, 128, 8, 1, 1, 1, 0, 0),
    (128, 16, 128, 8, 1, 1, 1, 1, 0),
    (128, 32, 16, 1, 2, 1, 1, 0, 0),
    (128, 32, 16, 2, 1, 1, 0, 0, 0),
    (128, 32, 16, 2, 1, 1, 1, 0, 0),
    (128, 32, 32, 1, 2, 1, 1, 0, 0),
    (128, 32, 32, 2, 1, 0, 1, 0, 0),
    (128, 32, 32, 2, 1, 1, 0, 0, 0),
    (128, 32, 32, 2, 1, 1, 1, 0, 0),
    (128, 32, 32, 2, 2, 1, 0, 0, 0),
    (128, 32, 32, 2, 2, 1, 1, 0, 0),
    (128, 32, 32, 2, 2, 1, 1, 0, 1),
    (128, 32, 32, 2, 2, 1, 1, 1, 0),
    (128, 32, 32, 4, 1, 0, 1, 0, 0),
    (128, 32, 32, 4, 1, 1, 0, 0, 0),
    (128, 32, 32, 4, 1, 1, 0, 0, 1),
    (128, 32, 32, 4, 1, 1, 1, 0, 0),
    (128, 32, 32, 4, 1, 1, 1, 1, 0),
    (128, 32, 64, 2, 1, 1, 1, 0, 0),
    (128, 32, 64, 2, 2, 1, 0, 0, 0),
    (128, 32, 64, 2, 2, 1, 1, 1, 0),
    (128, 32, 64, 4, 1, 1, 0, 0, 0),
    (128, 32, 64, 4, 1, 1, 1, 0, 0),
    (128, 32, 64, 4, 1, 1, 1, 1, 0),
    (128, 32, 64, 4, 1, 1, 1, 1, 1),
    (128, 32, 64, 4, 2, 1, 1, 0, 0),
    (128, 32, 64, 4, 2, 1, 1, 1, 0),
    (128, 32, 64, 8, 1, 1, 1, 0, 0),
    (128, 32, 64, 8, 1, 1, 1, 1, 0),
    (128, 32, 128, 2, 2, 1, 0, 0, 0),
    (128, 32, 128, 4, 1, 1, 0, 0, 0),
    (128, 32, 128, 4, 1, 1, 1, 1, 0),
    (128, 32, 128, 8, 1, 1, 1, 0, 0),
    (128, 32, 128, 8, 2, 1, 0, 0, 0),
    (128, 64, 16, 1, 2, 1, 0, 0, 0),
    (128, 64, 16, 1, 2, 1, 1, 0, 0),
    (128, 64, 16, 1, 4, 1, 1, 1, 0),
    (128, 64, 16, 2, 1, 1, 0, 0, 0),
    (128, 64, 16, 2, 1, 1, 1, 0, 0),
    (128, 64, 16, 2, 2, 0, 1, 1, 0),
    (128, 64, 16, 2, 2, 1, 0, 0, 0),
    (128, 64, 16, 2, 2, 1, 1, 0, 0),
    (128, 64, 16, 2, 2, 1, 1, 1, 0),
    (128, 64, 16, 4, 1, 1, 0, 0, 0),
    (128, 64, 16, 4, 1, 1, 1, 0, 0),
    (128, 64, 16, 4, 1, 1, 1, 1, 0),
    (128, 64, 32, 1, 2, 1, 1, 0, 0),
    (128, 64, 32, 1, 4, 1, 1, 1, 0),
    (128, 64, 32, 2, 1, 1, 0, 0, 0),
    (128, 64, 32, 2, 1, 1, 1, 0, 0),
    (128, 64, 32, 2, 2, 0, 1, 1, 0),
    (128, 64, 32, 2, 2, 1, 0, 0, 0),
    (128, 64, 32, 2, 2, 1, 1, 0, 0),
    (128, 64, 32, 2, 2, 1, 1, 1, 0),
    (128, 64, 32, 2, 4, 1, 1, 0, 0),
    (128, 64, 32, 2, 4, 1, 1, 1, 0),
    (128, 64, 32, 4, 1, 0, 0, 1, 0),
    (128, 64, 32, 4, 1, 0, 1, 0, 0),
    (128, 64, 32, 4, 1, 0, 1, 1, 0),
    (128, 64, 32, 4, 1, 1, 0, 0, 0),
    (128, 64, 32, 4, 1, 1, 0, 1, 0),
    (128, 64, 32, 4, 1, 1, 1, 0, 0),
    (128, 64, 32, 4, 1, 1, 1, 1, 0),
    (128, 64, 32, 4, 2, 1, 0, 0, 0),
    (128, 64, 32, 4, 2, 1, 1, 0, 0),
    (128, 64, 32, 8, 1, 1, 0, 0, 1),
    (128, 64, 64, 1, 4, 1, 1, 0, 0),
    (128, 64, 64, 1, 4, 1, 1, 1, 0),
    (128, 64, 64, 2, 2, 0, 1, 0, 0),
    (128, 64, 64, 2, 2, 1, 0, 1, 0),
    (128, 64, 64, 2, 2, 1, 1, 0, 0),
    (128, 64, 64, 2, 2, 1, 1, 0, 1),
    (128, 64, 64, 2, 2, 1, 1, 1, 0),
    (128, 64, 64, 2, 2, 1, 1, 1, 1),
    (128, 64, 64, 2, 4, 0, 1, 1, 0),
    (128, 64, 64, 2, 4, 1, 1, 1, 0),
    (128, 64, 64, 4, 1, 1, 0, 1, 0),
    (128, 64, 64, 4, 1, 1, 1, 0, 0),
    (128, 64, 64, 4, 1, 1, 1, 1, 0),
    (128, 64, 64, 4, 1, 1, 1, 1, 1),
    (128, 64, 64, 4, 2, 0, 0, 1, 1),
    (128, 64, 64, 4, 2, 0, 1, 1, 0),
    (128, 64, 64, 4, 2, 1, 0, 0, 0),
    (128, 64, 64, 4, 2, 1, 0, 0, 1),
    (128, 64, 64, 4, 2, 1, 1, 0, 0),
    (128, 64, 64, 4, 2, 1, 1, 1, 0),
    (128, 64, 64, 4, 2, 1, 1, 1, 1),
    (128, 64, 64, 8, 1, 0, 1, 1, 0),
    (128, 64, 64, 8, 1, 1, 1, 1, 0),
    (128, 64, 128, 2, 4, 1, 0, 0, 0),
    (128, 64, 128, 4, 2, 1, 0, 0, 0),
    (128, 64, 128, 4, 2, 1, 1, 1, 0),
    (128, 64, 128, 4, 4, 1, 1, 1, 0),
    (128, 64, 128, 8, 2, 1, 0, 0, 0),
    (128, 128, 16, 1, 4, 0, 0, 1, 0),
    (128, 128, 16, 1, 4, 0, 1, 0, 0),
    (128, 128, 16, 1, 4, 0, 1, 1, 0),
    (128, 128, 16, 1, 4, 1, 0, 0, 0),
    (128, 128, 16, 1, 4, 1, 1, 0, 0),
    (128, 128, 16, 1, 8, 0, 1, 1, 0),
    (128, 128, 16, 2, 2, 1, 0, 0, 0),
    (128, 128, 16, 2, 2, 1, 1, 0, 0),
    (128, 128, 16, 2, 2, 1, 1, 1, 0),
    (128, 128, 16, 2, 4, 1, 0, 0, 0),
    (128, 128, 16, 4, 1, 1, 1, 0, 0),
    (128, 128, 16, 4, 2, 0, 1, 0, 0),
    (128, 128, 32, 1, 4, 0, 1, 0, 0),
    (128, 128, 32, 1, 4, 0, 1, 1, 0),
    (128, 128, 32, 1, 4, 1, 1, 1, 0),
    (128, 128, 32, 2, 2, 0, 1, 0, 0),
    (128, 128, 32, 2, 2, 0, 1, 1, 0),
    (128, 128, 32, 2, 2, 1, 0, 0, 0),
    (128, 128, 32, 2, 2, 1, 0, 1, 0),
    (128, 128, 32, 2, 2, 1, 1, 0, 0),
    (128, 128, 32, 2, 2, 1, 1, 1, 0),
    (128, 128, 32, 2, 4, 0, 1, 1, 0),
    (128, 128, 32, 2, 4, 1, 0, 0, 0),
    (128, 128, 32, 2, 4, 1, 0, 1, 0),
    (128, 128, 32, 2, 4, 1, 1, 0, 0),
    (128, 128, 32, 2, 4, 1, 1, 1, 0),
    (128, 128, 32, 4, 1, 1, 0, 0, 0),
    (128, 128, 32, 4, 2, 1, 0, 0, 0),
    (128, 128, 32, 4, 2, 1, 1, 0, 0),
    (128, 128, 32, 4, 2, 1, 1, 1, 0),
    (128, 128, 32, 4, 4, 1, 1, 0, 0),
    (128, 128, 64, 2, 2, 1, 0, 0, 0),
    (128, 128, 64, 2, 4, 1, 0, 0, 0),
    (128, 128, 64, 2, 4, 1, 0, 1, 0),
    (128, 128, 64, 2, 4, 1, 1, 0, 0),
    (128, 128, 64, 2, 4, 1, 1, 1, 0),
    (128, 128, 64, 4, 1, 1, 0, 0, 0),
    (128, 128, 64, 4, 2, 1, 0, 0, 0),
    (128, 128, 64, 4, 2, 1, 0, 1, 0),
    (128, 128, 64, 4, 2, 1, 1, 0, 0),
    (128, 128, 64, 4, 2, 1, 1, 1, 0),
    (128, 128, 64, 4, 2, 1, 1, 1, 1),
    (128, 128, 64, 4, 4, 1, 0, 0, 0),
    (128, 128, 64, 4, 4, 1, 0, 1, 0),
    (128, 128, 64, 4, 4, 1, 1, 0, 0),
    (128, 128, 64, 8, 1, 1, 1, 1, 0),
    (128, 128, 128, 1, 8, 0, 1, 1, 0),
    (128, 128, 128, 2, 4, 0, 1, 1, 0),
    (128, 128, 128, 2, 4, 1, 1, 0, 0),
    (128, 128, 128, 2, 4, 1, 1, 1, 0),
    (128, 128, 128, 4, 2, 1, 1, 1, 0),
    (128, 128, 128, 4, 4, 0, 1, 1, 0),
    (128, 128, 128, 4, 4, 1, 1, 1, 0),
    (128, 256, 16, 1, 8, 1, 1, 0, 0),
    (128, 256, 16, 2, 4, 1, 0, 0, 0),
    (128, 256, 16, 2, 4, 1, 1, 0, 0),
    (128, 256, 32, 1, 8, 1, 0, 0, 0),
    (128, 256, 32, 1, 8, 1, 1, 0, 0),
    (128, 256, 32, 1, 8, 1, 1, 1, 0),
    (128, 256, 32, 2, 4, 0, 1, 0, 0),
    (128, 256, 32, 2, 4, 1, 1, 1, 0),
    (128, 256, 32, 2, 8, 1, 0, 0, 0),
    (128, 256, 32, 2, 8, 1, 1, 1, 0),
    (128, 256, 32, 4, 2, 1, 1, 0, 0),
    (128, 256, 32, 4, 4, 0, 1, 1, 0),
    (128, 256, 64, 1, 8, 0, 0, 1, 0),
    (128, 256, 64, 1, 8, 0, 1, 1, 0),
    (128, 256, 64, 1, 8, 1, 0, 0, 0),
    (128, 256, 64, 1, 8, 1, 0, 1, 0),
    (128, 256, 64, 1, 8, 1, 1, 0, 0),
    (128, 256, 64, 1, 8, 1, 1, 1, 0),
    (128, 256, 64, 2, 4, 0, 1, 1, 0),
    (128, 256, 64, 2, 4, 1, 0, 0, 0),
    (128, 256, 64, 2, 4, 1, 0, 1, 0),
    (128, 256, 64, 2, 4, 1, 1, 0, 0),
    (128, 256, 64, 2, 8, 0, 0, 1, 0),
    (128, 256, 64, 2, 8, 0, 1, 1, 0),
    (128, 256, 64, 2, 8, 1, 0, 0, 0),
    (128, 256, 64, 2, 8, 1, 0, 1, 0),
    (128, 256, 64, 2, 8, 1, 1, 0, 0),
    (128, 256, 64, 2, 8, 1, 1, 1, 0),
    (128, 256, 64, 4, 4, 1, 0, 0, 0),
    (128, 256, 64, 4, 4, 1, 0, 1, 0),
    (128, 256, 64, 4, 4, 1, 1, 1, 0),
    (128, 256, 64, 8, 1, 1, 1, 1, 0),
    (256, 16, 16, 1, 1, 1, 0, 0, 0),
    (256, 16, 16, 1, 1, 1, 1, 0, 0),
    (256, 16, 64, 4, 1, 1, 1, 0, 0),
    (256, 32, 16, 1, 2, 1, 1, 0, 0),
    (256, 32, 16, 2, 1, 1, 1, 0, 0),
    (256, 32, 32, 1, 2, 1, 1, 0, 0),
    (256, 32, 32, 2, 1, 1, 1, 0, 0),
    (256, 32, 32, 2, 2, 1, 0, 0, 0),
    (256, 32, 32, 2, 2, 1, 1, 0, 0),
    (256, 32, 32, 2, 2, 1, 1, 1, 0),
    (256, 32, 32, 4, 1, 0, 1, 0, 0),
    (256, 32, 32, 4, 1, 1, 0, 0, 0),
    (256, 32, 32, 4, 1, 1, 1, 0, 0),
    (256, 32, 32, 4, 1, 1, 1, 1, 0),
    (256, 32, 64, 2, 2, 1, 1, 1, 0),
    (256, 32, 64, 4, 1, 1, 1, 1, 0),
    (256, 32, 64, 4, 2, 1, 1, 1, 0),
    (256, 32, 64, 8, 1, 1, 0, 0, 0),
    (256, 32, 64, 8, 1, 1, 1, 0, 0),
    (256, 32, 64, 8, 1, 1, 1, 1, 0),
    (256, 64, 16, 1, 4, 1, 1, 1, 0),
    (256, 64, 16, 2, 2, 1, 0, 0, 0),
    (256, 64, 16, 2, 2, 1, 1, 0, 0),
    (256, 64, 16, 2, 2, 1, 1, 1, 0),
    (256, 64, 16, 4, 1, 1, 0, 0, 0),
    (256, 64, 32, 1, 4, 1, 1, 0, 0),
    (256, 64, 32, 2, 2, 0, 1, 1, 0),
    (256, 64, 32, 2, 2, 1, 1, 0, 0),
    (256, 64, 32, 2, 2, 1, 1, 0, 1),
    (256, 64, 32, 2, 2, 1, 1, 1, 0),
    (256, 64, 32, 2, 4, 1, 1, 1, 0),
    (256, 64, 32, 4, 1, 0, 1, 0, 0),
    (256, 64, 32, 4, 1, 0, 1, 1, 0),
    (256, 64, 32, 4, 1, 1, 0, 0, 0),
    (256, 64, 32, 4, 1, 1, 1, 1, 0),
    (256, 64, 32, 4, 2, 1, 0, 0, 0),
    (256, 64, 32, 4, 2, 1, 0, 0, 1),
    (256, 64, 32, 4, 2, 1, 1, 0, 0),
    (256, 64, 32, 4, 2, 1, 1, 1, 0),
    (256, 64, 32, 8, 1, 0, 0, 1, 0),
    (256, 64, 32, 8, 1, 1, 1, 1, 0),
    (256, 64, 64, 2, 4, 1, 1, 0, 0),
    (256, 64, 64, 2, 4, 1, 1, 1, 0),
    (256, 64, 64, 4, 2, 1, 1, 0, 0),
    (256, 64, 64, 4, 2, 1, 1, 1, 0),
    (256, 64, 64, 4, 2, 1, 1, 1, 1),
    (256, 64, 64, 4, 4, 1, 1, 1, 0),
    (256, 64, 64, 8, 1, 1, 0, 1, 0),
    (256, 64, 64, 8, 1, 1, 1, 0, 0),
    (256, 64, 64, 8, 1, 1, 1, 1, 0),
    (256, 64, 64, 8, 2, 1, 0, 0, 0),
    (256, 64, 64, 8, 2, 1, 0, 0, 1),
    (256, 64, 64, 8, 2, 1, 1, 0, 0),
    (256, 64, 64, 8, 2, 1, 1, 1, 0),
    (256, 128, 16, 1, 8, 1, 1, 1, 0),
    (256, 128, 16, 2, 4, 1, 1, 0, 0),
    (256, 128, 16, 4, 2, 1, 1, 0, 0),
    (256, 128, 32, 2, 4, 1, 0, 0, 0),
    (256, 128, 32, 2, 4, 1, 1, 0, 0),
    (256, 128, 32, 2, 4, 1, 1, 1, 0),
    (256, 128, 32, 4, 2, 1, 0, 0, 0),
    (256, 128, 32, 4, 2, 1, 0, 1, 0),
    (256, 128, 32, 4, 2, 1, 1, 1, 0),
    (256, 128, 32, 4, 4, 1, 1, 1, 0),
    (256, 128, 64, 2, 4, 1, 0, 1, 0),
    (256, 128, 64, 4, 2, 1, 0, 0, 0),
    (256, 128, 64, 4, 2, 1, 1, 0, 0),
    (256, 128, 64, 4, 4, 1, 0, 0, 0),
    (256, 128, 64, 4, 4, 1, 0, 1, 0),
    (256, 128, 64, 4, 4, 1, 1, 0, 0),
    (256, 128, 64, 4, 4, 1, 1, 1, 0),
    (256, 128, 64, 4, 8, 1, 1, 1, 0),
    (256, 128, 64, 8, 1, 1, 0, 0, 0),
    (256, 128, 64, 8, 2, 0, 1, 1, 0),
    (256, 128, 64, 8, 2, 1, 0, 1, 0),
    (256, 128, 64, 8, 2, 1, 1, 1, 0),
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


def _wgrad_extra_k_only(arch: str, tile_k: int) -> bool:
    """Whether a wgrad geometry at ``tile_k`` is on the RDNA4 tile_k axis, where
    only the listed register-transpose kernels are built (no M-outer kernel,
    stream-K or group-merged job: none of them is verified at that depth)."""
    return arch in CACHE_RDNA4_ARCHS and tile_k in CACHE_RDNA_EXTRA_TILE_K


def _wgrad_regt_only(arch: str, tile_k: int, epilogue: str) -> bool:
    """Whether the wgrad geometry builds register-transpose kernels only.

    The axis walk (:func:`_wgrad_extra_k_only`) yields default-epilogue
    geometries alone; WMMA wgrad's deep-K geometry at that depth
    (:data:`CACHE_WGRAD_DEEPK_GEOMETRIES`, a cshuffle one) is its own list and
    keeps its usual kernels.
    """
    return _wgrad_extra_k_only(arch, tile_k) and epilogue == "default"


@functools.lru_cache(maxsize=None)
def _wgrad_regt_listed_geometries() -> frozenset:
    from kernels.conv.rdna4_wgrad_regt_kernels import CACHE_WGRAD_REGT_KERNELS

    return frozenset(tuple(k[:6]) for k in CACHE_WGRAD_REGT_KERNELS)


def _wgrad_extra_k_listed(geometry: tuple, epilogue: str) -> bool:
    """Whether ``geometry`` ((tile_m, tile_n, tile_k, warp_m, warp_n, warp
    tile)) carries a kernel of CACHE_WGRAD_REGT_KERNELS (default epilogue)."""
    return epilogue == "default" and geometry in _wgrad_regt_listed_geometries()


def _rdna_extra_tile_k_directions(arch: str) -> Tuple[str, ...]:
    """The directions that walk :data:`CACHE_RDNA_EXTRA_TILE_K` on ``arch``."""
    if arch in CACHE_RDNA4_ARCHS:
        return CACHE_RDNA4_EXTRA_TILE_K_DIRECTIONS
    if arch in CACHE_RDNA3_ARCHS:
        return CACHE_RDNA3_EXTRA_TILE_K_DIRECTIONS
    return ()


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
    base grid. The RDNA targets (:data:`CACHE_RDNA_ARCHS`) walk the same grid
    again at :data:`CACHE_RDNA_EXTRA_TILE_K` after it, for the directions of
    :func:`_rdna_extra_tile_k_directions` (forward; on the gfx12 RDNA targets
    wgrad too); wgrad walks only the geometries of a listed register-transpose
    kernel there (:func:`_wgrad_extra_k_only`). WMMA wgrad then adds the
    :data:`CACHE_WGRAD_DEEPK_GEOMETRIES` after the grid; targets whose LDS
    cannot hold them (a 64x64x512 16-bit tile pair is 128 KB) are filtered by
    :func:`_spec_is_valid`, not by a per-arch list. It must be threaded
    through wherever a geometry list is built for a direction, or the chunk
    bounds stop matching the list the worker walks.
    """
    tile_mn, warp_mn = _grid_axes(direction)
    tile_ks = [_TILE_K]
    if direction in _rdna_extra_tile_k_directions(target.gfx):
        # The RDNA tile_k axis (CACHE_RDNA_EXTRA_TILE_K), after the base grid.
        tile_ks.append(CACHE_RDNA_EXTRA_TILE_K)
    for (
        tile_m,
        tile_n,
        tile_k,
        warp_m,
        warp_n,
        wt,
        pipeline,
        epilogue,
    ) in itertools.chain.from_iterable(
        itertools.product(
            tile_mn,
            tile_mn,
            tile_k_axis,
            warp_mn,
            warp_mn,
            _WARP_TILE_MN,
            _PIPELINES,
            _EPILOGUES,
        )
        for tile_k_axis in tile_ks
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
        if (
            direction == "wgrad"
            and _wgrad_extra_k_only(target.gfx, tile_k)
            and not _wgrad_extra_k_listed(
                (tile_m, tile_n, tile_k, warp_m, warp_n, wt), epilogue
            )
        ):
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


def _wgrad_two_stage_cover(
    arch: str, mma_family: str, geometry: tuple, in_cover: bool
) -> bool:
    """Whether a wgrad geometry gets two-stage split-K kernels: the
    :func:`_wgrad_wmma_cover` (``in_cover``), plus
    :data:`CACHE_WGRAD_WMMA_TWO_STAGE_RDNA4_GEOMETRIES` on the RDNA4 targets."""
    return in_cover or (
        mma_family == "wmma"
        and arch in CACHE_RDNA4_ARCHS
        and tuple(geometry[:5]) in CACHE_WGRAD_WMMA_TWO_STAGE_RDNA4_GEOMETRIES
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
    cshuffle epilogue, on the ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover.
    """
    if not (
        arch in CACHE_DGRAD_SPLIT_K_ARCHS
        and wave_size == 64
        and (vec_a, vec_bc) == (8, 8)
        and epilogue == "cshuffle"
        and not caps.get("stride", 0)
    ):
        return ()
    return tuple(
        g[7]
        for g in CACHE_DGRAD_SPLIT_K_GEOMETRIES
        if tuple(g[:6]) == tuple(geometry) and g[6] == pipeline
    )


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
        # tile_k 128 on the RDNA targets: only the deep-K rows of the arch
        # (_fwd_rdna_deep_k_rows) for this geometry.
        deep_k = _fwd_rdna_deep_k(arch, tile_k)
        deep_merges = _fwd_deep_k_merges(arch, geometry) if deep_k else ()
        # fwd's A (X) and B (W) are both contiguous along cpg, so they share
        # one width; D (Y) runs along kpg.
        for vec_ab, vec_c in itertools.product(_VECS, _VECS):
            for (unroll_k, async_dma), caps in itertools.product(
                _fwd_k_loops(pipeline), _layout_caps()
            ):
                if deep_k and not (
                    0 in deep_merges
                    and vec_ab == vec_c == CACHE_FWD_RDNA_VEC
                    and not unroll_k
                    and not async_dma
                    and caps["grouped"]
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
                    unroll_k=unroll_k,
                    async_dma=async_dma,
                )
                cfgs = [cfg]
                if (vec_ab, vec_c) == (8, 8) and not (unroll_k or async_dma):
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
                            **_async_chunks(kc, (da, db, dd), caps, arch),
                            **kc,
                        ),
                        direction="fwd",
                        spec_kwargs=kc,
                        caps=caps,
                    )
        yield from _fwd_patch_jobs(
            arch,
            da,
            db,
            dd,
            flavor,
            wave_size,
            geometry,
        )
        for job in _fwd_merged_jobs(
            arch,
            da,
            db,
            dd,
            flavor,
            wave_size,
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom),
        ):
            if not deep_k or (
                job.spec_kwargs["group_merge"] in deep_merges
                and not job.spec_kwargs["unroll_k"]
            ):
                yield job
        yield from _fwd_rdna_jobs(arch, da, db, dd, flavor, wave_size, geometry)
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


def _fwd_rdna_deep_k_rows(arch: str) -> Tuple[tuple, ...]:
    """The tile_k 128 rows of ``arch``: :data:`CACHE_FWD_RDNA4_DEEP_K_ROWS` on
    the gfx12 RDNA targets, :data:`CACHE_FWD_RDNA3_DEEP_K_ROWS` on gfx11
    generic, none elsewhere."""
    if arch in CACHE_RDNA4_ARCHS:
        return CACHE_FWD_RDNA4_DEEP_K_ROWS
    if arch in CACHE_RDNA3_ARCHS:
        return CACHE_FWD_RDNA3_DEEP_K_ROWS
    return ()


def _fwd_rdna_knob_rows(arch: str) -> Tuple[Tuple[int, ...], ...]:
    """The knob rows of ``arch`` (:data:`CACHE_FWD_RDNA4_KNOB_ROWS` /
    :data:`CACHE_FWD_RDNA3_KNOB_ROWS`), none off the RDNA targets."""
    if arch in CACHE_RDNA4_ARCHS:
        return CACHE_FWD_RDNA4_KNOB_ROWS
    if arch in CACHE_RDNA3_ARCHS:
        return CACHE_FWD_RDNA3_KNOB_ROWS
    return ()


def _fwd_rdna_deep_k(arch: str, tile_k: int) -> bool:
    """Whether a forward geometry is on the RDNA tile_k 128 axis, where only
    the kernels of :func:`_fwd_rdna_deep_k_rows` are built."""
    return arch in CACHE_RDNA_ARCHS and tile_k in CACHE_RDNA_EXTRA_TILE_K


def _fwd_deep_k_merges(arch: str, geometry: tuple) -> Tuple[int, ...]:
    """The ``group_merge`` values :func:`_fwd_rdna_deep_k_rows` lists for a
    tile_k 128 geometry of ``arch`` (a :func:`_geometries` tuple; 0 = the plain
    kernel). Shared by :func:`_fwd_jobs` and :func:`count_jobs`."""
    tile_m, tile_n, _tk, warp_m, warp_n, wt, pipeline, epilogue, _atom = geometry
    if wt != 16 or epilogue != "cshuffle":
        return ()
    return tuple(
        gm
        for tm, tn, wm, wn, pipe, gm in _fwd_rdna_deep_k_rows(arch)
        if (tm, tn, wm, wn, pipe) == (tile_m, tile_n, warp_m, warp_n, pipeline)
        and (gm == 0 or (gm in _FWD_GROUP_MERGES and _fwd_merged_geometry(geometry)))
    )


def _fwd_rdna_knob_sets(arch: str, geometry: tuple) -> List[dict]:
    """The :func:`_fwd_rdna_knob_rows` knob sets of one forward geometry
    (a :func:`_geometries` tuple), as spec kwargs past the tile. Shared by
    :func:`_fwd_rdna_jobs` and :func:`count_jobs`."""
    if arch not in CACHE_RDNA_ARCHS:
        return []
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    if atom.family != "wmma" or wt != 16 or pipeline != "mem" or epilogue != "cshuffle":
        return []
    out = []
    for tm, tn, tk, wm, wn, ukd, lxs, rtp, gfr in _fwd_rdna_knob_rows(arch):
        if (tm, tn, tk, wm, wn) != (tile_m, tile_n, tile_k, warp_m, warp_n):
            continue
        knobs: dict = {}
        if ukd:
            knobs["uniform_k_decode"] = True
        if rtp:
            knobs["regt_prefetch"] = rtp
        if lxs:
            knobs["lds_swizzle"] = True
        if gfr:
            knobs["group_fast_raster"] = True
        out.append(knobs)
    return out


def _fwd_rdna_jobs(
    arch: str,
    da: str,
    db: str,
    dd: str,
    flavor: str,
    wave_size: int,
    geometry: tuple,
) -> Iterator[BuildJob]:
    """The RDNA forward knob kernels of one geometry
    (:func:`_fwd_rdna_knob_sets`), at ``CACHE_FWD_RDNA_VEC`` widths."""
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue, atom = geometry
    vec = CACHE_FWD_RDNA_VEC
    for knobs in _fwd_rdna_knob_sets(arch, geometry):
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
                **cfg,
                **knobs,
            ),
            direction="fwd",
            spec_kwargs={**cfg, **knobs},
            caps=dict(grouped=True),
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
        regt_only = _wgrad_regt_only(arch, tile_k, epilogue)
        ts_cover = _wgrad_two_stage_cover(
            arch, mma_family, (tile_m, tile_n, tile_k, warp_m, warp_n), in_cover
        )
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
        # Register-transpose kernels (RDNA4 WMMA): the same configurations on
        # the M-outer tile with the transpose moved into registers, at the
        # CACHE_REGT_VECS widths, plus their register-prefetch, address-step,
        # paired-atomic and filter-row-run twins. Default epilogue only: no
        # register-transpose cshuffle kernel was measured.
        regt_geometry = epilogue == "default" and _wgrad_regt_geometry(
            target, (tile_m, tile_n, tile_k, warp_m, warp_n, wt), da, db
        )
        regt_args = (
            arch,
            (da, db, dd),
            flavor,
            (tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue),
            atom,
            wave_size,
            split_ks,
            ts_cover,
            _pad_cfg,
        )
        if regt_only:
            # The RDNA4 tile_k axis builds the register-transpose rows and
            # nothing else (no M-outer, stream-K or group-merged job).
            if regt_geometry:
                yield from _wgrad_regt_jobs(*regt_args)
            continue
        # wgrad's B (X) and D (dW) are both contiguous along cpg, so they
        # share one width; A (dY) runs along kpg. The default epilogue (and so
        # every two-stage kernel) stores scalar, so there D is 1 and B takes
        # its own width -- tied to D it could only ever load scalar.
        for vec_a, vec_bc, split_k in itertools.product(_VECS, _VECS, split_ks):
            for two_stage, caps in itertools.product(
                _wgrad_split_reductions(arch, split_k, False), _layout_caps()
            ):
                if two_stage and not ts_cover:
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
        if regt_geometry:
            yield from _wgrad_regt_jobs(*regt_args)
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


def _wgrad_regt_geometry(target, geometry: tuple, da: str, db: str) -> bool:
    """Whether :func:`_wgrad_jobs` builds register-transpose kernels for
    ``geometry`` ((tile_m, tile_n, tile_k, warp_m, warp_n, warp tile, ...)):
    the CACHE_REGT_ARCHS targets, on the geometries that keep the M-outer
    tile. Shared with :func:`count_jobs`."""
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    if target.gfx not in CACHE_REGT_ARCHS:
        return False
    wt = geometry[5]
    return not WgradConvSpec.default_lds_k_outer(
        arch=target.gfx,
        dtype_a=storage_dtype(da),
        dtype_b=storage_dtype(db),
        warp_tile_m=wt,
        warp_tile_n=wt,
        wave_size=target.wave_size,
    )


def _wgrad_regt_variants(
    arch: str, dtype_d: str, geometry: tuple, split_ks: Sequence[int]
) -> Iterator[Tuple[int, int, int, int, bool, bool, bool]]:
    """``(vec_a, vec_b, split_k, regt_prefetch, two_stage, regt_addr_step,
    wmma_atomic_pair)`` of every register-transpose job of a geometry
    ((tile_m, tile_n, tile_k, warp_m, warp_n, warp tile)), before the layout
    capability and the two-stage cover, restricted to CACHE_WGRAD_REGT_KERNELS
    on the CACHE_WGRAD_REGT_KERNEL_ARCHS targets. Shared with
    :func:`count_jobs`."""
    from kernels.conv.rdna4_wgrad_regt_kernels import CACHE_WGRAD_REGT_KERNELS

    listed = arch in CACHE_WGRAD_REGT_KERNEL_ARCHS
    tile_m, tile_n = geometry[:2]
    for vec_a, vec_b, split_k, rpf in itertools.product(
        CACHE_REGT_VECS, CACHE_REGT_VECS, split_ks, _regt_prefetch_modes(geometry)
    ):
        for two_stage, addr_step in itertools.product(
            _wgrad_split_reductions(arch, split_k, True),
            _wgrad_regt_addr_steps(arch, tile_m, tile_n),
        ):
            for apr in _wgrad_atomic_pairs(arch, split_k, two_stage, dtype_d):
                v = (vec_a, vec_b, split_k, rpf, two_stage, addr_step, apr)
                if listed and tuple(geometry[:6]) + v not in CACHE_WGRAD_REGT_KERNELS:
                    continue
                yield v


def _wgrad_regt_jobs(
    arch: str,
    dtypes: Tuple[str, str, str],
    flavor: str,
    geometry: tuple,
    atom,
    wave_size: int,
    split_ks: Sequence[int],
    ts_cover: bool,
    pad_cfg: dict,
) -> Iterator[BuildJob]:
    """The register-transpose wgrad jobs of one geometry ((tile_m, tile_n,
    tile_k, warp_m, warp_n, warp tile, pipeline, epilogue)). lds_k_outer,
    prefetch_addr and the K-loop variants stay at their defaults (none of them
    applies to the register-transpose tile); two-stage is built on the
    two-stage cover (``ts_cover``) only, as for the M-outer loader."""
    from kernels.common.conv_implicit_gemm_wgrad import _DEFAULT_WS_REPLICAS

    da, db, dd = dtypes
    tile_m, tile_n, tile_k, warp_m, warp_n, wt, pipeline, epilogue = geometry
    for (
        vec_a,
        vec_b,
        split_k,
        rpf,
        two_stage,
        addr_step,
        apr,
    ) in _wgrad_regt_variants(arch, dd, geometry[:6], split_ks):
        if two_stage and not ts_cover:
            continue
        for caps in _layout_caps():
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
                vector_size_c=_wgrad_vec_c(
                    arch, dd, epilogue, vec_b, split_k, two_stage
                ),
                split_k=split_k,
                two_stage=two_stage,
                reg_transpose=True,
                **pad_cfg,
            )
            if rpf:
                cfg["regt_prefetch"] = rpf
            if addr_step:
                cfg["regt_addr_step"] = True
            if apr:
                cfg["wmma_atomic_pair"] = True
            if two_stage:
                cfg["ws_replicas"] = _DEFAULT_WS_REPLICAS
            jobs = [(cfg, caps)]
            if caps["grouped"] and _wgrad_x_run(cfg, arch):
                # The ungrouped filter-row-run twin.
                jobs.append((dict(cfg, x_run=True), dict(grouped=False, xrun=True)))
            for kc, kcaps in jobs:
                yield BuildJob(
                    identity=KernelIdentity(
                        arch=arch,
                        direction="wgrad",
                        algorithm="implicit_gemm",
                        llvm_flavor=flavor,
                        dtype_a=da,
                        dtype_b=db,
                        dtype_d=dd,
                        grouped=kcaps["grouped"],
                        **kc,
                    ),
                    direction="wgrad",
                    spec_kwargs=kc,
                    caps=kcaps,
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
            for tapk in _dgrad_tap_outer_variants(caps, wave_size, pipeline):
                if tapk:
                    cfg = {**cfg, "uniform_k_decode": False, "tap_outer_k": True}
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
                        **cfg,
                    ),
                    direction="dgrad",
                    spec_kwargs=cfg,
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
                if _fwd_rdna_deep_k(target.gfx, geo[2]):
                    total += len(_fwd_deep_k_merges(target.gfx, geo))
                else:
                    total += vecs * len(_fwd_k_loops(pipeline)) * layouts
                    if 8 in _VECS:
                        # The K-loop variants of the (8, 8, 8) plain-loop kernel.
                        total += layouts * len(
                            _fwd_loop_variants(
                                target.gfx, dtype, geo[:6], pipeline, geo[7]
                            )
                        )
                    total += len(_fwd_patch_variants(target.gfx, dtype, geo))
                    if _fwd_merged_geometry(geo):
                        total += len(_FWD_GROUP_MERGES) * len(_fwd_merged_k_loops())
                total += len(_fwd_rdna_knob_sets(target.gfx, geo))
                if fwd_split and _fwd_split_geometry(geo):
                    total += len(_fwd_split_vecs(geo[8])) ** 2
                if fwd_cluster and _fwd_split_cluster_geometry(geo):
                    total += len(CACHE_FWD_SPLIT_K_CLUSTER_DEGREES)
            elif direction == "wgrad":
                in_cover = _wgrad_wmma_cover(mma_family, geo)
                if geo[7] != "default" and not in_cover:
                    continue
                reductions = [
                    ts
                    for sk in split_ks
                    for ts in _wgrad_split_reductions(target.gfx, sk, False)
                ]
                n_plain = sum(1 for ts in reductions if not ts)
                ts_cover = _wgrad_two_stage_cover(target.gfx, mma_family, geo, in_cover)
                stages = len(reductions) if ts_cover else n_plain
                # The async loop: once per non-two-stage configuration.
                asyncs = (
                    n_plain
                    * (len(_wgrad_k_loops(wave_size, pipeline, False, target)) - 1)
                    if in_cover
                    else 0
                )
                regt_total = 0
                if geo[7] == "default" and _wgrad_regt_geometry(target, geo, da, db):
                    for v in _wgrad_regt_variants(
                        target.gfx, dtype_triple(dtype)[2], geo[:6], split_ks
                    ):
                        two_stage = v[4]
                        if two_stage and not ts_cover:
                            continue
                        regt_total += layouts
                        if _wgrad_x_run(
                            dict(
                                tile_m=geo[0],
                                tile_n=geo[1],
                                vector_size_a=v[0],
                                vector_size_b=v[1],
                                split_k=v[2],
                                regt_prefetch=v[3],
                                two_stage=two_stage,
                                wmma_atomic_pair=v[6],
                            ),
                            target.gfx,
                        ):
                            # The ungrouped x_run twin of the grouped job.
                            regt_total += sum(1 for c in _layout_caps() if c["grouped"])
                if _wgrad_regt_only(target.gfx, geo[2], geo[7]):
                    # The RDNA4 tile_k axis: register-transpose rows only.
                    total += regt_total
                    continue
                total += vecs * stages * layouts + asyncs * layouts + regt_total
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
                    1
                    + len(
                        _dgrad_pgr_twins(
                            target.gfx,
                            dtype,
                            dict(
                                uniform_k_decode=ukd and not tapk,
                                pipeline=pipeline,
                                tile_k=geo[2],
                            ),
                        )
                    )
                    for caps in _dgrad_caps()
                    for tapk in _dgrad_tap_outer_variants(caps, wave_size, pipeline)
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
    jobs = _direction_jobs_base(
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


def _direction_jobs_base(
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
    if caps.get("xrun"):
        # wgrad x_run: ungrouped, no W padding / dilation (the filter-row run).
        return ConvProblem(N=1, Hi=16, Wi=16, C=8, K=64, Y=4, X=4, sH=4, sW=4)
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
