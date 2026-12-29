#!/usr/bin/env python3
################################################################################
# GL2-prefetch address verification test (gfx1250).
#
# Runs the *production* GL2 prefetch address computation
# (GL2PrefetchLoad.init / setIncrement / calculateStartAddr / incrementAddr)
# inside a real assembled kernel on a gfx1250 GPU. The prefetch
# (global_prefetch_b8, which returns no data) is replaced by exporting each
# computed address as a byte offset from the tensor base. The host then checks
# that, across all cooperative threads and all per-thread loads, the computed
# offsets tile the coalesced x perpendicular block exactly once in steps of
# GlobalPrefetchSize.
#
# Each config describes a problem and a list of tensors to prefetch. A single
# kernel computes the addresses for *all* of them in one round -- exactly like
# production gl2PrefetchCalcAddr (setIncrement then calculateStartAddr per
# tensor) -- so A, B, MXSA and MXSB are exercised together, catching
# register/sgpr aliasing across tensors.
#
# Coverage:
#   - data tensors A and B (non-MX), TLU and non-TLU layouts
#   - MX scale tensors MXSA / MXSB (MX1xK and MX128xK layouts)
#   - FP8 (bpe=1) and FP4 (bpe=0.5) element sizes, including mixed A/B dtypes
#   - ClusterDim != [1,1]: gl2-prefetch is emitted whenever PrefetchGL2 is set,
#     but the cooperative fan-out only engages for a real cluster, so every config
#     runs a [cx, cy] grid (shapes vary, incl. [4,4]). Each
#     WG self-identifies via ttmp (gfx12 carries the workgroup id in ttmp, not
#     s2): wg_x -> WorkGroup0, wg_y -> WorkGroup1. A 2D cluster drives A and B
#     (and MXSA/MXSB) cooperatively at the same time. The *whole* cluster
#     cooperates: A is macro-tile-selected by WorkGroup0 and cooperative across
#     the rest of the cluster, B is the mirror, and together the cluster's
#     workgroups cover every macro-tile the cluster consumes (contiguous along
#     the MT-selector axis). Each WG writes to its own output region; the host
#     aggregates across all cx*cy.
#   - StridedBatched: a batch dim (index 2) maps to WorkGroup2, and
#     calculateStartAddr folds WorkGroup2 * Stride{tc}K into the base address.
#     Batched configs launch a 3D [cx, cy, num_batches * GSU groups] grid (wg_z from
#     ttmp7[31:16]); each batch b is verified against its footprint shifted by
#     b * Stride{tc}K * bpe.
#   - SupportUserArgs: under ArgType == 3 (general batch; bits 8+ carry a TDM wave
#     id the compare must mask) Address{A,B} is a pointer array and the base is
#     Address{tc}[WorkGroup2] + batchOffset{tc}. The entries are only used in
#     address arithmetic, never dereferenced, so each batch is checked against the
#     footprint shifted by its own entry + batchOffset{tc}, chosen to carry into
#     the high word. K == 0 skips the dereference; MX scales keep the strided
#     base. Under GSU the chunk offset must land on top of the resolved base,
#     so pointer-array configs also run with GSU.
#   - Address increment (PGL=2): the start address skips the PGR iterations the
#     regular loads already fetched via skipPGR, guarded like production by
#     LoopCounterL > PGR (with fewer iterations there is nothing to prefetch, so
#     the skip must not run). Each prefetched-ahead iteration then advances every
#     address by `inc` (incrementAddr). The kernel re-exports all addresses across
#     n_inc+1 stages; stage s must be the base footprint shifted by (skip+s)*inc
#     along the summation (K) axis, where skip is PGR if the guard passes else 0.
#     PGR 0, 1 (the carry-add path) and >1 (the 64-bit multiply path) are covered.
#   - GlobalSplitU: each workgroup prefetches only its own slice of K, so
#     calculateGSUIterOffset/applyGSUChunk shift the start address by
#     startIter*inc and widen the per-iteration step to the chunk stride. Both
#     chunk layouts are covered: interleaved (GSUC=0, group g starts at
#     iteration g and steps G at a time) and contiguous (GSUC=1, group g starts
#     after every lower group's run and steps one at a time, with the first
#     numIter%G groups getting an extra iteration). Each group is verified
#     against its *own* chunk rather than aggregated, so a group landing on the
#     wrong K slice fails. The group index is fed from the grid z axis rather
#     than split out of workgroup y as production does; see build_kernel. Both
#     workgroup mappings are covered: ClusterDim [1,1] for the default mapping,
#     where a cluster's workgroups cannot share a group, and GSU x cluster for
#     GSUWGMRR=1, where they can; see the GSU block in CONFIGS.
#   - Non-power-of-2 MacroTile (e.g. 384 for A/B, 192/96 for MX scales): exercises
#     MT offset, non-POT gl2ncc (vectorStaticDivideAndRemainder), and non-POT
#     perpendicular/coalesced extents. DepthU remains a multiple of MatrixInstK.
# Verification is set-based: the union of each tensor's computed byte offsets
# (per stage) must equal the cluster's contiguous prefetch footprint
# {perp*perp_stride + c*GPS} (the mt_tiles macro-tiles the cluster spans folded
# into one block), shifted by the stage's K increment. The cluster's workgroups
# jointly enumerate this footprint (the host aggregates across all cx*cy). It
# tolerates the benign replication of the whole-cluster scheme (overlapping
# cooperative-thread slices, and nc < cooperative threads, e.g. MX scales).
# That footprint mirrors the implementation's chunk count, so a second check
# is derived from the tile alone: every valid byte of every tile row must fall
# inside some [offset, offset + GlobalPrefetchSize) window. An undercounted
# gl2ncc that leaves a row tail unprefetched fails there even if the footprint
# model undercounts the same way.
#
# test_gl2_prefetch_codegen runs without a device: it only generates and
# assembles each config's kernel, so CPU-only runners (including the coverage
# lane) still exercise GL2Prefetch's codegen paths. The same test also runs the
# KernelWriterAssembly hooks (defineVariableSgprs, allocGL2PrefetchAddrVgprs,
# gl2PrefetchClearIncrement) that this harness does not emit itself.
#
# Usage:
#   pytest test_gl2_prefetch_offset.py -v -s
#   python test_gl2_prefetch_offset.py --debug
################################################################################

import os
import shutil
import subprocess
import sys
import struct
import tempfile
import types
from bisect import bisect_right
from dataclasses import dataclass, replace
from math import ceil
from types import SimpleNamespace

import pytest
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TENSILE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
sys.path.insert(0, TENSILE_ROOT)

# Reuse the shared GPU test harness (target detection, rocIsa init, assembly,
# register scanning, kernel launch) instead of re-implementing it here. The
# wave32-specific bits (gfx1250) are passed as args to the wave-size-aware
# helpers.
from gpu_test_helpers import (  # noqa: E402
    GFX_TARGET,
    run_on_gpu,
    init_rocisa,
    assemble_kernel,
    _scan_register_indices,
)


# ---------------------------------------------------------------------------
# GPU target (this test is gfx1250-only)
# ---------------------------------------------------------------------------
TARGET = "gfx1250"
HAS_GFX1250 = GFX_TARGET == TARGET
WAVESIZE = 32
HOST_PAD_K_BYTES = 64   # host K padding of a swizzled-TDM operand (SwizzledTdmGeometry.PAD_K_BYTES)
GLOBAL_PREFETCH_SIZE = 256


# ---------------------------------------------------------------------------
# Test configurations
# ---------------------------------------------------------------------------
@dataclass
class TensorSpec:
    tc: str            # "A", "B", "MXSA", "MXSB", "Metadata"
    tlu: bool
    mt: int            # MacroTile (A-type tensors share MacroTileA; B-type MacroTileB)
    bpe: float = 1     # bytes/elem: FP8/scale=1 (int), FP4=0.5
    is_m: bool = False       # sparse metadata tensor (isM in GL2Prefetch)
    sparse_side: str = None  # for is_m: "A" or "B" -- which sparse data tensor this
                             # metadata mirrors (Sparse==1 -> A, Sparse==2 -> B); tc
                             # itself is always literally "Metadata"
    swizzled_tdm: bool = False  # gfx1250 global pre-swizzle consumed through TDM

    @property
    def subtc(self):
        return self.sparse_side if self.is_m else self.tc[-1]  # 'A' or 'B'

    @property
    def idx(self):
        return 0 if self.subtc == "A" else 1

    @property
    def is_mx(self):
        return self.tc.startswith("MX")

    @property
    def ia(self):
        return [self.idx, 3]


@dataclass
class GL2Config:
    name: str
    tensors: list             # list[TensorSpec] computed together in one kernel
    depth_u: int = 256
    num_threads: int = 256
    cluster: tuple = (1, 1)   # ClusterDim [x, y]. A-type tensors are cooperative
                              # along y (WorkGroup1) and macro-tile-selected by x
                              # (WorkGroup0); B-type is the mirror image. So a 2D
                              # cluster exercises A and B cooperatively at once.
    matrix_inst_k: int = 128
    matrix_inst_m: int = 16
    matrix_inst_n: int = 16
    mx_block: int = 32
    mx_block_free: int = 1
    size_l: int = 2048       # runtime K used to derive swizzled-TDM paddedK row stride
    size_i: int = None        # free-dim size (M) override for A-type; None => clean M*MT
    size_j: int = None        # free-dim size (N) override for B-type; None => clean N*MT
    pgr: int = 2              # PrefetchGlobalRead: skipPGR advances the start
                              # address by PGR*inc (PGR==1 is a plain carry add,
                              # PGR>1 a 64-bit multiply, 0 emits nothing).
    pgl: int = 2              # PrefetchGL2 (>=2 prefetches ahead, advancing the
                              # address by `inc` each iteration via incrementAddr).
    n_inc: int = 2            # extra incrementAddr stages to verify after the start
                              # addr, i.e. exercise the per-iteration advance.
    batched: bool = False     # StridedBatched: add a batch dim (index 2 -> wg_z).
                              # calculateStartAddr then folds WorkGroup2 * Stride{tc}K
                              # into the base address (the batch-offset path).
    num_batches: int = 1      # batch extent (grid z, times the GSU groups). Each batch b shifts the whole
                              # footprint by b * Stride{tc}K * bpe.
    sparse: int = 0           # 0 = dense; 1 = A is the 2:4-compressed sparse operand;
                              # 2 = B is. Halves _DepthU{A,B} for that data tensor
                              # (GL2Prefetch reads _DepthU{A,B}, not the raw DepthU,
                              # so this must be modeled here too) and is required
                              # whenever cfg.tensors includes a Metadata (_M) spec.
    depth_u_metadata: int = 0 # _DepthUMetadata: metadata's own (already-compressed)
                              # unroll extent; independent of DepthU/_DepthU{A,B}.
    gsu: int = 0              # GlobalSplitU group count; 0 leaves the GSU paths off
                              # entirely (GlobalSplitU=0), 1 exercises them with a
                              # single group. Production splits the y axis to derive
                              # the group index; this harness feeds it from z instead
                              # (see build_kernel for why that is equivalent here), so
                              # a batched GSU config packs z as batch * gsu + group.
    gsuc: bool = False        # GlobalSplitUCoalesced: False = interleaved chunks
                              # (group g starts at iteration g, steps G at a time),
                              # True = contiguous chunks (group g starts after the
                              # lower groups' runs, steps one at a time).
    k_iters: int = 8          # unroll iterations in the summation loop; programmed as
                              # SizesSum = k_iters * DepthU. Only the contiguous
                              # layout reads it (numIter = SizesSum / DepthU), where
                              # k_iters % gsu picks how many groups get an extra
                              # iteration.
    loop_counter: int = None  # LoopCounterL seen by the skipPGR guard; None =>
                              # PGR+1, the smallest count that still skips.
    user_args: bool = False   # SupportUserArgs: a batched kernel that may run with ArgType == 3
    arg_type: int = 0         # runtime ArgType; low 8 bits = named domain, bits 8+ = TDM wave id
    sizes_sum_zero: bool = False  # K == 0 (SizesSum = 0): the pointer-array dereference is skipped
    inc64: bool = False       # PrefetchGL2Inc64Bit: 64-bit (sgpr pair) addr increment.
    saddr: bool = False       # PrefetchGL2SAddr: sgpr pair base + 32-bit vgpr offset.
    k_start: int = None       # StreamKLocalStart: a StreamK work item's first unroll
                              # iteration within its tile; None leaves the K-start
                              # path off, as for non-StreamK kernels.
    runtime_cd: bool = False  # compile with ClusterDim [-1, -1] and launch `cluster`.
                              # The grid is one cluster, so the prologue builds the
                              # TTMP6 the hardware would report (position and extents
                              # minus 1) and the kernel reads that sgpr instead.
    pad_guard: int = 0        # PrefetchGL2PadGuard (runtime_cd only): also exports
                              # GL2PrefetchSlots{tc} for the host to check.
    persistent: bool = False  # persistent DataParallel (StreamK with k_start): a peer
                              # past the tile edge is clamped to the edge tile, as
                              # ClusterTileMapping.clampPhantomTile does, and still
                              # takes its share of the prefetch.
    tail_fold: bool = False   # _TailFolding with K a multiple of DepthU: the K-index
                              # clamp is emitted and changes no address.

    @property
    def lc(self):
        return self.pgr + 1 if self.loop_counter is None else self.loop_counter

    @property
    def skip_iters(self):
        """Iterations skipPGR advances by: PGR, unless LoopCounterL <= PGR."""
        return self.pgr if self.lc > self.pgr else 0

    @property
    def n_wg(self):
        return self.cluster[0] * self.cluster[1]

    @property
    def gsu_on(self):
        return self.gsu > 0

    @property
    def n_groups(self):
        """GSU groups the launch splits K across (1 when the GSU paths are off)."""
        return max(1, self.gsu)

    @property
    def grid_z(self):
        # batches and GSU groups share the z axis: wg_z = batch * n_groups + group
        return self.num_batches * self.n_groups

    @property
    def n_regions(self):
        # distinct output regions = cooperative cluster wgs * grid z
        return self.n_wg * self.grid_z


def num_cooperative_threads(cfg, subtc):
    """Cooperative thread count = the *whole* cluster (matches GL2Prefetch.init).
    Every workgroup in the cluster cooperates on the prefetch, so the pool is
    ClusterDim[0]*ClusterDim[1]*NumThreads regardless of the tensor."""
    return cfg.cluster[0] * cfg.cluster[1] * cfg.num_threads


def depth_u_side(side, cfg):
    """_DepthU{A,B}: the per-tensor unroll extent GL2Prefetch.init actually reads
    for a plain data tensor (matches Solution.py). Equal to DepthU, except for
    the 2:4-compressed sparse data tensor (A when Sparse==1, B when Sparse==2),
    which is physically halved along K."""
    if (cfg.sparse == 1 and side == "A") or (cfg.sparse == 2 and side == "B"):
        return cfg.depth_u // 2
    return cfg.depth_u


def data_depth_u(spec, cfg):
    return depth_u_side(spec.subtc, cfg)


def tensor_dims(spec, cfg):
    """(coal_dim, perp_dim, ncc, nc) for a tensor, matching GL2Prefetch.init.
    The prefetched block spans *all* the macro-tiles the cluster consumes along
    the MT-selector axis (mt_tiles of them, contiguous in memory), so the tile
    dimension is scaled by mt_tiles: it is the coalesced dim for TLU/MX and the
    perpendicular dim for non-TLU."""
    M = mt_tiles(spec, cfg)
    if spec.is_m:
        # metadata uses its own compressed unroll extent (_DepthUMetadata), not
        # DepthU/_DepthU{A,B}; bpe is always 1 (already byte-granular)
        coal, perp = (spec.mt * M, cfg.depth_u_metadata) if spec.tlu else (cfg.depth_u_metadata, spec.mt * M)
    elif spec.is_mx:
        mx_unit = cfg.matrix_inst_k // cfg.mx_block
        coal = ((spec.mt * M + cfg.mx_block_free - 1) // cfg.mx_block_free) * mx_unit
        perp = cfg.depth_u // cfg.matrix_inst_k
    elif spec.swizzled_tdm:
        mi = cfg.matrix_inst_m if spec.subtc == "A" else cfg.matrix_inst_n
        assert spec.mt % mi == 0
        coal = mi * data_depth_u(spec, cfg)
        perp = spec.mt * M // mi
    else:
        du = data_depth_u(spec, cfg)
        coal, perp = (spec.mt * M, du) if spec.tlu else (du, spec.mt * M)

    coal_bytes = round(coal * spec.bpe)
    ncc = max(1, (coal_bytes + GLOBAL_PREFETCH_SIZE - 1) // GLOBAL_PREFETCH_SIZE)

    return coal, perp, ncc, perp * ncc


def tensor_gl2nl(spec, cfg):
    """Loads per thread (gl2nl), matching GL2Prefetch.init."""
    nc = tensor_dims(spec, cfg)[3]
    return max(1, ceil(nc / num_cooperative_threads(cfg, spec.subtc)))


def runtime_gl2nl(spec, cfg):
    """Loads per thread of a runtime ClusterDim kernel: the most any launchable shape needs."""
    from tensilelite.ExecutionPolicy import runtimeClusterShapes
    return max(tensor_gl2nl(spec, replace(cfg, cluster=cd)) for cd in runtimeClusterShapes(cfg.persistent))


def free_dim_size(cfg, subtc):
    """Programmed SizeI/SizeJ (the GEMM free-dim, used for the edge-limit clamp).
    Defaults to a clean tiling (cluster_extent * MacroTile); an explicit size_i/
    size_j makes the last macro-tile partial so the edge clamp fires."""
    mt = next((t.mt for t in cfg.tensors if t.subtc == subtc and not t.is_m), 1)
    if subtc == "A":
        return cfg.size_i if cfg.size_i is not None else cfg.cluster[0] * mt
    return cfg.size_j if cfg.size_j is not None else cfg.cluster[1] * mt


def gsu_start_iter(cfg, group):
    """Unroll iteration where `group`'s K chunk starts, matching
    GL2Prefetch.calculateGSUIterOffset.

    Interleaved chunks put group g at iteration g. Contiguous chunks put it
    after every lower group's run: with numIter = q*G + r, the first r groups
    get q+1 iterations and the rest get q."""
    if not cfg.gsu_on:
        return 0
    if not cfg.gsuc:
        return group
    q, r = divmod(cfg.k_iters, cfg.n_groups)
    return group * q + min(group, r)


def gsu_iter_stride(cfg):
    """Unroll iterations one prefetch increment covers, matching the increment
    scaling in GL2Prefetch.applyGSUChunk: a whole GSU round for interleaved
    chunks, a single iteration for contiguous ones (and with GSU off)."""
    return cfg.n_groups if (cfg.gsu_on and not cfg.gsuc) else 1


def mt_tiles(spec, cfg):
    """Number of distinct macro-tiles this tensor sweeps = the launch extent
    along its macro-tile-selector axis (WorkGroup{tIdx}). A-type tensors are
    MT-selected by WorkGroup0 (ClusterDim[0]); B-type by WorkGroup1
    (ClusterDim[1]). The other axis is the cooperative one."""
    return cfg.cluster[0] if spec.subtc == "A" else cfg.cluster[1]


def _A(tlu, mt, bpe=1, swizzled_tdm=False):
    return TensorSpec("A", tlu, mt, bpe, swizzled_tdm=swizzled_tdm)


def _B(tlu, mt, bpe=1, swizzled_tdm=False):
    return TensorSpec("B", tlu, mt, bpe, swizzled_tdm=swizzled_tdm)


def _MXSA(mt):            return TensorSpec("MXSA", True, mt, 1)
def _MXSB(mt):            return TensorSpec("MXSB", True, mt, 1)
def _M(side, tlu, mt):    return TensorSpec("Metadata", tlu, mt, 1, is_m=True, sparse_side=side)


# gl2-prefetch is emitted whenever PrefetchGL2 is set (KernelWriter guards
# gl2PrefetchCalcAddr on kernel["PrefetchGL2"] only, not ClusterDim). The
# cooperative fan-out only kicks in for a real cluster, so the layout/sparse/edge
# configs run ClusterDim != [1,1] to exercise it. The degenerate path has its own
# [1,1] case. The plain GSU block runs at [1,1] and GSU is paired with a cluster
# only for the GSUWGMRR=1 launch (see the mapping note in the GSU block).
# ClusterDim = [cx, cy]: A/MXSA cooperate along cy and span cx macro-tiles; B/MXSB are the mirror. Shapes
# include power-of-2 and non-POT MacroTile / cluster extents
# (scalarStaticRemainder, ceil(gl2nl), ncc divide).
CONFIGS = [
    # ---- ClusterDim [1,1]: gl2-prefetch is still emitted (guard is PrefetchGL2,
    # not ClusterDim), but there is no cooperative fan-out -- numTileWGs ==
    # numShareWGs == 1, so every scalarStaticRemainder divides by 1 and the whole
    # footprint is covered by this single WG's threads. Guards the degenerate
    # single-workgroup path. ----
    GL2Config("ab_fp8_tlu_nocluster", [_A(True, 256), _B(True, 256)], cluster=(1, 1)),
    # ---- gfx1250 global pre-swizzle through TDM. Exercise the per-tensor gate
    # independently first, then A+B together with whole-cluster cooperation. ----
    GL2Config("a_swizzled_tdm", [_A(True, 64, swizzled_tdm=True), _B(False, 64)],
              depth_u=128, cluster=(2, 1)),
    GL2Config("b_swizzled_tdm", [_A(True, 64), _B(False, 64, swizzled_tdm=True)],
              depth_u=128, cluster=(1, 2)),
    GL2Config("ab_swizzled_tdm", [_A(True, 64, swizzled_tdm=True),
                                   _B(False, 64, swizzled_tdm=True)],
              depth_u=256, cluster=(2, 2)),
    # Degenerate non-cooperative path: a single workgroup must cover the complete
    # swizzled A/B footprint without cluster-local tile/share indices.
    GL2Config("ab_swizzled_tdm_nocluster", [_A(True, 64, swizzled_tdm=True),
                                             _B(False, 64, swizzled_tdm=True)],
              depth_u=128, cluster=(1, 1)),
    # More cache-line addresses than cooperative threads forces two address VGPRs
    # per thread and exercises the swizzled per-instruction stride-add path.
    GL2Config("ab_swizzled_tdm_nl2", [_A(True, 64, swizzled_tdm=True),
                                       _B(False, 64, swizzled_tdm=True)],
              depth_u=256, num_threads=32, cluster=(1, 1)),
    # Runtime K is not padK-aligned. The physical row stride must use the
    # host-padded K extent (alignUp(2033, 64) == 2048), not raw SizeL.
    GL2Config("ab_swizzled_tdm_padded_k", [_A(True, 64, swizzled_tdm=True),
                                            _B(False, 64, swizzled_tdm=True)],
              depth_u=128, cluster=(2, 2), size_l=2033),
    # Last cluster is partial in both free dimensions. The host-padded final MI row
    # remains addressable; excess cooperative rows clamp to that row.
    GL2Config("ab_swizzled_tdm_edge", [_A(True, 64, swizzled_tdm=True),
                                        _B(False, 64, swizzled_tdm=True)],
              depth_u=128, cluster=(2, 2), size_i=91, size_j=77),
    # ---- 384-byte coalesced range with two 256-byte prefetch chunks. ----
    GL2Config("ab_fp8_ncc_partial",    [_A(True, 384), _B(True, 384)],
              depth_u=128, cluster=(1, 1)),
    # ---- A + B together, FP8 TLU; MT=384 (non-POT) folded over 2 tiles -> gl2ncc==3 ----
    GL2Config("ab_fp8_tlu",          [_A(True, 384),  _B(True, 384)],  cluster=(2, 2)),
    # ---- A + B non-TLU; MT=384 (non-POT) on perpendicular dim ----
    GL2Config("ab_fp8_ntlu",         [_A(False, 384), _B(False, 384)], cluster=(4, 4)),
    # batched=True also exercises the StridedBatched path (WorkGroup2 * Stride{tc}K
    # folded into the base addr): batch 0 reproduces the non-batched footprint, and
    # batch >0 verifies the per-batch shift. The grid gains a z extent (wg_z from
    # ttmp7[31:16]). FP8 (integer bpe) so the batch stride * bpe stays integral.
    GL2Config("ab_fp8_mixed_layout", [_A(True, 256),  _B(False, 256)], cluster=(2, 4),
              batched=True, num_batches=3),
    # coal*bpe == 2*GPS per tile, folded over the cluster -> gl2ncc == 8 (A) / 4 (B)
    GL2Config("ab_fp8_ncc2",         [_A(True, 512),  _B(True, 512)], depth_u=128, cluster=(4, 2)),
    # ---- A + B with mixed dtypes (F8 x F4) ----
    GL2Config("ab_f8f4_mixed", [_A(True, 256, bpe=1), _B(True, 512, bpe=0.5)],
              depth_u=512, cluster=(1, 2)),
    # ---- A + B + MXSA + MXSB together (full MX problem); MT=192 (non-POT) folded
    # over 2 tiles -> MX gl2ncc==6. batched=True here also covers the StridedBatched
    # path for MX scales (Stride{MXSx}K). ----
    GL2Config("abmx_fp8",      [_A(True, 192),  _B(True, 192),  _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(2, 2), batched=True, num_batches=2),
    # ---- full MX problem, non-TLU data; MT=384 (non-POT) ----
    GL2Config("abmx_fp8_ntlu", [_A(False, 384), _B(False, 384), _MXSA(384), _MXSB(384)],
              depth_u=256, mx_block=32, cluster=(2, 1)),
    # ---- FP4 (bpe=0.5) on A and B, TLU: ab_fp4_tlu has ncc==1 (A) / 4 (B),
    # ab_fp4_tlu_ncc2 has ncc==8 (A) / 2 (B) once folded over the cluster ----
    GL2Config("ab_fp4_tlu",      [_A(True, 512, bpe=0.5),  _B(True, 512, bpe=0.5)],
              depth_u=256, cluster=(1, 4)),
    GL2Config("ab_fp4_tlu_ncc2", [_A(True, 1024, bpe=0.5), _B(True, 1024, bpe=0.5)],
              depth_u=128, cluster=(4, 1)),
    # ---- non-TLU: FP4 tile-split on A + FP8 coalesced-split ncc2 on B (coal==DepthU) ----
    GL2Config("ab_ntlu_f4f8", [_A(False, 256, bpe=0.5), _B(False, 128, bpe=1)],
              depth_u=512, cluster=(2, 2)),
    # ---- MX scales together: non-POT MT 192 / 96, folded over 2 / 4 tiles -> ncc==6 for both ----
    GL2Config("mxab_ncc", [_MXSA(192), _MXSB(96)], depth_u=1024, num_threads=16,
              mx_block=32, cluster=(2, 4)),
    # ---- Edge clamp: SizeI/SizeJ is NOT a clean multiple of the tiling, so the
    # last macro-tile is partial and the edge-limit clamp min(idx, Size-1) fires.
    # non-TLU clamps the perpendicular index; TLU/MX clamp the coalesced index.
    GL2Config("ab_ntlu_edge", [_A(False, 256), _B(False, 256)],
              cluster=(2, 2), size_i=384, size_j=384),
    GL2Config("ab_tlu_edge",  [_A(True, 512), _B(True, 512)],
              depth_u=128, cluster=(2, 2), size_i=700, size_j=700),
    GL2Config("mx_edge", [_MXSA(128), _MXSB(64)], depth_u=1024, num_threads=16,
              mx_block=32, cluster=(2, 2), size_i=150, size_j=80),
    # ---- gl2nl >> 1 with an uneven nc/nl: exercises the per-inst index stride
    # ncPerInst = ceil(nc/nl). A floor(nc/nl) stride under-tiles the top of the
    # footprint here (nc=1536, T=144, nl=11 -> floor stride 139 leaves the last
    # two cache lines uncovered; ceil stride 140 covers them). Needs a small
    # thread pool so nc/T is large; DU stays MIK-aligned (512 % 128 == 0). ----
    GL2Config("ab_tlu_nl_ceil", [_A(True, 256), _B(True, 256)], depth_u=512,
              num_threads=16, cluster=(3, 3)),
    # ---- non-POT cooperative cluster extent (scalarStaticRemainder non-POT path) ----
    GL2Config("ab_cluster_cy3", [_A(True, 256), _B(True, 256)], cluster=(2, 3)),
    # ---- Sparse metadata (isM) coverage. Sparse=1 -> A is the 2:4-compressed
    # data tensor (_DepthUA halved) and Metadata mirrors A's tile axis (idx=0);
    # Sparse=2 is the mirror on B. MetadataLayout is independent of the data
    # tensor's TLU (real kernels support both), so both are exercised. ----
    # ---- Sparse=1, data TLU, metadata also TLU (MetadataLayout=1) ----
    GL2Config("a_sparse_tlu_mlayout1", [_A(True, 256), _B(True, 256), _M("A", True, 256)],
              cluster=(2, 2), sparse=1, depth_u_metadata=64),
    # ---- Sparse=2 (mirror on B), non-TLU data on a non-POT [3,3] cluster: every
    # scalarStaticRemainder (tile-selector and share) takes the non-POT path for
    # A, B and the metadata, with the MT offset/folded tile dim on the perp dim ----
    GL2Config("b_sparse_ntlu_nonpot", [_A(False, 384), _B(False, 384), _M("B", True, 384)],
              cluster=(3, 3), sparse=2, depth_u_metadata=96),
    # ---- Sparse=1, data TLU, metadata non-TLU (MetadataLayout=0), StridedBatched:
    # batch 0 is the plain layout-0 footprint, and later batches exercise the
    # WorkGroup2*Stride{tc}K offset for Metadata too (AddressMetadata/StrideMetadataK) ----
    GL2Config("a_sparse_batched", [_A(True, 256), _B(True, 256), _M("A", False, 256)],
              cluster=(2, 2), sparse=1, depth_u_metadata=64, batched=True, num_batches=2),
    # ---- Sparse=1 + gl2nl > 1 for the metadata tensor (small thread pool, larger
    # DepthUMetadata) -> exercises the per-inst stride-add path on isM ----
    GL2Config("a_sparse_nl2", [_A(True, 256), _B(True, 256), _M("A", True, 256)],
              cluster=(2, 2), num_threads=16, sparse=1, depth_u_metadata=256),
    # ---- GlobalSplitU. Each group prefetches its own K chunk, so the start
    # address gains startIter*inc and the per-iteration step widens to the chunk
    # stride. The group index is the grid z axis and every group is verified
    # against its own chunk (never aggregated), so a group landing on the wrong
    # slice of K fails. DepthU stays a power of 2 and the thread count a whole
    # number of waves (see the asserts in build_kernel).
    #
    # Whether a cluster may be paired with GSU depends on the workgroup mapping,
    # so both arrangements are covered. A cluster owns ClusterDim[1] *consecutive
    # raw* WorkGroup1 values (the WG-id decode sets WorkGroup1 = cluster_y*nwg_y +
    # wg_y) and GSUOn.graWorkGroup then splits that raw value. With
    # GlobalSplitUWorkGroupMappingRoundRobin off -- the default -- the split is
    # WorkGroup1 /= GSU, GSUSumIdx = wg1 % GSU, so GSU is the *fast* axis of raw
    # y: cluster peers land on different groups and their divided WorkGroup1
    # collapses onto one tile, which would make the cooperative slot
    # (WorkGroup{i} % ClusterDim in calculateStartAddr) repeat across peers. The
    # configs in this block therefore run ClusterDim [1,1]. GSUWGMRR=1 instead
    # splits GSUSumIdx = wg1 / NumWorkGroups1, making GSU the *slow* axis, so a
    # cluster shares one group and spans distinct tiles; that is the arrangement
    # the GSU x cluster block below covers. The prefetch itself only ever consumes
    # GSUSumIdx -- neither calculateGSUIterOffset nor calculateLoopNumIterOffsetGsu
    # looks at the mapping bit -- so what the mapping changes is which workgroups
    # cooperate, not the chunk arithmetic. ----
    # gsu=1: the identity case. The GSU paths are emitted but there is one group,
    # so startIter==0 and the stride is unscaled -- guards the GSU codegen against
    # perturbing a single-group launch.
    GL2Config("gsu1_tlu", [_A(True, 256), _B(True, 256)], cluster=(1, 1), gsu=1),
    # Interleaved chunks (GSUC=0): group g starts at iteration g and every
    # increment steps a whole GSU round. Mixed TLU/non-TLU so the chunk offset is
    # checked against both K-axis layouts (K perpendicular vs K coalesced).
    GL2Config("gsu4_interleaved", [_A(True, 256), _B(False, 256)], cluster=(1, 1),
              gsu=4, k_iters=10),
    # Contiguous chunks (GSUC=1) with an uneven split: 10 iterations over 4 groups
    # is q=2 r=2, so groups 0/1 own 3 iterations and start at 0/3 while groups 2/3
    # own 2 and start at 6/8. Exercises the (q+1)*g vs q*g+r select.
    GL2Config("gsu4_contiguous_rem", [_A(True, 256), _B(False, 256)], cluster=(1, 1),
              gsu=4, gsuc=True, k_iters=10),
    # Non-POT group count with remainder 1 (10 = 3*3 + 1): only group 0 gets the
    # extra iteration, so the select flips for exactly one group. MT 768 carries
    # the geometry the cluster used to supply: a non-POT ncc of 3 (the non-POT
    # vectorStaticDivideAndRemainder) and gl2nl 3, so the widened increment has to
    # reach every per-inst address register rather than only the first.
    GL2Config("gsu3_contiguous_rem", [_A(True, 768), _B(True, 768)], cluster=(1, 1),
              gsu=3, gsuc=True, k_iters=10),
    # Exact split (no remainder, 9 = 3*3) on a non-POT group count: every group
    # gets q iterations and the select must never take the (q+1) side.
    GL2Config("gsu3_contiguous_exact", [_A(False, 256), _B(False, 256)], cluster=(1, 1),
              gsu=3, gsuc=True, k_iters=9),
    # MX scales under GSU: the chunk offset is startIter * that tensor's own
    # increment, so MXSA/MXSB must shift by SizeFree*(DepthU/MXBlock) per iteration
    # while A/B shift by their (much larger) stride. A shared shift would fail here.
    GL2Config("gsu2_mx", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(1, 1), gsu=2, gsuc=True, k_iters=7),
    # Sparse metadata under GSU: _DepthUA is halved and _DepthUMetadata differs
    # from DepthU, so each of the three tensors needs its own chunk offset even
    # though they all share one start iteration.
    GL2Config("gsu2_sparse", [_A(True, 256), _B(True, 256), _M("A", False, 256)],
              cluster=(1, 1), sparse=1, depth_u_metadata=64, gsu=2, k_iters=6),
    # Edge clamp + GSU: the K-direction chunk shift must stay orthogonal to the
    # free-dim clamp (it translates the clamped footprint, it does not re-clamp).
    GL2Config("gsu2_ntlu_edge", [_A(False, 256), _B(False, 256)], cluster=(1, 1),
              size_i=384, size_j=384, gsu=2, gsuc=True, k_iters=5),

    # ---- GSU x workgroup cluster, i.e. the GSUWGMRR=1 launch where a cluster's
    # workgroups share one group and span distinct tiles (see the mapping note
    # above). Holding the group constant across the cluster is what this harness
    # already does by driving it from grid z, so these configs model that launch
    # directly. They are not a second copy of the chunk math: the per-iteration
    # increment is built from the *cluster-folded* leading extent (mt *
    # ClusterDim, via _data_coal/free_dim_size), so the chunk offset startIter*inc
    # is scaled by the cluster, and the folded mt_tiles block has to translate as
    # one piece while the cooperative threads still tile it exactly once. ----
    # Interleaved chunks on a plain [2,2]: mixed layouts so the cluster-scaled
    # increment is checked on both K axes (A's stride grows with the cluster, B's
    # non-TLU K increment stays DepthU*bpe).
    GL2Config("gsu4_interleaved_cluster", [_A(True, 256), _B(False, 256)],
              cluster=(2, 2), gsu=4, k_iters=10),
    # Widest fan-out [4,4] with contiguous chunks and an uneven split: 10
    # iterations over 3 groups is q=3 r=1, so group 0 owns 4 and starts at 0 while
    # groups 1/2 own 3 and start at 4/7. 4096 cooperative threads share one group
    # here, and A's increment is folded over 4 macro-tiles.
    GL2Config("gsu3_contiguous_cluster44", [_A(True, 256), _B(False, 256)],
              cluster=(4, 4), gsu=3, gsuc=True, k_iters=10),
    # Non-POT cluster extents on both axes with the chunk offset live: every
    # scalarStaticRemainder in the fan-out takes the non-POT path while the
    # footprint is translated onto group 1's chunk (7 = 2*3 + 1, so starts 0/4).
    GL2Config("gsu2_cluster_nonpot", [_A(False, 384), _B(False, 384)],
              cluster=(3, 3), gsu=2, gsuc=True, k_iters=7),
    # MX scales under GSU x cluster: MXSA/MXSB derive their increment from the
    # cluster-folded free dim (SizeFree*(DepthU/MXBlock)) while A/B use their own
    # folded stride, so one shared chunk shift across tensors fails here.
    GL2Config("gsu2_mx_cluster", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(2, 2), gsu=2, gsuc=True, k_iters=7),

    # ---- PGR skip. Every config above runs PGR=2 with LoopCounterL = PGR+1 (the
    # tightest count that still skips), which also checks the skip against the
    # GSU-widened stride in the GSU blocks. These cover the other PGR codegen
    # paths and the loop-counter guard. ----
    # PGR=1: the 32-bit carry add path, with gl2nl 2 (and gl2nl > 1 on a
    # plain-DepthU TLU layout) so every per-inst register pair is advanced.
    GL2Config("pgr1_nl2", [_A(True, 256), _B(True, 256)], depth_u=640, cluster=(2, 2), pgr=1),
    # PGR=3: a multiplier that is not a power of 2 in the 64-bit multiply path.
    GL2Config("pgr3_ntlu", [_A(False, 384), _B(True, 384)], cluster=(2, 2), pgr=3),
    # PGR=0: skipPGR emits nothing, so the start address is used as is.
    GL2Config("pgr0", [_A(True, 256), _B(False, 256)], cluster=(2, 2), pgr=0),
    # Guard taken (LoopCounterL == PGR): the regular loads cover every iteration,
    # so the skip must not run and stage 0 is the raw start address.
    GL2Config("pgr2_guard_taken", [_A(True, 256), _B(False, 256)], cluster=(2, 2),
              loop_counter=2),

    # ---- StreamK. A work item starts StreamKLocalStart unroll iterations into its
    # tile, so the start address gains kStart*inc before skipPGR, the same shift
    # its TDM loads take. Mixed layouts so the shift is checked on both K axes,
    # and MX scales so each tensor scales kStart by its own increment. ----
    GL2Config("streamk_kstart", [_A(True, 256), _B(False, 256)], cluster=(2, 2), k_start=3),
    GL2Config("streamk_kstart_mx", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(2, 2), k_start=5),

    # ---- SupportUserArgs (see the coverage note at the top). ----
    # Strided launch of a UserArgs kernel (ArgType 0 + TDM wave id in bits 8+):
    # the batch stride still applies.
    GL2Config("userargs_strided", [_A(True, 256), _B(False, 256)], cluster=(2, 2),
              batched=True, num_batches=3, user_args=True, arg_type=0x300),
    # ArgType == 3 with a TDM wave id in bits 8+: A/B bases come from the pointer
    # arrays. Mixed layouts so both the TLU and non-TLU MT offsets sit on top.
    GL2Config("userargs_ptr_array", [_A(True, 256), _B(False, 256)], cluster=(2, 2),
              batched=True, num_batches=3, user_args=True, arg_type=0x303),
    # MX scales next to pointer-array A/B: the scales stay strided.
    GL2Config("userargs_ptr_array_mx", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(2, 2), batched=True, num_batches=2,
              user_args=True, arg_type=3),
    # K == 0: the dereference is skipped. Production arrays may then be null; the
    # zeroed base buffer stands in for them, so a missed skip mismatches instead of faulting.
    GL2Config("userargs_ptr_k0", [_A(False, 256), _B(True, 256)], cluster=(2, 2),
              batched=True, num_batches=2, user_args=True, arg_type=3, sizes_sum_zero=True),
    # UserArgs + GSU, on a cluster like the GSU x cluster block (the GSUWGMRR=1
    # launch). A strided launch must take the chunk offset too, not only the
    # pointer-array path:
    GL2Config("userargs_strided_gsu4", [_A(True, 256), _B(False, 256)],
              cluster=(2, 2), batched=True, num_batches=3, user_args=True, arg_type=0x300,
              gsu=4, k_iters=10),
    # Pointer array + GSU: the resolve overwrites the base, so the GSU chunk offset
    # has to be added after it. Group 0 starts at iteration 0, so only the other
    # groups catch a chunk offset applied before the resolve. Interleaved chunks
    # with three batches over four groups:
    GL2Config("userargs_ptr_array_gsu4_interleaved", [_A(True, 256), _B(False, 256)],
              cluster=(2, 2), batched=True, num_batches=3, user_args=True, arg_type=0x303,
              gsu=4, k_iters=10),
    # Contiguous chunks with an uneven split (7 = 2*3 + 1), next to MX scales,
    # which keep the strided base and take the chunk offset on top of it.
    GL2Config("userargs_ptr_array_gsu2_mx", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, cluster=(2, 2), batched=True, num_batches=2,
              user_args=True, arg_type=3, gsu=2, gsuc=True, k_iters=7),
    # MX1x128 with GSU and a [4,4] cooperative cluster.
    GL2Config("gsu2_mx1x128_cluster", [_A(True, 128), _B(True, 64), _MXSA(128), _MXSB(64)],
              depth_u=512, mx_block=128, mx_block_free=1, cluster=(4, 4),
              gsu=2, gsuc=True, k_iters=14),
    # MX128x128 with free sizes that are not a multiple of MXBlockFree: the scale
    # tensor has ceil(Size/128) rows, so the K step must use that pitch, not a floor.
    GL2Config("mx128x128_unaligned_free", [_A(True, 128), _B(True, 128), _MXSA(128), _MXSB(128)],
              depth_u=256, mx_block=128, mx_block_free=128, cluster=(2, 2),
              size_i=264, size_j=200, k_iters=6),
    # MX128x128 with asymmetric MT and cluster shapes for MXSA and MXSB.
    GL2Config("gsu2_mx128x128_cluster", [_A(True, 64), _B(True, 192), _MXSA(64), _MXSB(192)],
              depth_u=512, mx_block=128, mx_block_free=128, cluster=(4, 2),
              gsu=2, gsuc=True, k_iters=14),
]

# ---- PrefetchGL2Inc64Bit: the same footprints with a 64-bit increment, covering
# every consumer of it -- setIncrement on each layout (TLU, non-TLU, MX, sparse
# metadata), the GSU chunk offset and stride widening (both chunk layouts),
# skipPGR on PGR 1 / >1 and the guard, and incrementAddr. ----
_INC64_CONFIGS = {
    "ab_fp8_mixed_layout", "abmx_fp8", "a_sparse_tlu_mlayout1",
    "gsu4_interleaved", "gsu4_contiguous_rem", "gsu2_mx_cluster",
    "pgr1_nl2", "pgr3_ntlu", "pgr2_guard_taken", "streamk_kstart", "streamk_kstart_mx",
    "ab_swizzled_tdm",  # the swizzled-TDM increment is MI*DepthU*bpe, widened to a pair
}
CONFIGS += [replace(c, name=f"{c.name}_inc64", inc64=True)
            for c in CONFIGS if c.name in _INC64_CONFIGS]

# ---- PrefetchGL2SAddr: the scalar-base + 32-bit offset address form, covering
# the 32-bit per-lane offset on each layout (TLU, non-TLU, MX, FP4 bpe, sparse
# metadata, gl2nl > 1), the base folding the batch and GSU chunk offsets, and
# skipPGR / incrementAddr on the sgpr base with both increment widths. ----
_SADDR_CONFIGS = {
    "ab_fp8_mixed_layout", "abmx_fp8", "ab_fp4_tlu", "ab_ntlu_edge",
    "a_sparse_nl2", "ab_tlu_nl_ceil", "gsu4_interleaved", "gsu3_contiguous_rem",
    "pgr1_nl2", "pgr3_ntlu", "pgr2_guard_taken",
    "abmx_fp8_inc64", "gsu4_contiguous_rem_inc64", "pgr1_nl2_inc64", "pgr3_ntlu_inc64",
    "userargs_strided", "userargs_ptr_array", "userargs_ptr_k0",
    "userargs_ptr_array_gsu4_interleaved", "userargs_ptr_array_gsu2_mx",
    "streamk_kstart", "streamk_kstart_inc64",
}
CONFIGS += [replace(c, name=f"{c.name}_saddr", saddr=True)
            for c in CONFIGS if c.name in _SADDR_CONFIGS]


def batch_stride_elems(spec, cfg):
    """Per-tensor batch stride in *elements* (the programmed Stride{tc}K). Arbitrary
    but fixed and distinct per tensor so the verifier can reproduce the
    WorkGroup2 * Stride{tc}K * bpe shift and so a cross-tensor stride mixup fails.
    Chosen even so that stride * bpe is integral for fractional bpe (FP4)."""
    return {"A": 1_000_002, "B": 2_000_006, "MXSA": 3_000_010, "MXSB": 4_000_014,
            "Metadata": 5_000_018}[spec.tc]


def derefs_ptr_array(spec, cfg):
    """True when spec's base is read from a pointer array: A/B under ArgType == 3 with K > 0."""
    return (cfg.user_args and (cfg.arg_type & 0xFF) == 3 and not cfg.sizes_sum_zero
            and spec.tc in ("A", "B"))


def ptr_array_tcs(cfg):
    """Tensors with a pointer-array kernarg, in kernarg order after the base buffer."""
    return [t.tc for t in cfg.tensors if derefs_ptr_array(t, cfg)]


def ptr_array_entry(tc, batch):
    """Address{tc}[batch]: only used in address arithmetic, never dereferenced. Just
    below a 4 GiB boundary so adding batchOffset{tc} carries into the high word."""
    lo = {"A": 0xFF00_0000, "B": 0xFE80_0000}[tc] + batch * 0x0010_0000
    return (0x7F12 << 32) | lo


def batch_offset_bytes(tc):
    """batchOffset{tc} kernarg (bytes), with a non-zero high word."""
    return {"A": 0x1_0123_4440, "B": 0x1_0189_AB80}[tc]


def ptr_array_base(tc, batch):
    """Batch base the prefetch must use: Address{tc}[batch] + batchOffset{tc}. The
    entries make the add carry, and every batch shares the resulting high word."""
    return ptr_array_entry(tc, batch) + batch_offset_bytes(tc)

# ---------------------------------------------------------------------------
# Kernel + writer construction
# ---------------------------------------------------------------------------

def _subtc_attr(cfg, sub, attr, default):
    for t in cfg.tensors:
        if t.subtc == sub and not t.is_m:
            return getattr(t, attr)
    return default


def _make_kernel(cfg):
    has_mxa = any(t.tc == "MXSA" for t in cfg.tensors)
    has_mxb = any(t.tc == "MXSB" for t in cfg.tensors)
    m_spec = next((t for t in cfg.tensors if t.is_m), None)
    kernel = {
        "ProblemType": {
            "UseScaleAlphaVec": 0,
            "FusedA2A": "Disabled",
            "Batched": cfg.batched,
            "StridedBatched": cfg.batched,
            "IndicesBatch": [2] if cfg.batched else [],
            "IndicesFree": [0, 1],
            "IndicesSummation": [3],
            "IndexAssignmentsA": [0, 3, 2] if cfg.batched else [0, 3],
            "IndexAssignmentsB": [1, 3, 2] if cfg.batched else [1, 3],
            "UseInitialStridesAB": True,
            "MXBlockA": cfg.mx_block if has_mxa else 0,
            "MXBlockB": cfg.mx_block if has_mxb else 0,
            "MXBlockFreeA": cfg.mx_block_free if has_mxa else 1,
            "MXBlockFreeB": cfg.mx_block_free if has_mxb else 1,
            "TLUA": _subtc_attr(cfg, "A", "tlu", True),
            "TLUB": _subtc_attr(cfg, "B", "tlu", True),
            "Sparse": cfg.sparse,
            "SupportUserArgs": cfg.user_args,
            "GroupedGemm": False,
        },
        "MacroTileA": _subtc_attr(cfg, "A", "mt", 256),
        "MacroTileB": _subtc_attr(cfg, "B", "mt", 256),
        # _DepthU{A,B}: per-tensor unroll extent (== DepthU for dense; GL2Prefetch
        # reads these instead of the plain DepthU so it matches the sparse-halved
        # layout when a data tensor is the compressed (2:4) sparse operand).
        "_DepthUA": depth_u_side("A", cfg),
        "_DepthUB": depth_u_side("B", cfg),
        "MatrixInstK": cfg.matrix_inst_k,
        "MatrixInstM": cfg.matrix_inst_m,
        "MatrixInstN": cfg.matrix_inst_n,
        "ClusterDim": list(cfg.cluster),
        "NumThreads": cfg.num_threads,
        "DepthU": cfg.depth_u,
        "PrefetchGlobalRead": cfg.pgr,
        "WavefrontSize": WAVESIZE,
        "PrefetchGL2": cfg.pgl,
        "PrefetchGL2Inc64Bit": cfg.inc64,
        "PrefetchGL2SAddr": cfg.saddr,
        "PrefetchGL2PadGuard": cfg.pad_guard,
        "GlobalSplitU": cfg.gsu,
    }
    if cfg.runtime_cd:
        kernel["ClusterDim"] = [-1, -1]
    if cfg.persistent:
        kernel["TileProcessingStrategy"] = "DataParallel" if cfg.k_start is None else "StreamK"
    if cfg.tail_fold:
        kernel["_TailFolding"] = True
        kernel["ReuseAcrossPersistent"] = 0
    if m_spec is not None:
        kernel["MacroTileMetadata"] = m_spec.mt
        kernel["_DepthUMetadata"] = cfg.depth_u_metadata
    return kernel


def _make_writer(kernel):
    """Mock writer that binds the real KernelWriterAssembly methods GL2Prefetch needs."""
    from tensilelite.Common import INDEX_CHARS
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly as KWA
    from rocisa.label import LabelManager
    from rocisa.register import RegisterPool
    from rocisa.enum import RegisterType

    w = SimpleNamespace()
    w.vgprPool = RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False)
    w.sgprPool = RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False)
    w.sgprs = {}
    w.labels = LabelManager()
    w.db = {"AssertOnSgprOverflow": False}
    w.states = SimpleNamespace(
        kernel=kernel,
        indexChars=INDEX_CHARS,
        regCaps={"MaxSgpr": 106, "MaxVgpr": 1024, "PhysicalMaxVgpr": 1024,
                 "GlobalPrefetchSize": GLOBAL_PREFETCH_SIZE},
        asmCaps={"HasSMulHi": True, "HasGlobalPrefetch": True},
        unrollIdx=0,
        overflowedResources=0,
        numSgprSizesSum=1,
        a=SimpleNamespace(), b=SimpleNamespace(),
    )
    # gsuMaskHex/calculateLoopNumIterOffsetGsu back the contiguous-chunk branch of
    # calculateGSUIterOffset; both come from the real writer so the test cannot
    # drift from production's chunk arithmetic.
    for m in ["strideRef", "allocTmpSgpr", "s_mul_u64_u32",
              "gsuMaskHex", "calculateLoopNumIterOffsetGsu", "cmpNamedArgTypeEq"]:
        setattr(w, m, types.MethodType(getattr(KWA, m), w))
    w.sgprPool.checkOut(6)  # reserve hardware sgprs (s0:1 kernarg ptr, etc.)
    return w


# ---------------------------------------------------------------------------
# Kernel assembly generation
# ---------------------------------------------------------------------------

def build_kernel(cfg, with_prefetch=False):
    """Build a kernel computing GL2 addresses for all of cfg.tensors at once.

    with_prefetch also emits each stage's issueLoad and a final clearIncrement,
    for assembling only: the dummy base buffer does not back the whole footprint.

    The kernel emits cfg.n_inc+1 "stages": stage 0 is the start address after
    the loop-counter-guarded skipPGR, and each later stage calls incrementAddr
    once more, so stage s is shifted by (cfg.skip_iters + s) * inc from the base
    footprint. This exercises both addr-increment paths (skipPGR and the
    per-iteration incrementAddr).

    Returns (asm, layout, n_out) where layout is a list of
    (TensorSpec, num_loads, stage, region_start) describing the output partition.
    """
    from rocisa.code import Module, TextBlock, Label
    from rocisa.container import sgpr, ContinuousRegister
    from rocisa.instruction import SMovB32, SCmpLeU32, SCBranchSCC1
    from tensilelite.KernelWriterAssembly import GL2PrefetchLoad

    init_rocisa(target=TARGET, wavesize=WAVESIZE)
    kernel = _make_kernel(cfg)
    w = _make_writer(kernel)
    comp = GL2PrefetchLoad()

    if cfg.gsu_on:
        # The GSU group index rides the grid z axis, which the batch index also
        # uses, so a batched config packs z as batch * n_groups + group and the
        # prologue splits it with a mask and a shift.
        assert not cfg.batched or cfg.n_groups & (cfg.n_groups - 1) == 0, \
            f"{cfg.name}: a batched GSU config needs a power-of-2 group count, got {cfg.n_groups}"
        # calculateLoopNumIterOffsetGsu's divide resets exec to all lanes, which is
        # only correct when every wave is full -- as it always is in production.
        assert cfg.num_threads % WAVESIZE == 0, \
            f"{cfg.name}: GSU needs full waves (num_threads % {WAVESIZE} == 0)"
        # the contiguous branch derives numIter with a shift, like computeLoadSrd
        assert cfg.depth_u & (cfg.depth_u - 1) == 0, \
            f"{cfg.name}: GSU needs a power-of-2 DepthU, got {cfg.depth_u}"

    subtcs = {t.subtc for t in cfg.tensors}

    # ---- named sgprs (resolved via .set; values assigned in the prologue) ----
    w.sgprs["OutPtr"] = w.sgprPool.checkOutAligned(2, 2, "OutPtr", preventOverflow=False)
    shared = ["WorkGroup0", "WorkGroup1", "WorkGroup2", "LoopCounterL"]
    if cfg.n_regions > 1:
        shared += ["WGOUT"]   # per-region output shift = linear_wg_id * n_out
    if cfg.saddr:
        shared += ["BaseDelta"]   # GL2PrefetchBase{tc} - Address{tc} (low 32 bits)
    if cfg.runtime_cd:
        shared += ["Ttmp6"]
    if "A" in subtcs:
        shared += ["StrideAI", "StrideAL", "SizeI"]
    if "B" in subtcs:
        shared += ["StrideBJ", "StrideBL", "SizeJ"]
    if any(t.swizzled_tdm for t in cfg.tensors):
        shared += ["SizeL"]
    for t in cfg.tensors:
        if t.is_m:                        # StrideMetadata{I,J} + StrideMetadataL
            idxChar = "I" if t.idx == 0 else "J"
            shared += [f"StrideMetadata{idxChar}", "StrideMetadataL"]
    if cfg.gsu_on:
        # GSU packs the group count and the GSUC bit; SizesSum feeds numIter in the
        # contiguous branch.
        shared += ["GSU", "SizesSum"]
    assert not (cfg.persistent and cfg.gsu_on), f"{cfg.name}: persistent kernels have GlobalSplitU=0"
    if cfg.tail_fold:
        assert not cfg.gsu_on and not cfg.user_args, f"{cfg.name}: tail_fold programs SizesSum itself"
        shared += ["SizesSum"]
        w.states.unrollIdx = 0
        w.tailFoldGsu = lambda kernel: False
    if cfg.k_start is not None:
        assert not cfg.gsu_on, f"{cfg.name}: StreamK forces GlobalSplitU=0"
        shared += ["StreamKLocalStart"]
    if cfg.user_args:
        assert cfg.batched, f"{cfg.name}: SupportUserArgs needs a batched config"
        assert not (cfg.gsu_on and cfg.sizes_sum_zero), \
            f"{cfg.name}: GSU programs SizesSum from k_iters, so it cannot also be zeroed"
        # ArgType selects the general batch, SizesSum gates it on K, and
        # batchOffset{tc} is read through KernArgAddress (s[0:1])
        shared += ["ArgType"] + ([] if cfg.gsu_on else ["SizesSum"])
        w.sgprs["KernArgAddress"] = 0
    for n in shared:
        w.sgprs[n] = w.sgprPool.checkOut(1, n, preventOverflow=False)
    if cfg.gsu_on:
        # 2 registers: calculateLoopNumIterOffsetGsu uses GSUSumIdx+1 as the
        # divide's remainder scratch. Allocated before the Address{tc} pairs so the
        # .set-based sgpr count (which only sees the base index) still covers +1.
        w.sgprs["GSUSumIdx"] = w.sgprPool.checkOut(2, "GSUSumIdx", preventOverflow=False)
    for t in cfg.tensors:
        w.sgprs[f"Address{t.tc}"] = w.sgprPool.checkOutAligned(2, 2, f"Address{t.tc}", preventOverflow=False)
        n_inc = 2 if cfg.inc64 else 1
        w.sgprs[f"GL2PrefetchInc{t.tc}"] = w.sgprPool.checkOutAligned(
            n_inc, n_inc, f"GL2PrefetchInc{t.tc}", preventOverflow=False)
        if cfg.saddr:
            w.sgprs[f"GL2PrefetchBase{t.tc}"] = w.sgprPool.checkOutAligned(
                2, 2, f"GL2PrefetchBase{t.tc}", preventOverflow=False)
        if cfg.batched:    # batch stride Stride{tc}K (index 2 -> 'K')
            w.sgprs[f"Stride{t.tc}K"] = w.sgprPool.checkOut(1, f"Stride{t.tc}K", preventOverflow=False)

    w.vgprPool.checkOut(1)  # v0 = Serial (workitem id)

    # kernarg layout matches run_config: [base, ptr arrays..., out] u64 pointers,
    # then batchOffsetA and batchOffsetB as u64 (two u32 scalars each)
    ptr_tcs = ptr_array_tcs(cfg)
    out_kernarg = 8 * (1 + len(ptr_tcs))
    kernarg_size = out_kernarg + 8
    if cfg.user_args:
        w.states.batchOffsetAKernArgOffset = out_kernarg + 8
        w.states.batchOffsetBKernArgOffset = out_kernarg + 16
        kernarg_size += 16

    # ---- init each tp, allocate its per-load address vgprs ----
    tps = []
    vgpr_sets = {}
    for t in cfg.tensors:
        ia = t.ia + [2] if cfg.batched else t.ia   # batch index 2 must be in ia
        tp = {"tensorChar": t.tc, "idx": t.idx, "tlu": t.tlu, "bpeGR": t.bpe,
              "ia": ia, "isM": t.is_m, "isSwizzledTDM": t.swizzled_tdm}
        if t.swizzled_tdm:
            mi = cfg.matrix_inst_m if t.subtc == "A" else cfg.matrix_inst_n
            inner_k = round(16 / t.bpe)
            tp["swizzleK"] = inner_k * (WAVESIZE // mi)
            tp["swizzlePadK"] = round(HOST_PAD_K_BYTES / t.bpe)
        comp.init(w, kernel, tp)
        if cfg.runtime_cd:
            assert tp["gl2Shapes"][cfg.cluster]["nc"] == tensor_dims(t, cfg)[3], \
                f"{t.tc}: gl2nc {tp['gl2Shapes'][cfg.cluster]['nc']} != expected {tensor_dims(t, cfg)[3]}"
            assert tp["gl2nl"] == runtime_gl2nl(t, cfg), \
                f"{t.tc}: gl2nl {tp['gl2nl']} != expected {runtime_gl2nl(t, cfg)}"
        else:
            assert tp["gl2nc"] == tensor_dims(t, cfg)[3], \
                f"{t.tc}: gl2nc {tp['gl2nc']} != expected {tensor_dims(t, cfg)[3]}"
            assert tp["gl2nl"] == tensor_gl2nl(t, cfg), \
                f"{t.tc}: gl2nl {tp['gl2nl']} != expected {tensor_gl2nl(t, cfg)}"
        n_addr = comp.numAddrVgpr(kernel)
        for i in range(tp["gl2nl"]):
            name = f"GL2PrefetchAddr{t.tc}_{i}"
            vgpr_sets[name] = w.vgprPool.checkOutAligned(n_addr, n_addr, name, preventOverflow=False)
        if GL2PrefetchLoad.runtimeSlotGuard(kernel, tp):
            w.sgprs[f"GL2PrefetchSlots{t.tc}"] = w.sgprPool.checkOut(
                1, f"GL2PrefetchSlots{t.tc}", preventOverflow=False)
        tps.append((t, tp))
    guarded = [(t, tp) for t, tp in tps if f"GL2PrefetchSlots{t.tc}" in w.sgprs]

    # output elements written by one workgroup (used to shift per-wg regions);
    # each of the n_stages re-exports every tensor's loads.
    n_stages = cfg.n_inc + 1
    n_out_per_wg = n_stages * sum(cfg.num_threads * tp["gl2nl"] for _, tp in tps)
    n_out_per_wg += len(guarded)   # one GL2PrefetchSlots{tc} word per guarded tensor

    # ---- body: setIncrement (all), then calculateStartAddr (each), then the
    # guarded skipPGR. calculateStartAddr folds in the base Address{tc} and the
    # GSU chunk offset, so there is no separate gsuOffset step. Under GSU this
    # mirrors production gl2PrefetchCalcAddr: the chunk start iteration is tensor
    # independent, so it is derived once and each tensor scales it by its own
    # per-iteration increment. ----
    body = Module("body")
    if cfg.gsu_on:
        with w.allocTmpSgpr(3, tag="gl2_gsu") as tmpSgprRes:
            gsu_iter_sgpr = tmpSgprRes.idx
            body.add(comp.calculateGSUIterOffset(
                w, kernel, gsu_iter_sgpr,
                ContinuousRegister(idx=tmpSgprRes.idx + 1, size=2)))
            for t, tp in tps:
                body.add(comp.setIncrement(w, kernel, tp))
                body.add(comp.calculateStartAddr(w, kernel, tp, gsu_iter_sgpr))
    else:
        k_start_sgpr = None if cfg.k_start is None else "StreamKLocalStart"
        for t, tp in tps:
            body.add(comp.setIncrement(w, kernel, tp))
            body.add(comp.calculateStartAddr(w, kernel, tp, kStartSgprName=k_start_sgpr))

    # Same guard as the pre-loop GL2 issue in KernelWriter: with LoopCounterL <=
    # PGR there is nothing left to prefetch, so the skip is branched over. It runs
    # after calculateStartAddr so it sees the GSU-widened increment.
    skip_label = Label("GL2SkipPGR", "")
    body.add(SCmpLeU32(src0=sgpr("LoopCounterL"), src1=hex(cfg.pgr), comment="counterL<=PGR"))
    body.add(SCBranchSCC1(labelName=skip_label.getLabelName(), comment=""))
    for t, tp in tps:
        body.add(comp.skipPGR(w, kernel, tp))
    body.add(skip_label)

    # ---- prologue ----
    prologue = Module("prologue")
    for t in cfg.tensors:   # its pointer array, or the dummy base buffer every other tensor shares
        ab = w.sgprs[f"Address{t.tc}"]
        arg_off = 8 * (1 + ptr_tcs.index(t.tc)) if t.tc in ptr_tcs else 0
        prologue.add(TextBlock("  s_load_b64 s[%d:%d], s[0:1], 0x%x\n" % (ab, ab + 1, arg_off)))
    prologue.add(TextBlock("  s_load_b64 s[%d:%d], s[0:1], 0x%x\n"
                           % (w.sgprs["OutPtr"], w.sgprs["OutPtr"] + 1, out_kernarg)))
    prologue.add(TextBlock("  s_wait_kmcnt 0x0\n"))

    consts = []
    if "A" in subtcs:
        coal_a = _data_coal(cfg, "A")
        # free-dim size spans all MT-selector tiles (clean tiling), unless an
        # explicit size_i makes the last tile partial to exercise the edge clamp.
        consts += [("StrideAI", coal_a), ("StrideAL", coal_a),
                   ("SizeI", free_dim_size(cfg, "A"))]
    if "B" in subtcs:
        coal_b = _data_coal(cfg, "B")
        consts += [("StrideBJ", coal_b), ("StrideBL", coal_b),
                   ("SizeJ", free_dim_size(cfg, "B"))]
    if any(t.swizzled_tdm for t in cfg.tensors):
        consts += [("SizeL", cfg.size_l)]
    for t in cfg.tensors:
        if t.is_m:
            # StrideMetadata{I,J}/StrideMetadataL are both programmed to the
            # metadata's own (folded) coalesced extent, mirroring how StrideAI==
            # StrideAL / StrideBJ==StrideBL are set for a plain data tensor.
            coal_m = tensor_dims(t, cfg)[0]
            idxChar = "I" if t.idx == 0 else "J"
            consts += [(f"StrideMetadata{idxChar}", coal_m), ("StrideMetadataL", coal_m)]
    consts += [("WorkGroup0", 0), ("WorkGroup1", 0), ("WorkGroup2", 0), ("LoopCounterL", cfg.lc)]
    if cfg.k_start is not None:
        consts += [("StreamKLocalStart", cfg.k_start)]
    if cfg.batched:                              # programmed batch stride Stride{tc}K
        consts += [(f"Stride{t.tc}K", batch_stride_elems(t, cfg)) for t in cfg.tensors]
    if cfg.gsu_on:
        # packed GSU kernel argument: group count in the low bits, GSUC in bit 15
        consts += [("GSU", cfg.n_groups | (0x8000 if cfg.gsuc else 0)),
                   ("SizesSum", cfg.k_iters * cfg.depth_u)]
    if cfg.tail_fold:
        consts += [("SizesSum", cfg.k_iters * cfg.depth_u)]
    if cfg.user_args:
        consts += [("ArgType", cfg.arg_type)]
        if not cfg.gsu_on:
            consts += [("SizesSum", 0 if cfg.sizes_sum_zero else cfg.k_iters * cfg.depth_u)]
    for n, v in consts:
        prologue.add(SMovB32(dst=sgpr(n), src=v))

    # gfx1250 carries the workgroup id in ttmp (not s2): wg_x in ttmp9, wg_y in
    # ttmp7[15:0], wg_z in ttmp7[31:16] (matching the production non-cluster
    # decode). The cooperative cluster drives WorkGroup0/1; the z axis drives
    # WorkGroup2. Each region's linear id is wg_z*(cx*cy) + wg_y*cx + wg_x.
    cx, cy = cfg.cluster
    if cfg.n_wg > 1:
        prologue.add(TextBlock("  s_mov_b32 s%d, ttmp9\n" % w.sgprs["WorkGroup0"]))
        prologue.add(TextBlock("  s_and_b32 s%d, 0xFFFF, ttmp7\n" % w.sgprs["WorkGroup1"]))
    if cfg.grid_z > 1:
        prologue.add(TextBlock("  s_lshr_b32 s%d, ttmp7, 16\n" % w.sgprs["WorkGroup2"]))
    if cfg.runtime_cd:
        # TTMP6 of a [cx, cy] cluster launch: wg_x | wg_y << 4 | (cx - 1) << 12 | (cy - 1) << 16
        t6 = w.sgprs["Ttmp6"]
        prologue.add(TextBlock("  s_lshl_b32 s%d, s%d, 4\n" % (t6, w.sgprs["WorkGroup1"])))
        prologue.add(TextBlock("  s_or_b32 s%d, s%d, s%d\n" % (t6, t6, w.sgprs["WorkGroup0"])))
        prologue.add(TextBlock("  s_or_b32 s%d, s%d, 0x%x\n" % (t6, t6, ((cx - 1) << 12) | ((cy - 1) << 16))))
    if cfg.gsu_on:
        # NB: production does not get the group index from z. GSUOn.graWorkGroup
        # launches cy*GSU workgroups along *y* and splits them, WorkGroup1 = wg_y /
        # GSU and GSUSumIdx = wg_y % GSU (or the GSUWGMRR round-robin variant). That
        # split happens before gl2PrefetchCalcAddr, so by the time the prefetch code
        # runs, GSUSumIdx and the already-divided WorkGroup1 are simply inputs to it
        # -- the prefetch never participates in the derivation.
        # Driving the group index off z instead enumerates exactly the same
        # (WorkGroup0, WorkGroup1, GSUSumIdx) tuples, without reimplementing the
        # divide in the harness and without tying the group index to the tile index.
        # WorkGroup2 holds the raw wg_z here; a batched config splits it into the
        # batch and the group after WGOUT has consumed it below.
        prologue.add(SMovB32(dst=sgpr("GSUSumIdx"), src=sgpr("WorkGroup2")))
    if cfg.n_regions > 1:
        # WGOUT = (wg_z*cy + wg_y)*cx + wg_x, then * n_out_per_wg. WorkGroup2 still
        # holds the raw wg_z (0 for a single-z launch) and WorkGroup0/1 are 0
        # without a cluster, so this one chain covers every launch shape.
        wgout = w.sgprs["WGOUT"]
        prologue.add(TextBlock("  s_mul_i32 s%d, s%d, %d\n" % (wgout, w.sgprs["WorkGroup2"], cy)))
        prologue.add(TextBlock("  s_add_u32 s%d, s%d, s%d\n" % (wgout, wgout, w.sgprs["WorkGroup1"])))
        prologue.add(TextBlock("  s_mul_i32 s%d, s%d, %d\n" % (wgout, wgout, cx)))
        prologue.add(TextBlock("  s_add_u32 s%d, s%d, s%d\n" % (wgout, wgout, w.sgprs["WorkGroup0"])))
        prologue.add(TextBlock("  s_mul_i32 s%d, s%d, %d\n" % (wgout, wgout, n_out_per_wg)))
    if cfg.gsu_on and cfg.batched:
        # wg_z = batch * n_groups + group (the split run_config's divmod undoes)
        prologue.add(TextBlock("  s_and_b32 s%d, s%d, %d\n"
                               % (w.sgprs["GSUSumIdx"], w.sgprs["WorkGroup2"], cfg.n_groups - 1)))
        prologue.add(TextBlock("  s_lshr_b32 s%d, s%d, %d\n"
                               % (w.sgprs["WorkGroup2"], w.sgprs["WorkGroup2"], cfg.n_groups.bit_length() - 1)))
    if cfg.persistent:
        # clampPhantomTile; TTMP6 and WGOUT above keep the peer's own position
        for wg, subtc in (("WorkGroup0", "A"), ("WorkGroup1", "B")):
            mt = next((t.mt for t in cfg.tensors if t.subtc == subtc), None)
            if mt is not None:
                prologue.add(TextBlock("  s_min_u32 s%d, s%d, %d\n" % (
                    w.sgprs[wg], w.sgprs[wg], ceil(free_dim_size(cfg, subtc) / mt) - 1)))

    # ---- epilogue: for each stage, export (addr - base) per tensor into its own
    # output region, then incrementAddr to advance to the next stage. ----
    epi = Module("epi")
    off = w.vgprPool.checkOut(1, "off", preventOverflow=False)
    a_lo = w.vgprPool.checkOutAligned(2, 2, "outaddr", preventOverflow=False)
    a_hi = a_lo + 1
    val = w.vgprPool.checkOut(1, "val", preventOverflow=False)

    def export_tensor(t, tp, region):
        num_loads = tp["gl2nl"]
        base = w.sgprs[f"Address{t.tc}"]
        if cfg.saddr:
            # exported offset = (GL2PrefetchBase - Address) + per-lane 32-bit offset
            delta = w.sgprs["BaseDelta"]
            epi.add(TextBlock("  s_sub_u32 s%d, s%d, s%d\n"
                              % (delta, w.sgprs[f"GL2PrefetchBase{t.tc}"], base)))
        k = 0
        for i in range(tp["gl2nl"]):
            addr = vgpr_sets[f"GL2PrefetchAddr{t.tc}_{i}"]
            if derefs_ptr_array(t, cfg):
                # export the low word (the host subtracts the batch base), or -1 on a wrong high word
                if cfg.saddr:
                    # rebuild the 64-bit address; a_hi is free until the store below
                    sbase = w.sgprs[f"GL2PrefetchBase{t.tc}"]
                    epi.add(TextBlock("  v_add_co_u32 v%d, vcc_lo, s%d, v%d\n" % (val, sbase, addr)))
                    epi.add(TextBlock("  v_mov_b32 v%d, s%d\n" % (a_hi, sbase + 1)))
                    epi.add(TextBlock("  v_add_co_ci_u32 v%d, vcc_lo, v%d, 0, vcc_lo\n" % (a_hi, a_hi)))
                    hi_vgpr = a_hi
                else:
                    epi.add(TextBlock("  v_mov_b32 v%d, v%d\n" % (val, addr)))
                    hi_vgpr = addr + 1
                epi.add(TextBlock("  v_cmp_ne_u32 vcc_lo, 0x%x, v%d\n" % (ptr_array_base(t.tc, 0) >> 32, hi_vgpr)))
                epi.add(TextBlock("  v_cndmask_b32 v%d, v%d, -1, vcc_lo\n" % (val, val)))
            elif cfg.saddr:
                epi.add(TextBlock("  v_add_nc_u32 v%d, s%d, v%d\n" % (val, delta, addr)))
            else:
                epi.add(TextBlock("  v_sub_co_u32 v%d, vcc_lo, v%d, s%d\n" % (val, addr, base)))
            # output element index = region + Serial*num_loads + k
            if num_loads == 1:
                epi.add(TextBlock("  v_add_nc_u32 v%d, %d, v0\n" % (off, region + k)))
            else:
                epi.add(TextBlock("  v_mul_u32_u24 v%d, v0, %d\n" % (off, num_loads)))
                epi.add(TextBlock("  v_add_nc_u32 v%d, %d, v%d\n" % (off, region + k, off)))
            if cfg.n_regions > 1:          # shift this region's results into its own slice
                epi.add(TextBlock("  v_add_nc_u32 v%d, s%d, v%d\n"
                                  % (off, w.sgprs["WGOUT"], off)))
            epi.add(TextBlock("  v_lshlrev_b32 v%d, 2, v%d\n" % (off, off)))
            epi.add(TextBlock("  v_add_co_u32 v%d, vcc_lo, s%d, v%d\n"
                              % (a_lo, w.sgprs["OutPtr"], off)))
            epi.add(TextBlock("  v_mov_b32 v%d, s%d\n" % (a_hi, w.sgprs["OutPtr"] + 1)))
            epi.add(TextBlock("  v_add_co_ci_u32 v%d, vcc_lo, v%d, 0, vcc_lo\n" % (a_hi, a_hi)))
            epi.add(TextBlock("  flat_store_b32 v[%d:%d], v%d\n" % (a_lo, a_hi, val)))
            k += 1

    layout = []
    region = 0
    for stage in range(n_stages):
        if stage > 0:                          # advance every tensor by one inc
            for t, tp in tps:
                epi.add(comp.incrementAddr(w, kernel, tp))
        for t, tp in tps:
            num_loads = tp["gl2nl"]
            if with_prefetch:
                epi.add(comp.issueLoad(w, kernel, tp))
            export_tensor(t, tp, region)
            layout.append((t, num_loads, stage, region))
            region += cfg.num_threads * num_loads
    if guarded:
        for t, tp in guarded:
            epi.add(TextBlock("  v_mov_b32 v%d, s%d\n" % (val, w.sgprs[f"GL2PrefetchSlots{t.tc}"])))
            epi.add(TextBlock("  v_mov_b32 v%d, %d\n" % (off, region)))
            if cfg.n_regions > 1:
                epi.add(TextBlock("  v_add_nc_u32 v%d, s%d, v%d\n" % (off, w.sgprs["WGOUT"], off)))
            epi.add(TextBlock("  v_lshlrev_b32 v%d, 2, v%d\n" % (off, off)))
            epi.add(TextBlock("  v_add_co_u32 v%d, vcc_lo, s%d, v%d\n" % (a_lo, w.sgprs["OutPtr"], off)))
            epi.add(TextBlock("  v_mov_b32 v%d, s%d\n" % (a_hi, w.sgprs["OutPtr"] + 1)))
            epi.add(TextBlock("  v_add_co_ci_u32 v%d, vcc_lo, v%d, 0, vcc_lo\n" % (a_hi, a_hi)))
            epi.add(TextBlock("  flat_store_b32 v[%d:%d], v%d\n" % (a_lo, a_hi, val)))
            layout.append((t, 0, "slots", region))
            region += 1
    if with_prefetch:
        for t, tp in tps:
            epi.add(comp.clearIncrement(w, kernel, tp))
    epi.add(TextBlock("  s_wait_storecnt 0x0\n"))
    n_out = region

    bodyText, epiText = str(body), str(epi)
    if cfg.runtime_cd:
        import re
        bodyText, epiText = (re.sub(r"\bttmp6\b", "s%d" % w.sgprs["Ttmp6"], text) for text in (bodyText, epiText))
    inner = "\n".join([str(prologue), bodyText, epiText])

    set_lines = [".set vgprSerial, 0"]
    set_lines += [".set sgpr%s, %d" % (n, i) for n, i in w.sgprs.items()]
    set_lines += [".set vgpr%s, %d" % (n, i) for n, i in vgpr_sets.items()]
    set_dir = "\n".join(set_lines)

    text = inner + "\n" + set_dir
    vgprs, _, sgprs = _scan_register_indices(text)
    max_v = max((((max(vgprs | {0}) + 1) + 3) // 4) * 4, 4)
    max_s = max(sgprs | {0}) + 1

    def ptr_arg(name, off, value_type):
        return (f"      - {{.name: {name}, .size: 8, .offset: {off}, .value_kind: global_buffer, "
                f".address_space: global, .value_type: {value_type}}}")
    args = [ptr_arg("addrT", 0, "u8")]
    args += [ptr_arg(f"ptrArray{tc}", 8 * (1 + i), "u64") for i, tc in enumerate(ptr_tcs)]
    args += [ptr_arg("outptr", out_kernarg, "u32")]
    if cfg.user_args:
        args += [f"      - {{.name: batchOffset{tc}, .size: 8, .offset: {off}, .value_kind: by_value}}"
                 for tc, off in (("A", w.states.batchOffsetAKernArgOffset),
                                 ("B", w.states.batchOffsetBKernArgOffset))]
    args_md = "\n".join(args)

    asm = f"""\
.amdgcn_target "amdgcn-amd-amdhsa--{TARGET}"
{set_dir}
.text
.protected test_kernel
.globl test_kernel
.p2align 8
.type test_kernel,@function
.section .rodata,#alloc
.p2align 6
.amdhsa_kernel test_kernel
  .amdhsa_user_sgpr_kernarg_segment_ptr 1
  .amdhsa_next_free_vgpr {max_v}
  .amdhsa_next_free_sgpr {max_s}
  .amdhsa_group_segment_fixed_size 0
  .amdhsa_private_segment_fixed_size 0
  .amdhsa_system_sgpr_workgroup_id_x 1
  .amdhsa_system_sgpr_workgroup_id_y 1
  .amdhsa_system_sgpr_workgroup_id_z 1
  .amdhsa_system_vgpr_workitem_id 0
  .amdhsa_float_denorm_mode_32 3
  .amdhsa_float_denorm_mode_16_64 3
.end_amdhsa_kernel
.text
test_kernel:
{inner}
  s_endpgm
.amdgpu_metadata
---
amdhsa.version: [1, 2]
amdhsa.kernels:
  - .name: test_kernel
    .symbol: 'test_kernel.kd'
    .kernarg_segment_size: {kernarg_size}
    .kernarg_segment_align: 8
    .group_segment_fixed_size: 0
    .private_segment_fixed_size: 0
    .wavefront_size: {WAVESIZE}
    .sgpr_count: {max_s}
    .vgpr_count: {max_v}
    .max_flat_workgroup_size: {cfg.num_threads}
    .args:
{args_md}
...
.end_amdgpu_metadata
"""
    return asm, layout, n_out


def _data_coal(cfg, sub):
    """Leading (coalesced) extent of the data tensor for subtc, used as the
    contiguous stride. MX tensors derive their stride in-kernel, so any value
    works there; fall back to whatever tensor is present. Excludes Metadata:
    the data tensor's stride is programmed independently of StrideMetadataL."""
    for t in cfg.tensors:
        if t.subtc == sub and not t.is_mx and not t.is_m:
            return tensor_dims(t, cfg)[0]
    for t in cfg.tensors:
        if t.subtc == sub:
            return tensor_dims(t, cfg)[0]
    return 1


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def inc_bytes(spec, cfg):
    """Per-iteration K (summation) address increment in bytes, matching
    GL2Prefetch.setIncrement. Advancing the prefetch by one iteration moves a
    full DepthU along the summation axis; in bytes this is:
      - MX:       ceil(SizeFree / MXBlockFree) * (DepthU // MXBlock) (* bpe == 1)
      - Metadata: StrideMetadataL(=coal_m) * DepthUMetadata if TLUMetadata,
                  else DepthUMetadata                          (bpe == 1)
      - TLU:      StrideUnroll(=coal) * (_DepthU{A,B} * bpe)
      - non-TLU:  (_DepthU{A,B} * bpe)                        (K is the coalesced axis)
    """
    bpe = spec.bpe
    if spec.is_mx:
        scale_rows = (free_dim_size(cfg, spec.subtc) + cfg.mx_block_free - 1) // cfg.mx_block_free
        return scale_rows * round(cfg.depth_u // cfg.mx_block * bpe)
    if spec.is_m:
        coal, _, _, _ = tensor_dims(spec, cfg)
        return round(coal * cfg.depth_u_metadata) if spec.tlu else round(cfg.depth_u_metadata)
    if spec.swizzled_tdm:
        mi = cfg.matrix_inst_m if spec.subtc == "A" else cfg.matrix_inst_n
        return round(mi * data_depth_u(spec, cfg) * bpe)
    if spec.tlu:
        return _data_coal(cfg, spec.subtc) * round(data_depth_u(spec, cfg) * bpe)
    return round(data_depth_u(spec, cfg) * bpe)


def expected_offsets(spec, cfg, stage=0, batch=0, group=0):
    """Geometric prefetch footprint: the *set* of byte offsets a tensor's
    prefetch must cover, independent of how threads are allocated to addresses.

    `stage` shifts the whole footprint along the K axis: stage 0 is the start
    address (skipPGR already advanced it by PGR increments unless the
    loop-counter guard branched over it), and each later stage adds one
    incrementAddr. The shift is orthogonal to the free-dim edge clamp, so it
    just translates the set.

    `group` is the GSU group, which shifts the footprint onto that group's K
    chunk. Both the chunk start and the stage stride are whole multiples of the
    one-DepthU increment, so the K shift is
        (startIter(group) + (skip + stage) * iterStride) * inc
    with GSU off collapsing to the plain (skip + stage) * inc.

    `batch` adds the StridedBatched shift batch * Stride{tc}K * bpe (the
    WorkGroup2 * batchStride term calculateStartAddr folds into the base
    address); like the stage shift it is a pure translation of the set.
    The whole cluster cooperates, so the footprint spans all mt_tiles macro-tiles
    the cluster consumes as one contiguous block (folded into tensor_dims): ncc
    coalesced GPS-chunks x `perp` perpendicular rows, with the edge-limit clamp
    min(index, SizeFree-1) applied to the coalesced index (TLU/MX) or the
    perpendicular index (non-TLU).

    We deliberately do NOT model the thread<->address mapping (cooperative-WG
    fan-out, inactive-bit shifts, per-thread load counts): those are an
    implementation detail. Any allocation that yields the same footprint passes;
    only a coverage bug (a missing/extra/out-of-bounds address) fails."""
    g = _footprint_geometry(spec, cfg, stage, batch, group)
    if g.swizzled:
        return {
            min(row, g.last_valid_row) * g.row_stride_bytes + line * GLOBAL_PREFETCH_SIZE + g.shift
            for row in range(g.perp)
            for line in range(tensor_dims(spec, cfg)[2])
        }
    bpe, edge, perp_stride, shift = g.bpe, g.edge, g.perp_stride, g.shift
    ncc = tensor_dims(spec, cfg)[2]
    gps_elems = round(GLOBAL_PREFETCH_SIZE / bpe)
    out = set()
    for c in range(ncc):
        for p in range(g.perp):
            if g.coal_to_mt:
                coal_idx = min(c * gps_elems, edge)
                perp_idx = p
            else:
                perp_idx = min(p, edge)
                coal_idx = c * gps_elems
            out.add(round((perp_idx * perp_stride + coal_idx) * bpe) + shift)
    return out


def _footprint_geometry(spec, cfg, stage, batch, group):
    """Layout of one tensor's prefetched block: the tile dim is folded over the
    cluster (tensor_dims), rows are `perp` apart by `perp_stride` elements, the
    edge clamp is `edge`, and `shift` is the K/batch translation in bytes."""
    coal, perp, _, _ = tensor_dims(spec, cfg)
    size_free = free_dim_size(cfg, spec.subtc)
    # One free-dim index spans `unit` coalesced elements: mxUnit scale groups for
    # MX, a single element otherwise. 2D MX indexes scale rows
    # ceil(SizeFree / MXBlockFree); MXBlockFree == 1 collapses to SizeFree.
    unit = cfg.matrix_inst_k // cfg.mx_block if spec.is_mx else 1
    if spec.is_mx:
        scale_rows = (size_free + cfg.mx_block_free - 1) // cfg.mx_block_free
        perp_stride = scale_rows * unit
        edge = (scale_rows - 1) * unit
    else:
        # StrideAL (TLU) / StrideAI (nTLU): the folded leading dim.
        perp_stride = coal
        edge = size_free - 1
    k_iter = gsu_start_iter(cfg, group) + (cfg.skip_iters + stage) * gsu_iter_stride(cfg)
    k_iter += cfg.k_start or 0
    shift = k_iter * inc_bytes(spec, cfg)
    # a pointer-array base already selects the batch (run_config strips it)
    if cfg.batched and not derefs_ptr_array(spec, cfg):
        shift += batch * round(batch_stride_elems(spec, cfg) * spec.bpe)
    g = SimpleNamespace(
        bpe=spec.bpe, coal=coal, perp=perp, size_free=size_free, unit=unit,
        perp_stride=perp_stride, edge=edge,
        coal_to_mt=spec.is_mx or spec.tlu,   # MT offset & clamp land in coal (else perp)
        shift=shift, swizzled=spec.swizzled_tdm)
    if spec.swizzled_tdm:
        # Swizzled-TDM rows are outer MI rows `MI * alignUp(SizeL, padK)`
        # elements apart; each row's DepthU slice (coal elements) is contiguous.
        mi = cfg.matrix_inst_m if spec.subtc == "A" else cfg.matrix_inst_n
        pad_k = round(HOST_PAD_K_BYTES / spec.bpe)
        padded_k = (cfg.size_l + pad_k - 1) // pad_k * pad_k
        g.row_stride_bytes = round(mi * padded_k * spec.bpe)
        g.last_valid_row = (size_free - 1) // mi
    return g


def uncovered_bytes(offsets, spec, cfg, stage=0, batch=0, group=0):
    """Byte ranges of the tile that no prefetch reaches.

    Independent of the chunk count the implementation picks: each tile row must
    lie inside the union of the [offset, offset + GlobalPrefetchSize) windows.
    A row holds min(coal, edge + unit) valid elements when the tile dim is
    coalesced (TLU/MX) — SizeFree elements, or ceil(SizeFree / MXBlockFree)
    scale rows for 2D MX — and there are min(perp, SizeFree) valid rows when it
    is perpendicular (non-TLU). Rows are measured from their own start, so this
    does not model cache-line alignment of a row that starts mid-line."""
    g = _footprint_geometry(spec, cfg, stage, batch, group)
    if g.swizzled:
        row_bytes = round(g.coal * g.bpe)
        row_starts = [r * g.row_stride_bytes + g.shift
                      for r in range(min(g.perp, g.last_valid_row + 1))]
    elif g.coal_to_mt:
        rows, row_elems = g.perp, min(g.coal, g.edge + g.unit)
    else:
        rows, row_elems = min(g.perp, g.size_free), g.coal
    if not g.swizzled:
        row_bytes = round(row_elems * g.bpe)
        row_starts = [round(p * g.perp_stride * g.bpe) + g.shift for p in range(rows)]

    merged = []
    for o in sorted(set(offsets)):
        if merged and o <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], o + GLOBAL_PREFETCH_SIZE)
        else:
            merged.append([o, o + GLOBAL_PREFETCH_SIZE])
    starts = [m[0] for m in merged]

    gaps = []
    for lo in row_starts:
        hi = lo + row_bytes
        i = bisect_right(starts, lo) - 1
        if i < 0 or merged[i][1] < hi:
            gaps.append((lo, hi))
    return gaps


def verify_tensor(offsets, spec, cfg, stage, batch=0, group=0, debug=False):
    """Compare the union of GPU-computed byte offsets for one
    (stage, batch, GSU group) against the geometric prefetch footprint
    (set-based, edge-clamp aware, shifted by the group's K chunk, the stage's K
    increment and the batch's Stride{tc}K offset)."""
    expected = expected_offsets(spec, cfg, stage, batch, group)
    got = set(offsets)
    errors = []
    tag = f"{spec.tc}[s{stage}b{batch}" + (f"g{group}" if cfg.gsu_on else "") + "]"
    missing = sorted(expected - got)
    extra = sorted(got - expected)
    if missing:
        errors.append(f"{tag}: missing {missing[:6]}")
    if extra:
        errors.append(f"{tag}: unexpected {extra[:6]}")
    gaps = uncovered_bytes(got, spec, cfg, stage, batch, group)
    if gaps:
        errors.append(f"{tag}: tile rows not fully prefetched {gaps[:4]}")
    if debug:
        _, _, ncc, nc = tensor_dims(spec, cfg)
        M = mt_tiles(spec, cfg)
        clamped = "" if free_dim_size(cfg, spec.subtc) == M * spec.mt else " EDGE"
        gsu = f" startIter={gsu_start_iter(cfg, group)}x{gsu_iter_stride(cfg)}" if cfg.gsu_on else ""
        print(f"  {tag:12s}: ncc={ncc} nc={nc} mt_tiles={M}{clamped}{gsu} "
              f"inc={inc_bytes(spec, cfg)} expect={len(expected)} unique={len(got)} "
              f"total={len(offsets)} max={max(got) if got else 0}")
    return errors


def run_config(cfg, tmp_dir, debug=False):
    asm, layout, n_out = build_kernel(cfg)
    co_path = os.path.join(tmp_dir, f"gl2_{cfg.name}.co")
    if debug:
        with open(os.path.join(tmp_dir, f"gl2_{cfg.name}.s"), "w") as f:
            f.write(asm)
    # gfx1250 is natively wave32; its assembler rejects -mwavefrontsize32, so
    # omit the flag and let the target default apply.
    assemble_kernel(asm, co_path, wavefront_size=None)

    base = np.zeros(64 * 1024 * 1024, dtype=np.uint8)   # valid base pointer (contents unused)
    # Launch a real [cx, cy, grid_z] grid in one shot. Each wg self-identifies
    # via ttmp and writes its offsets into region [lin*n_out, (lin+1)*n_out), with
    # lin = wg_z*(cx*cy) + wg_y*cx + wg_x in [0, n_regions). wg_z = lin // (cx*cy)
    # is batch * n_groups + group; offsets are aggregated per (tensor, stage, batch,
    # group) and each is checked against its own shifted footprint.
    n_wg = cfg.n_wg
    n_groups = cfg.n_groups
    n_regions = cfg.n_regions
    ptr_arrays = tuple(np.array([ptr_array_entry(tc, b) for b in range(cfg.num_batches)], dtype=np.uint64)
                       for tc in ptr_array_tcs(cfg))
    scalars = ()
    if cfg.user_args:   # batchOffsetA, batchOffsetB as (lo, hi) u32 pairs
        scalars = tuple(v for tc in ("A", "B")
                        for v in (batch_offset_bytes(tc) & 0xFFFF_FFFF, batch_offset_bytes(tc) >> 32))
    raw = run_on_gpu(co_path, n_regions * n_out * 4, inputs=(base,) + ptr_arrays,
                     scalars=scalars, num_threads=cfg.num_threads,
                     grid=(cfg.cluster[0], cfg.cluster[1], cfg.grid_z))
    vals = struct.unpack(f"{n_regions * n_out}I", raw)
    # Aggregate each (tensor, stage, batch, GSU group)'s offsets across the
    # cooperative cluster wgs -- but *not* across GSU groups: those do not
    # cooperate, each owns a different K chunk and is checked against it. Batches
    # and groups share the z axis as batch * n_groups + group, so divmod splits
    # them back apart.
    slots = [(t, region) for t, _, stage, region in layout if stage == "slots"]
    layout = [entry for entry in layout if entry[2] != "slots"]
    per = {(t.tc, stage, b, g): []
           for t, _, stage, _ in layout
           for b in range(cfg.num_batches) for g in range(n_groups)}
    errors = []
    for lin in range(n_regions):
        b, g = divmod(lin // n_wg, n_groups)
        lin_base = lin * n_out
        for t, num_loads, stage, region in layout:
            start = lin_base + region
            chunk = vals[start: start + cfg.num_threads * num_loads]
            if derefs_ptr_array(t, cfg):
                shift = ptr_array_base(t.tc, b) & 0xFFFF_FFFF
                chunk = [(v - shift) & 0xFFFF_FFFF for v in chunk]
            per[(t.tc, stage, b, g)].extend(chunk)
        for t, region in slots:
            if vals[lin_base + region] != tensor_gl2nl(t, cfg):
                errors.append(f"{t.tc}: GL2PrefetchSlots {vals[lin_base + region]} in region {lin}, "
                              f"expected {tensor_gl2nl(t, cfg)}")

    for t, _, stage, _ in layout:
        for b in range(cfg.num_batches):
            for g in range(n_groups):
                errors += verify_tensor(per[(t.tc, stage, b, g)], t, cfg, stage, b, g, debug=debug)
    return errors


# ---------------------------------------------------------------------------
# Pytest
# ---------------------------------------------------------------------------
@pytest.mark.gfx1250
@pytest.mark.skipif(not HAS_GFX1250, reason=f"GL2 prefetch tests require gfx1250, found {GFX_TARGET}")
class TestGL2PrefetchOffset:

    @pytest.fixture(params=CONFIGS, ids=lambda c: c.name)
    def cfg(self, request):
        return request.param

    def test_gl2_prefetch_offset(self, cfg, tmp_path):
        errors = run_config(cfg, str(tmp_path))
        assert not errors, f"Config {cfg.name}: " + "; ".join(errors)


def _assemble_for_target(asm, obj_path):
    """Assemble for TARGET without a device present. assemble_kernel targets the
    detected GPU, which a CPU-only runner does not have."""
    clang = shutil.which("amdclang++")
    if clang is None:
        pytest.skip("amdclang++ not found")
    proc = subprocess.run(
        [clang, "-x", "assembler", "--target=amdgcn-amd-amdhsa", f"-mcpu={TARGET}",
         "-mcode-object-version=5", "-o", obj_path, "-"],
        input=asm, capture_output=True, text=True)
    if proc.returncode != 0 and "not a recognized processor" in proc.stderr:
        pytest.skip(f"amdclang++ in this environment does not support {TARGET}")
    assert proc.returncode == 0, proc.stderr


class _NoPackDataType:
    """DataType stand-in so defineVariableSgprs skips the pack-sgpr block."""
    def isHalf(self): return False
    def isBFloat16(self): return False
    def isInt8(self): return False
    def is8bitFloat(self): return False


def _cover_kwa_gl2_hooks(cfg):
    """Run the KernelWriterAssembly GL2 hooks this harness does not emit.

    build_kernel calls GL2PrefetchLoad directly. defineVariableSgprs (the
    GL2PrefetchInc / GL2PrefetchBase sgprs), allocGL2PrefetchAddrVgprs (the
    64-bit-vaddr alignment), and gl2PrefetchClearIncrement live on the writer.
    """
    from tensilelite.KernelWriter import KernelWriter
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly as KWA

    # The base hooks are the fallback an override replaces. Call them once per
    # config; they do not depend on cfg.
    assert KernelWriter.allocGL2PrefetchAddrVgprs(None, {}, {}, {}, 7) == 7
    assert KernelWriter.gl2PrefetchClearIncrement(None, {}, {}, {}) == ""

    kernel = _make_kernel(cfg)
    kernel["enableTDMMetadata"] = any(t.is_m for t in cfg.tensors)
    tPA = {"tensorChar": "A", "gl2nl": 2, "is_sparse": cfg.sparse == 1}
    tPB = {"tensorChar": "B", "gl2nl": 1}
    if kernel["ProblemType"]["MXBlockA"]:
        tPA["MX"] = {"tensorChar": "MXSA", "gl2nl": 1}
    if kernel["ProblemType"]["MXBlockB"]:
        tPB["MX"] = {"tensorChar": "MXSB", "gl2nl": 1}
    if kernel["enableTDMMetadata"]:
        meta = {"tensorChar": "Metadata", "gl2nl": 1}
        (tPA if cfg.sparse == 1 else tPB)["tpsMetadata"] = meta

    w = _make_writer(kernel)
    w.states.mxsa = SimpleNamespace()
    w.states.mxsb = SimpleNamespace()
    w.states.m = SimpleNamespace()
    w.states.rapDropResidentLoads = False
    for name in ("allocGL2PrefetchAddrVgprs", "gl2PrefetchClearIncrement", "gl2PrefetchTpList",
                 "rapSkipsResidentLoads"):
        setattr(w, name, types.MethodType(getattr(KWA, name), w))

    # Odd start: a 64-bit vaddr rounds up to an even VGPR, a 32-bit saddr offset does not.
    a_start = w.allocGL2PrefetchAddrVgprs(kernel, tPA, tPB, 5)
    assert w.states.a.startVgprGL2PrefetchAddr == (5 if cfg.saddr else 6)
    assert a_start > w.states.a.startVgprGL2PrefetchAddr
    cleared = str(w.gl2PrefetchClearIncrement(kernel, tPA, tPB))
    inc = "GL2PrefetchIncA"
    if cfg.inc64:
        assert "s[sgpr%s:sgpr%s+1], 0" % (inc, inc) in cleared
    else:
        assert "s[sgpr%s], 0" % inc in cleared and "+1" not in cleared

    # defineVariableSgprs walks the whole sgpr prologue. Turn off every block
    # except PrefetchGL2 so only the inc/base allocation runs.
    sgpr_kernel = _make_kernel(cfg)
    sgpr_kernel.update(UseSubtileImpl=True, BufferLoad=False, enableTDMA=False,
                       enableTDMB=False, _UseSgprForGRO=False, NumWaves=1,
                       DirectToVgprA=False, DirectToVgprB=False,
                       DirectToVgprSparseMetadata=False,
                       _GlobalAccumulation="Off", AdaptiveGemmGSUA=0,
                       enableTDMMetadata=kernel["enableTDMMetadata"])
    sgpr_kernel["ProblemType"]["DataType"] = _NoPackDataType()
    sw = _make_writer(sgpr_kernel)
    sw.states.freeSgprVarPool = set()
    sw.states.use64bShadowLimit = False
    sw.states.use64bShadowLimitMX = False
    sw.states.staggerUCode = False
    sw.states.IncLdsBufSwitch = False
    sw.states.lrvwTileA = sw.states.lrvwTileB = sw.states.lrvwTileMetadata = 1
    sw.states.nonPostLoopSgpr = []
    for obj in (sw.states.a, sw.states.b):
        obj.numSgprGlobalReadIncs = 0
    sw.states.mxsa = SimpleNamespace(numSgprGlobalReadIncs=0)
    sw.states.mxsb = SimpleNamespace(numSgprGlobalReadIncs=0)
    sw.states.m = SimpleNamespace(numSgprGlobalReadIncs=0)
    for obj in (sw.states.a, sw.states.b, sw.states.mxsa, sw.states.mxsb, sw.states.m):
        obj.gl2SlotGuard = False
    for name in ("defineSgpr", "defineSgprIdx", "defineVariableSgprs",
                 "setSgprToInUseState", "setSgprToFreeState"):
        setattr(sw, name, types.MethodType(getattr(KWA, name), sw))
    defined = str(sw.defineVariableSgprs(sgpr_kernel))
    for tc in ("A", "B"):
        assert "sgprGL2PrefetchInc%s" % tc in defined
        assert ("sgprGL2PrefetchBase%s" % tc in defined) == cfg.saddr
    if cfg.inc64:
        # numIncSgpr == 2, so the inc register is allocated as a pair.
        assert "GL2PrefetchIncA" in sw.sgprs


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_gl2_prefetch_codegen(cfg, tmp_path):
    """Generate and assemble every config's kernel, on CPU.

    The address check above needs a gfx1250 device, so CPU-only runners (the
    coverage lane among them) skip it. This half keeps every codegen path in
    GL2Prefetch exercised there, and still catches register-model mismatches
    (build_kernel asserts gl2nc/gl2nl) and assembly the target rejects.
    It also runs the KernelWriterAssembly GL2 hooks for this config's inc64/saddr."""
    asm, _, _ = build_kernel(cfg, with_prefetch=True)
    _assemble_for_target(asm, str(tmp_path / f"gl2_{cfg.name}.o"))
    _cover_kwa_gl2_hooks(cfg)


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="GL2 prefetch address verification (gfx1250)")
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    if not HAS_GFX1250:
        print(f"SKIP: requires gfx1250, found {GFX_TARGET}")
        sys.exit(0)

    total = 0
    with tempfile.TemporaryDirectory() as tmp:
        for cfg in CONFIGS:
            print(f"\n=== {cfg.name} ===")
            errs = run_config(cfg, tmp, debug=args.debug)
            if errs:
                print("  FAIL:", "; ".join(errs))
                total += len(errs)
            else:
                print("  PASS")
    print(f"\nResult: {total} errors")
    sys.exit(1 if total else 0)
