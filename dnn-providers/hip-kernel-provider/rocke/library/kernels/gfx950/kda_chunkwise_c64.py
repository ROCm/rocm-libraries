# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Split (two-kernel) chunk prep for the gfx950 chunkwise KDA/GDN prefill.

Why this file exists
--------------------
The scan half of the split path costs ``NC x per-step`` with ``NC = T / C``, so
a longer chunk is a straight win there: on MI355X at B1/T2048/Hk16/Hv32/D128 the
scan measures 280.2 us at ``C=16`` and 176.3 us at ``C=32``. ``C=64`` is the next
step and the scan already validates at that length. The *prep* kernel is what
blocks it: its thirteen staged LDS tiles come to **189,184 B** at ``C=64``
against a 163,840 B budget (over by 25,344 B).

The tiles do not all have the same lifetime. Phases 1-5 (stage q/k/g/beta,
cumulative decay, ``dec``, the fused elementwise pass, and the two ``C x C``
MFMAs that build ``T'`` and ``Aqk``) need the whole ``C x DK`` family. Phase 6
(the blocked triangular solve) needs none of it -- only ``T'``, the right-hand
side ``Diag(beta)``, and the two bf16 rank-update operands. Cutting the kernel
at that seam gives each half only its own working set:

.. code-block:: text

    half A  kda_chunk_prep_tiles   phases 1-5   153,344 B at C=64  (fits)
    half B  kda_chunk_prep_solve   phases 6-7    53,504 B at C=64  (fits)

Half A writes ``gk``, ``gq``, ``kt``, ``dec`` and ``aqk`` to their existing
destinations, plus the intermediate ``T'`` to a new fp32 ``[NT, C, C+pad_c]``
buffer. Half B reads ``T'`` back, rebuilds ``RHS = Diag(beta)`` from ``beta_ptr``
directly (carrying ``a_mat`` across the boundary instead would put half A back
over budget), solves, and writes ``a``. The six tiles the scan consumes come out
bit-identical in layout to the single-kernel path, so ``build_kda_chunk_scan``
is unchanged.

What this costs
---------------
In the single kernel, phase 6 runs on wave 0 while the other waves emit ``Kt``
in the same window (``_emit_idle_during_solve``). Splitting removes that
overlap: half A emits ``Kt`` on every wave after the ``Aqk`` store, and half B
leaves three of its four waves idle across the solve. It also adds one round
trip of ``T'`` (16 KB per chunk at ``C=64``) and one extra dispatch per prep.
Whether the longer chunk pays for that is a measurement, not an argument -- see
``builders/gfx950/kda/c64_variant.py`` for the uniform entry point the A/B
harness drives.

Everything here is new code. ``kda_chunkwise.py`` is untouched: the phase bodies
are copied rather than parameterised, so the existing ``build_kda_chunk_prep``
emits byte-identical IR for every spec it already served.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Tuple

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.activations import _sigmoid_via_exp2
from rocke.helpers.atoms import MfmaAtom
from rocke.helpers.spec import SignatureBuilder, kernel_name_join

from .kda_chunkwise import (
    _DTYPE_IR,
    _SCAN_ATOMS,
    LDS_LIMIT,
    KdaChunkPrepSpec,
    KdaTileSpec,
    _ChunkCtx,
    _ChunkOffsets,
    _GlobalTileSink,
    _RawTokenAddr,
    _emit_kt_all_waves,
    _emit_stage_inputs,
    _ld,
    _st,
)

# Chunk lengths the split prep's schedules cover. Superset of the single-kernel
# ``KDA_CHUNK_SIZES``: the extra entry is the whole point of this file. Kept
# local so nothing reads the single kernel's declared coverage through here.
KDA_C64_CHUNK_SIZES: Tuple[int, ...] = (16, 32, 64)


def _solve_atom(chunk: int) -> MfmaAtom:
    """The atom the triangular solve's rank update runs on.

    Same rule the single kernel uses: the wide atom everywhere, except ``C=16``
    which has no 32-row output to fill and takes the K=32 narrow atom with a
    zero-padded contraction.
    """
    return MfmaAtom.bf16_16x16x32() if chunk == 16 else MfmaAtom.bf16_32x32x16()


# ---------------------------------------------------------------------
# specs
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class KdaChunkPrepTilesSpec(KdaChunkPrepSpec):
    """Half A: phases 1-5 of the per-chunk tile build.

    Field-for-field the single-kernel prep spec -- the two halves must agree on
    chunk, padding, atom and the raw/GDN preprocessing flags -- with the solve's
    three tiles dropped from the LDS accounting and one extra output (``T'``).
    """

    name: str = "rocke_kda_chunk_prep_tiles"

    def lds_bytes(self) -> int:
        """Staged tiles for phases 1-5.

        Against the single kernel's thirteen, this drops ``a_mat`` (the solve's
        right-hand side and result, rebuilt in half B from ``beta_ptr``),
        ``tb_s`` (the bf16 copy of ``T'``, rebuilt in half B from the ``T'``
        buffer) and ``zs_s`` (the solved-so-far mirror, which is pure solve
        scratch). At ``C=64, DK=128`` that is 189,184 -> 153,344 B.
        """
        c, t = self.tile.chunk, self.tile
        pdk, pc = self.head_k + t.pad_dk, c + t.pad_c
        return (
            4 * c * self.head_k  # g_cum       fp32 (C x DK)
            + 2 * c * self.head_k  # k_s       bf16
            + 2 * c * self.head_k  # q_s       bf16
            + 2 * c * pdk  # x_s               bf16 Akk A operand
            + 2 * c * pdk  # y_s               bf16 shared B operand
            + 2 * c * pdk  # xq_s              bf16 Aqk A operand
            + 4 * c * pc  # m_mat              fp32 T' -> the T' buffer
            + 4 * c * pc  # aqk_mat            fp32 Aqk
            + 4 * c  # beta_s                  fp32
            + 4 * self.head_k  # gl_s          fp32 whole-chunk log decay
        )

    def tprime_elems(self, num_tiles: int) -> int:
        """Element count of the fp32 ``T'`` hand-off buffer, ``[NT, C, C+pad_c]``.

        The padded pitch is carried into HBM so the store and the reload are the
        same ``(row, col)`` arithmetic on both sides. Only columns ``[0, C)`` are
        written and only those are read back; the pad columns are never touched.
        """
        c = self.tile.chunk
        return int(num_tiles) * c * (c + self.tile.pad_c)


@dataclass(frozen=True)
class KdaChunkPrepSolveSpec(KdaChunkPrepSpec):
    """Half B: phases 6-7, the blocked triangular solve and the ``A`` store.

    Derived from the half-A spec so chunk, padding and beta cooking cannot drift.
    Most inherited fields (``head_v``, ``fuse_qk_l2norm``, ``fuse_gate``, ...) do
    not reach this kernel at all; only ``chunk``, ``solve_block``, the pads,
    ``block_size``, ``dtype`` and whether ``beta`` needs its sigmoid do, and
    :meth:`kernel_name` names exactly those.
    """

    name: str = "rocke_kda_chunk_prep_solve"

    def lds_bytes(self) -> int:
        """``T'`` (fp32 + bf16 copies), the solve's RHS/result, and ``beta``."""
        c, t = self.tile.chunk, self.tile
        pc, pcb = c + t.pad_c, c + t.pad_cb
        return (
            4 * c * pc  # m_mat                fp32 T', in-block substitution
            + 4 * c * pc  # a_mat              fp32 RHS then the solved A
            + 2 * c * pcb  # tb_s              bf16 rank-update A operand
            + 2 * c * pcb  # zs_s              bf16 solved-so-far, transposed
            + 4 * c  # beta_s                  fp32
        )

    def kernel_name(self) -> str:
        parts = [self.name, f"dk{self.head_k}", self.dtype, *self.tile.name_parts()]
        if self.raw_inputs:
            parts.append("raw")
            if self.fuse_beta_sigmoid:
                parts.append("fb")
        return kernel_name_join(*parts)


def split_prep_specs(
    prep: KdaChunkPrepSpec,
) -> Tuple[KdaChunkPrepTilesSpec, KdaChunkPrepSolveSpec]:
    """The two halves of ``prep``, guaranteed to agree on every shared field."""
    fields = {
        f: getattr(prep, f)
        for f in (
            "head_k",
            "head_v",
            "dtype",
            "tile",
            "raw_inputs",
            "fuse_qk_l2norm",
            "fuse_gate",
            "fuse_beta_sigmoid",
            "has_dt_bias",
            "lower_bound",
            "gate_kind",
            "kv_group",
        )
    }
    return KdaChunkPrepTilesSpec(**fields), KdaChunkPrepSolveSpec(**fields)


# ---------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------


def _shared_checks(spec: KdaChunkPrepSpec, arch: str) -> Tuple[bool, str]:
    """The rules both halves inherit from the single-kernel prep validator.

    Copied from ``kda_chunkwise.is_valid_spec`` rather than shared through it:
    the one rule that has to differ is the chunk-length guard, and threading a
    parameter through the live validator would put ``C=64`` inside the code path
    the untouched kernel uses.
    """
    if arch != "gfx950":
        return False, f"the split prep is gfx950-only (got {arch})"
    if spec.dtype not in _DTYPE_IR:
        return False, f"unsupported dtype {spec.dtype!r} (bf16 only)"

    if spec.gate_kind not in ("kda", "gdn"):
        return False, f"gate_kind must be 'kda' or 'gdn' (got {spec.gate_kind!r})"
    if spec.gate_kind == "gdn":
        for flag in ("raw_inputs", "fuse_gate", "fuse_qk_l2norm", "fuse_beta_sigmoid"):
            if not getattr(spec, flag):
                return False, f"gate_kind='gdn' requires {flag}=True"
    if spec.kv_group < 1:
        return False, f"kv_group must be >= 1 (got {spec.kv_group})"
    if spec.kv_group > 1 and spec.gate_kind != "gdn":
        return False, "kv_group>1 (GQA) is only valid with gate_kind='gdn'"
    if spec.has_dt_bias and not spec.fuse_gate:
        return False, "has_dt_bias requires fuse_gate"
    for flag, name in (
        (spec.fuse_qk_l2norm, "fuse_qk_l2norm"),
        (spec.fuse_gate, "fuse_gate"),
        (spec.fuse_beta_sigmoid, "fuse_beta_sigmoid"),
    ):
        if flag and not spec.raw_inputs:
            return False, f"{name} requires raw_inputs=True"
    if spec.raw_inputs and not (
        spec.fuse_qk_l2norm or spec.fuse_gate or spec.fuse_beta_sigmoid
    ):
        return False, (
            "raw_inputs requires at least one fused preprocessing flag "
            "(fuse_qk_l2norm, fuse_gate, fuse_beta_sigmoid)"
        )

    t = spec.tile
    if t.chunk not in KDA_C64_CHUNK_SIZES:
        return False, (
            f"chunk must be one of {list(KDA_C64_CHUNK_SIZES)} for the emitted "
            "tile-atom schedules"
        )
    if t.block_size % t.wave_size:
        return False, f"block_size ({t.block_size}) must be a wave multiple"
    if t.block_size < t.wave_size:
        return False, "block_size must be at least one wave"
    if t.block_size < t.chunk:
        return False, (
            f"block_size ({t.block_size}) must be at least chunk ({t.chunk}): "
            "both halves stage beta under a single `tid < C` predicate, so a "
            "narrower block would leave the tail of beta_s unwritten"
        )
    if spec.head_k % 8 or t.chunk % 8:
        return False, "head_k and chunk must be multiples of 8 for 128-bit access"
    if t.pad_dk % 8:
        return False, (
            f"pad_dk ({t.pad_dk}) must be a multiple of 8 so the padded row "
            "pitch keeps ds_read_b128 alignment"
        )
    if t.pad_c % 4:
        return False, f"pad_c ({t.pad_c}) must be a multiple of 4"
    if (t.chunk + t.pad_cb) % 8:
        return False, (
            f"chunk + pad_cb ({t.chunk + t.pad_cb}) must be a multiple of 8 so "
            "the bf16 C x C row pitch keeps ds_read_b128 alignment"
        )

    # Solve geometry. Beyond the single kernel's rules, the rank update is now
    # panelized over ``C / solve_atom.m`` row panels, so a solve block has to
    # land wholly inside one panel for its accumulator slots to be a contiguous
    # compile-time range.
    solve_atom = _solve_atom(t.chunk)
    if t.chunk + t.pad_cb < solve_atom.k:
        return False, (
            f"chunk + pad_cb ({t.chunk + t.pad_cb}) must cover solve MFMA K "
            f"({solve_atom.k}) so the C=16 tail can be zero padded"
        )
    if t.solve_block % 8 or t.chunk % t.solve_block:
        return False, (
            f"solve_block ({t.solve_block}) must be a multiple of 8 and divide "
            f"chunk ({t.chunk})"
        )
    if t.chunk % solve_atom.m or t.chunk % solve_atom.n:
        return False, (
            f"solve atom ({solve_atom.m}x{solve_atom.n}) must tile chunk "
            f"({t.chunk}) evenly"
        )
    if min(t.chunk, solve_atom.m) % t.solve_block:
        return False, (
            f"solve_block ({t.solve_block}) must divide the solve atom's row "
            f"extent ({solve_atom.m}) so a block stays inside one row panel"
        )
    return True, "ok"


def is_valid_prep_tiles_spec(
    spec: KdaChunkPrepTilesSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for half A on ``arch``."""
    ok, why = _shared_checks(spec, arch)
    if not ok:
        return False, why

    t = spec.tile
    if t.tile_atom_m not in _SCAN_ATOMS:
        return False, (
            f"unsupported tile_atom_m {t.tile_atom_m}; have {sorted(_SCAN_ATOMS)}"
        )
    atom = spec.atom
    if t.chunk % atom.m or t.chunk % atom.n:
        return False, f"tile atom ({atom.m}x{atom.n}) must divide chunk ({t.chunk})"
    panels = (t.chunk // atom.m) * (t.chunk // atom.n)
    if t.num_waves % panels:
        return False, (
            f"waves ({t.num_waves}) must be a multiple of C x C panels "
            f"({panels}) so every panel has equal wave coverage"
        )
    if spec.head_k % atom.k:
        return False, (
            f"head_k ({spec.head_k}) must be a multiple of the MFMA K step "
            f"({atom.k})"
        )
    # The cumulative sum gives one thread a whole (row-group, channel) column.
    if t.block_size % spec.head_k or t.block_size < 2 * spec.head_k:
        return False, (
            f"block_size ({t.block_size}) must be a multiple of head_k "
            f"({spec.head_k}), at least 2x, for the grouped cumulative sum"
        )
    n_groups = t.block_size // spec.head_k
    if t.chunk % n_groups:
        return False, (
            f"chunk ({t.chunk}) must split evenly into the {n_groups} cumsum "
            "row groups implied by block_size/head_k"
        )
    if (t.chunk // n_groups) % n_groups:
        return False, (
            f"cumsum group height ({t.chunk // n_groups}) must be a multiple of "
            f"the group count ({n_groups}) so the fold's offsets stay uniform"
        )
    # Kt runs on every wave here (there is no solve left to hide it behind) and
    # its sweep deals out ``tid + i*BLOCK`` slots with no tail predicate, so the
    # C x DK extent has to be a whole number of block-wide 128-bit passes.
    if (t.chunk * spec.head_k) % (8 * t.block_size):
        return False, (
            f"chunk * head_k ({t.chunk * spec.head_k}) must be a multiple of "
            f"8 * block_size ({8 * t.block_size}) so the Kt sweep covers every "
            "slot"
        )
    lds = spec.lds_bytes()
    if lds > LDS_LIMIT:
        return False, f"LDS request {lds} B exceeds the {LDS_LIMIT} B budget"
    return True, "ok"


def is_valid_prep_solve_spec(
    spec: KdaChunkPrepSolveSpec, arch: str = "gfx950"
) -> Tuple[bool, str]:
    """Return ``(ok, reason)`` for half B on ``arch``."""
    ok, why = _shared_checks(spec, arch)
    if not ok:
        return False, why
    lds = spec.lds_bytes()
    if lds > LDS_LIMIT:
        return False, f"LDS request {lds} B exceeds the {LDS_LIMIT} B budget"
    return True, "ok"


# ---------------------------------------------------------------------
# LDS contexts
# ---------------------------------------------------------------------


class _PrepTilesCtx(_ChunkCtx):
    """Half A's LDS set: the ``C x DK`` family, ``T'``, ``Aqk``, beta, ``gl``.

    Everything else about the context -- thread decomposition, the vector LDS
    helpers, the clamped ``exp2`` -- is the single kernel's, so this only
    replaces the allocation set. ``overlay=True`` is the base class's seam for
    "allocate the LDS yourself", which is exactly what a different tile set is.
    """

    def __init__(self, b: IRBuilder, spec, inputs):
        super().__init__(b, spec, inputs, overlay=True)

    def _init_overlay_lds(self) -> None:
        b, C, DK, ELEM = self.b, self.C, self.DK, self.ELEM
        self.g_lds = b.smem_alloc(F32, [C, DK], "g_cum")
        self.k_lds = b.smem_alloc(ELEM, [C, DK], "k_s")
        self.q_lds = b.smem_alloc(ELEM, [C, DK], "q_s")
        self.x_lds = b.smem_alloc(ELEM, [C, self.PDK], "x_s")
        self.y_lds = b.smem_alloc(ELEM, [C, self.PDK], "y_s")
        self.xq_lds = b.smem_alloc(ELEM, [C, self.PDK], "xq_s")
        self.m_lds = b.smem_alloc(F32, [C, self.PC], "m_mat")
        self.qk_lds = b.smem_alloc(F32, [C, self.PC], "aqk_mat")
        self.beta_lds = b.smem_alloc(F32, [C], "beta_s")
        self.gl_lds = b.smem_alloc(F32, [DK], "gl_s")
        # Solve-only and fused-only tiles: half A never touches them.
        self.a_lds = self.tb_lds = self.zs_lds = None
        self.kt_lds = self.stb_lds = self.vn_lds = None


class _PrepSolveCtx(_ChunkCtx):
    """Half B's LDS set: ``T'`` in both precisions, the RHS/result, ``beta``."""

    def __init__(self, b: IRBuilder, spec, inputs):
        super().__init__(b, spec, inputs, overlay=True)

    def _init_overlay_lds(self) -> None:
        b, C, ELEM = self.b, self.C, self.ELEM
        self.m_lds = b.smem_alloc(F32, [C, self.PC], "m_mat")
        self.a_lds = b.smem_alloc(F32, [C, self.PC], "a_mat")
        self.tb_lds = b.smem_alloc(ELEM, [C, self.PCB], "tb_s")
        self.zs_lds = b.smem_alloc(ELEM, [C, self.PCB], "zs_s")
        self.beta_lds = b.smem_alloc(F32, [C], "beta_s")
        self.g_lds = self.k_lds = self.q_lds = None
        self.x_lds = self.y_lds = self.xq_lds = self.qk_lds = None
        self.gl_lds = None
        self.kt_lds = self.stb_lds = self.vn_lds = None


class _TilesSink(_GlobalTileSink):
    """Half A's HBM destinations. Same stores as the single kernel, minus ``A``.

    ``A`` is half B's output, so the hook is poisoned rather than left pointing
    at a null parameter -- a caller that reaches it has mis-cut the seam.
    """

    def __init__(self, gk_ptr, gq_ptr, aqk_ptr, kt_ptr, dec_ptr):
        super().__init__(None, gk_ptr, gq_ptr, aqk_ptr, kt_ptr, dec_ptr)

    def a(self, ctx, ch, off, row, col, vals):  # pragma: no cover - guard
        raise AssertionError("half A does not emit A; that is kda_chunk_prep_solve")


# ---------------------------------------------------------------------
# half A: phases 1-5, plus the Aqk / Kt / T' stores
# ---------------------------------------------------------------------


def _emit_prep_tiles(ctx: _ChunkCtx, tile, sink, tp_ptr) -> None:
    """Phases 1-5 of the per-chunk tile build for the chunk indexed by ``tile``.

    Identical arithmetic to ``_emit_chunk_tiles`` phases 1-5, with three
    differences, all of them consequences of the seam:

    * ``a_mat`` is not seeded here (half B rebuilds ``Diag(beta)``) and ``tb_s``
      / ``zs_s`` are not written (half B rebuilds them from ``T'``). Dropping
      those three tiles is what brings ``C=64`` under the LDS budget.
    * ``T'`` goes out to ``tp_ptr`` instead of staying in LDS.
    * There is no solve to hide ``Kt`` behind, so ``Kt`` runs on every wave
      after the ``Aqk`` store -- the single kernel's ``overlap_solve=False``
      shape.
    """
    b, spec = ctx.b, ctx.spec
    C, DK, BLOCK = ctx.C, ctx.DK, ctx.BLOCK
    CREF, N_CD = ctx.CREF, ctx.N_CD
    ELEM, atom, scale = ctx.ELEM, ctx.atom, ctx.scale
    tid, lane = ctx.tid, ctx.lane
    g_lds, k_lds, q_lds = ctx.g_lds, ctx.k_lds, ctx.q_lds
    x_lds, y_lds, xq_lds = ctx.x_lds, ctx.y_lds, ctx.xq_lds
    m_lds, qk_lds = ctx.m_lds, ctx.qk_lds
    beta_lds, gl_lds = ctx.beta_lds, ctx.gl_lds
    c_log2e = ctx.c_log2e
    ex2, lds_get = ctx.ex2, ctx.lds_get
    lds_get8_f32, lds_get8_elem = ctx.lds_get8_f32, ctx.lds_get8_elem
    lds_put8 = ctx.lds_put8
    PC = ctx.PC

    ch = _ChunkOffsets(ctx, tile)

    # =================================================================
    # 1. stage g / k / q into LDS with 128-bit transactions
    # =================================================================
    _emit_stage_inputs(ctx, ch)
    b.sync_lds_only()

    # =================================================================
    # 2. in-place cumulative log decay, scaled to log2
    # =================================================================
    NG, GROUP = ctx.NG, ctx.GROUP
    d_ch = b.mod(tid, b.const_i32(DK))
    grp = b.div(tid, b.const_i32(DK))
    row0 = b.mul(grp, b.const_i32(GROUP))
    acc = b.const_f32(0.0)
    for i in range(GROUP):
        rr = b.add(row0, b.const_i32(i))
        acc = b.fadd(acc, lds_get(g_lds, [rr, d_ch]))
        _st(b, g_lds, rr, d_ch, value=b.fmul(acc, c_log2e), n=1)
    b.sync_lds_only()

    totals = [
        lds_get(g_lds, [b.const_i32((j + 1) * GROUP - 1), d_ch]) for j in range(NG - 1)
    ]
    if NG > 2:
        b.sync_lds_only()
    for i in range((C - GROUP) // NG):
        base = GROUP + i * NG
        rr = b.add(b.const_i32(base), grp)
        off = totals[0]
        for j in range(1, base // GROUP):
            off = b.fadd(off, totals[j])
        _st(b, g_lds, rr, d_ch, value=b.fadd(lds_get(g_lds, [rr, d_ch]), off), n=1)
    b.sync_lds_only()

    # =================================================================
    # 3. dec = gamma_C, and cache the whole-chunk log decay for Kt
    # =================================================================
    with b.scf_if(b.cmp_gt(b.const_i32(DK // 4), tid)):
        col4 = b.mul(tid, b.const_i32(4))
        gl = [
            lds_get(g_lds, [b.const_i32(C - 1), b.add(col4, b.const_i32(j))])
            for j in range(4)
        ]
        _st(b, gl_lds, col4, value=b.vec_pack(gl, F32), n=4)
        sink.dec(ctx, ch, col4, [ex2(v) for v in gl])

    # =================================================================
    # 4. fused elementwise pass: GK / GQ out, and all three MFMA operands
    # =================================================================
    ew_col = b.mod(b.mul(tid, b.const_i32(8)), b.const_i32(DK))
    ew_row = b.div(b.mul(tid, b.const_i32(8)), b.const_i32(DK))
    ew_rstep = (BLOCK * 8) // DK
    gref8 = lds_get8_f32(g_lds, b.const_i32(CREF), ew_col)

    for p in range((N_CD + 8 * BLOCK - 1) // (8 * BLOCK)):
        vidx = b.add(tid, b.const_i32(p * BLOCK))
        guard = (
            b.scf_if(b.cmp_gt(b.const_i32(N_CD // 8), vidx))
            if N_CD % (8 * BLOCK)
            else nullcontext()
        )
        with guard:
            row = b.add(ew_row, b.const_i32(p * ew_rstep))
            off = b.mul(vidx, b.const_i32(8))
            g8 = lds_get8_f32(g_lds, row, ew_col)
            k8 = lds_get8_elem(k_lds, row, ew_col)
            q8 = lds_get8_elem(q_lds, row, ew_col)

            gk8, gq8, x8, y8, xq8 = [], [], [], [], []
            for j in range(8):
                gc, kv = g8[j], k8[j]
                qv = b.fmul(q8[j], scale)
                dref = b.fsub(gc, gref8[j])
                emr = ex2(dref)
                erm = ex2(b.fsub(gref8[j], gc))
                eg = ex2(gc)
                gk8.append(b.fmul(kv, eg))
                gq8.append(b.fmul(qv, eg))
                x8.append(b.fmul(kv, emr))
                y8.append(b.fmul(kv, erm))
                xq8.append(b.fmul(qv, emr))

            sink.gk_gq(ctx, ch, row, ew_col, off, gk8, gq8)
            lds_put8(x_lds, row, ew_col, x8)
            lds_put8(y_lds, row, ew_col, y8)
            lds_put8(xq_lds, row, ew_col, xq8)
    b.sync_lds_only()

    panelized = atom.m < C
    if panelized:
        wave = b.div(tid, b.const_i32(64))
        panel = b.mod(wave, b.const_i32((C // atom.m) ** 2))
        panel_m = b.div(panel, b.const_i32(C // atom.n))
        panel_n = b.mod(panel, b.const_i32(C // atom.n))
        panel_row = b.mul(panel_m, b.const_i32(atom.m))
        panel_col = b.mul(panel_n, b.const_i32(atom.n))
    else:
        panel_row = panel_col = b.const_i32(0)
    tile_lane_m = b.mod(lane, b.const_i32(atom.m))
    tile_frag_k_off = b.mul(
        b.div(lane, b.const_i32(atom.m)), b.const_i32(atom.a_per_lane)
    )

    def tile_output(i):
        row, col = atom.lane_to_output(b, lane, i)
        return b.add(panel_row, row), b.add(panel_col, col)

    def cxc_mfma(a_smem, b_smem):
        """This wave's panel of ``C x C = (C x DK)(C x DK)^T``."""
        acc = atom.zero_acc(b)
        for ks in range(spec.k_steps):
            kb = b.add(b.const_i32(ks * atom.k), tile_frag_k_off)
            av = _ld(b, a_smem, b.add(panel_row, tile_lane_m), kb, dtype=ELEM, n=8)
            bv = _ld(b, b_smem, b.add(panel_col, tile_lane_m), kb, dtype=ELEM, n=8)
            acc = atom.emit(b, av, bv, acc)
        return acc

    acc_kk = cxc_mfma(x_lds, y_lds)
    acc_qk = cxc_mfma(xq_lds, y_lds)

    # =================================================================
    # 5. T' = StrictTril(Diag(beta) Akk), Aqk = Tril(.)
    # =================================================================
    # The single kernel also seeds ``a_mat`` with the right-hand side and mirrors
    # ``T'`` into bf16 here. Both belong to the solve, so both moved to half B.
    writer = nullcontext() if panelized else b.scf_if(b.cmp_gt(b.const_i32(64), tid))
    with writer:
        for i in range(atom.c_per_lane):
            row, col = tile_output(i)
            bet = lds_get(beta_lds, [row])
            tp = b.select(
                b.cmp_gt(row, col),
                b.fmul(bet, b.vec_extract(acc_kk, i)),
                b.const_f32(0.0),
            )
            _st(b, m_lds, row, col, value=tp, n=1)
            _st(
                b,
                qk_lds,
                row,
                col,
                value=b.select(
                    b.cmp_gt(b.add(row, b.const_i32(1)), col),  # row >= col
                    b.vec_extract(acc_qk, i),
                    b.const_f32(0.0),
                ),
                n=1,
            )
    b.sync_lds_only()

    # =================================================================
    # 5b. T' out to HBM, fp32, 128-bit stores
    # =================================================================
    # Only the C valid columns of each row are written; the padded pitch is kept
    # so half B's reload is the same index arithmetic against the same tile
    # shape. fp32 because the in-block substitution multiplies these values
    # directly -- this is the precision-critical copy, exactly as it was in LDS.
    tp_base = b.mul(tile, b.const_i32(C * PC))
    n_vec_tp = (C * C) // 4
    for i in range((n_vec_tp + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_tp), vidx)):
            off = b.mul(vidx, b.const_i32(4))
            row = b.div(off, b.const_i32(C))
            col = b.mod(off, b.const_i32(C))
            b.global_store_vN(
                tp_ptr,
                b.add(tp_base, b.add(b.mul(row, b.const_i32(PC)), col)),
                _ld(b, m_lds, row, col, dtype=F32, n=4),
                4,
            )

    # =================================================================
    # 7a. Aqk out, then Kt on every wave
    # =================================================================
    n_vec_cc = (C * C) // 8
    for i in range((n_vec_cc + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_cc), vidx)):
            off = b.mul(vidx, b.const_i32(8))
            row = b.div(off, b.const_i32(C))
            col = b.mod(off, b.const_i32(C))
            vals = [
                lds_get(qk_lds, [row, b.add(col, b.const_i32(j))]) for j in range(8)
            ]
            sink.aqk(ctx, ch, off, row, col, vals)
    _emit_kt_all_waves(ctx, ch, sink)


# ---------------------------------------------------------------------
# half B: phases 6-7
# ---------------------------------------------------------------------


def _emit_prep_solve(ctx: _ChunkCtx, tile, tp_ptr, sink) -> None:
    """``A = (I + T')^-1 Diag(beta)`` for the chunk indexed by ``tile``.

    Stages ``T'`` back from HBM (fp32 for the substitution, bf16 for the rank
    update), rebuilds the right-hand side from ``beta_ptr``, then runs the same
    blocked forward substitution the single kernel runs -- generalized so the
    rank update tiles a ``C x C`` product with a ``solve_atom.m x solve_atom.n``
    atom instead of assuming one covers the whole chunk. At ``C=32`` that is one
    panel and the emitted schedule matches the single kernel's; at ``C=64`` a
    block's rows sit inside one row panel, so only that panel row is computed --
    two ``32x32`` panels per block step, not four.
    """
    b, spec = ctx.b, ctx.spec
    C, BLOCK, ELEM = ctx.C, ctx.BLOCK, ctx.ELEM
    PC, PCB = ctx.PC, ctx.PCB
    tid, lane = ctx.tid, ctx.lane
    m_lds, a_lds = ctx.m_lds, ctx.a_lds
    tb_lds, zs_lds = ctx.tb_lds, ctx.zs_lds
    beta_lds = ctx.beta_lds
    lds_get, lds_put8 = ctx.lds_get, ctx.lds_put8
    raw = ctx.raw

    solve_atom = _solve_atom(C)
    solve_lane_m = b.mod(lane, b.const_i32(solve_atom.m))
    solve_frag_k_off = b.mul(
        b.div(lane, b.const_i32(solve_atom.m)),
        b.const_i32(solve_atom.a_per_lane),
    )
    ch = _ChunkOffsets(ctx, tile)

    # =================================================================
    # 6a. stage beta and T'
    # =================================================================
    # beta is loaded on every thread against a clamped index and only stored
    # under ``tid < C``, the same shape the single kernel's staging uses.
    bcol = b.select(b.cmp_gt(b.const_i32(C), tid), tid, b.const_i32(C - 1))
    if raw is not None:
        beta = b.global_load_f32(ctx.beta_ptr, raw.beta_off(tile, bcol))
    else:
        beta = b.global_load_f32(ctx.beta_ptr, b.add(ch.c, bcol))
    if spec.fuse_beta_sigmoid and raw is not None:
        beta = _sigmoid_via_exp2(b, beta)
    with b.scf_if(b.cmp_gt(b.const_i32(C), tid)):
        _st(b, beta_lds, tid, value=beta, n=1)

    tp_base = b.mul(tile, b.const_i32(C * PC))
    n_vec_tp = (C * C) // 8
    for i in range((n_vec_tp + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_tp), vidx)):
            off = b.mul(vidx, b.const_i32(8))
            row = b.div(off, b.const_i32(C))
            col = b.mod(off, b.const_i32(C))
            gidx = b.add(tp_base, b.add(b.mul(row, b.const_i32(PC)), col))
            vals = []
            for h in range(2):
                v4 = b.global_load_vN(
                    tp_ptr, b.add(gidx, b.const_i32(4 * h)), F32, 4
                )
                _st(b, m_lds, row, b.add(col, b.const_i32(4 * h)), value=v4, n=4)
                vals += [b.vec_extract(v4, j) for j in range(4)]
            lds_put8(tb_lds, row, col, vals)

    # ``zs`` accumulates the solved columns for the rank update and must read as
    # zero for rows not yet solved, so the unsolved part contributes nothing.
    zs_zero_cols = PCB if C < solve_atom.k else C
    n_vec_zs = (C * zs_zero_cols) // 8
    zero8 = b.vec_pack([b.cast_f32_to(b.const_f32(0.0), ELEM)] * 8, ELEM)
    for i in range((n_vec_zs + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_zs), vidx)):
            zoff = b.mul(vidx, b.const_i32(8))
            _st(
                b,
                zs_lds,
                b.div(zoff, b.const_i32(zs_zero_cols)),
                b.mod(zoff, b.const_i32(zs_zero_cols)),
                value=zero8,
                n=8,
            )
    # The C=16 solve contracts over a K=32 atom. Keep only the valid lower half
    # of T'; the padded columns must read as exact zero.
    if PCB > C:
        n_pad = (C * (PCB - C)) // 8
        for i in range((n_pad + BLOCK - 1) // BLOCK):
            vidx = b.add(tid, b.const_i32(i * BLOCK))
            with b.scf_if(b.cmp_gt(b.const_i32(n_pad), vidx)):
                poff = b.mul(vidx, b.const_i32(8))
                _st(
                    b,
                    tb_lds,
                    b.div(poff, b.const_i32(PCB - C)),
                    b.add(b.const_i32(C), b.mod(poff, b.const_i32(PCB - C))),
                    value=zero8,
                    n=8,
                )
    b.sync_lds_only()

    # =================================================================
    # 6b. seed the right-hand side, RHS = Diag(beta)
    # =================================================================
    # The substitution reads its starting value straight out of ``a_mat``, so it
    # is seeded with the right-hand side here and each block overwrites its own
    # rows with (RHS - rank update). The single kernel folded this into the
    # phase-5 writer loop; carrying the seeded tile across the kernel boundary
    # instead would cost half A the 17,408 B it cannot spare at C=64.
    n_vec_a = (C * C) // 4
    for i in range((n_vec_a + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_a), vidx)):
            off = b.mul(vidx, b.const_i32(4))
            row = b.div(off, b.const_i32(C))
            col = b.mod(off, b.const_i32(C))
            bet = lds_get(beta_lds, [row])
            _st(
                b,
                a_lds,
                row,
                col,
                value=b.vec_pack(
                    [
                        b.select(
                            b.cmp_eq(row, b.add(col, b.const_i32(j))),
                            bet,
                            b.const_f32(0.0),
                        )
                        for j in range(4)
                    ],
                    F32,
                ),
                n=4,
            )
    b.sync_lds_only()

    # =================================================================
    # 6c. A = (I + T')^-1 Diag(beta) by blocked forward substitution
    # =================================================================
    # Per block: rank-update the block's rows against every already-solved row
    # (a matmul, issued on MFMA), then substitute within the block (scalar, and
    # the only irreducibly serial part). The whole loop runs on wave 0 alone, so
    # the LDS hand-offs between the two halves need no s_barrier -- they are
    # ordered by the wave's own lgkmcnt.
    BS = spec.tile.solve_block
    NB = C // BS
    ks_solve = (C + solve_atom.k - 1) // solve_atom.k
    n_panels = C // solve_atom.n
    blocks_per_panel = min(C, solve_atom.m) // BS
    with b.scf_if(b.cmp_gt(b.const_i32(64), tid)):
        for bi in range(NB):
            if bi > 0:
                # The previous block wrote its solved rows into zs, and this
                # rank update reads them at a row another lane wrote. Being on
                # one wave orders the two only once the write has retired, so
                # drain lgkmcnt explicitly -- cheaper than an s_barrier, and
                # correctness does not survive without it once blocks are
                # adjacent.
                b.s_waitcnt(lgkmcnt=0)
                # U = T' @ Zs. Rows outside this block and columns of
                # already-solved-but-irrelevant rows cost nothing to include:
                # Zs is zero wherever a row is unsolved, so the extra lanes of
                # the product are exact zeros. Only the row panel holding this
                # block is computed; the block sits wholly inside one (checked
                # by the validator), so the others would be discarded anyway.
                p_row = (bi * BS) // solve_atom.m
                bl = bi - p_row * blocks_per_panel
                row_base = b.const_i32(p_row * solve_atom.m)
                for p_col in range(n_panels):
                    col_base = b.const_i32(p_col * solve_atom.n)
                    accu = solve_atom.zero_acc(b)
                    for ks in range(ks_solve):
                        kb = b.add(b.const_i32(ks * solve_atom.k), solve_frag_k_off)
                        accu = solve_atom.emit(
                            b,
                            _ld(
                                b,
                                tb_lds,
                                b.add(row_base, solve_lane_m),
                                kb,
                                dtype=ELEM,
                                n=8,
                            ),
                            _ld(
                                b,
                                zs_lds,
                                b.add(col_base, solve_lane_m),
                                kb,
                                dtype=ELEM,
                                n=8,
                            ),
                            accu,
                        )
                    # Slots [4*bl*t, 4*(bl+1)*t) are exactly this block's rows
                    # within the panel, so the update folds straight into
                    # a_mat's seeded right-hand side.
                    if solve_atom.m == 32:
                        slots = range(bl * 4 * (BS // 8), (bl + 1) * 4 * (BS // 8))
                        for i in slots:
                            row, col = solve_atom.lane_to_output(b, lane, i)
                            row = b.add(row_base, row)
                            col = b.add(col_base, col)
                            _st(
                                b,
                                a_lds,
                                row,
                                col,
                                value=b.fsub(
                                    lds_get(a_lds, [row, col]),
                                    b.vec_extract(accu, i),
                                ),
                                n=1,
                            )
                    else:
                        lo = p_row * solve_atom.m + bl * BS
                        for i in range(solve_atom.c_per_lane):
                            row, col = solve_atom.lane_to_output(b, lane, i)
                            row = b.add(row_base, row)
                            col = b.add(col_base, col)
                            with b.scf_if(b.cmp_ge(row, b.const_i32(lo))):
                                with b.scf_if(b.cmp_lt(row, b.const_i32(lo + BS))):
                                    _st(
                                        b,
                                        a_lds,
                                        row,
                                        col,
                                        value=b.fsub(
                                            lds_get(a_lds, [row, col]),
                                            b.vec_extract(accu, i),
                                        ),
                                        n=1,
                                    )
                # Same hand-off in the other direction: the substitution below
                # reads rows this loop just wrote from a different lane.
                b.s_waitcnt(lgkmcnt=0)

            with b.scf_if(b.cmp_gt(b.const_i32(C), lane)):
                zblk = []
                for r in range(bi * BS, (bi + 1) * BS):
                    cr = b.const_i32(r)
                    val = lds_get(a_lds, [cr, lane])
                    for j in range(bi * BS, r):
                        val = b.fsub(
                            val,
                            b.fmul(
                                lds_get(m_lds, [cr, b.const_i32(j)]),
                                zblk[j - bi * BS],
                            ),
                        )
                    zblk.append(val)
                    _st(b, a_lds, cr, lane, value=val, n=1)
                # Transposed, so a thread's whole solved block is contiguous and
                # goes out as one ds_write_b128 -- and lands in the (n, k) order
                # the next rank update's B operand wants.
                if bi + 1 < NB:
                    for h in range(BS // 8):
                        lds_put8(
                            zs_lds,
                            lane,
                            b.const_i32(bi * BS + h * 8),
                            zblk[h * 8 : h * 8 + 8],
                        )
    b.sync_lds_only()

    # =================================================================
    # 7b. A out, 128-bit stores
    # =================================================================
    n_vec_cc = (C * C) // 8
    for i in range((n_vec_cc + BLOCK - 1) // BLOCK):
        vidx = b.add(tid, b.const_i32(i * BLOCK))
        with b.scf_if(b.cmp_gt(b.const_i32(n_vec_cc), vidx)):
            off = b.mul(vidx, b.const_i32(8))
            row = b.div(off, b.const_i32(C))
            col = b.mod(off, b.const_i32(C))
            vals = [lds_get(a_lds, [row, b.add(col, b.const_i32(j))]) for j in range(8)]
            sink.a(ctx, ch, off, row, col, vals)


# ---------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------


def build_kda_chunk_prep_tiles(
    spec: KdaChunkPrepTilesSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for half A of the split prep.

    Kernel signature::

        (q, k: ptr<bf16>,      # [NT, C * DK] or raw [B,T,H,D]
         g:    ptr<f32>,       # [NT, C * DK] per-channel log decay, or raw bf16
         beta: ptr<f32>,       # [NT, C]
         gk_out, gq_out, aqk_out, kt_out: ptr<bf16>,
         dec_out: ptr<f32>,    # [NT, DK]
         tp_out:  ptr<f32>,    # [NT, C, C + pad_c]  intermediate T'
         scale: f32)

    Raw mode adds ``a_log``, ``dt_bias``, and ``batch``/``heads``/``tseq``/``nc``.

    Grid ``(NT, 1, 1)`` where ``NT = BH * NC``; block ``(block_size, 1, 1)``.
    """
    ok, why = is_valid_prep_tiles_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid kda_chunk_prep_tiles spec for {arch}: {why}")

    ELEM = _DTYPE_IR[spec.dtype]
    t = spec.tile
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = t.block_size
    if t.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (t.waves_per_eu, t.waves_per_eu)

    q_ptr = b.param("q_ptr", PtrType(ELEM, "global"), readonly=True, align=16)
    k_ptr = b.param("k_ptr", PtrType(ELEM, "global"), readonly=True, align=16)
    g_elem = ELEM if spec.raw_inputs else F32
    g_ptr = b.param("g_ptr", PtrType(g_elem, "global"), readonly=True, align=16)
    beta_ptr = b.param("beta_ptr", PtrType(F32, "global"), readonly=True, align=4)
    gk_ptr = b.param("gk_ptr", PtrType(ELEM, "global"), writeonly=True, align=16)
    gq_ptr = b.param("gq_ptr", PtrType(ELEM, "global"), writeonly=True, align=16)
    aqk_ptr = b.param("aqk_ptr", PtrType(ELEM, "global"), writeonly=True, align=16)
    kt_ptr = b.param("kt_ptr", PtrType(ELEM, "global"), writeonly=True, align=16)
    dec_ptr = b.param("dec_ptr", PtrType(F32, "global"), writeonly=True, align=16)
    tp_ptr = b.param("tp_ptr", PtrType(F32, "global"), writeonly=True, align=16)
    scale = b.param("scale", F32)

    raw = None
    if spec.raw_inputs:
        a_log_ptr = b.param("a_log_ptr", PtrType(F32, "global"), readonly=True, align=4)
        dt_bias_ptr = b.param(
            "dt_bias_ptr", PtrType(F32, "global"), readonly=True, align=4
        )
        b.param("batch", I32)
        heads = b.param("heads", I32)
        tseq = b.param("tseq", I32)
        nc = b.param("nc", I32)
        raw = _RawTokenAddr(
            b,
            heads=heads,
            tseq=tseq,
            nc=nc,
            chunk=t.chunk,
            dk=spec.head_k,
            a_log=a_log_ptr,
            dt_bias=dt_bias_ptr,
            kv_group=spec.kv_group,
        )

    ctx = _PrepTilesCtx(b, spec, (q_ptr, k_ptr, g_ptr, beta_ptr, scale, raw))
    sink = _TilesSink(gk_ptr, gq_ptr, aqk_ptr, kt_ptr, dec_ptr)
    _emit_prep_tiles(ctx, b.block_id_x(), sink, tp_ptr)

    b.ret()
    return b.kernel


def build_kda_chunk_prep_solve(
    spec: KdaChunkPrepSolveSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR for half B of the split prep.

    Kernel signature::

        (tp_ptr:   ptr<f32>,   # [NT, C, C + pad_c]  T' from half A
         beta_ptr: ptr<f32>,   # [NT, C] or raw [B,T,H]
         a_ptr:    ptr<bf16>,  # [NT, C * C]
         )

    Raw mode adds ``batch``/``heads``/``tseq``/``nc`` for the token-major beta
    addressing (``batch`` is carried for a uniform host argument dict; the
    offset arithmetic does not read it, exactly as in the single kernel).

    Grid ``(NT, 1, 1)``; block ``(block_size, 1, 1)``.
    """
    ok, why = is_valid_prep_solve_spec(spec, arch=arch)
    if not ok:
        raise ValueError(f"invalid kda_chunk_prep_solve spec for {arch}: {why}")

    ELEM = _DTYPE_IR[spec.dtype]
    t = spec.tile
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = t.block_size
    if t.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (t.waves_per_eu, t.waves_per_eu)

    tp_ptr = b.param("tp_ptr", PtrType(F32, "global"), readonly=True, align=16)
    beta_ptr = b.param("beta_ptr", PtrType(F32, "global"), readonly=True, align=4)
    a_ptr = b.param("a_ptr", PtrType(ELEM, "global"), writeonly=True, align=16)

    raw = None
    if spec.raw_inputs:
        b.param("batch", I32)
        heads = b.param("heads", I32)
        tseq = b.param("tseq", I32)
        nc = b.param("nc", I32)
        raw = _RawTokenAddr(
            b,
            heads=heads,
            tseq=tseq,
            nc=nc,
            chunk=t.chunk,
            dk=spec.head_k,
            kv_group=spec.kv_group,
        )

    ctx = _PrepSolveCtx(b, spec, (None, None, None, beta_ptr, None, raw))
    sink = _GlobalTileSink(a_ptr, None, None, None, None, None)
    _emit_prep_solve(ctx, b.block_id_x(), tp_ptr, sink)

    b.ret()
    return b.kernel


# ---------------------------------------------------------------------
# grid + signature
# ---------------------------------------------------------------------


def kda_chunk_prep_tiles_grid(spec, num_tiles: int) -> Tuple[int, int, int]:
    """One workgroup per chunk. ``num_tiles = BH * NC``."""
    return (int(num_tiles), 1, 1)


kda_chunk_prep_solve_grid = kda_chunk_prep_tiles_grid


def kda_chunk_prep_tiles_signature(spec: KdaChunkPrepTilesSpec):
    sb = (
        SignatureBuilder()
        .ptr("q_ptr", spec.dtype)
        .ptr("k_ptr", spec.dtype)
        .ptr("g_ptr", "bf16" if spec.raw_inputs else "f32")
        .ptr("beta_ptr", "f32")
        .ptr("gk_ptr", spec.dtype)
        .ptr("gq_ptr", spec.dtype)
        .ptr("aqk_ptr", spec.dtype)
        .ptr("kt_ptr", spec.dtype)
        .ptr("dec_ptr", "f32")
        .ptr("tp_ptr", "f32")
        .scalar("scale", "f32")
    )
    if spec.raw_inputs:
        sb = (
            sb.ptr("a_log_ptr", "f32")
            .ptr("dt_bias_ptr", "f32")
            .scalar("batch", "i32")
            .scalar("heads", "i32")
            .scalar("tseq", "i32")
            .scalar("nc", "i32")
        )
    return sb.build()


def kda_chunk_prep_solve_signature(spec: KdaChunkPrepSolveSpec):
    sb = (
        SignatureBuilder()
        .ptr("tp_ptr", "f32")
        .ptr("beta_ptr", "f32")
        .ptr("a_ptr", spec.dtype)
    )
    if spec.raw_inputs:
        sb = (
            sb.scalar("batch", "i32")
            .scalar("heads", "i32")
            .scalar("tseq", "i32")
            .scalar("nc", "i32")
        )
    return sb.build()


__all__ = [
    "KDA_C64_CHUNK_SIZES",
    "KdaChunkPrepSolveSpec",
    "KdaChunkPrepTilesSpec",
    "KdaTileSpec",
    "build_kda_chunk_prep_solve",
    "build_kda_chunk_prep_tiles",
    "is_valid_prep_solve_spec",
    "is_valid_prep_tiles_spec",
    "kda_chunk_prep_solve_grid",
    "kda_chunk_prep_solve_signature",
    "kda_chunk_prep_tiles_grid",
    "kda_chunk_prep_tiles_signature",
    "split_prep_specs",
]
