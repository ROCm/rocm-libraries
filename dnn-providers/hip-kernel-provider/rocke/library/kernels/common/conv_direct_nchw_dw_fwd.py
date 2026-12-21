# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW depthwise forward direct convolution (gfx950, VALU, stride 1/2).

Depthwise (``groups == C``, one input and one output channel per group) in
NCHW: every ``(n, c)`` plane of ``X`` and ``Y`` is contiguous, so the
convolution is a 2-D stencil per plane with that channel's ``KH x KW`` taps.
There is no channel reduction for an MFMA to do; the kernel is scalar FMA
(fp32 accumulate) and, at the corpus shapes, memory bound.
The opt-in ``mfma`` path (stride 1) instead runs the stencil as dense MFMAs
against a banded (Toeplitz) filter matrix, one per filter row and 16 x 16
output sub-tile (:func:`_build_mfma_body`).

AOT-buildable like the other native-NCHW families (variant
``"direct_nchw_dw_fwd"`` in ``kernels/conv/direct_variants.py`` /
``kernels/conv/direct_aot_jobs.py``), not dispatch-wired. The C++ mirror is
``library/cpp/instances/common/conv_direct_nchw_dw.cpp`` (parity pair
``library/tests/parity/conv_direct_nchw_dw_emit.{py,c}``).

* **Work split**: a workgroup owns ``planes`` consecutive ``(n, c)`` planes
  (plane index ``n * C + c``) and one ``tile_h x tile_w`` output tile of
  each; the 1-D grid walks the tiles of a plane group fastest, so the
  workgroups that share a halo run together. A thread computes ``rows x
  vec`` outputs (``vec`` consecutive columns of ``rows`` consecutive rows).
* **Staging**: the input window of every plane, ``(tile_h-1)*S + KH`` rows of
  ``(tile_w-1)*S + KW`` columns from input row ``oy0*S - PAD`` and column
  ``ox0*S - PAD_W``, is loaded element by element (16-bit buffer loads,
  coalesced along ``w``), widened to fp32 and written to LDS (``[plane][row]
  [col]``, row stride :attr:`DirectNchwDwFwdSpec.row_stride`). Every element
  outside the image -- the padding, the right / bottom edge, a plane past
  ``N * C`` -- takes the out-of-bounds offset and reads zero, so the window
  is exact for any extent, padding and alignment (no ``W % 8`` rule, no tail
  binaries). The window's columns are cut into at most two segments
  (:func:`_col_segments`: a power-of-two body and the halo remainder), each
  with its own lane mapping, so the halo columns do not cost a whole load
  pass per row.
* **Taps**: the plane's channel taps are staged in LDS too (fp32, ``KH*KW``
  padded to a multiple of 4 per plane) and read into registers once.
* **Compute**: per window row the thread reads its ``(vec-1)*S + KW``
  columns as 16-byte LDS reads and runs every tap of the filter row that
  lands on each of its output rows. The row stride is chosen to keep those
  reads bank-conflict free (:func:`read_conflict_ways`).
* **Epilogue**: one masked 16-bit store per output (any ``Wo``).

Kernargs: the direct-conv forward ABI (:func:`emit_direct_params`), ``A`` = X
(NCHW), ``B`` = W (``[C][1][KH][KW]``, torch's KCYX as is), ``D`` = Y (NCHW);
launch values from ``ConvArgs.from_problem(problem, direction="fwd")``. Batch,
channels and extents are runtime (``p_N``, ``p_total_c``, ``p_Hi`` / ``p_Wi``,
``p_Ho`` / ``p_Wo``); the filter, stride and paddings are baked.

The depthwise dgrad (:mod:`kernels.common.conv_direct_nchw_dw_bwd`) is this
builder with the gather index math of :class:`DirectNchwDwFwdSpec` 's dgrad
subclass (the window is staged from dY, every dX pixel gathers the taps of
its stride phase); its wgrad reuses the window staging (:func:`_stage_window`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar, List, Tuple

from rocke.core.ir import F32, I32, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _io_type,
    _mfma,
    _scalar_load,
    _scalar_store,
    emit_direct_params,
)
from kernels.common.conv_direct_nchw_common import (
    DTYPES,
    OOB_BASE,
    launch_arch_reason,
    mma_reason,
)

_V = 4  # fp32 elements of one 16-byte LDS read
_MAX_TAPS = 128  # taps held in registers per thread
_MAX_ACC = 64  # accumulators per thread
_D2_VW = 8  # halves per staging vector of the dot2 path (16 bytes)
# Arches whose backend selects llvm.amdgcn.fdot2 for bf16 (v_dot2c_f32_bf16).
_DOT2_BF16_ARCHES = ("gfx950",)


def _pow2_ceil(x: int) -> int:
    v = 1
    while v < x:
        v *= 2
    return v


def _col_segments(width: int, wave: int) -> Tuple[Tuple[int, int, int], ...]:
    """The window's columns as ``(start, width, lanes per row)`` segments.

    The body is the widest multiple of the wave (or, below a wave, the widest
    power of two) that fits; the remainder (the halo) gets a power-of-two lane
    count of its own, so its few columns of many rows share one load.
    """
    if width >= wave:
        body = width - width % wave
    else:
        body = 1
        while body * 2 <= width:
            body *= 2
    segs = [(0, body, min(wave, body))]
    rest = width - body
    if rest:
        segs.append((body, rest, _pow2_ceil(rest)))
    return tuple(segs)


@dataclass(frozen=True)
class DirectNchwDwFwdSpec:
    """One native-NCHW depthwise forward configuration.

    ``tile_h x tile_w`` outputs of ``planes`` planes per workgroup; ``rows x
    vec`` outputs per thread.
    """

    problem: DirectConvProblem
    name: str = "conv_direct_nchw_dw_fwd"

    tile_h: int = 16
    tile_w: int = 32
    rows: int = 2
    vec: int = 4
    planes: int = 4
    wave_size: int = 64
    waves_per_eu: int = 0
    # Opt-in packed path (see _build_dot2_body): the window is staged as
    # 16-bit pairs with whole-vector loads and the taps are accumulated two
    # at a time with v_dot2c_f32_{f16,bf16}.
    dot2: bool = False
    # Opt-in Toeplitz MFMA path (stride 1, see _build_mfma_body): one wave
    # per plane and ``rows`` waves per plane, 16 x 16 output sub-tiles, each
    # filter row one v_mfma_f32_16x16x32 against a banded filter matrix.
    mfma: bool = False

    # The depthwise dgrad subclass flips this (gather index math, dY window).
    dgrad: ClassVar[bool] = False

    # ---- derived ----------------------------------------------------------

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def threads_per_row(self) -> int:
        return self.tile_w // self.vec

    @property
    def threads_per_plane(self) -> int:
        if self.mfma:
            return self.rows * self.wave_size
        return (self.tile_h // self.rows) * self.threads_per_row

    @property
    def threads_per_block(self) -> int:
        return self.planes * self.threads_per_plane

    @property
    def n_waves(self) -> int:
        return self.threads_per_block // self.wave_size

    @property
    def win_h(self) -> int:
        return (self.tile_h - 1) * self.S + self.problem.KH

    @property
    def win_w(self) -> int:
        return (self.tile_w - 1) * self.S + self.problem.KW

    @property
    def seg(self) -> int:
        """Window columns one thread reads per row."""
        return (self.vec - 1) * self.S + self.problem.KW

    @property
    def x_row_step(self) -> int:
        """Window rows between two vertically adjacent threads."""
        return self.rows * self.S

    @property
    def x_col_step(self) -> int:
        """Window columns between two horizontally adjacent threads."""
        return self.vec * self.S

    @property
    def thread_rows(self) -> int:
        """Window rows one thread reads."""
        return (self.rows - 1) * self.S + self.problem.KH

    @property
    def out_hw(self) -> Tuple[int, int]:
        """Extents of the tensor the tiles cover (the kernel's output)."""
        return self.problem.Ho, self.problem.Wo

    @property
    def seg_reads(self) -> int:
        return ceil_div(self.seg, _V)

    @property
    def row_tasks(self) -> int:
        return self.planes * self.win_h

    @property
    def taps(self) -> int:
        return self.problem.KH * self.problem.KW

    @property
    def w_stride(self) -> int:
        return ceil_div(self.taps, _V) * _V

    @property
    def row_stride(self) -> int:
        """LDS fp32 elements per window row: wide enough for the last
        thread's 16-byte reads, then the conflict-free choice (mod 64)."""
        return _row_stride(self)

    @property
    def lds_x_elems(self) -> int:
        # + one 16-byte dump slot for the staging lanes past a row.
        return self.row_tasks * self.row_stride + _V

    @property
    def lds_w_elems(self) -> int:
        return self.planes * self.w_stride + _V

    @property
    def lds_bytes(self) -> int:
        if self.mfma:
            return 2 * (self.mf_lds_x_halves + self.mf_lds_w_halves)
        if self.dot2:
            return 2 * self.d2_lds_x_halves + 4 * self.lds_w_elems
        return 4 * (self.lds_x_elems + self.lds_w_elems)

    # ---- dot2 path (16-bit window, see _build_dot2_body) ---------------------

    @property
    def d2_sh(self) -> int:
        """Columns between the 8-aligned image column the staged window
        starts at and the tile's first window column (a build-time constant:
        the tile origin advances in multiples of 8 columns)."""
        p = self.problem
        if self.dgrad:
            return self.win_x0 % _D2_VW
        return (-p.PAD_W) % _D2_VW

    @property
    def d2_rw(self) -> int:
        """Halves per LDS read of a thread's row segment (8 or 4)."""
        return 8 if self.x_col_step % 8 == 0 else 4

    @property
    def d2_r0(self) -> int:
        return self.d2_sh % self.d2_rw

    @property
    def d2_reads(self) -> int:
        """LDS reads per window row: the segment plus the zero-tap partner."""
        return ceil_div(self.d2_r0 + self.seg + 1, self.d2_rw)

    @property
    def d2_stage_w(self) -> int:
        """Staged halves per window row (whole 8-column vectors)."""
        return ceil_div(self.d2_sh + self.win_w + 1, _D2_VW) * _D2_VW

    @property
    def d2_row_stride(self) -> int:
        return _d2_row_stride(self)

    @property
    def d2_lds_x_halves(self) -> int:
        # + slack for the last row's over-read and one 16-byte dump slot.
        return self.row_tasks * self.d2_row_stride + 2 * _D2_VW + 8

    # ---- Toeplitz MFMA path (see _build_mfma_body) ----------------------------

    @property
    def mf_stage_w(self) -> int:
        """Staged halves per window row: the last sub-tile's 32-column
        chunks end at column tile_w + 15 (from the 8-aligned start)."""
        return ceil_div(max(self.tile_w + 16, self.d2_sh + self.win_w), _D2_VW) * _D2_VW

    @property
    def mf_row_stride(self) -> int:
        """Row stride in halves, an odd multiple of 8: the 16 rows one
        16-byte read phase touches land on distinct bank groups."""
        w = self.mf_stage_w
        return w if w % 16 == 8 else w + 8

    @property
    def mf_lds_x_halves(self) -> int:
        return self.row_tasks * self.mf_row_stride + 2 * _D2_VW

    @property
    def mf_lds_w_halves(self) -> int:
        return self.planes * self.problem.KH * 64

    @property
    def acc_vgprs(self) -> int:
        return self.rows * self.vec

    # Host-side contract shared with the native-NCHW forward (harness / plan).
    @property
    def weight_c_align(self) -> int:
        return 1

    @property
    def split_c(self) -> int:
        return 1

    @property
    def workspace_bytes(self) -> int:
        return 0

    def grid(self) -> Tuple[int, int, int]:
        p = self.problem
        oh, ow = self.out_hw
        n = (
            ceil_div(ow, self.tile_w)
            * ceil_div(oh, self.tile_h)
            * ceil_div(p.N * p.total_c, self.planes)
        )
        return (n, 1, 1)

    def launch_geometry(self):
        return self.grid(), (self.threads_per_block, 1, 1)

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}s{p.stride}p{p.PAD}"
            + (f"q{p.PAD_W}" if p.PAD_W != p.PAD else ""),
            f"t{self.tile_h}x{self.tile_w}",
            f"r{self.rows}v{self.vec}",
            f"pl{self.planes}",
            f"wpe{self.waves_per_eu}" if self.waves_per_eu else "",
            "bf16" if p.dtype == "bf16" else "",
            "d2" if self.dot2 else "",
            "mf" if self.mfma else "",
        )

    def _validate_mfma(self) -> None:
        p = self.problem
        if self.wave_size != 64:
            raise ValueError("mfma: the 16x16x32 lane mapping assumes wave64")
        if self.S != 1:
            raise ValueError("mfma: stride 1 only")
        if self.vec != 4:
            raise ValueError("mfma: vec must be 4 (the 4 output columns of a lane)")
        if self.tile_w % 16 or self.tile_h % (16 * self.rows):
            raise ValueError("mfma: tile_w a multiple of 16, tile_h of 16 * rows")
        if self.d2_sh + 15 + p.KW - 1 >= 32:
            raise ValueError("mfma: a filter row must fit one 32-column chunk run")
        if p.KH > 16 or p.KW > 16:
            raise ValueError("mfma: filter too large")
        # At stride 1 (the only stride MFMA takes) the dgrad window always starts at
        # the flipped filter: an invariant, not a refusal.
        assert not self.dgrad or (
            p.PAD - self.win_y0 == p.KH - 1 and p.PAD_W - self.win_x0 == p.KW - 1
        ), "mfma: dgrad window must start at the flipped filter"

    def validate(self) -> None:
        p = self.problem
        if p.dtype not in DTYPES:
            raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
        if p.cpg != 1 or p.kpg != 1:
            raise ValueError(
                f"depthwise (1 input and 1 output channel per group) only "
                f"(cpg {p.cpg}, kpg {p.kpg})"
            )
        if p.is_dilated:
            raise ValueError("dilation is not supported")
        if p.stride not in (1, 2):
            raise ValueError(f"stride {p.stride} not supported (1 or 2)")
        if p.PAD < 0 or p.PAD_W < 0:
            raise ValueError("negative padding")
        if p.Ho < 1 or p.Wo < 1:
            raise ValueError("empty output")
        if self.rows not in (1, 2, 4):
            raise ValueError("rows must be 1, 2 or 4")
        if self.mfma:
            self._validate_mfma()
        elif self.vec not in (4, 8):
            raise ValueError("vec must be 4 or 8 (whole 16-byte LDS reads)")
        if self.mfma and self.dot2:
            raise ValueError("mfma and dot2 are exclusive")
        if self.tile_h < 1 or self.tile_h % self.rows:
            raise ValueError("tile_h must be a positive multiple of rows")
        if self.tile_w < 1 or self.tile_w % self.vec:
            raise ValueError("tile_w must be a positive multiple of vec")
        if self.planes < 1:
            raise ValueError("planes must be >= 1")
        if self.threads_per_block % self.wave_size:
            raise ValueError("threads per block must be whole waves")
        if self.threads_per_block > 1024:
            raise ValueError("too many threads")
        if self.waves_per_eu < 0:
            raise ValueError("waves_per_eu must be >= 0")
        if self.taps > _MAX_TAPS:
            raise ValueError(f"{self.taps} taps exceed {_MAX_TAPS} registers")
        if self.acc_vgprs > _MAX_ACC and not self.mfma:
            raise ValueError(f"{self.acc_vgprs} accumulators exceed {_MAX_ACC}")
        if self.dot2:
            step = self.tile_w // self.S if self.dgrad else self.tile_w * self.S
            if step % _D2_VW:
                raise ValueError("dot2: the tile origin must advance by 8 columns")
            if self.x_col_step % 4:
                raise ValueError("dot2: thread column step must be a multiple of 4")
        eb = 2
        big = max(
            eb * p.N * p.total_c * p.H * p.W,
            eb * p.N * p.total_c * p.Ho * p.Wo,
            eb * p.total_c * self.taps,
        )
        if big > OOB_BASE:
            raise ValueError("tensors must fit below the masked-access offset")


def is_valid_direct_nchw_dw_fwd_spec(spec: DirectNchwDwFwdSpec, arch: str = "gfx950"):
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
        spec.validate()
        if spec.mfma:
            # The Toeplitz path's 16x16x32 atom, from the arch's MMA catalog.
            why = mma_reason(target, arch, "16x16x32", 16, 32, spec.problem.dtype)
            if why:
                return False, why
        if spec.dot2 and spec.problem.dtype == "bf16" and arch not in _DOT2_BF16_ARCHES:
            return False, f"dot2: no bf16 dot2 on {arch}"
        why = launch_arch_reason(
            target, spec.wave_size, spec.threads_per_block, spec.lds_bytes
        )
        if why:
            return False, why
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


# ---------------------------------------------------------------------------
# LDS bank-conflict model of the window reads (gfx950 ds_read_b128)
# ---------------------------------------------------------------------------


def _read_ways(spec: DirectNchwDwFwdSpec, rs: int) -> int:
    """Worst bank-conflict degree of the first 16-byte window read at row
    stride ``rs``: 16-lane phases, distinct addresses that agree modulo 256
    bytes conflict (as conv_direct_nchw_fwd.x_read_conflict_ways)."""
    tpp, tpr = spec.threads_per_plane, spec.threads_per_row
    worst = 1
    for w in range(spec.n_waves):
        groups = {}
        for lane in range(spec.wave_size):
            tid = w * spec.wave_size + lane
            pl, rem = divmod(tid, tpp)
            ty, tx = divmod(rem, tpr)
            e = (pl * spec.win_h + ty * spec.x_row_step) * rs + tx * spec.x_col_step
            addr = 4 * e
            groups.setdefault((lane // 16, addr % 256), set()).add(addr)
        worst = max(worst, max(len(v) for v in groups.values()))
    return worst


@lru_cache(maxsize=None)
def _row_stride_cached(key) -> int:
    spec = key
    last = (spec.threads_per_row - 1) * spec.x_col_step
    base = ceil_div(last, _V) * _V + _V * spec.seg_reads
    best = None
    for rs in range(base, base + 64, _V):
        k = (_read_ways(spec, rs), rs)
        if best is None or k < best:
            best = k
    return best[1]


def _row_stride(spec: DirectNchwDwFwdSpec) -> int:
    return _row_stride_cached(spec)


def _d2_read_ways(spec: DirectNchwDwFwdSpec, rs: int) -> int:
    """Worst bank-conflict degree of the dot2 path's first segment read
    (ds_read_b64 / b128 of 16-bit pairs) at row stride ``rs`` halves:
    distinct dwords per bank within a 32-lane (b64) or 16-lane (b128)
    phase."""
    tpp, tpr = spec.threads_per_plane, spec.threads_per_row
    rw = spec.d2_rw
    phase = 32 if rw == 4 else 16
    off = spec.d2_sh - spec.d2_r0
    worst = 1
    for w in range(spec.n_waves):
        banks = {}
        for lane in range(spec.wave_size):
            tid = w * spec.wave_size + lane
            pl, rem = divmod(tid, tpp)
            ty, tx = divmod(rem, tpr)
            e = (
                (pl * spec.win_h + ty * spec.x_row_step) * rs
                + tx * spec.x_col_step
                + off
            )
            for d in range(rw // 2):
                dw = e // 2 + d
                banks.setdefault((lane // phase, dw % 64), set()).add(dw)
        worst = max(worst, max(len(v) for v in banks.values()))
    return worst


@lru_cache(maxsize=None)
def _d2_row_stride(spec) -> int:
    tpr, xcs = spec.threads_per_row, spec.x_col_step
    need = (tpr - 1) * xcs + spec.d2_sh - spec.d2_r0 + spec.d2_reads * spec.d2_rw
    base = ceil_div(max(spec.d2_stage_w, need), _D2_VW) * _D2_VW
    best = None
    for rs in range(base, base + 128, _D2_VW):
        k = (_d2_read_ways(spec, rs), rs)
        if best is None or k < best:
            best = k
    return best[1]


def read_conflict_ways(spec: DirectNchwDwFwdSpec) -> int:
    """Modelled bank-conflict degree of the window reads at the chosen
    :attr:`DirectNchwDwFwdSpec.row_stride`."""
    return _read_ways(spec, spec.row_stride)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def _stage_window(
    b: IRBuilder,
    spec: DirectNchwDwFwdSpec,
    lds: Value,
    rsrc: Value,
    lane: Value,
    wave: Value,
    iy0: Value,
    ix0: Value,
    p_H: Value,
    p_W: Value,
    plane,
    dump: Value,
    consts: Tuple[Value, Value, Value],
) -> None:
    """Stage the window of every plane, ``win_h`` rows of ``win_w`` columns
    from row ``iy0`` / column ``ix0`` of a ``p_H x p_W`` plane, into LDS
    (fp32, ``[plane][row][col]``). ``plane(j)`` maps a workgroup plane index
    to ``(element offset base, in-range predicate emitter)``; every element
    outside the image or past the planes reads zero. ``consts`` are the
    caller's i32 constants 0, 2 (element bytes) and the out-of-bounds offset."""
    dtype = spec.problem.dtype
    WAVE, NW = spec.wave_size, spec.n_waves
    WH, RS, RT = spec.win_h, spec.row_stride, spec.row_tasks
    c0, eb, oob = consts

    def k(v: int) -> Value:
        return b.const_i32(v)

    for c_start, width, lpr in _col_segments(spec.win_w, WAVE):
        rpp = WAVE // lpr
        lr = b.div(lane, k(lpr))
        lc = b.mod(lane, k(lpr))
        cols = []
        for q in range(ceil_div(width, lpr)):
            c = b.add(lc, k(c_start + q * lpr))
            ix = b.add(ix0, c)
            cok = b.land(b.cmp_ge(ix, c0), b.cmp_lt(ix, p_W))
            if (q + 1) * lpr > width:
                cok = b.land(cok, b.cmp_lt(c, k(c_start + width)))
            cols.append((c, ix, cok, c_start + (q + 1) * lpr > RS))
        n_pass = ceil_div(RT, NW * rpp)
        for i in range(n_pass):
            j = b.add(b.mul(b.add(wave, k(i * NW)), k(rpp)), lr)
            pj = b.div(j, k(WH))
            r = b.mod(j, k(WH))
            g, g_ok = plane(pj)
            iy = b.add(iy0, r)
            rok = b.land(g_ok(), b.land(b.cmp_ge(iy, c0), b.cmp_lt(iy, p_H)))
            partial = (i + 1) * NW * rpp > RT
            if partial:
                rok = b.land(rok, b.cmp_lt(j, k(RT)))
            row_off = b.mul(b.add(b.mul(g, p_H), iy), p_W)
            lds_row = b.mul(j, k(RS))
            for c, ix, cok, past_row in cols:
                ok = b.land(rok, cok)
                off = b.select(ok, b.mul(b.add(row_off, ix), eb), oob)
                v = b.cast_to_f32(_scalar_load(b, dtype, rsrc, off, c0))
                idx = b.add(lds_row, c)
                keep = None
                if past_row:
                    keep = b.cmp_lt(c, k(RS))
                if partial:
                    jt = b.cmp_lt(j, k(RT))
                    keep = jt if keep is None else b.land(keep, jt)
                if keep is not None:
                    idx = b.select(keep, idx, dump)
                b.smem_store_vN(lds, [c0, idx], v, 1)


def build_direct_conv_nchw_dw_fwd(
    spec: DirectNchwDwFwdSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCHW depthwise forward kernel (see the
    module docstring). The dgrad and wgrad specs subclass the forward one but
    have their own builders, so they are refused here."""
    if type(spec) is not DirectNchwDwFwdSpec:
        raise TypeError("expected a DirectNchwDwFwdSpec")
    return _build_window_kernel(spec, arch)


def _build_window_kernel(spec: DirectNchwDwFwdSpec, arch: str) -> KernelDef:
    """The output-window kernel of the depthwise forward, and of the depthwise
    dgrad when ``spec.dgrad`` (its stride phases)."""
    ok, why = is_valid_direct_nchw_dw_fwd_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid {type(spec).__name__} for {arch}: {why}")

    p = spec.problem
    dtype = p.dtype
    KH, KW, S = p.KH, p.KW, spec.S
    PAD, PAD_W = p.PAD, p.PAD_W
    TH, TW, RY, RX, P = spec.tile_h, spec.tile_w, spec.rows, spec.vec, spec.planes
    WAVE = spec.wave_size
    T = spec.threads_per_block
    WH, RS = spec.win_h, spec.row_stride
    KK, WS = spec.taps, spec.w_stride
    TPR, TPP = spec.threads_per_row, spec.threads_per_plane
    SEGV = spec.seg_reads
    DG = spec.dgrad

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = T
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)
    params = emit_direct_params(b, io_type=_io_type(dtype))
    p_H, p_W = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    C = params["p_total_c"]
    # The window is read from A (X, or dY for the dgrad), the tiles cover D.
    in_H, in_W, out_H, out_W = (p_Ho, p_Wo, p_H, p_W) if DG else (p_H, p_W, p_Ho, p_Wo)

    def k(v: int) -> Value:
        return b.const_i32(v)

    c0 = k(0)
    eb = k(2)
    oob = k(OOB_BASE)
    x_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    w_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    y_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])
    NC = b.mul(params["p_N"], C)

    if spec.mfma:
        _build_mfma_body(b, spec, params, w_rsrc, x_rsrc, y_rsrc, C, NC, (c0, eb, oob))
        return b.kernel

    if spec.dot2:
        X_lds = b.smem_alloc(
            _io_type(dtype), [1, spec.d2_lds_x_halves], name_hint="lds_x"
        )
    else:
        X_lds = b.smem_alloc(F32, [1, spec.lds_x_elems], name_hint="lds_x")
    W_lds = b.smem_alloc(F32, [1, spec.lds_w_elems], name_hint="lds_w")
    x_dump = k(spec.lds_x_elems - _V)
    w_dump = k(spec.lds_w_elems - _V)

    tid = b.thread_id_x()
    lane = b.mod(tid, k(WAVE))
    wave = b.div(tid, k(WAVE))

    # Workgroup -> (plane group, tile row, tile column), tile column fastest.
    bid = b.block_id_x()
    n_tw = b.div(b.add(out_W, k(TW - 1)), k(TW))
    n_th = b.div(b.add(out_H, k(TH - 1)), k(TH))
    tw_i = b.mod(bid, n_tw)
    rest = b.div(bid, n_tw)
    th_i = b.mod(rest, n_th)
    pg = b.div(rest, n_th)
    oy0 = b.mul(th_i, k(TH))
    ox0 = b.mul(tw_i, k(TW))
    if DG:
        # The tile's dY window starts at row oy0 / S + win_y0 (TH, TW are
        # multiples of S).
        iy0 = b.add(b.mul(th_i, k(TH // S)), k(spec.win_y0))
        ix0 = b.add(b.mul(tw_i, k(TW // S)), k(spec.win_x0))
    else:
        iy0 = b.sub(b.mul(oy0, k(S)), k(PAD))
        ix0 = b.sub(b.mul(ox0, k(S)), k(PAD_W))
    g0 = b.mul(pg, k(P))

    def store_lds(lds: Value, idx: Value, v: Value) -> None:
        b.smem_store_vN(lds, [c0, idx], v, 1)

    # ---- taps -> LDS: [plane][w_stride] fp32, the pad taps read zero ---------
    for i in range(ceil_div(P * WS, T)):
        e = b.add(tid, k(i * T))
        pw = b.div(e, k(WS))
        tap = b.mod(e, k(WS))
        g = b.add(g0, pw)
        ok = b.land(b.cmp_lt(tap, k(KK)), b.cmp_lt(g, NC))
        if (i + 1) * T > P * WS:
            ok = b.land(ok, b.cmp_lt(e, k(P * WS)))
        off = b.mul(b.add(b.mul(b.mod(g, C), k(KK)), tap), eb)
        v = b.cast_to_f32(_scalar_load(b, dtype, w_rsrc, b.select(ok, off, oob), c0))
        idx = e
        if (i + 1) * T > P * WS:
            idx = b.select(b.cmp_lt(e, k(P * WS)), e, w_dump)
        store_lds(W_lds, idx, v)

    # ---- input window -> LDS: [plane][row][col] fp32 --------------------------
    def plane(pj: Value):
        g = b.add(g0, pj)
        return g, lambda: b.cmp_lt(g, NC)

    if spec.dot2:
        _build_dot2_body(
            b,
            spec,
            params,
            X_lds,
            W_lds,
            x_rsrc,
            y_rsrc,
            tid,
            iy0,
            ix0,
            in_H,
            in_W,
            out_H,
            out_W,
            oy0,
            ox0,
            g0,
            NC,
            plane,
            (c0, eb, oob),
        )
        return b.kernel

    _stage_window(
        b,
        spec,
        X_lds,
        x_rsrc,
        lane,
        wave,
        iy0,
        ix0,
        in_H,
        in_W,
        plane,
        x_dump,
        (c0, eb, oob),
    )

    b.sync()

    # ---- compute -------------------------------------------------------------
    pc = b.div(tid, k(TPP))
    rem = b.mod(tid, k(TPP))
    ty = b.div(rem, k(TPR))
    tx = b.mod(rem, k(TPR))

    def read4(lds: Value, idx: Value) -> List[Value]:
        v = b.smem_load_vN(lds, c0, idx, dtype=F32, n=_V)
        return [b.vec_extract(v, t) for t in range(_V)]

    w_base = b.mul(pc, k(WS))
    w: List[Value] = []
    for t in range(WS // _V):
        w += read4(W_lds, b.add(w_base, k(t * _V)))
    w = w[:KK]

    x_base = b.add(
        b.mul(b.add(b.mul(pc, k(WH)), b.mul(ty, k(spec.x_row_step))), k(RS)),
        b.mul(tx, k(spec.x_col_step)),
    )
    zero = b.const_f32(0.0)
    acc = [[zero] * RX for _ in range(RY)]
    for lrow in range(spec.thread_rows):
        rb = b.add(x_base, k(lrow * RS))
        seg: List[Value] = []
        for t in range(SEGV):
            seg += read4(X_lds, b.add(rb, k(t * _V)))
        for i in range(RY):
            if DG:
                # dX row i gathers the taps kh of its stride phase; tap kh
                # reads window row (i + PAD - kh) / S - win_y0 of the thread.
                khs = [
                    kh
                    for kh in range(KH)
                    if (i + PAD - kh) % S == 0
                    and (i + PAD - kh) // S - spec.win_y0 == lrow
                ]
            else:
                khs = [lrow - i * S] if 0 <= lrow - i * S < KH else []
            for kh in khs:
                for jx in range(RX):
                    a = acc[i][jx]
                    for kw in range(KW):
                        if not DG:
                            col = jx * S + kw
                        elif (jx + PAD_W - kw) % S == 0:
                            col = (jx + PAD_W - kw) // S - spec.win_x0
                        else:
                            continue
                        a = b.fma(w[kh * KW + kw], seg[col], a)
                    acc[i][jx] = a

    # ---- epilogue: one masked store per output -------------------------------
    g = b.add(g0, pc)
    gok = b.cmp_lt(g, NC)
    y_plane = b.mul(g, b.mul(out_H, out_W))
    oy_t = b.add(oy0, b.mul(ty, k(RY)))
    ox_t = b.add(ox0, b.mul(tx, k(RX)))
    oxs = []
    for jx in range(RX):
        ox = b.add(ox_t, k(jx))
        oxs.append((ox, b.cmp_lt(ox, out_W)))
    for i in range(RY):
        oy = b.add(oy_t, k(i))
        rok = b.land(gok, b.cmp_lt(oy, out_H))
        y_row = b.add(y_plane, b.mul(oy, out_W))
        for jx in range(RX):
            ox, cok = oxs[jx]
            off = b.select(b.land(rok, cok), b.mul(b.add(y_row, ox), eb), oob)
            _scalar_store(b, dtype, y_rsrc, off, c0, acc[i][jx])

    return b.kernel


# ---------------------------------------------------------------------------
# dot2 path (opt-in ``dot2=True``)
# ---------------------------------------------------------------------------


def _build_dot2_body(
    b: IRBuilder,
    spec: DirectNchwDwFwdSpec,
    params,
    X16: Value,
    W_lds: Value,
    x_rsrc: Value,
    y_rsrc: Value,
    tid: Value,
    iy0: Value,
    ix0: Value,
    in_H: Value,
    in_W: Value,
    out_H: Value,
    out_W: Value,
    oy0: Value,
    ox0: Value,
    g0: Value,
    NC: Value,
    plane,
    consts: Tuple[Value, Value, Value],
) -> None:
    """Window staging, compute and epilogue of the dot2 path.

    * Staging: the window is kept as 16-bit values in LDS, from the 8-aligned
      image column ``ix0 - d2_sh``; each row is loaded in whole vectors of 8
      / 4 / 2 / 1 elements (the widest dividing the runtime row width, a
      uniform branch), so every vector lies wholly inside or wholly outside
      the image and takes one predicate (outside -> the out-of-bounds offset
      -> zeros). Every staged column past the window is a real or zero value.
    * Compute: a thread reads its row segment as 8- / 16-byte LDS reads,
      forms the 16-bit pairs of adjacent columns (an aligned pair is a read
      dword, an odd one one ``v_perm_b32``) and accumulates the taps that
      read two adjacent columns with one ``v_dot2c_f32_*`` (a lone tap pairs
      with a zero tap). Tap pairs are packed once per thread.
    * Epilogue: the ``vec`` outputs of a row go out as one vector store when
      the output width is a multiple of ``vec`` (else pairs, else scalars).

    Non-finite semantics: a lone tap's zero partner still multiplies the
    staged column next to it (``col + 1``, one past the receptive field), so
    an Inf / NaN in X just outside an output's receptive field makes that
    output NaN (``0 * Inf``).
    """
    p = spec.problem
    dtype = p.dtype
    DT = _io_type(dtype)
    PT = VectorType(DT, 2)
    KH, KW, S = p.KH, p.KW, spec.S
    PAD, PAD_W = p.PAD, p.PAD_W
    RY, RX = spec.rows, spec.vec
    T = spec.threads_per_block
    WH, RSH, SW = spec.win_h, spec.d2_row_stride, spec.d2_stage_w
    RT = spec.row_tasks
    KK, WS = spec.taps, spec.w_stride
    TPR, TPP = spec.threads_per_row, spec.threads_per_plane
    SH, RW, R0, NR = spec.d2_sh, spec.d2_rw, spec.d2_r0, spec.d2_reads
    DG = spec.dgrad
    c0, eb, oob = consts

    def k(v: int) -> Value:
        return b.const_i32(v)

    ix0a = b.sub(ix0, k(SH))
    dump = k(spec.d2_lds_x_halves - 2 * _D2_VW)

    # ---- window -> LDS (16-bit), whole vectors -------------------------------
    def stage(vw: int) -> None:
        nv = SW // vw
        tasks = RT * nv
        for i in range(ceil_div(tasks, T)):
            e = b.add(tid, k(i * T)) if i else tid
            j = b.div(e, k(nv))
            v = b.mod(e, k(nv))
            pj = b.div(j, k(WH))
            r = b.mod(j, k(WH))
            g, g_ok = plane(pj)
            iy = b.add(iy0, r)
            ix = b.add(ix0a, b.mul(v, k(vw)))
            ok = b.land(g_ok(), b.land(b.cmp_ge(iy, c0), b.cmp_lt(iy, in_H)))
            ok = b.land(ok, b.land(b.cmp_ge(ix, c0), b.cmp_lt(ix, in_W)))
            partial = (i + 1) * T > tasks
            if partial:
                ok = b.land(ok, b.cmp_lt(e, k(tasks)))
            off = b.select(
                ok, b.mul(b.add(b.mul(b.add(b.mul(g, in_H), iy), in_W), ix), eb), oob
            )
            if vw == 1:
                val = _scalar_load(b, dtype, x_rsrc, off, c0)
            else:
                val = b.buffer_load_vN(x_rsrc, off, c0, DT, vw)
            idx = b.add(b.mul(j, k(RSH)), b.mul(v, k(vw)))
            if partial:
                idx = b.select(b.cmp_lt(e, k(tasks)), idx, dump)
            b.smem_store_vN(X16, [c0, idx], val, vw)

    def chain(widths, body, extent: Value) -> None:
        vw = widths[0]
        if len(widths) == 1:
            body(vw)
            return
        cond = b.cmp_eq(b.mod(extent, k(vw)), c0)
        with b.scf_if_else(cond) as (then_ctx, else_ctx):
            with then_ctx:
                body(vw)
            with else_ctx:
                chain(widths[1:], body, extent)

    chain((8, 4, 2, 1), stage, in_W)
    b.sync()

    # ---- taps (fp32 in LDS) -> packed 16-bit pairs ----------------------------
    pc = b.div(tid, k(TPP))
    rem = b.mod(tid, k(TPP))
    ty = b.div(rem, k(TPR))
    tx = b.mod(rem, k(TPR))

    w_base = b.mul(pc, k(WS))
    w: List[Value] = []
    for t in range(WS // _V):
        v = b.smem_load_vN(W_lds, c0, b.add(w_base, k(t * _V)), dtype=F32, n=_V)
        w += [b.vec_extract(v, q) for q in range(_V)]
    w = w[:KK]
    zero16 = b.cast_f32_to(b.const_f32(0.0), DT)
    tap_pairs = {}

    def tap_pair(ta: int, tb) -> Value:
        key = (ta, tb)
        if key not in tap_pairs:
            lo = b.cast_f32_to(w[ta], DT)
            hi = zero16 if tb is None else b.cast_f32_to(w[tb], DT)
            tap_pairs[key] = b.vec_pack([lo, hi], DT)
        return tap_pairs[key]

    # ---- compute -------------------------------------------------------------
    x_base = b.add(
        b.mul(b.add(b.mul(pc, k(WH)), b.mul(ty, k(spec.x_row_step))), k(RSH)),
        b.add(b.mul(tx, k(spec.x_col_step)), k(SH - R0)),
    )
    zero = b.const_f32(0.0)
    acc = [[zero] * RX for _ in range(RY)]
    # A lone tap (odd tap count per row) pairs with the lone tap of the same
    # output one window row below when both read the same column (one
    # v_perm_b32 per (row, column), shared by the outputs): vertical pairs
    # start on even thread rows. Filters below 5 wide (memory bound) keep
    # the zero-tap partner.
    VPAIR = KW >= 5
    prev = None  # (words, memo) of the previous thread row
    pending = {}  # (i, jx) -> (col, tap) lone term of an even row

    def row_pair(words, memo, c: int) -> Value:
        if c not in memo:
            q = R0 + c
            if q % 2 == 0:
                wd = words[q // 2]
            else:
                wd = b.byte_perm(words[(q + 1) // 2], words[(q - 1) // 2], 0x05040302)
            memo[c] = b.vec_bitcast(b.vec_pack([wd], I32), PT)
        return memo[c]

    vmemo = {}

    def vert_pair(lrow: int, words_lo, words_hi, c: int) -> Value:
        key = (lrow, c)
        if key not in vmemo:
            q = R0 + c
            sel = 0x05040100 if q % 2 == 0 else 0x07060302
            wd = b.byte_perm(words_hi[q // 2], words_lo[q // 2], sel)
            vmemo[key] = b.vec_bitcast(b.vec_pack([wd], I32), PT)
        return vmemo[key]

    for lrow in range(spec.thread_rows):
        rb = b.add(x_base, k(lrow * RSH))
        words: List[Value] = []
        for t in range(NR):
            v = b.smem_load_vN(X16, c0, b.add(rb, k(t * RW)), dtype=DT, n=RW)
            vi = b.vec_bitcast(v, VectorType(I32, RW // 2))
            words += [b.vec_extract(vi, q) for q in range(RW // 2)]
        memo = {}
        new_pending = {}
        lone_here = {}
        for i in range(RY):
            if DG:
                khs = [
                    kh
                    for kh in range(KH)
                    if (i + PAD - kh) % S == 0
                    and (i + PAD - kh) // S - spec.win_y0 == lrow
                ]
            else:
                khs = [lrow - i * S] if 0 <= lrow - i * S < KH else []
            for kh in khs:
                for jx in range(RX):
                    terms = []
                    for kw in range(KW):
                        if not DG:
                            col = jx * S + kw
                        elif (jx + PAD_W - kw) % S == 0:
                            col = (jx + PAD_W - kw) // S - spec.win_x0
                        else:
                            continue
                        terms.append((col, kh * KW + kw))
                    terms.sort()
                    a = acc[i][jx]
                    n = 0
                    while n < len(terms):
                        col, ta = terms[n]
                        if n + 1 < len(terms) and terms[n + 1][0] == col + 1:
                            a = b.fdot2(
                                row_pair(words, memo, col),
                                tap_pair(ta, terms[n + 1][1]),
                                a,
                            )
                            n += 2
                        elif VPAIR:
                            lone_here[(i, jx)] = (col, ta)
                            n += 1
                        else:
                            a = b.fdot2(
                                row_pair(words, memo, col), tap_pair(ta, None), a
                            )
                            n += 1
                    acc[i][jx] = a
        # Lone taps: pair with the pending ones of the row above, else keep
        # (even row) or emit alone (odd row).
        for key, (col, ta) in lone_here.items():
            i, jx = key
            up = pending.pop(key, None)
            if up is not None and up[0] == col:
                acc[i][jx] = b.fdot2(
                    vert_pair(lrow - 1, prev[0], words, col),
                    tap_pair(up[1], ta),
                    acc[i][jx],
                )
            elif lrow % 2 == 0:
                new_pending[key] = (col, ta)
            else:
                acc[i][jx] = b.fdot2(
                    row_pair(words, memo, col), tap_pair(ta, None), acc[i][jx]
                )
            if up is not None and up[0] != col:
                acc[i][jx] = b.fdot2(
                    row_pair(prev[0], prev[1], up[0]), tap_pair(up[1], None), acc[i][jx]
                )
        for key, (col, ta) in pending.items():
            i, jx = key
            acc[i][jx] = b.fdot2(
                row_pair(prev[0], prev[1], col), tap_pair(ta, None), acc[i][jx]
            )
        pending = new_pending
        prev = (words, memo)
    for key, (col, ta) in pending.items():
        i, jx = key
        acc[i][jx] = b.fdot2(
            row_pair(prev[0], prev[1], col), tap_pair(ta, None), acc[i][jx]
        )

    # ---- epilogue: vector stores ---------------------------------------------
    g = b.add(g0, pc)
    gok = b.cmp_lt(g, NC)
    y_plane = b.mul(g, b.mul(out_H, out_W))
    oy_t = b.add(oy0, b.mul(ty, k(RY)))
    ox_t = b.add(ox0, b.mul(tx, k(RX)))
    outs = [[b.cast_f32_to(acc[i][jx], DT) for jx in range(RX)] for i in range(RY)]

    def store(vw: int) -> None:
        for i in range(RY):
            oy = b.add(oy_t, k(i))
            rok = b.land(gok, b.cmp_lt(oy, out_H))
            y_row = b.add(y_plane, b.mul(oy, out_W))
            for j0 in range(0, RX, vw):
                ox = b.add(ox_t, k(j0)) if j0 else ox_t
                ok = b.land(rok, b.cmp_lt(ox, out_W))
                off = b.select(ok, b.mul(b.add(y_row, ox), eb), oob)
                if vw == 1:
                    _scalar_store(b, dtype, y_rsrc, off, c0, acc[i][j0])
                else:
                    b.buffer_store_vN(
                        y_rsrc, off, c0, b.vec_pack(outs[i][j0 : j0 + vw], DT)
                    )

    chain(tuple(sorted({RX, 2, 1}, reverse=True)), store, out_W)


# ---------------------------------------------------------------------------
# Toeplitz MFMA path (opt-in ``mfma=True``, stride 1)
# ---------------------------------------------------------------------------


def _build_mfma_body(
    b: IRBuilder,
    spec: DirectNchwDwFwdSpec,
    params,
    w_rsrc: Value,
    x_rsrc: Value,
    y_rsrc: Value,
    C: Value,
    NC: Value,
    consts: Tuple[Value, Value, Value],
) -> None:
    """The depthwise stencil of a plane as dense ``16x16x32`` MFMAs.

    Per 16 x 16 output sub-tile (M = 16 output columns, N = 16 output rows)
    and filter row ``r``: ``D[w, h] += sum_k A[w, k] B[k, h]`` with ``k`` the
    32 staged columns ``w0 .. w0 + 31`` of window row ``h0 + h + r``, ``B`` a
    16-byte LDS read per lane and ``A[w, k] = f[r, k - SH - w]`` (zero off the
    band) -- the banded (Toeplitz) filter row, the same for every sub-tile,
    built once per wave from a zero-padded copy of the plane's taps in LDS.
    The window is staged as 16-bit values from the 8-aligned image column in
    whole vectors (as the dot2 path). A lane's 4 accumulators are 4
    consecutive output columns of one row: one 8-byte store.

    Non-finite semantics: an Inf / NaN in X reaches the outputs of its
    16-column sub-tile run through the zero band entries (``0 * Inf``).
    """
    p = spec.problem
    dtype = p.dtype
    DT = _io_type(dtype)
    KH, KW = p.KH, p.KW
    TH, TW, P, WPP = spec.tile_h, spec.tile_w, spec.planes, spec.rows
    T = spec.threads_per_block
    WAVE = spec.wave_size
    WH, RSH, SW, RT = spec.win_h, spec.mf_row_stride, spec.mf_stage_w, spec.row_tasks
    SH = spec.d2_sh
    DG = spec.dgrad
    KK = KH * KW
    c0, eb, oob = consts
    in_H, in_W, out_H, out_W = (
        (params["p_Ho"], params["p_Wo"], params["p_Hi"], params["p_Wi"])
        if DG
        else (params["p_Hi"], params["p_Wi"], params["p_Ho"], params["p_Wo"])
    )

    def k(v: int) -> Value:
        return b.const_i32(v)

    X16 = b.smem_alloc(DT, [1, spec.mf_lds_x_halves], name_hint="lds_x")
    F16 = b.smem_alloc(DT, [1, spec.mf_lds_w_halves], name_hint="lds_w")
    dump = k(spec.mf_lds_x_halves - 2 * _D2_VW)

    tid = b.thread_id_x()
    bid = b.block_id_x()
    n_tw = b.div(b.add(out_W, k(TW - 1)), k(TW))
    n_th = b.div(b.add(out_H, k(TH - 1)), k(TH))
    tw_i = b.mod(bid, n_tw)
    rest = b.div(bid, n_tw)
    th_i = b.mod(rest, n_th)
    pg = b.div(rest, n_th)
    oy0 = b.mul(th_i, k(TH))
    ox0 = b.mul(tw_i, k(TW))
    if DG:
        iy0 = b.add(oy0, k(spec.win_y0))
        ix0 = b.add(ox0, k(spec.win_x0))
    else:
        iy0 = b.sub(oy0, k(p.PAD))
        ix0 = b.sub(ox0, k(p.PAD_W))
    g0 = b.mul(pg, k(P))
    ix0a = b.sub(ix0, k(SH))

    # ---- zero-padded filter rows -> LDS: [plane][r][64], taps at 24 .. ----
    FW = P * KH * 64
    for i in range(ceil_div(FW, T)):
        e = b.add(tid, k(i * T)) if i else tid
        pl = b.div(e, k(KH * 64))
        rem = b.mod(e, k(KH * 64))
        ri = b.div(rem, k(64))
        dc = b.sub(b.mod(rem, k(64)), k(24))
        g = b.add(g0, pl)
        ok = b.land(b.cmp_lt(g, NC), b.land(b.cmp_ge(dc, c0), b.cmp_lt(dc, k(KW))))
        partial = (i + 1) * T > FW
        if partial:
            ok = b.land(ok, b.cmp_lt(e, k(FW)))
        if DG:
            tap = b.sub(k(KK - 1), b.add(b.mul(ri, k(KW)), dc))
        else:
            tap = b.add(b.mul(ri, k(KW)), dc)
        off = b.select(ok, b.mul(b.add(b.mul(b.mod(g, C), k(KK)), tap), eb), oob)
        v = _scalar_load(b, dtype, w_rsrc, off, c0)
        idx = e
        if partial:
            idx = b.select(b.cmp_lt(e, k(FW)), e, k(FW - 1))
        b.smem_store_vN(F16, [c0, idx], v, 1)

    # ---- window -> LDS (16-bit), whole vectors from the 8-aligned column -----
    def stage(vw: int) -> None:
        nv = SW // vw
        tasks = RT * nv
        for i in range(ceil_div(tasks, T)):
            e = b.add(tid, k(i * T)) if i else tid
            j = b.div(e, k(nv))
            v = b.mod(e, k(nv))
            pj = b.div(j, k(WH))
            r = b.mod(j, k(WH))
            g = b.add(g0, pj)
            iy = b.add(iy0, r)
            ix = b.add(ix0a, b.mul(v, k(vw)))
            ok = b.land(b.cmp_lt(g, NC), b.land(b.cmp_ge(iy, c0), b.cmp_lt(iy, in_H)))
            ok = b.land(ok, b.land(b.cmp_ge(ix, c0), b.cmp_lt(ix, in_W)))
            partial = (i + 1) * T > tasks
            if partial:
                ok = b.land(ok, b.cmp_lt(e, k(tasks)))
            off = b.select(
                ok, b.mul(b.add(b.mul(b.add(b.mul(g, in_H), iy), in_W), ix), eb), oob
            )
            if vw == 1:
                val = _scalar_load(b, dtype, x_rsrc, off, c0)
            else:
                val = b.buffer_load_vN(x_rsrc, off, c0, DT, vw)
            idx = b.add(b.mul(j, k(RSH)), b.mul(v, k(vw)))
            if partial:
                idx = b.select(b.cmp_lt(e, k(tasks)), idx, dump)
            b.smem_store_vN(X16, [c0, idx], val, vw)

    def chain(widths, body, extent: Value) -> None:
        vw = widths[0]
        if len(widths) == 1:
            body(vw)
            return
        cond = b.cmp_eq(b.mod(extent, k(vw)), c0)
        with b.scf_if_else(cond) as (then_ctx, else_ctx):
            with then_ctx:
                body(vw)
            with else_ctx:
                chain(widths[1:], body, extent)

    chain((8, 4, 2, 1), stage, in_W)
    b.sync()

    # ---- per wave: plane, sub-tile rows; per lane: column / row, chunk ------
    wave = b.div(tid, k(WAVE))
    lane = b.mod(tid, k(WAVE))
    pl = b.div(wave, k(WPP))
    wr = b.mod(wave, k(WPP))
    l16 = b.mod(lane, k(16))
    q = b.div(lane, k(16))

    # Banded filter rows (A): lane (w = l16, chunk q) holds f[r, 8q + e - SH - w].
    a_base = b.add(b.sub(b.add(b.mul(pl, k(KH * 64)), b.mul(q, k(8))), l16), k(24 - SH))
    A = []
    for r in range(KH):
        vals = [
            b.smem_load_vN(F16, c0, b.add(a_base, k(r * 64 + e)), dtype=DT, n=1)
            for e in range(8)
        ]
        A.append(b.vec_pack([b.vec_extract(x, 0) for x in vals], DT))

    NSH = TH // 16 // WPP
    x_base = b.add(
        b.mul(b.add(b.add(b.mul(pl, k(WH)), b.mul(wr, k(NSH * 16))), l16), k(RSH)),
        b.mul(q, k(8)),
    )
    g = b.add(g0, pl)
    gok = b.cmp_lt(g, NC)
    y_plane = b.mul(g, b.mul(out_H, out_W))
    oy_w = b.add(b.add(oy0, b.mul(wr, k(NSH * 16))), l16)
    ox_l = b.add(ox0, b.mul(q, k(4)))

    def store(sh: int, sw: int, acc: Value, vw: int) -> None:
        oy = b.add(oy_w, k(16 * sh)) if sh else oy_w
        rok = b.land(gok, b.cmp_lt(oy, out_H))
        y_row = b.add(y_plane, b.mul(oy, out_W))
        outs = [b.cast_f32_to(b.vec_extract(acc, t), DT) for t in range(4)]
        for j0 in range(0, 4, vw):
            ox = b.add(ox_l, k(16 * sw + j0)) if (sw or j0) else ox_l
            ok = b.land(rok, b.cmp_lt(ox, out_W))
            off = b.select(ok, b.mul(b.add(y_row, ox), eb), oob)
            if vw == 1:
                _scalar_store(b, dtype, y_rsrc, off, c0, b.vec_extract(acc, j0))
            else:
                b.buffer_store_vN(y_rsrc, off, c0, b.vec_pack(outs[j0 : j0 + vw], DT))

    # Each sub-tile is stored as soon as it is done (4 live accumulators).
    for sh in range(NSH):
        for sw in range(TW // 16):
            acc = b.zero_vec_f32(4)
            for r in range(KH):
                bv = b.smem_load_vN(
                    X16,
                    c0,
                    b.add(x_base, k((16 * sh + r) * RSH + 16 * sw)),
                    dtype=DT,
                    n=8,
                )
                acc = _mfma(b, dtype, "16x16x32", A[r], bv, acc)
            chain(
                (4, 2, 1),
                lambda vw, sh=sh, sw=sw, acc=acc: store(sh, sw, acc, vw),
                out_W,
            )
