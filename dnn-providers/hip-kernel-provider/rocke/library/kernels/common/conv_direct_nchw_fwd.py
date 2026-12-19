# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW forward direct convolution (gfx950, stride 1/2).

A productionized AOT-buildable kernel family: a C++ mirror lives at
``library/cpp/instances/common/conv_direct_nchw_fwd.cpp`` and is gated by
``tools/check_byte_identity.py`` like every other family, with a ``.py``/``.c``
parity pair under ``library/tests/parity/``. Runtime dispatch selection is
**deliberately not yet wired**: this family is not registered in
``library/dispatch/grouped_convolution.py`` or its instance JSONs, so
``algorithm="auto"`` never reaches it. Callers build and launch it explicitly
(directly via :func:`build_direct_conv_nchw_fwd`, or through the AOT sweep in
``kernels/conv/direct_variants.py`` / ``kernels/conv/direct_aot_jobs.py`` with
variant ``"direct_nchw_fwd"``), not via the request-level dispatcher.

``groups == 1`` (the ``grouped`` binaries: ``groups > 1``, not depthwise,
every group's k tiles in the grid and ``C`` / ``K`` per group from the
``p_groups`` kernarg), fp16 / bf16 storage, stride 1 or 2 (a dilated filter:
stride 1 only, see ``dil_h`` / ``dil_w`` below). It consumes
``X`` in NCHW and produces ``Y`` in NKHW, and reuses the design of the native
dgrad family
(:mod:`kernels.common.conv_direct_nchw_dgrad`), whose stride-1 case already is
a forward conv of the transposed problem. What changes for the forward
direction is where the stride sits: on the *input* side. The output-side
stride-phase trick of dgrad does not apply; instead the MFMA reads the
``[row][col][c]`` LDS tile at column ``wo*S + s`` for tap ``s``.

* **X staging** (NCHW source): one workgroup owns a ``tile_i x tile_j`` block
  of output positions and ``tile_k`` output channels. Per ``ck``-deep chunk of
  the input channels it stages the input window: ``(tile_i-1)*S + KH`` rows of
  ``PAD + tile_j*S + max(0, KW-PAD-S)`` columns. ``tile_j*S`` is a multiple of
  8 and the window body starts at input column ``j0*S`` (a multiple of 8), so
  the body is whole aligned 8-element runs along ``w``
  (``buffer_load_dwordx4``, always all-in or all-out of the row given
  ``W % 8 == 0``), and the ``PAD``-wide left / ``KW-PAD-S``-wide right halos
  are one narrow aligned load per row. ``stage_group`` channels are moved to
  the innermost LDS axis per position (register transpose, ``G``-wide LDS
  writes), exactly as in the dgrad prototype.
* **LDS layout**: ``[row][col][c]`` (``c`` contiguous, padded by ``lds_pad``;
  each row padded by ``lds_wpad`` positions). With ``col_split`` (stride 2)
  the columns are stored as two planes, even input columns then odd ones, so
  the 32 lanes of one MFMA fragment read adjacent positions instead of every
  other one -- this keeps the ``ds_read_b128`` lane stride an odd number of
  16-byte units (bank-conflict free, see :func:`x_read_conflict_ways`).
* **W staging**: weights repacked once at plan time to ``[K][KH][KW][C]``
  (KRSC, ``c`` contiguous, :func:`repack_weights_krsc`); fragment-slot LDS
  layout as in the dgrad prototype.
* **MFMA**: operands swapped (the X fragment is the A operand) so the
  accumulator rows are output positions and each lane holds 4 consecutive
  ``wo`` of one ``k``; the epilogue stores them as one ``dwordx2`` along
  NKHW's contiguous axis, masked per element only on edge tiles.
* **Levers** (as in the wgrad direct prototype): ``waves_per_eu``,
  ``pin_prefetch`` (a scheduling barrier keeps the next chunk's register
  prefetch ahead of the MFMA stream) and the LDS pads.

Dilation (``problem.dil_h`` / ``dil_w``, baked like the filter): tap ``(r, s)``
reads window row ``i*S + r*dil_h`` and column ``wo*S + s*dil_w``, so a dilated
filter is the undilated kernel over its dilated extent ``(KH-1)*dil_h + 1``
rows / ``(KW-1)*dil_w + 1`` columns (window height and right halo grow). Only
build-time LDS offsets change: the staging, the masks and the kernargs are
those of dilation 1, and a dilation-1 binary is emitted exactly as before.
Stride 1 only (no corpus row has a strided dilated filter). A halo wider than
8 columns (up to ``_MAX_HALO``; the large dilations) takes ``whole_halo``:
``ceil(halo / 8)`` whole aligned runs per side in the body's unit pass, each
all-in or all-out of the row, their unused columns in the row slack. With
``row_bands`` (dilated filters, ``dil_h > 1``) the window is the ``KH`` bands
of ``tile_i`` rows the filter rows read -- band ``r`` = input rows
``i0 - PAD + r*dil_h ..`` -- instead of the whole dilated span
``tile_i - 1 + (KH-1)*dil_h + 1``: tap ``(r, s)`` of output row ``i`` reads
window row ``r*tile_i + i``. At dilation 12..36 the span would be 25..73 rows
for a tile of a few; the bands stage ``KH * tile_i`` rows.

Runtime precondition (checked by :func:`is_valid_direct_nchw_fwd_spec` on the
spec's problem, *not* by the binary): ``W % 8 == 0``. The ``w_tail`` binaries
serve the other widths instead (and only those): a run that crosses the row end
is still one vector load, but the commit zeroes its elements past ``W`` (they
would hold the next row's first columns). The range check of a multi-dword
buffer load is per dword, so with ``W`` odd the run that ends ``X`` reads its
last element (sharing a dword with the first element past the end) as zero: the
tiles that hold that element's outputs add its products after the epilogue, and
run first (the ``w_tail`` binaries walk the tiles in reverse;
:func:`tail_end_load`). Likewise ``C % ck == 0``: the ``c_tail`` binaries serve
``C % ck != 0`` instead (and only those, ``C % 8 == 0``): ``ceil(C / ck)``
chunks, the X staging groups and W fragments at or past channel ``C`` take the
out-of-bounds offset (read zero), so the last chunk is zero-filled. The
``c_mask`` binaries serve ``C % 8 != 0`` (and only those, the small-C stems):
the same chunking, masked per channel load, and the weights repacked with ``C``
zero-padded to a multiple of 8 (:func:`repack_weights_krsc` with ``c_align`` =
:attr:`DirectNchwFwdSpec.weight_c_align`), so every W fragment is whole and
aligned.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

from rocke.core.ir import F32, IRBuilder, KernelDef, Value
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _trunc_f32,
    emit_direct_params,
)

_DTYPES = ("fp16", "bf16")
_OOB_BASE = 0x7F000000
_ALIGN = 8  # elements in 16 bytes of a 16-bit dtype
# Widest halo (columns per side) the multi-run halo staging takes.
_MAX_HALO = 64

# Atom name -> (tile, K, frag).
_ATOMS = {
    "32x32x16": (32, 16, 8),
    "32x32x8": (32, 8, 4),
    "16x16x32": (16, 32, 8),
    "16x16x16": (16, 16, 4),
}


def tail_end_load(b: IRBuilder, dtype: str, rsrc: Value, nbytes: Value) -> Value:
    """``w_tail``: the buffer's last element, with a 2-byte load (in range).

    The range check of a multi-dword buffer load is per dword: the runs start
    at multiples of 8 columns, so with an odd width the run that ends the
    buffer has an odd count left, and the dword that holds the last element
    and the first one past the end reads zero -- the staged copy of the last
    element is zero, nothing else is lost. The kernels re-read it with this
    load after their epilogue, only in the workgroups whose tiles hold its
    products (a uniform branch; forward / dgrad walk the tiles in reverse so
    those run first, off the tail of the grid), and add them to their outputs
    (forward: Y, dgrad: dX, wgrad: their dW slice), the items by lane and the
    loads issued together. The main loop is the plain one; the fix reads no
    per-thread value from before it (the lane is ``lane_id``), which keeps
    what the main loop holds in registers as without it.
    """
    off = b.sub(nbytes, b.const_i32(2))
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, off, b.const_i32(0))
    return b.buffer_load_f16(rsrc, off, b.const_i32(0))


def _buf_load_1(b: IRBuilder, dtype: str, rsrc: Value, off: Value) -> Value:
    """One 16-bit element at byte offset ``off`` (2-byte aligned)."""
    if dtype == "bf16":
        return b.buffer_load_bf16(rsrc, off, b.const_i32(0))
    return b.buffer_load_f16(rsrc, off, b.const_i32(0))


def tail_has(b: IRBuilder, base: Value, size: int, count: Value) -> Value:
    """Whether the tile ``base .. base + size - 1`` holds index ``count - 1``."""
    last = b.sub(count, b.const_i32(1))
    return b.land(b.cmp_le(base, last), b.cmp_lt(last, b.add(base, b.const_i32(size))))


def tail_in(b: IRBuilder, x: Value, n: Value) -> Value:
    """``0 <= x < n`` (``n`` a Value or an int)."""
    if isinstance(n, int):
        n = b.const_i32(n)
    return b.land(b.cmp_ge(x, b.const_i32(0)), b.cmp_lt(x, n))


def repack_weights_krsc(W_kcyx, c_align: int = 1):
    """Plan-time repack of torch KCYX weights into this kernel's ``[K][KH][KW][C]``,
    ``C`` zero-padded to a multiple of ``c_align`` (the spec's
    :attr:`DirectNchwFwdSpec.weight_c_align`)."""
    W = W_kcyx.permute(0, 2, 3, 1)
    pad = -W.shape[3] % c_align
    if not pad:
        return W.contiguous()
    out = W.new_zeros(*W.shape[:3], W.shape[3] + pad)
    out[..., : W.shape[3]] = W
    return out


@dataclass(frozen=True)
class DirectNchwFwdSpec:
    """One native-NCHW forward prototype configuration.

    Tile sizes are in output units: a workgroup writes ``tile_i`` rows,
    ``tile_j`` columns and ``tile_k`` channels of ``Y``.
    """

    problem: DirectConvProblem
    name: str = "conv_direct_nchw_fwd"

    tile_i: int = 8
    tile_j: int = 32
    tile_k: int = 64
    ck: int = 32

    waves_m: int = 2  # split tile_k
    waves_n: int = 2  # split tile_i

    atom: str = "32x32x16"
    wave_size: int = 64
    lds_pad: int = 8  # elements on the channel stride of one LDS position
    lds_wpad: int = 0  # extra positions per LDS row
    stage_group: int = 4
    # Stride 2: store even / odd input columns as two LDS planes.
    col_split: bool = False
    waves_per_eu: int = 0
    # Scheduling barrier after the next chunk's global loads.
    pin_prefetch: bool = False
    # Split the channel chunks over this many workgroups per output tile; each
    # writes an fp32 slab of a packed [split_c, N, K, Ho, Wo] workspace bound
    # to D, folded into Y by direct_split_reduce (an elementwise sum).
    split_c: int = 1
    # Stage the halos as whole aligned 8-column runs in the same unit pass as
    # the body (NV+2 runs per (cg, row)); the unused halo columns land in
    # per-row LDS slack instead of separate narrow halo loads.
    whole_halo: bool = False
    # Small K: kernels.common.conv_direct_nchw_fwd_smallk (K baked in the caps).
    smallk: bool = False
    # XCD-aware workgroup order (chiplet remap + super-tile swizzle over
    # (k tile, split-major cell)), as conv_direct_nongrouped.
    chiplet_swizzle: bool = False
    swizzle_wgm: int = 8
    chiplet_chunk: int = 64
    num_xcds: int = 8
    # Dead 16-byte units inserted after every 8 window columns: spreads the
    # commit writes (lane stride 8 positions) over the banks.
    commit_skew: int = 0
    # Issue the next chunk's loads in this many groups spread through the
    # MFMA stream (0 = all at the top of the body).
    load_spread: int = 0
    # Persistent workgroups: a grid of persist * num_cus workgroups walks the
    # tiles in one flattened (tile, chunk) loop; the last chunk of a tile
    # prefetches chunk 0 of the next and runs the epilogue in the loop.
    persist: int = 0
    num_cus: int = 256
    # 1 = run a tile's epilogue in the next iteration, after its commit (the
    # staging registers are dead there), instead of after the last MFMAs.
    persist_ep: int = 0
    # Rows with W % 8 != 0 (and only those): every staged element at or past
    # column W is zeroed at commit time (a per-unit "columns left" value).
    w_tail: bool = False
    # Rows with C % ck != 0 (and only those): ceil(C / ck) chunks, the loads
    # of channels at or past C (X planes and W fragments) are redirected out
    # of bounds and read zero, so the last chunk is zero-filled.
    c_tail: bool = False
    # Rows with C % 8 != 0 (and only those; the small-C stems): as c_tail,
    # but every X channel load is masked on its own and W is repacked with C
    # zero-padded to a multiple of 8 (weight_c_align).
    c_mask: bool = False
    # Rows with groups > 1 (and only those; not depthwise): the k tiles of
    # every group in the grid (group-major), C / K per group = p_total_c /
    # p_total_k over the p_groups kernarg, X / W / Y offset by the group.
    grouped: bool = False
    # Dilated filters (dil_h > 1, stride 1): stage the KH bands of tile_i
    # rows the filter rows read instead of the whole dilated row span.
    row_bands: bool = False
    # The stride-1 dgrad through this kernel (variant direct_nchw_dgrad_fprop,
    # problem = dgrad_4c_transposed_problem): W is the dgrad's CYXK repack
    # (repack_weights_cyxk, = [K'][KH][KW][C'] of the transposed problem) read
    # with the taps reversed -- tap (r, s) loads (KH-1-r, KW-1-s), the 180
    # degree filter rotation -- so no weight pre-pass. Only the W source
    # offsets change.
    w_flip: bool = False
    # Read the weights in torch's KCYX layout (no per-call KRSC repack): one
    # staging unit = the FRAG channels of one W fragment over every tap, a
    # contiguous [c][tap] run of FRAG * KH * KW elements (FRAG-wide loads),
    # transposed in registers to one fragment per tap at commit time; the
    # chunk step is ck * KH * KW elements. Not with smallk. With c_mask (the
    # small-C stems, C % 8 != 0) the run is not 16-byte aligned and ends past
    # the filter's last channel: it is read element by element (2-byte loads,
    # one per channel and tap), the channels at or past C taking the
    # out-of-bounds offset (zero), so C is zero-padded in registers instead of
    # in a per-call copy (weight_c_align 1). With
    # w_flip (the dgrad through this kernel) W is the dgrad's graph filter,
    # KCYX of the forward problem = [C'][K'][KH][KW] of this pass: one chunk is
    # ck rows of tile_k * KH * KW contiguous elements. A staging unit is FRAG
    # rows x one 8-element run (FRAG 16-byte loads), transposed in registers
    # into the 8 fragments of its 8 (k', tap) positions. Not with persist;
    # K' * KH * KW % 8 == 0 (16-byte aligned rows).
    w_kcyx: bool = False

    # ---- derived ----------------------------------------------------------

    @property
    def S(self) -> int:
        return self.problem.stride

    @property
    def atom_tile(self) -> int:
        return _ATOMS[self.atom][0]

    @property
    def atom_k(self) -> int:
        return _ATOMS[self.atom][1]

    @property
    def frag(self) -> int:
        return _ATOMS[self.atom][2]

    @property
    def acc_per_lane(self) -> int:
        return self.atom_tile * self.atom_tile // self.wave_size

    @property
    def n_col_blocks(self) -> int:
        return self.tile_j // self.atom_tile

    @property
    def m_tiles_total(self) -> int:
        return self.tile_k // self.atom_tile

    @property
    def m_tiles_per_wave(self) -> int:
        return self.m_tiles_total // self.waves_m

    @property
    def rows_per_wave(self) -> int:
        return self.tile_i // self.waves_n

    @property
    def k_atoms(self) -> int:
        return self.ck // self.atom_k

    @property
    def threads_per_block(self) -> int:
        return self.waves_m * self.waves_n * self.wave_size

    @property
    def kh_eff(self) -> int:
        """Window rows one output row reads (the dilated filter height)."""
        return (self.problem.KH - 1) * self.problem.dil_h + 1

    @property
    def kw_eff(self) -> int:
        """Window columns one output column reads (the dilated filter width)."""
        return (self.problem.KW - 1) * self.problem.dil_w + 1

    @property
    def halo_l(self) -> int:
        return self.problem.PAD_W

    @property
    def halo_r(self) -> int:
        return max(0, self.kw_eff - self.problem.PAD_W - self.S)

    @property
    def body_w(self) -> int:
        return self.tile_j * self.S

    @property
    def lds_h(self) -> int:
        if self.row_bands:
            return self.problem.KH * self.tile_i
        return (self.tile_i - 1) * self.S + self.kh_eff

    @property
    def lds_w(self) -> int:
        """Window columns (input columns ``j0*S - PAD ..``)."""
        return self.halo_l + self.body_w + self.halo_r

    @property
    def plane_w(self) -> int:
        """Positions per even/odd column plane (``col_split``)."""
        return ceil_div(self.lds_w, 2)

    @property
    def lds_row(self) -> int:
        """Positions per LDS row (incl. ``lds_wpad``)."""
        w = 2 * self.plane_w if self.col_split else self.lds_w
        return w + self.lds_wpad + self.wh_slack

    @property
    def wh_lead(self) -> int:
        """Slack positions before row 0 (garbage of the left halo runs)."""
        if not (self.whole_halo and self.halo_l):
            return 0
        return _ALIGN * ceil_div(self.halo_l, _ALIGN) - self.halo_l

    @property
    def wh_slack(self) -> int:
        """Slack positions per row: left-run garbage of the next row and
        right-run garbage of this row."""
        if not self.whole_halo:
            return 0
        h = self.halo_r
        return max(self.wh_lead, _ALIGN * ceil_div(h, _ALIGN) - h if h else 0)

    @staticmethod
    def _halo_vec(h: int) -> int:
        v = 2  # at least one dword
        while v < h:
            v *= 2
        return v

    @property
    def c_stride(self) -> int:
        return self.ck + self.lds_pad

    @property
    def weight_c_align(self) -> int:
        """``C`` multiple the repacked weights are zero-padded to
        (:func:`repack_weights_krsc`); a w_kcyx binary reads the graph's
        filter as is (c_mask: zero-padded in registers)."""
        return _ALIGN if self.c_mask and not self.w_kcyx else 1

    @property
    def row_stride(self) -> int:
        """LDS elements per window row with ``commit_skew``."""
        y = self.wh_lead + self.lds_row
        return y * self.c_stride + ceil_div(y, _ALIGN) * self.commit_skew * _ALIGN

    def x_elem(self, row: int, x: int, ch: int = 0) -> int:
        """LDS element index of window (row, LDS column x), channel ch."""
        if not self.commit_skew:
            e = (self.wh_lead + row * self.lds_row + x) * self.c_stride + ch
        else:
            y = x + self.wh_lead
            skew = (y // _ALIGN) * self.commit_skew * _ALIGN
            e = row * self.row_stride + y * self.c_stride + skew + ch
        return e

    @property
    def lds_x_elems(self) -> int:
        if self.commit_skew:
            return self.lds_h * self.row_stride
        return (self.wh_lead + self.lds_h * self.lds_row) * self.c_stride

    @property
    def lds_w_elems(self) -> int:
        p = self.problem
        return self.tile_k * p.KH * p.KW * self.ck

    @property
    def lds_bytes(self) -> int:
        if self.smallk:
            from kernels.common.conv_direct_nchw_fwd_smallk import smallk_lds_bytes

            return smallk_lds_bytes(self)
        # + one dump slot per tile for a partial last staging pass.
        return 2 * (self.lds_x_elems + _ALIGN + self.lds_w_elems + self.frag)

    @property
    def acc_vgprs(self) -> int:
        return (
            self.rows_per_wave
            * self.n_col_blocks
            * self.m_tiles_per_wave
            * self.acc_per_lane
        )

    def lds_col(self, x: int) -> int:
        """LDS position (within a row) of window column ``x``."""
        if self.col_split:
            return (x % 2) * self.plane_w + x // 2
        return x

    def grid(self) -> Tuple[int, int, int]:
        p = self.problem
        k_tiles = (
            p.groups * ceil_div(p.kpg, self.tile_k)
            if self.grouped
            else ceil_div(p.total_k, self.tile_k)
        )
        n = ceil_div(p.Wo, self.tile_j) * ceil_div(p.Ho, self.tile_i) * p.N * k_tiles
        if self.persist:
            return (min(n * self.split_c, self.persist * self.num_cus), 1, 1)
        return (n * self.split_c, 1, 1)

    @property
    def workspace_bytes(self) -> int:
        if self.split_c == 1:
            return 0
        p = self.problem
        return 4 * self.split_c * p.N * p.total_k * p.Ho * p.Wo

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}s{p.stride}p{p.PAD}",
            f"d{p.dil_h}x{p.dil_w}" if p.is_dilated else "",
            f"t{self.tile_i}x{self.tile_j}x{self.tile_k}",
            f"ck{self.ck}",
            f"w{self.waves_m}x{self.waves_n}",
            f"a{self.atom}",
            f"g{self.stage_group}",
            f"lp{self.lds_pad}",
            f"wp{self.lds_wpad}" if self.lds_wpad else "",
            "cs" if self.col_split else "",
            f"wpe{self.waves_per_eu}" if self.waves_per_eu else "",
            "pin" if self.pin_prefetch else "",
            f"sc{self.split_c}" if self.split_c > 1 else "",
            "wh" if self.whole_halo else "",
            "sk" if self.smallk else "",
            f"xg{self.swizzle_wgm}" if self.chiplet_swizzle else "",
            (
                f"xc{self.chiplet_chunk}"
                if self.chiplet_swizzle and self.chiplet_chunk != 64
                else ""
            ),
            f"ks{self.commit_skew}" if self.commit_skew else "",
            f"ls{self.load_spread}" if self.load_spread else "",
            f"ps{self.persist}" if self.persist else "",
            f"pe{self.persist_ep}" if self.persist_ep else "",
            "wt" if self.w_tail else "",
            "ct" if self.c_tail else "",
            "cm" if self.c_mask else "",
            "gr" if self.grouped else "",
            "rb" if self.row_bands else "",
            "wf" if self.w_flip else "",
            "wk" if self.w_kcyx else "",
            "bf16" if p.dtype == "bf16" else "",
        )

    def validate(self) -> None:
        p = self.problem
        if self.w_flip and (
            self.smallk or self.S != 1 or p.is_dilated or p.PAD < 0 or p.pad_w < -1
        ):
            raise ValueError(
                "w_flip (dgrad via the forward): stride 1, no dilation, no small-K, "
                "padding within the filter (KH-1-PAD, KW-1-PAD_W >= 0)"
            )
        if self.w_kcyx and self.smallk:
            raise ValueError("w_kcyx: no smallk")
        if self.w_kcyx and self.c_mask and self.w_flip:
            raise ValueError("w_kcyx with c_mask: no w_flip")
        if self.w_kcyx and self.w_flip:
            if self.persist:
                raise ValueError("w_kcyx with w_flip: no persist")
            if (self.problem.kpg * self.problem.KH * self.problem.KW) % _ALIGN:
                raise ValueError("w_kcyx with w_flip: K * KH * KW % 8 (aligned W rows)")
        if self.row_bands and (self.smallk or self.S != 1 or p.KH < 2 or p.dil_h < 2):
            raise ValueError(
                "row_bands: a dilated filter (dil_h > 1, KH > 1), stride 1"
            )
        if self.smallk:
            from kernels.common.conv_direct_nchw_fwd_smallk import smallk_reason

            why = smallk_reason(self)
            if why:
                raise ValueError(why)
            if p.dtype not in _DTYPES or p.groups != 1 or p.is_dilated:
                raise ValueError("smallk: fp16/bf16, groups 1, no dilation")
            if p.cpg % self.ck or p.W % _ALIGN or self.w_tail or self.c_tail:
                raise ValueError("smallk: C % ck, W % 8, no w_tail / c_tail")
            if self.c_mask or self.grouped:
                raise ValueError("smallk: no c_mask / grouped")
            return
        if p.dtype not in _DTYPES:
            raise ValueError(f"unsupported dtype {p.dtype!r} (16-bit storage only)")
        if self.grouped:
            if p.groups < 2:
                raise ValueError("grouped binaries serve groups > 1 only")
            if p.cpg < 2 or p.kpg < 2:
                raise ValueError("grouped: depthwise (1 channel per group) not served")
            if self.persist:
                raise ValueError("grouped: persist not supported")
        elif p.groups != 1:
            raise ValueError("groups==1 only")
        if p.stride not in (1, 2):
            raise ValueError(f"stride {p.stride} not supported (1 or 2)")
        if p.is_dilated and (p.stride != 1 or min(p.dil_h, p.dil_w) < 1):
            raise ValueError("a dilated filter takes stride 1 only")
        if self.atom not in _ATOMS:
            raise ValueError(f"unknown atom {self.atom!r}")
        t = self.atom_tile
        if self.tile_j % t or self.tile_j % _ALIGN:
            raise ValueError(f"tile_j must be a multiple of {t} and {_ALIGN}")
        if self.tile_k % t:
            raise ValueError(f"tile_k must be a multiple of {t}")
        if self.m_tiles_total % self.waves_m:
            raise ValueError("tile_k / atom not divisible by waves_m")
        if self.tile_i % self.waves_n:
            raise ValueError("tile_i not divisible by waves_n")
        if self.ck % self.atom_k or self.ck % _ALIGN:
            raise ValueError(f"ck must be a multiple of {self.atom_k} and {_ALIGN}")
        if self.stage_group not in (1, 2, 4, 8) or self.ck % self.stage_group:
            raise ValueError("stage_group must be 1/2/4/8 and divide ck")
        if self.lds_pad < 0 or self.lds_pad % _ALIGN:
            raise ValueError(f"lds_pad must be a non-negative multiple of {_ALIGN}")
        if self.lds_wpad < 0:
            raise ValueError("lds_wpad must be >= 0")
        if self.whole_halo and self.col_split:
            raise ValueError("whole_halo does not support col_split")
        if self.col_split and self.S != 2:
            raise ValueError("col_split needs stride 2")
        if self.waves_per_eu < 0:
            raise ValueError("waves_per_eu must be >= 0")
        if self.commit_skew < 0 or self.load_spread < 0 or self.swizzle_wgm < 1:
            raise ValueError("commit_skew / load_spread >= 0, swizzle_wgm >= 1")
        if self.c_mask:
            if self.c_tail:
                raise ValueError("c_mask and c_tail are exclusive")
            if not p.cpg % _ALIGN:
                raise ValueError(
                    f"c_mask binaries serve C % {_ALIGN} != 0 only (C {p.cpg})"
                )
            if self.persist or self.split_c > 1:
                raise ValueError("c_mask: persist / split_c not supported")
        elif self.c_tail:
            if not p.cpg % self.ck:
                raise ValueError(
                    f"c_tail binaries serve C % ck != 0 only (C {p.cpg}, ck {self.ck})"
                )
            if p.cpg % _ALIGN:
                # Whole W fragments and staging groups per channel tail.
                raise ValueError(f"c_tail: C {p.cpg} must be a multiple of {_ALIGN}")
            if self.persist or self.split_c > 1:
                raise ValueError("c_tail: persist / split_c not supported")
        elif p.cpg % self.ck:
            raise ValueError(f"C {p.cpg} not divisible by ck {self.ck}")
        if self.persist < 0 or self.num_cus < 1 or self.num_cus % self.num_xcds:
            raise ValueError("persist >= 0, num_cus a multiple of num_xcds")
        if self.persist_ep not in (0, 1) or (self.persist_ep and not self.persist):
            raise ValueError("persist_ep must be 0 or 1 and needs persist")
        if self.persist and self.split_c > 1:
            raise ValueError("persist: split_c 1 only")
        if self.split_c not in (1, 2, 4, 8, 16):
            raise ValueError("split_c must be 1/2/4/8/16")
        if (p.cpg // self.ck) % self.split_c:
            raise ValueError(f"C / ck not divisible by split_c {self.split_c}")
        if self.workspace_bytes > _OOB_BASE:
            raise ValueError("split_c workspace must fit below the masked offset")
        if self.w_tail:
            if not p.W % _ALIGN:
                raise ValueError(
                    f"w_tail binaries serve W % {_ALIGN} != 0 only (W {p.W})"
                )
        elif p.W % _ALIGN:
            raise ValueError(f"W {p.W} must be a multiple of {_ALIGN} (whole X runs)")
        if not (0 <= p.PAD_W <= _MAX_HALO) or self.halo_r > _MAX_HALO:
            raise ValueError(f"halo wider than {_MAX_HALO} columns")
        if max(p.PAD_W, self.halo_r) > _ALIGN and not self.whole_halo:
            raise ValueError("a halo wider than 8 columns needs whole_halo")
        if p.PAD < 0:
            raise ValueError("negative padding")
        if self.threads_per_block > 1024:
            raise ValueError("too many threads")
        if self.acc_vgprs > 256:
            raise ValueError(f"accumulators need {self.acc_vgprs} registers per lane")
        eb = 2
        big = max(
            eb * p.N * p.total_c * p.H * p.W,
            eb * p.total_c * p.total_k * p.KH * p.KW,
            eb * p.N * p.total_k * p.Ho * p.Wo,
        )
        if big + eb * self.ck * p.H * p.W > _OOB_BASE:
            raise ValueError("tensors must fit below the masked-access offset")


def is_valid_direct_nchw_fwd_spec(spec: DirectNchwFwdSpec, arch: str = "gfx950"):
    from rocke.core.arch import ArchTarget

    try:
        target = ArchTarget.from_gfx(arch)
        spec.validate()
        p = spec.problem
        t, k = spec.atom_tile, spec.atom_k
        ab = "bf16" if p.dtype == "bf16" else "f16"
        if not target.mma.has_shape(
            a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=t, n=t, k=k
        ):
            return False, f"missing mfma {spec.atom} {ab} on {arch}"
        if spec.wave_size != target.wave_size:
            return False, "wave size mismatch"
        if spec.threads_per_block > target.max_threads_per_block:
            return False, "too many threads for arch"
        if not target.fits_lds(spec.lds_bytes):
            return (
                False,
                f"LDS {spec.lds_bytes} B exceeds {target.lds_capacity_bytes} B",
            )
    except (ValueError, KeyError) as e:
        return False, str(e)
    return True, "ok"


# ---------------------------------------------------------------------------
# LDS bank-conflict model of the X fragment reads (gfx950 ds_read_b128)
# ---------------------------------------------------------------------------


def _b128_read_phase(lane: int) -> Tuple[int, int]:
    b = [(lane >> i) & 1 for i in range(6)]
    return b[5], b[4] ^ b[3] ^ b[2]


def x_read_conflict_ways(spec: DirectNchwFwdSpec) -> int:
    """Worst modelled bank-conflict degree of the X ``ds_read_b128`` reads.

    gfx950 groups the 64 lanes of a ``ds_read_b128`` into four 16-lane
    phases; within a phase, distinct addresses with the same byte address
    modulo 256 conflict (the lds-bank-conflict-expert gfx950 profile).
    Returns the largest number of distinct addresses sharing a class over
    every tap column the kernel reads (row offsets are wave-uniform).
    """
    AT, FRAG, CS, S = spec.atom_tile, spec.frag, spec.c_stride, spec.S
    worst = 1
    for s in range(spec.problem.KW):
        for cb in range(spec.n_col_blocks):
            groups: Dict[Tuple[int, int, int], set] = {}
            for lane in range(spec.wave_size):
                j = cb * AT + lane % AT
                col = spec.lds_col(j * S + s * spec.problem.dil_w)
                addr = 2 * spec.x_elem(0, col, (lane // AT) * FRAG)
                key = (*_b128_read_phase(lane), addr % 256)
                groups.setdefault(key, set()).add(addr)
            worst = max(worst, max(len(v) for v in groups.values()))
    return worst


def with_conflict_free_pad(spec: DirectNchwFwdSpec, pads=(0, 8, 16, 24, 32)):
    """``spec`` with the smallest ``lds_pad`` minimising the read model."""
    best = None
    for pad in pads:
        s2 = replace(spec, lds_pad=pad)
        key = (x_read_conflict_ways(s2), pad)
        if best is None or key < best:
            best = key
    return replace(spec, lds_pad=best[1])


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def build_direct_conv_nchw_fwd(
    spec: DirectNchwFwdSpec, arch: str = "gfx950"
) -> KernelDef:
    """Build the IR of one native-NCHW forward prototype kernel.

    Kernargs: the direct-conv forward ABI (:func:`emit_direct_params`) with
    ``A`` = X (NCHW), ``B`` = W repacked to ``[K][KH][KW][C]``, ``D`` = Y
    (NKHW); launch values from ``ConvArgs.from_problem(problem)``.
    """
    ok, why = is_valid_direct_nchw_fwd_spec(spec, arch)
    if not ok:
        raise ValueError(f"invalid DirectNchwFwdSpec for {arch}: {why}")
    if spec.smallk:
        from kernels.common.conv_direct_nchw_fwd_smallk import build_nchw_fwd_smallk

        return build_nchw_fwd_smallk(spec, arch)

    p = spec.problem
    dtype = p.dtype
    io = _io_type(dtype)
    EB = 2
    KH, KW, S = p.KH, p.KW, spec.S
    # Dilation: tap (r, s) reads window row row*S + r*DH, column + s*DW.
    DH, DW = p.dil_h, p.dil_w
    TI, TJ, TK, CK = spec.tile_i, spec.tile_j, spec.tile_k, spec.ck
    THREADS = spec.threads_per_block
    WAVE = spec.wave_size
    AT, AK, FRAG = spec.atom_tile, spec.atom_k, spec.frag
    ACC = spec.acc_per_lane
    QUADS = ACC // 4
    NCB = spec.n_col_blocks
    M_TILES = spec.m_tiles_total
    MT_W = spec.m_tiles_per_wave
    ROWS_W = spec.rows_per_wave
    KATOMS = spec.k_atoms
    CSTRIDE = spec.c_stride
    LDS_H, LDS_ROW = spec.lds_h, spec.lds_row
    G = spec.stage_group
    HALO_L, HALO_R = spec.halo_l, spec.halo_r
    HV_L = spec._halo_vec(HALO_L) if HALO_L else 0
    HV_R = spec._halo_vec(HALO_R) if HALO_R else 0
    BODY = spec.body_w
    N_TAPS = KH * KW
    SPLIT = spec.col_split
    SC = spec.split_c
    WH = spec.whole_halo
    SKEW = spec.commit_skew
    LEAD = 0 if SKEW else spec.wh_lead * CSTRIDE
    RSE = spec.row_stride
    WT = spec.w_tail
    # c_mask runs the c_tail chunking with per-channel X masks.
    CM = spec.c_mask
    CT = spec.c_tail or CM
    GR = spec.grouped
    RB = spec.row_bands
    WF = spec.w_flip
    WK = spec.w_kcyx

    def w_tap(tap: Value) -> Value:
        """The W source tap of ``tap`` (w_flip: the rotated filter)."""
        return b.sub(b.const_i32(N_TAPS - 1), tap) if WF else tap

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)
    params = emit_direct_params(b, io_type=io)
    X, Wt, Y = params["A"], params["B"], params["D"]
    p_Hi, p_Wi = params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    C = params["p_total_c"]
    K = params["p_total_k"]
    # Image strides span every group; C / K below are per group (grouped).
    C_img, K_img = C, K
    if GR:
        C = b.div(C_img, params["p_groups"])
        K = b.div(K_img, params["p_groups"])

    c0 = b.const_i32(0)
    c1 = b.const_i32(1)
    c_eb = b.const_i32(EB)
    oob = b.const_i32(_OOB_BASE)
    x_rsrc = b.buffer_rsrc(X, params["A_bytes"])
    w_rsrc = b.buffer_rsrc(Wt, params["B_bytes"])
    y_rsrc = b.buffer_rsrc(Y, params["D_bytes"])

    x_c_stride = b.mul(p_Hi, p_Wi)
    x_n_stride = b.mul(C_img, x_c_stride)
    y_k_stride = b.mul(p_Ho, p_Wo)
    y_n_stride = b.mul(K_img, y_k_stride)
    # Channel stride of the repacked weights: C, padded to weight_c_align.
    if CM:
        C_W = b.mul(
            b.div(b.add(C, b.const_i32(_ALIGN - 1)), b.const_i32(_ALIGN)),
            b.const_i32(_ALIGN),
        )
    else:
        C_W = C

    x_stage = spec.lds_x_elems + _ALIGN
    w_stage = spec.lds_w_elems + FRAG
    X_smem = b.smem_alloc(io, [1, x_stage], name_hint="lds_x")
    W_smem = b.smem_alloc(io, [1, w_stage], name_hint="lds_w")
    # w_kcyx + w_flip: W rows of this pass's C' channels ([C'][K'][taps]).
    WT_RAW = WK and WF
    x_dump = b.const_i32(spec.lds_x_elems)
    w_dump = spec.lds_w_elems

    tid = b.thread_id_x()
    lane = b.mod(tid, b.const_i32(WAVE))
    wave_id = b.div(tid, b.const_i32(WAVE))
    wave_m = b.div(wave_id, b.const_i32(spec.waves_n))
    wave_n = b.mod(wave_id, b.const_i32(spec.waves_n))
    lane_lo = b.mod(lane, b.const_i32(AT))
    lane_hi = b.div(lane, b.const_i32(AT))

    # ---- grid decode: k tile fastest (the X window is shared by k tiles) --
    n_jt = b.div(b.add(p_Wo, b.const_i32(TJ - 1)), b.const_i32(TJ))
    n_it = b.div(b.add(p_Ho, b.const_i32(TI - 1)), b.const_i32(TI))
    n_kt = b.div(b.add(K, b.const_i32(TK - 1)), b.const_i32(TK))
    if GR:
        # Group-major k tiles: tile k_tile of group k_tile / (k tiles of one).
        n_ktg = n_kt
        n_kt = b.mul(n_ktg, params["p_groups"])

    def decode(wgid: Value):
        """Tile coordinates of (virtual) workgroup ``wgid``."""
        s_idx = None
        if spec.chiplet_swizzle:
            from rocke.helpers.grid import chiplet_aware_super_tile_dynamic

            # Split-major cell axis: the splits count as more spatial cells.
            n_cells = b.mul(b.mul(n_jt, n_it), params["p_N"])
            n_cols = b.mul(n_cells, b.const_i32(SC)) if SC > 1 else n_cells
            sw = chiplet_aware_super_tile_dynamic(
                b,
                wgid,
                num_pid_m=n_kt,
                num_pid_n=n_cols,
                wgm=spec.swizzle_wgm,
                num_xcds=spec.num_xcds,
                chunk_size=spec.chiplet_chunk,
            )
            k_tile, cell = sw.row, sw.col
            if SC > 1:
                s_idx = b.div(cell, n_cells)
                cell = b.mod(cell, n_cells)
        else:
            if SC > 1:
                # Split index outermost: wgid = s_idx * tiles + tile.
                n_tiles = b.mul(b.mul(b.mul(n_jt, n_it), params["p_N"]), n_kt)
                s_idx = b.div(wgid, n_tiles)
                wgid = b.mod(wgid, n_tiles)
            k_tile = b.mod(wgid, n_kt)
            cell = b.div(wgid, n_kt)
        if WT:
            # Tiles in reverse: the tiles that hold the outputs of X's last
            # element (tail_end_fix) start first, off the tail of the grid.
            k_tile = b.sub(b.sub(n_kt, c1), k_tile)
            cell = b.sub(b.sub(b.mul(b.mul(n_jt, n_it), params["p_N"]), c1), cell)
            if SC > 1:
                s_idx = b.sub(b.const_i32(SC - 1), s_idx)
        g_k0 = None
        if GR:
            grp = b.div(k_tile, n_ktg)
            k_tile = b.mod(k_tile, n_ktg)
            g_k0 = b.mul(grp, K)  # the group's first output channel
        n_ij = b.mul(n_jt, n_it)
        n_img = b.div(cell, n_ij)
        st = b.mod(cell, n_ij)
        j_tile = b.mod(st, n_jt)
        i_tile = b.div(st, n_jt)
        i0 = b.mul(i_tile, b.const_i32(TI))
        j0 = b.mul(j_tile, b.const_i32(TJ))
        k_base = b.mul(k_tile, b.const_i32(TK))

        x_img = b.mul(n_img, x_n_stride)
        if GR:
            # The group's input channel planes.
            x_img = b.add(x_img, b.mul(b.mul(grp, C), x_c_stride))
        row0 = b.sub(b.mul(i0, b.const_i32(S)), b.const_i32(p.PAD))  # first X row
        xcol0 = b.mul(j0, b.const_i32(S))  # first body column (multiple of 8)
        return dict(
            s_idx=s_idx,
            n_img=n_img,
            i0=i0,
            j0=j0,
            k_base=k_base,
            x_img=x_img,
            row0=row0,
            xcol0=xcol0,
            g_k0=g_k0,
            grp=grp if GR else None,
        )

    wg0 = b.block_id_x()
    T0 = decode(wg0)

    # w_tail: per x unit (in x_units order), W minus its first load column;
    # element e is kept only when e < that (persist: carried per tile).
    x_rem: List[Value] = []
    # c_tail: channel group of each x unit (in x_units order) and first
    # chunk-relative channel of each W slot; masked against the chunk's
    # channels left (C % 8 == 0: whole groups / fragments).
    x_cg: List[Value] = []
    w_cin: List[Value] = []

    def stage_meta(T):
        """(x units, w meta) of tile ``T``: offsets are tile-dependent,
        LDS destinations are not."""
        x_img, row0, xcol0, k_base = T["x_img"], T["row0"], T["xcol0"], T["k_base"]
        g_k0 = T["g_k0"]
        # ---- X staging metadata ------------------------------------------------
        n_kg = CK // G
        NV = BODY // _ALIGN

        def _unit_passes(n_units: int):
            out = []
            for j in range(ceil_div(n_units, THREADS)):
                u = b.add(tid, b.const_i32(j * THREADS)) if j else tid
                in_tile = (
                    b.cmp_lt(u, b.const_i32(n_units)) if n_units % THREADS else None
                )
                out.append((u, in_tile))
            return out

        def _row_meta(u, n_inner):
            """Split ``u`` = (cg, row, inner) with inner fastest."""
            inner = b.mod(u, b.const_i32(n_inner)) if n_inner > 1 else c0
            rest = b.div(u, b.const_i32(n_inner)) if n_inner > 1 else u
            row = b.mod(rest, b.const_i32(LDS_H))
            cg = b.div(rest, b.const_i32(LDS_H))
            if RB:
                # Band row // TI (filter row) of the dilated filter, row % TI in it.
                band = b.div(row, b.const_i32(TI)) if TI > 1 else row
                h = b.add(row0, b.mul(band, b.const_i32(DH)))
                if TI > 1:
                    h = b.add(h, b.mod(row, b.const_i32(TI)))
            else:
                h = b.add(row0, row)
            ok_h = b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Hi))
            cc0 = b.mul(cg, b.const_i32(G))
            src = b.add(b.add(x_img, b.mul(cc0, x_c_stride)), b.mul(h, p_Wi))
            return inner, row, cg, ok_h, src

        def _pos(row, x_const_or_val, cg):
            """LDS element index of window (row, column x), channel group cg."""
            if SKEW:
                y = b.add(x_const_or_val, b.const_i32(spec.wh_lead))
                sk = b.mul(b.div(y, b.const_i32(_ALIGN)), b.const_i32(SKEW * _ALIGN))
                d = b.add(b.mul(row, b.const_i32(RSE)), b.mul(y, b.const_i32(CSTRIDE)))
                return b.add(b.add(d, sk), b.mul(cg, b.const_i32(G)))
            d = b.add(
                b.mul(
                    b.add(b.mul(row, b.const_i32(LDS_ROW)), x_const_or_val),
                    b.const_i32(CSTRIDE),
                ),
                b.mul(cg, b.const_i32(G)),
            )
            return b.add(d, b.const_i32(LEAD)) if LEAD else d

        # Body: window columns [HALO_L, HALO_L + BODY) == input [xcol0, xcol0+BODY).
        body = []
        if WH:
            # Runs v' in [0, NL + NV + NR): input columns xcol0 + 8*(v'-NL);
            # the first NL / last NR are the halo runs (one each up to 8
            # columns), their unused columns fall into the row slack.
            NL, NR = ceil_div(HALO_L, _ALIGN), ceil_div(HALO_R, _ALIGN)
            n_runs = NV + NL + NR
            for u, in_tile in _unit_passes(n_kg * LDS_H * n_runs):
                v, row, cg, ok_h, src = _row_meta(u, n_runs)
                w0 = b.add(xcol0, b.mul(v, b.const_i32(_ALIGN)))
                if NL:
                    w0 = b.sub(w0, b.const_i32(_ALIGN * NL))
                if WT:
                    x_rem.append(b.sub(p_Wi, w0))
                if CT:
                    x_cg.append(cg)
                valid = b.land(ok_h, b.land(b.cmp_ge(w0, c0), b.cmp_lt(w0, p_Wi)))
                if in_tile is not None:
                    valid = b.land(valid, in_tile)
                off = b.select(valid, b.mul(b.add(src, w0), c_eb), oob)
                dsts = []
                for e in range(_ALIGN):
                    x = HALO_L - _ALIGN * NL + e
                    d = _pos(
                        row, b.add(b.mul(v, b.const_i32(_ALIGN)), b.const_i32(x)), cg
                    )
                    if in_tile is not None:
                        d = b.select(in_tile, d, x_dump)
                    dsts.append(d)
                body.append((off, list(range(_ALIGN)), dsts, _ALIGN))
        for u, in_tile in _unit_passes(0 if WH else n_kg * LDS_H * NV):
            v, row, cg, ok_h, src = _row_meta(u, NV)
            w0 = b.add(xcol0, b.mul(v, b.const_i32(_ALIGN)))
            if WT:
                x_rem.append(b.sub(p_Wi, w0))
            if CT:
                x_cg.append(cg)
            valid = b.land(ok_h, b.cmp_lt(w0, p_Wi))
            if in_tile is not None:
                valid = b.land(valid, in_tile)
            off = b.select(valid, b.mul(b.add(src, w0), c_eb), oob)
            # Window column of element e: HALO_L + 8*v + e. With col_split the
            # plane is fixed by the parity of (HALO_L + e) (8*v is even).
            dsts = []
            for e in range(_ALIGN):
                x = HALO_L + e
                if SPLIT:
                    colv = b.add(
                        b.mul(v, b.const_i32(_ALIGN // 2)),
                        b.const_i32((x % 2) * spec.plane_w + x // 2),
                    )
                else:
                    colv = b.add(b.mul(v, b.const_i32(_ALIGN)), b.const_i32(x))
                d = _pos(row, colv, cg)
                if in_tile is not None:
                    d = b.select(in_tile, d, x_dump)
                dsts.append(d)
            body.append((off, list(range(_ALIGN)), dsts, _ALIGN))

        # Halo columns: one aligned HV-wide load per (cg, row); only the columns
        # adjacent to the body are written.
        halos = []
        for side, h, hv in (("l", HALO_L, HV_L), ("r", HALO_R, HV_R)):
            if not h or WH:
                continue
            for u, in_tile in _unit_passes(n_kg * LDS_H):
                _, row, cg, ok_h, src = _row_meta(u, 1)
                if side == "l":
                    w0 = b.sub(xcol0, b.const_i32(hv))
                    valid = b.land(ok_h, b.cmp_ge(w0, c0))
                    elems = list(range(hv - h, hv))
                    xs_ = [e - (hv - h) for e in elems]  # window columns 0..h-1
                else:
                    w0 = b.add(xcol0, b.const_i32(BODY))
                    valid = b.land(ok_h, b.cmp_lt(w0, p_Wi))
                    elems = list(range(h))
                    xs_ = [HALO_L + BODY + e for e in elems]
                if WT:
                    x_rem.append(b.sub(p_Wi, w0))
                if CT:
                    x_cg.append(cg)
                if in_tile is not None:
                    valid = b.land(valid, in_tile)
                off = b.select(valid, b.mul(b.add(src, w0), c_eb), oob)
                dsts = []
                for x in xs_:
                    d = _pos(row, b.const_i32(spec.lds_col(x)), cg)
                    if in_tile is not None:
                        d = b.select(in_tile, d, x_dump)
                    dsts.append(d)
                halos.append((off, elems, dsts, hv))

        x_units = body + halos

        # ---- W staging metadata: fragment-slot layout, [K][KH][KW][C] source --
        if WT_RAW:
            return body + halos, _w_meta_raw(k_base, T.get("grp"))
        if WK:
            return body + halos, _w_meta_kcyx(k_base, g_k0)
        W_SLOTS = N_TAPS * M_TILES * KATOMS * WAVE
        w_meta = []
        for j in range(ceil_div(W_SLOTS, THREADS)):
            g = b.add(tid, b.const_i32(j * THREADS))
            g_lane = b.mod(g, b.const_i32(WAVE))
            rest = b.div(g, b.const_i32(WAVE))
            katom = b.mod(rest, b.const_i32(KATOMS))
            rest2 = b.div(rest, b.const_i32(KATOMS))
            m_tile = b.mod(rest2, b.const_i32(M_TILES))
            tap = b.div(rest2, b.const_i32(M_TILES))
            k_out = b.add(
                k_base,
                b.add(b.mul(m_tile, b.const_i32(AT)), b.mod(g_lane, b.const_i32(AT))),
            )
            c_in = b.add(
                b.mul(katom, b.const_i32(AK)),
                b.mul(b.div(g_lane, b.const_i32(AT)), b.const_i32(FRAG)),
            )
            if CT:
                w_cin.append(c_in)
            valid = b.cmp_lt(k_out, K)
            lds_idx = b.mul(g, b.const_i32(FRAG))
            if W_SLOTS % THREADS:
                in_tile = b.cmp_lt(g, b.const_i32(W_SLOTS))
                valid = b.land(valid, in_tile)
                lds_idx = b.select(in_tile, lds_idx, b.const_i32(w_dump))
            k_row = b.add(g_k0, k_out) if GR else k_out
            elems = b.add(
                b.mul(b.add(b.mul(k_row, b.const_i32(N_TAPS)), w_tap(tap)), C_W),
                c_in,
            )
            w_meta.append((b.select(valid, b.mul(elems, c_eb), oob), lds_idx))
        return body + halos, w_meta

    def _w_meta_kcyx(k_base, g_k0):
        """w_kcyx: one unit per (m_tile, katom, lane) = the FRAG channels of
        that fragment over every tap, a contiguous KCYX run; its LDS slots
        are the fragment slots of taps 0..N_TAPS-1 (stride UNITS slots)."""
        UNITS = M_TILES * KATOMS * WAVE
        meta = []
        for j in range(ceil_div(UNITS, THREADS)):
            g = b.add(tid, b.const_i32(j * THREADS))
            g_lane = b.mod(g, b.const_i32(WAVE))
            rest = b.div(g, b.const_i32(WAVE))
            katom = b.mod(rest, b.const_i32(KATOMS))
            m_tile = b.div(rest, b.const_i32(KATOMS))
            k_out = b.add(
                k_base,
                b.add(b.mul(m_tile, b.const_i32(AT)), b.mod(g_lane, b.const_i32(AT))),
            )
            c_in = b.add(
                b.mul(katom, b.const_i32(AK)),
                b.mul(b.div(g_lane, b.const_i32(AT)), b.const_i32(FRAG)),
            )
            if CT:
                w_cin.append(c_in)
            valid = b.cmp_lt(k_out, K)
            idxs = [
                b.mul(b.add(g, b.const_i32(t * UNITS)), b.const_i32(FRAG))
                for t in range(N_TAPS)
            ]
            if UNITS % THREADS:
                in_tile = b.cmp_lt(g, b.const_i32(UNITS))
                valid = b.land(valid, in_tile)
                idxs = [b.select(in_tile, d, b.const_i32(w_dump)) for d in idxs]
            k_row = b.add(g_k0, k_out) if GR else k_out
            elems = b.mul(b.add(b.mul(k_row, C), c_in), b.const_i32(N_TAPS))
            meta.append((b.select(valid, b.mul(elems, c_eb), oob), idxs))
        return meta

    # w_kcyx + w_flip: per unit (FRAG rows of the chunk x one 8-element run of
    # the tile's [k' * taps] span) the LDS slot of each of its 8 positions
    # (tile-independent, filled by _w_meta_raw).
    raw_dsts: List[List[Value]] = []

    def _w_meta_raw(k_base, grp):
        """w_kcyx + w_flip: unit = (row group rg, run v): rows rg*FRAG .. +FRAG-1
        of the chunk, elements v*8 .. v*8+7 of their tile span, which starts at
        ((grp*C + row) * K + k_base) * taps."""
        VR = TK * N_TAPS // _ALIGN
        RG = CK // FRAG
        UNITS = RG * VR
        meta = []
        fill = not raw_dsts
        for j in range(ceil_div(UNITS, THREADS)):
            u = b.add(tid, b.const_i32(j * THREADS))
            v = b.mod(u, b.const_i32(VR))
            rg = b.div(u, b.const_i32(VR))
            r0 = b.mul(rg, b.const_i32(FRAG))
            if CT:
                w_cin.append(r0)
            pos = b.add(
                b.mul(k_base, b.const_i32(N_TAPS)), b.mul(v, b.const_i32(_ALIGN))
            )
            valid = b.cmp_lt(pos, b.mul(K, b.const_i32(N_TAPS)))
            in_tile = b.cmp_lt(u, b.const_i32(UNITS)) if UNITS % THREADS else None
            if in_tile is not None:
                valid = b.land(valid, in_tile)
            row = b.add(b.mul(grp, C), r0) if grp is not None else r0
            elems = b.add(b.mul(b.mul(row, K), b.const_i32(N_TAPS)), pos)
            meta.append((b.select(valid, b.mul(elems, c_eb), oob), None))
            if fill:
                # Slot of position e: k' = (v*8 + e) // taps, tap (v*8 + e) % taps
                # (flipped), channels r0 .. r0+FRAG-1 = one fragment.
                katom = b.div(r0, b.const_i32(AK))
                lane_hi = b.div(b.mod(r0, b.const_i32(AK)), b.const_i32(FRAG))
                dsts = []
                for e in range(_ALIGN):
                    q = b.add(b.mul(v, b.const_i32(_ALIGN)), b.const_i32(e))
                    k_l = b.div(q, b.const_i32(N_TAPS))
                    tap = w_tap(b.mod(q, b.const_i32(N_TAPS)))
                    m_tile = b.div(k_l, b.const_i32(AT))
                    g_lane = b.add(
                        b.mod(k_l, b.const_i32(AT)), b.mul(lane_hi, b.const_i32(AT))
                    )
                    g = b.add(
                        b.mul(
                            b.add(
                                b.mul(
                                    b.add(b.mul(tap, b.const_i32(M_TILES)), m_tile),
                                    b.const_i32(KATOMS),
                                ),
                                katom,
                            ),
                            b.const_i32(WAVE),
                        ),
                        g_lane,
                    )
                    d = b.mul(g, b.const_i32(FRAG))
                    if in_tile is not None:
                        d = b.select(in_tile, d, b.const_i32(w_dump))
                    dsts.append(d)
                raw_dsts.append(dsts)
        return meta

    x_units, w_meta = stage_meta(T0)

    assert not WT or len(x_rem) == len(x_units)
    assert not CT or (len(x_cg) == len(x_units) and len(w_cin) == len(w_meta))

    x_chunk_bytes = b.mul(b.mul(b.const_i32(CK), x_c_stride), c_eb)
    if WT_RAW:
        w_chunk_bytes = b.mul(b.const_i32(CK * N_TAPS * EB), K)
        row_step = [None] + [
            b.mul(K, b.const_i32(i * N_TAPS * EB)) for i in range(1, FRAG)
        ]
    else:
        w_chunk_bytes = b.const_i32(CK * N_TAPS * EB if WK else CK * EB)

    def load_thunks(cx: Value, cw: Value, x_offs=None, w_offs=None, ch=None):
        """(x loads, w loads) as deferred emitters, in issue order. ``ch``:
        the chunk index of (cx, cw) (``c_tail`` masks)."""
        if x_offs is None:
            x_offs = [u[0] for u in x_units]
            w_offs = [m[0] for m in w_meta]
        x_keep = None
        if CT:
            # Channels left from this chunk's first one; units / fragments at
            # or past it read zero (out-of-bounds offset).
            c_left = b.sub(C, b.mul(ch, b.const_i32(CK)))
            if CM:
                # Per channel load: channel cg*G + e of the chunk.
                x_keep = []
                for cg in x_cg:
                    cc = b.mul(cg, b.const_i32(G)) if G > 1 else cg
                    x_keep.append(
                        [
                            b.cmp_lt(b.add(cc, b.const_i32(e)) if e else cc, c_left)
                            for e in range(G)
                        ]
                    )
            else:
                g_left = b.div(c_left, b.const_i32(G)) if G > 1 else c_left
                x_offs = [
                    b.select(b.cmp_lt(cg, g_left), o, oob)
                    for o, cg in zip(x_offs, x_cg)
                ]
            w_offs = [
                b.select(b.cmp_lt(ci_, c_left), o, oob) for o, ci_ in zip(w_offs, w_cin)
            ]
        xs = []
        for ui, (u_off, (_o, _elems, _dsts, width)) in enumerate(zip(x_offs, x_units)):
            for e in range(G):
                off = u_off
                if x_keep is not None:
                    off = b.select(x_keep[ui][e], u_off, oob)

                def ld(off=off, e=e, width=width):
                    a = (
                        b.add(off, b.add(cx, b.mul(x_c_stride, b.const_i32(e * EB))))
                        if e
                        else b.add(off, cx)
                    )
                    return _buf_load_vN(b, dtype, x_rsrc, a, c0, width // 2)

                xs.append(ld)
        if WT_RAW:
            # FRAG row loads per unit (row i at + i * K * taps elements).
            ws = [
                (
                    lambda off=off, i=i: _buf_load_vN(
                        b,
                        dtype,
                        w_rsrc,
                        b.add(b.add(off, cw), row_step[i]) if i else b.add(off, cw),
                        c0,
                        _ALIGN // 2,
                    )
                )
                for off in w_offs
                for i in range(FRAG)
            ]
            return xs, ws
        if WK and CM:
            # c_mask: the run element by element (2-byte loads, any alignment),
            # channel c of the unit out of bounds (zero) at or past C.
            ws = []
            for ui, off in enumerate(w_offs):
                for c in range(FRAG):
                    o_c = off
                    if c:
                        keep = b.cmp_lt(b.add(w_cin[ui], b.const_i32(c)), c_left)
                        o_c = b.select(keep, off, oob)
                    for t in range(N_TAPS):
                        ws.append(
                            lambda o_c=o_c, c=c, t=t: _buf_load_1(
                                b,
                                dtype,
                                w_rsrc,
                                b.add(
                                    b.add(o_c, cw),
                                    b.const_i32((c * N_TAPS + t) * EB),
                                ),
                            )
                        )
            return xs, ws
        if WK:
            # N_TAPS FRAG-wide loads per unit (its contiguous [c][tap] run).
            ws = [
                (
                    lambda off=off, t=t: _buf_load_vN(
                        b,
                        dtype,
                        w_rsrc,
                        b.add(b.add(off, cw), b.const_i32(t * FRAG * EB)),
                        c0,
                        FRAG // 2,
                    )
                )
                for off in w_offs
                for t in range(N_TAPS)
            ]
            return xs, ws
        ws = [
            (
                lambda off=off: _buf_load_vN(
                    b, dtype, w_rsrc, b.add(off, cw), c0, FRAG // 2
                )
            )
            for off in w_offs
        ]
        return xs, ws

    def issue_loads(cx: Value, cw: Value, x_offs=None, w_offs=None, ch=None):
        xt, wt = load_thunks(cx, cw, x_offs, w_offs, ch)
        return [f() for f in xt], [f() for f in wt]

    def commit(xs, ws, xr=None):
        i = 0
        if WT:
            zero = b.vec_extract(b.zero_vec(io, 2), 0)
            if xr is None:
                xr = x_rem
        for ui, (_off, elems, dsts, _width) in enumerate(x_units):
            runs = xs[i : i + G]
            i += G
            for e, d in zip(elems, dsts):
                vals = [b.vec_extract(r, e) for r in runs]
                if WT:
                    # Column (first load column + e) at or past W: zero.
                    keep = b.cmp_lt(b.const_i32(e), xr[ui])
                    vals = [b.select(keep, v, zero) for v in vals]
                if G == 1:
                    b.smem_store_vN(X_smem, [c0, d], vals[0], 1)
                else:
                    b.smem_store_vN(X_smem, [c0, d], b.vec_pack(vals, io), G)
        if WT_RAW:
            # Position e of the FRAG rows -> one fragment (channels = rows).
            for ui, dsts in enumerate(raw_dsts):
                rows_v = ws[ui * FRAG : (ui + 1) * FRAG]
                for e, d in enumerate(dsts):
                    vals = [b.vec_extract(rv, e) for rv in rows_v]
                    b.smem_store_vN(W_smem, [c0, d], b.vec_pack(vals, io), FRAG)
            return
        if WK and CM:
            # One element per (channel c, tap t): fragment of tap t.
            per = FRAG * N_TAPS
            for ui, (_, idxs) in enumerate(w_meta):
                run = ws[ui * per : (ui + 1) * per]
                for t, d in enumerate(idxs):
                    vals = [run[c * N_TAPS + t] for c in range(FRAG)]
                    b.smem_store_vN(W_smem, [c0, d], b.vec_pack(vals, io), FRAG)
            return
        if WK:
            # Run element c * N_TAPS + t -> fragment of tap t, channel c.
            for ui, (_, idxs) in enumerate(w_meta):
                run = ws[ui * N_TAPS : (ui + 1) * N_TAPS]
                for t, d in enumerate(idxs):
                    vals = []
                    for c in range(FRAG):
                        e = c * N_TAPS + t
                        vals.append(b.vec_extract(run[e // FRAG], e % FRAG))
                    b.smem_store_vN(W_smem, [c0, d], b.vec_pack(vals, io), FRAG)
            return
        for (_, lds_idx), v in zip(w_meta, ws):
            b.smem_store_vN(W_smem, [c0, lds_idx], v, FRAG)

    # ---- LDS read bases ---------------------------------------------------
    # Lane (lane_lo, lane_hi) of col block cb reads output column
    # j = cb*AT + lane_lo at tap s: window column j*S + s.
    if SPLIT:
        lane_col = lane_lo  # j*2 + s -> plane s%2, position j + s//2
    else:
        lane_col = b.mul(lane_lo, b.const_i32(S)) if S > 1 else lane_lo
    x_base = b.add(
        b.mul(
            b.add(b.mul(wave_n, b.const_i32(ROWS_W * S * LDS_ROW)), lane_col),
            b.const_i32(CSTRIDE),
        ),
        b.mul(lane_hi, b.const_i32(FRAG)),
    )
    if LEAD:
        x_base = b.add(x_base, b.const_i32(LEAD))
    w_base = b.add(
        b.mul(wave_m, b.const_i32(MT_W * KATOMS * WAVE * FRAG)),
        b.mul(lane, b.const_i32(FRAG)),
    )

    def read_w(tap: int, mt: int, katom: int) -> Value:
        off = ((tap * M_TILES + mt) * KATOMS + katom) * WAVE * FRAG
        return b.smem_load_vN(
            W_smem, c0, b.add(w_base, b.const_i32(off)), dtype=io, n=FRAG
        )

    def _col_off(cb: int, s: int) -> int:
        if SPLIT:
            return (s % 2) * spec.plane_w + cb * AT + s // 2
        return cb * AT * S + s

    skew_bases: Dict[int, Value] = {}

    def _skew_base(r: int) -> Value:
        # Lane part of window column c' + l (c' = 8q + r): the skew of
        # c' + l is (q + (r + l) // 8) * SKEW units.
        if r not in skew_bases:
            sk = b.div(b.add(lane_col, b.const_i32(r)), b.const_i32(_ALIGN))
            skew_bases[r] = b.add(
                b.add(
                    b.mul(wave_n, b.const_i32(ROWS_W * S * RSE)),
                    b.mul(lane_col, b.const_i32(CSTRIDE)),
                ),
                b.add(
                    b.mul(sk, b.const_i32(SKEW * _ALIGN)),
                    b.mul(lane_hi, b.const_i32(FRAG)),
                ),
            )
        return skew_bases[r]

    def read_x(lrow: int, cb: int, s: int, katom: int) -> Value:
        if SKEW:
            cp = _col_off(cb, s) + spec.wh_lead
            q, r = divmod(cp, _ALIGN)
            off = lrow * RSE + cp * CSTRIDE + q * SKEW * _ALIGN + katom * AK
            return b.smem_load_vN(
                X_smem, c0, b.add(_skew_base(r), b.const_i32(off)), dtype=io, n=FRAG
            )
        off = (lrow * LDS_ROW + _col_off(cb, s)) * CSTRIDE + katom * AK
        return b.smem_load_vN(
            X_smem, c0, b.add(x_base, b.const_i32(off)), dtype=io, n=FRAG
        )

    def _mfma(a: Value, bv: Value, acc: Value) -> Value:
        fn = getattr(b, f"mfma_f32_{spec.atom}_{'bf16' if dtype == 'bf16' else 'f16'}")
        return fn(a, bv, acc)

    acc_idx: Dict[Tuple[int, int, int], int] = {}
    for row in range(ROWS_W):
        for cb in range(NCB):
            for mt in range(MT_W):
                acc_idx[(row, cb, mt)] = len(acc_idx)
    n_acc = len(acc_idx)

    N_MFMA = KATOMS * KW * KH * ROWS_W * NCB * MT_W

    def emit_mfmas(accs, hook=None):
        # Tap column s outer: the X fragments of one (row, cb, s) are reused
        # by every r that lands on the same window row.
        n = 0
        for katom in range(KATOMS):
            wf: Dict[Tuple[int, int], Value] = {}
            for s in range(KW):
                xf: Dict[Tuple[int, int], Value] = {}
                for r in range(KH):
                    tap = r * KW + s
                    for mt in range(MT_W):
                        if (tap, mt) not in wf:
                            wf[(tap, mt)] = read_w(tap, mt, katom)
                    for row in range(ROWS_W):
                        lrow = r * TI + row if RB else row * S + r * DH
                        for cb in range(NCB):
                            key = (lrow, cb)
                            if key not in xf:
                                xf[key] = read_x(lrow, cb, s * DW, katom)
                            for mt in range(MT_W):
                                if hook is not None:
                                    hook(n)
                                n += 1
                                ix = acc_idx[(row, cb, mt)]
                                accs[ix] = _mfma(xf[key], wf[(tap, mt)], accs[ix])

    def epilogue(accs_out, T):
        k_base, i0, j0, n_img, s_idx = (
            T[k] for k in ("k_base", "i0", "j0", "n_img", "s_idx")
        )
        # ---- epilogue: NKHW, wo-contiguous dwordx2 stores ----------------------
        k_wave = b.add(k_base, b.mul(wave_m, b.const_i32(MT_W * AT)))
        i_wave = b.add(i0, b.mul(wave_n, b.const_i32(ROWS_W)))
        y_img = b.mul(n_img, y_n_stride)
        if SC > 1:
            # D is the fp32 workspace: slab s_idx of [split_c, N, K, Ho, Wo].
            y_img = b.add(y_img, b.mul(s_idx, b.mul(params["p_N"], y_n_stride)))
            c_f32 = b.const_i32(4)
        lane_j = b.mul(lane_hi, b.const_i32(4))
        for mt in range(MT_W):
            k_out = b.add(b.add(k_wave, b.const_i32(mt * AT)), lane_lo)
            k_ok = b.cmp_lt(k_out, K)
            k_row = b.add(T["g_k0"], k_out) if GR else k_out
            k_off = b.add(y_img, b.mul(k_row, y_k_stride))
            for row in range(ROWS_W):
                ho = b.add(i_wave, b.const_i32(row))
                hk_ok = b.land(k_ok, b.cmp_lt(ho, p_Ho))
                row_off = b.add(k_off, b.mul(ho, p_Wo))
                for cb in range(NCB):
                    acc = accs_out[acc_idx[(row, cb, mt)]]
                    vals = acc if SC > 1 else _trunc_f32(b, dtype, acc)
                    for q in range(QUADS):
                        wo = b.add(
                            j0, b.add(b.const_i32(cb * AT + q * (AT // 4)), lane_j)
                        )
                        comps = [b.vec_extract(vals, 4 * q + e) for e in range(4)]
                        if SC == 1:
                            vec = b.vec_pack(comps, io)
                        d_el = b.add(row_off, wo)
                        full = b.land(hk_ok, b.cmp_lt(b.add(wo, b.const_i32(3)), p_Wo))
                        if SC > 1:
                            br = b.scf_if_else(full)
                            with br as (then_ctx, else_ctx):
                                with then_ctx:
                                    b.buffer_store_vN_f32(
                                        y_rsrc,
                                        b.mul(d_el, c_f32),
                                        c0,
                                        b.vec_pack(comps, F32),
                                        4,
                                    )
                                with else_ctx:
                                    for e in range(4):
                                        we = b.add(wo, b.const_i32(e)) if e else wo
                                        ok_e = b.land(hk_ok, b.cmp_lt(we, p_Wo))
                                        de = b.add(d_el, b.const_i32(e)) if e else d_el
                                        o = b.select(ok_e, b.mul(de, c_f32), oob)
                                        b.buffer_store_f32(y_rsrc, o, c0, comps[e])
                            continue
                        br = b.scf_if_else(full)
                        with br as (then_ctx, else_ctx):
                            with then_ctx:
                                _buf_store_vN(
                                    b, dtype, y_rsrc, b.mul(d_el, c_eb), c0, vec, 2
                                )
                            with else_ctx:
                                for e in range(4):
                                    we = b.add(wo, b.const_i32(e)) if e else wo
                                    ok_e = b.land(hk_ok, b.cmp_lt(we, p_Wo))
                                    de = b.add(d_el, b.const_i32(e)) if e else d_el
                                    o = b.select(ok_e, b.mul(de, c_eb), oob)
                                    if dtype == "bf16":
                                        b.buffer_store_bf16(y_rsrc, o, c0, comps[e])
                                    else:
                                        b.buffer_store_f16(y_rsrc, o, c0, comps[e])

    def tail_end_fix(T) -> None:
        """``w_tail``, W odd: X's last element read as zero (tail_end_load).
        The tiles that hold its outputs -- the last image's, near the bottom
        right; first in the (reversed) tile order -- add its products after
        their epilogue, (k, tap) items by lane (every wave the same, the
        loads issued together); a uniform branch for every other tile."""

        # Its outputs: rows (Hi - 1 + PAD - r*DH) / S, columns likewise.
        def span(n_in, pad, k, d):
            hi = b.add(n_in, b.const_i32(pad - 1))
            return b.div(b.sub(hi, b.const_i32((k - 1) * d)), b.const_i32(S)), b.div(
                hi, b.const_i32(S)
            )

        ho_lo, ho_hi = span(p_Hi, p.PAD, KH, DH)
        wo_lo, wo_hi = span(p_Wi, p.PAD_W, KW, DW)
        hit = b.land(
            b.cmp_ne(b.land(p_Wi, c1), c0),
            b.cmp_eq(T["n_img"], b.sub(params["p_N"], c1)),
        )
        hit = b.land(
            hit,
            b.land(
                b.land(
                    b.cmp_le(T["i0"], ho_hi),
                    b.cmp_gt(b.add(T["i0"], b.const_i32(TI)), ho_lo),
                ),
                b.land(
                    b.cmp_le(T["j0"], wo_hi),
                    b.cmp_gt(b.add(T["j0"], b.const_i32(TJ)), wo_lo),
                ),
            ),
        )
        if GR:
            hit = b.land(hit, b.cmp_eq(b.add(T["g_k0"], K), K_img))
        if SC > 1:
            hit = b.land(hit, b.cmp_eq(T["s_idx"], b.const_i32(SC - 1)))
        with b.scf_if(hit):
            b.sync(fence="workgroup")  # the epilogue's stores
            x = b.cast_to_f32(tail_end_load(b, dtype, x_rsrc, params["A_bytes"]))
            y_img = b.mul(T["n_img"], y_n_stride)
            if SC > 1:
                y_img = b.add(
                    y_img, b.mul(T["s_idx"], b.mul(params["p_N"], y_n_stride))
                )
            # Every wave does all the items, by lane (nothing per thread kept
            # live across the main loop for it): the loads and the sums
            # before a barrier, the stores after, so the waves store the
            # same values. Batches of at most 8 items per lane; no two items
            # share an output.
            ti = b.lane_id()
            items = []  # (ok, w offset, y offset)
            for j in range(ceil_div(TK * N_TAPS, WAVE)):
                it = b.add(ti, b.const_i32(j * WAVE)) if j else ti
                kk = b.mod(it, b.const_i32(TK))
                tap = b.div(it, b.const_i32(TK))
                r = b.div(tap, b.const_i32(KW)) if KW > 1 else tap
                s_ = b.mod(tap, b.const_i32(KW)) if KW > 1 else c0
                k = b.add(T["k_base"], kk)
                ok = b.land(b.cmp_lt(tap, b.const_i32(N_TAPS)), b.cmp_lt(k, K))
                k_row = b.add(T["g_k0"], k) if GR else k
                hn = b.sub(
                    b.add(p_Hi, b.const_i32(p.PAD - 1)), b.mul(r, b.const_i32(DH))
                )
                wn = b.sub(
                    b.add(p_Wi, b.const_i32(p.PAD_W - 1)), b.mul(s_, b.const_i32(DW))
                )
                ho = b.div(hn, b.const_i32(S)) if S > 1 else hn
                wo = b.div(wn, b.const_i32(S)) if S > 1 else wn
                ok = b.land(ok, b.land(b.cmp_ge(hn, c0), b.cmp_lt(ho, p_Ho)))
                ok = b.land(ok, b.land(b.cmp_ge(wn, c0), b.cmp_lt(wo, p_Wo)))
                if S > 1:
                    rem = b.add(b.mod(hn, b.const_i32(S)), b.mod(wn, b.const_i32(S)))
                    ok = b.land(ok, b.cmp_eq(rem, c0))
                ok = b.land(ok, tail_in(b, b.sub(ho, T["i0"]), TI))
                ok = b.land(ok, tail_in(b, b.sub(wo, T["j0"]), TJ))
                if WT_RAW:
                    # [C'][K'][taps]: row C'-1 of the group, column (k, tap).
                    c_last = b.sub(C, c1)
                    if GR:
                        c_last = b.add(b.mul(T["grp"], C), c_last)
                    w_el = b.add(
                        b.mul(b.add(b.mul(c_last, K), k), b.const_i32(N_TAPS)),
                        w_tap(tap),
                    )
                elif WK:
                    # KCYX: row k, channel C-1, column tap.
                    w_el = b.add(
                        b.mul(
                            b.add(b.mul(k_row, C), b.sub(C, c1)), b.const_i32(N_TAPS)
                        ),
                        tap,
                    )
                else:
                    w_el = b.add(
                        b.mul(
                            b.add(b.mul(k_row, b.const_i32(N_TAPS)), w_tap(tap)), C_W
                        ),
                        b.sub(C, c1),
                    )
                y_el = b.add(
                    b.add(y_img, b.mul(k_row, y_k_stride)), b.add(b.mul(ho, p_Wo), wo)
                )
                items.append((ok, w_el, y_el))
            eb_y = b.const_i32(4) if SC > 1 else c_eb
            for q in range(0, len(items), 8):
                batch = items[q : q + 8]
                ys = [b.select(ok, b.mul(ye, eb_y), oob) for ok, _we, ye in batch]
                ws = [
                    b.buffer_load(w_rsrc, b.select(ok, b.mul(we, c_eb), oob), c0, io)
                    for ok, we, _ye in batch
                ]
                yv = [b.buffer_load(y_rsrc, o, c0, F32 if SC > 1 else io) for o in ys]
                outs = []
                for wv, cur in zip(ws, yv):
                    cur = cur if SC > 1 else b.cast_to_f32(cur)
                    out = b.fadd(cur, b.fmul(x, b.cast_to_f32(wv)))
                    if SC == 1:
                        out = (
                            b.trunc_f32_to_bf16(out)
                            if dtype == "bf16"
                            else b.trunc_f32_to_f16(out)
                        )
                    outs.append(out)
                b.s_waitcnt(vmcnt=0)
                b.sync(fence="workgroup")  # every wave's loads before a store
                for o, out in zip(ys, outs):
                    if SC > 1:
                        b.buffer_store_f32(y_rsrc, o, c0, out)
                    elif dtype == "bf16":
                        b.buffer_store_bf16(y_rsrc, o, c0, out)
                    else:
                        b.buffer_store_f16(y_rsrc, o, c0, out)

    def chunk_mfmas(accs, cx: Value, cw: Value, x_offs=None, w_offs=None, ch=None):
        """MFMAs of the staged chunk with the loads of chunk (cx, cw) issued
        among them; returns the loaded (xs, ws)."""
        if spec.load_spread:
            # W loads first (L2 hits), then X; group g goes in before MFMA
            # g * N_MFMA / load_spread, pinned by scheduling barriers.
            xt, wt = load_thunks(cx, cw, x_offs, w_offs, ch)
            order = [("w", i, f) for i, f in enumerate(wt)]
            order += [("x", i, f) for i, f in enumerate(xt)]
            LS = min(spec.load_spread, N_MFMA)
            per = ceil_div(len(order), LS)
            at = {g * N_MFMA // LS: order[g * per : (g + 1) * per] for g in range(LS)}
            got: Dict[Tuple[str, int], Value] = {}

            def hook(n: int):
                grp = at.get(n)
                if not grp:
                    return
                if n:
                    b.sched_barrier(0)
                for kind, i, f in grp:
                    got[(kind, i)] = f()
                b.sched_barrier(0)

            emit_mfmas(accs, hook)
            xs_n = [got[("x", i)] for i in range(len(xt))]
            ws_n = [got[("w", i)] for i in range(len(wt))]
        else:
            xs_n, ws_n = issue_loads(cx, cw, x_offs, w_offs, ch)
            if spec.pin_prefetch:
                b.sched_barrier(0)
            emit_mfmas(accs)
        return xs_n, ws_n

    if spec.persist:
        # Flattened (tile, chunk) loop over tiles wg0, wg0 + GP, ... (GP is a
        # multiple of num_xcds, so every tile stays on the workgroup's XCD and
        # the chiplet remap of decode() keeps its meaning).
        GP = b.const_i32(spec.persist * spec.num_cus)
        n_chunks = b.smax(b.div(C, b.const_i32(CK)), c1)
        n_tiles = b.mul(b.mul(b.mul(n_jt, n_it), params["p_N"]), n_kt)
        my_tiles = b.div(b.add(b.sub(n_tiles, wg0), b.sub(GP, c1)), GP)
        xs0, ws0 = issue_loads(c0, c0)
        n_x, n_xo, n_wo = len(xs0), len(x_units), len(w_meta)
        zero = b.zero_vec_f32(ACC)
        iter_args = [(f"acc{i}", zero) for i in range(n_acc)]
        iter_args += [(f"xs{i}", v) for i, v in enumerate(xs0)]
        iter_args += [(f"ws{i}", v) for i, v in enumerate(ws0)]
        iter_args += [("ps_ch", c0), ("ps_t", wg0)]
        iter_args += [(f"ps_xo{i}", u[0]) for i, u in enumerate(x_units)]
        iter_args += [(f"ps_wo{i}", m[0]) for i, m in enumerate(w_meta)]
        # w_tail: the columns-left values of the staged tile (hoisted per tile).
        n_xr = len(x_rem) if WT else 0
        iter_args += [(f"ps_xr{i}", v) for i, v in enumerate(x_rem[:n_xr])]
        loop = b.scf_for_iter(
            c0,
            b.mul(my_tiles, n_chunks),
            c1,
            iter_args,
            iv_name="c_iter",
            elide_trailing_barrier=False,
        )
        with loop as (it, carried):
            accs = list(carried[:n_acc])
            o = n_acc
            xs = list(carried[o : o + n_x])
            o += n_x
            ws = list(carried[o : o + len(ws0)])
            o += len(ws0)
            ch, t = carried[o], carried[o + 1]
            o += 2
            xo = list(carried[o : o + n_xo])
            o += n_xo
            wo = list(carried[o : o + n_wo])
            o += n_wo
            xr = list(carried[o : o + n_xr]) if WT else None
            b.sync(fence="workgroup")
            commit(xs, ws, xr)
            b.sync(fence="workgroup")
            if spec.persist_ep:
                # Epilogue of the previous tile, now that its staging is done.
                prev = b.land(b.cmp_eq(ch, c0), b.cmp_ne(it, c0))
                ep = b.scf_if_else(prev, result_types=[zero.type] * n_acc)
                with ep as (then_ctx, else_ctx):
                    with then_ctx:
                        T_p = decode(b.sub(t, GP))
                        epilogue(accs, T_p)
                        if WT:
                            tail_end_fix(T_p)
                        b.scf_yield(*[b.zero_vec_f32(ACC) for _ in range(n_acc)])
                    with else_ctx:
                        b.scf_yield(*accs)
                accs = list(ep.results)
            last = b.cmp_eq(ch, b.sub(n_chunks, c1))
            # Prefetch target: chunk 0 of the next tile after the last chunk
            # (clamped to a real tile past this workgroup's final one).
            nb = b.scf_if_else(last, result_types=[c0.type] * (n_xo + n_wo + n_xr))
            with nb as (then_ctx, else_ctx):
                with then_ctx:
                    t_n = b.smin(b.add(t, GP), b.sub(n_tiles, c1))
                    r0 = len(x_rem)
                    xu, wm = stage_meta(decode(t_n))
                    xr_t = x_rem[r0:] if WT else []
                    b.scf_yield(*[u[0] for u in xu], *[m[0] for m in wm], *xr_t)
                with else_ctx:
                    b.scf_yield(*xo, *wo, *(xr or []))
            xo_n = list(nb.results[:n_xo])
            wo_n = list(nb.results[n_xo : n_xo + n_wo])
            xr_n = list(nb.results[n_xo + n_wo :])
            ch_n = b.select(last, c0, b.add(ch, c1))
            xs_n, ws_n = chunk_mfmas(
                accs,
                b.mul(ch_n, x_chunk_bytes),
                b.mul(ch_n, w_chunk_bytes),
                xo_n,
                wo_n,
            )
            if not spec.persist_ep:
                ep = b.scf_if_else(last, result_types=[zero.type] * n_acc)
                with ep as (then_ctx, else_ctx):
                    with then_ctx:
                        T_c = decode(t)
                        epilogue(accs, T_c)
                        if WT:
                            tail_end_fix(T_c)
                        b.scf_yield(*[b.zero_vec_f32(ACC) for _ in range(n_acc)])
                    with else_ctx:
                        b.scf_yield(*accs)
                accs = list(ep.results)
            t_n2 = b.select(last, b.add(t, GP), t)
            b.scf_yield(*accs, *xs_n, *ws_n, ch_n, t_n2, *xo_n, *wo_n, *xr_n)
        if spec.persist_ep:
            t_end = loop.results[n_acc + n_x + len(ws0) + 1]
            T_e = decode(b.sub(t_end, GP))
            epilogue(list(loop.results[:n_acc]), T_e)
            if WT:
                tail_end_fix(T_e)
        return b.kernel

    if SC > 1:
        n_chunks = b.div(b.smax(b.div(C, b.const_i32(CK)), c1), b.const_i32(SC))
        c_start = b.mul(T0["s_idx"], n_chunks)
        xs0, ws0 = issue_loads(
            b.mul(c_start, x_chunk_bytes), b.mul(c_start, w_chunk_bytes)
        )
    else:
        xs0, ws0 = issue_loads(c0, c0, ch=c0 if CT else None)
    n_x = len(xs0)
    zero = b.zero_vec_f32(ACC)
    iter_args = [(f"acc{i}", zero) for i in range(n_acc)]
    iter_args += [(f"xs{i}", v) for i, v in enumerate(xs0)]
    iter_args += [(f"ws{i}", v) for i, v in enumerate(ws0)]
    if CT:
        n_chunks = b.div(b.add(C, b.const_i32(CK - 1)), b.const_i32(CK))
    elif SC == 1:
        n_chunks = b.smax(b.div(C, b.const_i32(CK)), c1)
    loop = b.scf_for_iter(
        c0, n_chunks, c1, iter_args, iv_name="c_iter", elide_trailing_barrier=False
    )
    with loop as (c_iv, carried):
        accs = list(carried[:n_acc])
        xs = list(carried[n_acc : n_acc + n_x])
        ws = list(carried[n_acc + n_x :])
        b.sync(fence="workgroup")
        commit(xs, ws)
        b.sync(fence="workgroup")
        c_next = b.add(b.add(c_start, c_iv), c1) if SC > 1 else b.add(c_iv, c1)
        xs_n, ws_n = chunk_mfmas(
            accs,
            b.mul(c_next, x_chunk_bytes),
            b.mul(c_next, w_chunk_bytes),
            ch=c_next if CT else None,
        )
        b.scf_yield(*accs, *xs_n, *ws_n)
    accs_out = list(loop.results[:n_acc])

    epilogue(accs_out, T0)
    if WT:
        tail_end_fix(T0)
    return b.kernel


# ---------------------------------------------------------------------------
# AOT geometry table
# ---------------------------------------------------------------------------

# Searched geometries kept for the AOT grid: (stride, baked K (0 = runtime),
# atom, tile_i, tile_j, tile_k, ck, waves_m, waves_n, stage_group,
# waves_per_eu, lds_pad, split_c, chiplet chunk (0 = no chiplet_swizzle),
# commit_skew, load_spread, flags). Flags: "wh" whole_halo, "cs" col_split,
# "sk" smallk, "ps<N>" persist N, "pe" persist_ep, "wt" w_tail, "ct" c_tail
# (the last two only in tables of their own, e.g. the dgrad-via-forward picks).
_AOT_GEOMS = (
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 0, 0, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 0, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 0, 0, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, ""),
    (1, 0, "16x16x32", 4, 16, 32, 64, 2, 2, 8, 0, 8, 1, 64, 1, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 1, 64, 2, 4, ""),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 64, 1, 4, 4, 0, 8, 1, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 64, 2, 2, 4, 0, 8, 1, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 32, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 4, "wh+ps2+pe"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 0, "wh+ps2"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+ps1"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+ps2"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+ps2"),
    (1, 0, "16x16x32", 4, 64, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 4, 64, 128, 32, 2, 4, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 0, 0, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 0, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 0, "wh+ps2"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, ""),
    (1, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 2, 8, 1, 64, 1, 4, "ps2"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 8, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 64, 1, 4, 8, 2, 8, 1, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 8, "wh+ps2"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 8, 4, 0, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 8, 4, 0, 0, 1, 64, 3, 4, "wh+ps1"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 8, 4, 2, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 0, 0, 1, 64, 3, 0, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 0, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 4, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 0, 0, 1, 64, 2, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 2, 0, 1, 64, 2, 4, "wh+ps2"),
    (1, 0, "16x16x32", 8, 32, 128, 32, 2, 4, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 128, 32, 2, 4, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, ""),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 0, 0, 1, 64, 7, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 0, "ps2"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, ""),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 1, 64, 7, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 8, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 32, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, "ps2"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "ps1"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "ps1+pe"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh+ps1"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh+ps1+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 0, 2, 0, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 0, 2, 0, "wh+ps2"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh+ps1"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 0, "wh+ps1+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 0, 1, 64, 2, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 16, 1, 64, 0, 0, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 0, 16, 1, 64, 0, 0, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 2, 0, 1, 64, 2, 0, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 2, 0, 1, 64, 2, 0, "wh+ps2+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh+ps1+pe"),
    (1, 0, "16x16x32", 8, 64, 128, 32, 2, 4, 8, 2, 0, 1, 64, 2, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 64, 1, 4, 4, 0, 8, 1, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 32, 64, 1, 4, 4, 2, 8, 1, 64, 1, 4, "wh+ps2+pe"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 0, "wh+ps2"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 0, 0, 1, 64, 3, 8, "wh+ps1+pe"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 4, "wh+ps2"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, ""),
    (1, 0, "16x16x32", 16, 16, 128, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 1, 4, 4, 0, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 0, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 16, 128, 32, 2, 2, 4, 2, 16, 1, 64, 5, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 8, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 4, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 8, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 0, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 2, 16, 1, 64, 5, 0, "wh+ps1+pe"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 1, 8, 8, 2, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 2, 8, 0, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 4, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh+ps1+pe"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 0, 16, 1, 64, 5, 8, "wh+ps2+pe"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 4, "wh+ps1+pe"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh+ps1"),
    (1, 0, "16x16x32", 16, 32, 64, 32, 2, 4, 8, 2, 16, 1, 64, 5, 8, "wh+ps2"),
    (1, 0, "16x16x32", 16, 64, 32, 32, 1, 8, 4, 0, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "16x16x32", 16, 64, 32, 32, 1, 8, 4, 0, 0, 1, 64, 3, 8, "wh+ps1"),
    (1, 0, "16x16x32", 16, 64, 32, 32, 1, 8, 4, 2, 0, 1, 64, 3, 8, "wh"),
    (1, 0, "32x32x16", 4, 32, 32, 32, 1, 4, 4, 0, 8, 1, 0, 0, 4, ""),
    (1, 0, "32x32x16", 4, 32, 32, 32, 1, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 4, 64, 32, 32, 1, 4, 4, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 4, 64, 32, 32, 1, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 4, 64, 32, 32, 1, 4, 8, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 8, 32, 32, 32, 1, 4, 4, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 8, 32, 32, 32, 1, 8, 4, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 8, 64, 32, 32, 1, 8, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 8, 64, 32, 32, 1, 8, 8, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 32, 32, 1, 8, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 32, 32, 1, 8, 8, 2, 0, 1, 64, 1, 4, "wh"),
    (1, 0, "32x32x16", 16, 32, 32, 32, 1, 8, 8, 2, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 64, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 0, "wh+ps1"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps1"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps1+pe"),
    (1, 0, "32x32x16", 16, 32, 128, 32, 2, 4, 8, 0, 0, 1, 64, 1, 8, "wh+ps2+pe"),
    (1, 0, "32x32x16", 16, 64, 64, 32, 1, 8, 4, 0, 0, 1, 64, 1, 8, "wh"),
    (1, 0, "32x32x16", 16, 64, 64, 32, 1, 8, 4, 0, 0, 1, 64, 1, 8, "wh+ps1"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 0, 0, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 0, 0, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 4, 4, 2, 0, 2, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 4, 2, 0, 2, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 32, 32, 64, 2, 2, 4, 2, 8, 2, 64, 3, 8, ""),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 0, 2, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 64, 32, 32, 1, 4, 4, 2, 0, 2, 64, 7, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 2, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 2, 4, 2, 16, 2, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 64, 1, 4, 4, 2, 0, 2, 64, 3, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 64, 2, 2, 4, 2, 8, 2, 64, 1, 8, ""),
    (1, 0, "16x16x32", 16, 32, 64, 64, 1, 4, 4, 2, 8, 2, 64, 1, 8, ""),
    (1, 0, "16x16x32", 16, 64, 32, 32, 1, 4, 4, 2, 16, 2, 64, 5, 8, ""),
    (1, 0, "32x32x16", 4, 64, 32, 64, 1, 4, 4, 2, 16, 2, 64, 1, 8, ""),
    (1, 0, "32x32x16", 8, 32, 64, 32, 2, 2, 8, 2, 0, 2, 64, 1, 4, "wh"),
    (1, 0, "32x32x16", 8, 32, 64, 32, 2, 2, 8, 2, 0, 2, 64, 1, 8, "wh"),
    (1, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 4, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 32, 32, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 0, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 4, "wh"),
    (1, 0, "16x16x32", 8, 32, 32, 32, 2, 2, 8, 2, 16, 4, 64, 5, 8, "wh"),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 4, 2, 16, 4, 0, 0, 0, ""),
    (1, 0, "16x16x32", 8, 32, 128, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 1, 4, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 64, 64, 32, 2, 4, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 32, 1, 4, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 16, 64, 32, 1, 4, 4, 2, 16, 4, 64, 5, 4, ""),
    (1, 0, "16x16x32", 16, 16, 64, 32, 2, 2, 4, 2, 16, 4, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 4, 4, 2, 0, 4, 64, 2, 8, ""),
    (1, 0, "16x16x32", 16, 32, 32, 64, 1, 4, 4, 2, 8, 4, 64, 3, 8, ""),
    (1, 0, "16x16x32", 4, 16, 32, 32, 2, 2, 4, 2, 16, 8, 0, 0, 8, ""),
    (1, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 2, 16, 8, 0, 5, 0, "wh"),
    (1, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, ""),
    (1, 0, "16x16x32", 8, 32, 64, 32, 1, 4, 4, 2, 0, 8, 64, 2, 8, ""),
    (1, 0, "16x16x32", 8, 32, 64, 32, 2, 2, 8, 2, 0, 8, 64, 2, 4, "wh"),
    (1, 0, "16x16x32", 16, 16, 32, 32, 2, 2, 4, 2, 16, 8, 64, 5, 8, ""),
    (1, 0, "16x16x32", 16, 32, 32, 32, 1, 4, 4, 2, 0, 8, 64, 2, 8, ""),
    (1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk"),
    (1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 64, 0, 0, "sk"),
    (1, 3, "16x16x32", 4, 64, 16, 32, 1, 4, 4, 0, 0, 1, 128, 0, 0, "sk"),
    (1, 3, "16x16x32", 4, 64, 16, 32, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 3, "16x16x32", 8, 64, 16, 32, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 32, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 32, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 0, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 32, 16, 64, 1, 8, 4, 0, 0, 1, 32, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 32, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 64, 16, 32, 1, 4, 4, 0, 0, 1, 64, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 64, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (1, 4, "16x16x32", 2, 64, 16, 64, 1, 8, 4, 0, 0, 1, 32, 0, 0, "sk"),
    (1, 4, "16x16x32", 4, 64, 16, 64, 1, 8, 4, 0, 0, 1, 16, 0, 0, "sk"),
    (2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 4, 2, 16, 1, 64, 5, 4, "wh"),
    (2, 0, "16x16x32", 4, 16, 32, 32, 1, 4, 8, 0, 8, 1, 0, 0, 0, "cs"),
    (2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 0, 0, 1, 64, 5, 8, ""),
    (2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 1, 64, 5, 8, ""),
    (2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 8, 1, 64, 5, 0, "cs"),
    (2, 0, "16x16x32", 4, 32, 32, 32, 2, 2, 4, 2, 0, 1, 64, 5, 8, ""),
    (2, 0, "16x16x32", 4, 32, 32, 64, 1, 4, 4, 2, 16, 1, 64, 5, 8, ""),
    (2, 0, "16x16x32", 4, 32, 64, 32, 1, 4, 4, 2, 0, 1, 64, 5, 4, ""),
    (2, 0, "16x16x32", 4, 32, 64, 32, 2, 2, 4, 2, 0, 1, 64, 5, 4, ""),
    (2, 0, "16x16x32", 4, 32, 64, 32, 2, 2, 4, 2, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "16x16x32", 4, 64, 64, 32, 1, 4, 4, 2, 16, 1, 64, 5, 8, "cs"),
    (2, 0, "16x16x32", 4, 64, 128, 32, 2, 2, 4, 0, 0, 1, 64, 3, 8, "cs"),
    (2, 0, "16x16x32", 4, 64, 128, 32, 2, 2, 4, 0, 0, 1, 64, 3, 8, "cs+ps2+pe"),
    (2, 0, "16x16x32", 8, 16, 32, 32, 1, 4, 4, 0, 8, 1, 64, 4, 8, ""),
    (2, 0, "16x16x32", 8, 16, 32, 64, 2, 2, 4, 0, 8, 1, 64, 2, 8, ""),
    (2, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 4, 0, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "16x16x32", 8, 16, 64, 32, 1, 4, 4, 2, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "16x16x32", 8, 32, 64, 32, 1, 8, 4, 0, 8, 1, 64, 5, 4, "cs"),
    (2, 0, "32x32x16", 8, 32, 64, 32, 2, 2, 4, 2, 8, 1, 64, 5, 8, "cs"),
    (2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 2, 64, 5, 8, ""),
    (2, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 8, 2, 16, 2, 64, 5, 8, "wh"),
    (2, 0, "16x16x32", 4, 32, 32, 32, 1, 4, 4, 2, 0, 4, 64, 5, 8, ""),
    (2, 0, "16x16x32", 8, 16, 32, 32, 2, 2, 4, 2, 8, 4, 64, 5, 8, "cs"),
)


def nchw_fwd_knobs(stride: int, kpg: int = 0, rows=_AOT_GEOMS):
    """Knob dicts of the AOT geometry table (or ``rows`` in its format) for a
    ``stride`` / baked-K caps row."""
    for row in rows:
        s, kk, atom, ti, tj, tk, ck, wm, wn, sg, wpe, pad, sc, xc, skew, ls, flags = row
        if s != stride or kk != kpg:
            continue
        knobs = dict(
            atom=atom,
            tile_i=ti,
            tile_j=tj,
            tile_k=tk,
            ck=ck,
            waves_m=wm,
            waves_n=wn,
            stage_group=sg,
            waves_per_eu=wpe,
            lds_pad=pad,
        )
        if sc > 1:
            knobs["split_c"] = sc
        if xc:
            knobs["chiplet_swizzle"] = True
            if xc != 64:
                knobs["chiplet_chunk"] = xc
        if skew:
            knobs["commit_skew"] = skew
        if ls:
            knobs["load_spread"] = ls
        for flag, knob in (
            ("wh", "whole_halo"),
            ("cs", "col_split"),
            ("sk", "smallk"),
            ("wt", "w_tail"),
            ("ct", "c_tail"),
        ):
            if flag in flags.split("+"):
                knobs[knob] = True
        for flag in flags.split("+"):
            if flag.startswith("ps"):
                knobs["persist"] = int(flag[2:])
            elif flag == "pe":
                knobs["persist_ep"] = 1
        yield knobs


__all__: List[str] = [
    "DirectNchwFwdSpec",
    "build_direct_conv_nchw_fwd",
    "is_valid_direct_nchw_fwd_spec",
    "nchw_fwd_knobs",
    "repack_weights_krsc",
    "with_conflict_free_pad",
    "x_read_conflict_ways",
]
