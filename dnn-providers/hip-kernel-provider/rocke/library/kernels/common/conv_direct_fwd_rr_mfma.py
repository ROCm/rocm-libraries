# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rows-in-registers direct forward 3x3 convolution on wave64 MFMA (gfx950).

A dense NHWC 3x3 stride-1 "same" convolution with large channel counts:

* **Rows in registers.** A block computes a 16 x 32 pixel x 128 output channel
  tile with 8 waves (2 row halves x 2 column halves x 2 channel halves); a wave
  owns 8 rows x 16 pixels x 64 channels (32 fp32x4 accumulators). One *step*
  is one filter column and one 32-channel half of a 64-channel chunk: the wave
  reads the 10 input rows its 8 output rows need (8 + 2 halo) from LDS once
  and reuses each of them for the 3 filter rows -- 96 ``mfma_f32_16x16x32``
  from 10 LDS fragments.
* **Weights straight to VGPRs.** A helper kernel (:func:`build_fwd_rr_wfmt`)
  re-lays the KRSC filter into MFMA A-operand tiles (1 KiB per 16 x 32 tile,
  lane-major), so a step loads its 12 tiles with one 16-byte buffer load per
  lane each; the 4 waves of a channel half read the same tiles (L1 hits).
  LDS holds only the double-buffered input halo tile (18 x 34 pixels x 64
  channels, granule-swizzled, filled by ``buffer_load ... lds``).
* **Ping-pong.** The waves of channel half 1 run one barrier behind those of
  half 0; every step is ``weights + DMA + LDS reads; waitcnt; setprio 1;
  barrier; MFMAs; setprio 0; barrier``, so one half's memory phase overlaps
  the other half's MFMAs. The stagger is kept across tiles.
* **Persistent grid.** ``PERSIST`` blocks walk the tiles; the last chunk of a
  tile DMAs the next tile's first chunk and stores the tile (below), and the
  next tile's first weights load while those stores are in flight.
* **Register epilogue.** The output-channel order inside each 16-channel MFMA
  tile is interleaved by the weight format so that one ``permlane32_swap``
  per dword pair gives every lane 8 consecutive channels of one pixel, and a
  row-shift DPP exchange between pixel halves makes each 16-byte store cover
  8 whole pixels of the wave's 64 channels (full 128-byte lines). No LDS, no
  barrier: a channel half writes its tile while the other half computes.
  The tile's last step runs its MFMAs row by row and issues row ``p - 1``'s
  conversion and stores (non-temporal, except K96) between row ``p``'s MFMAs, so the
  epilogue overlaps the matrix pipe instead of lengthening the next memory
  phase; the stores stay in flight past the chunk's final wait.

The DMA addressing is scalar: a wave always DMAs the same 8-pixel quarter of
a halo row (the per-lane part is one VGPR per tile, the row goes in
``soffset``); the 2 right-hand halo columns are 256-byte dword DMAs. Rows
outside the image use a zero-size buffer descriptor (zero fill).

AOT: batch, extents, C and K are kernargs; the filter, padding and dtype are
baked. Limits: C % 128 == 0, K % 128 == 0. Partial row / pixel tiles at the
bottom and right edges read zeros past the image and mask their stores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, I32, I64, IRBuilder, KernelDef, PtrType, Value
from rocke.core.ir import VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import (
    I32_MAX,
    DirectConvProblem,
    _buf_load_half,
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _mfma,
    direct_lds_dma_mfma_caps_reason,
    emit_direct_params,
    problem_dims_reason,
)

__all__ = [
    "FwdRrMfmaSpec",
    "FwdRrWfmtSpec",
    "build_fwd_rr_mfma",
    "build_fwd_rr_wfmt",
    "fwd_rr_mfma_reason",
    "fwd_rr_weight_bytes",
]

_WAVE = 64
_CK = 64  # channels per chunk
_TP, _TQ, _TK = 16, 32, 128  # block tile: rows x pixels x output channels
_WP = 8  # output rows per wave
_NIN = _WP + 2  # input row fragments per step
_TR, _TC = _TP + 2, _TQ + 2  # halo tile (3x3, pad 1)
_PX_B = _CK * 2  # bytes per staged pixel (64 channels)
_BUF_B = 80 * 1024  # bytes per input buffer (2 buffers = the 160 KiB)
_PAD_B = _TR * _TC * _PX_B  # dummy side-DMA slots start here
_DMA_MAIN, _DMA_SIDE = 9, 3  # DMAs per wave and chunk
_DMA_N = _DMA_MAIN + _DMA_SIDE
_DMA_PER_STEP = 3  # steps 0..3 carry the DMA; 4..5 let it land
_STEPS = 6  # 3 filter columns x 2 channel halves
_TILE_B = 1024  # one 16 x 32 A-operand tile
_ST_NT = 2  # store aux: nt (K128 / K64 epilogue; slower for the K96 half-line stores)
KW16S = (4, 3, 2)  # 16-channel MFMA tiles per wave: block K 128 / 96 / 64


def _step_b(kw16: int, nwk: int = 2) -> int:
    """Formatted weight bytes per step: [wave_k nwk][r 3][k16 kw16] tiles."""
    return nwk * 3 * kw16 * _TILE_B


def _stores(kw16: int) -> int:
    """Epilogue stores per wave (per output row: 2, or 1 for a K32 wave)."""
    return _WP * (2 if kw16 > 2 else 1)


PERSIST = 256  # blocks of the persistent grid (one per gfx950 CU)
_XCD_ARCHES = {"gfx950": 8}  # XCDs (blocks dealt round-robin over them)
# WIP: each step forms its DMAs' row offsets, row checks and LDS addresses
# from a few per-tile scalars (opaque copies) instead of holding one of each
# per DMA across the chunk loop (those spilled to VGPR lanes: v_readlane /
# v_writelane in the memory phase). Not for unfold (few spills) nor
# odd_c (its two-tile body then spills VGPRs to scratch).
RR_SLIM = 1
# WIP: a step's 12 weight tiles from 3 scalar offsets, the rest in the
# instruction's immediate offset (12 s_add per step -> 3)
RR_WIMM = 1

assert _PAD_B + 6 * 256 <= _BUF_B


def fwd_rr_weight_bytes(problem: DirectConvProblem) -> int:
    """Bytes of the formatted weights (same element count as the filter)."""
    return 2 * problem.total_k * 3 * problem.KW * ceil_div(problem.cpg, _CK) * _CK


def _chan(m: int) -> int:
    """Output channel (inside a 16-channel tile) computed by MFMA row ``m``.

    Rows ``4g .. 4g + 3`` hold channels ``(g & 1) * 8 + (g >> 1) * 4 + j``, so
    lane rows 0 and 2 (and 1 and 3) together hold 8 consecutive channels: the
    pairing ``permlane32_swap`` exchanges.
    """
    g, j = divmod(m, 4)
    return (g & 1) * 8 + (g >> 1) * 4 + j


@dataclass(frozen=True)
class FwdRrMfmaSpec:
    """One configuration of :func:`build_fwd_rr_mfma`."""

    problem: DirectConvProblem
    name: str = "fwd_rr_mfma"
    wave_size: int = 64
    kw16: int = 4  # 16-channel MFMA tiles per wave (block K = 32 * kw16)
    odd_c: bool = False  # C / 64 odd (>= 3): tiles alternate the LDS buffer parity
    # WIP: one step per filter column covering both 32-channel halves (3 steps
    # per chunk instead of 6): twice the MFMAs per ping-pong phase, for the
    # narrow K64 / K96 blocks whose 6-step phases are shorter than the other
    # group's memory phase.
    c64: bool = False
    # WIP: the tile's 32 columns are 32 images of a width-1 layer (a 1xS
    # layer folded to Sx1 over [N*H, W, 1, C]: rows run along the original W)
    unfold: bool = False
    # WIP: 4 waves along K (2 x 4 wave grid, 8-row tile, block K = 64 * kw16):
    # half the input re-reads of the K128 block per output channel
    k4w: bool = False
    # WIP: C not a multiple of 64 (a multiple of 8): the last chunk's DMA lanes
    # past C read zeros (the weight format zero-pads C to 64)
    c_tail: bool = False
    # WIP: C <= 64 (one 64-channel chunk per tile): each tile is a single
    # chunk that DMAs the next tile's chunk, so tiles alternate the LDS buffer
    # (the odd_c two-tile loop)
    one_c: bool = False
    # WIP: grouped (runtime group count): a K block lies in one group; its
    # chunks read that group's cpg input channels
    grp: bool = False
    # WIP: XCD-local tile walk (gfx950: blocks are dealt round-robin over 8
    # XCDs, each with its own L2). Slot ``blk + round * PERSIST`` of XCD
    # ``blk % 8`` maps to that XCD's contiguous run of the tile order, so the
    # K blocks of one pixel tile and the neighbouring pixel tiles (shared
    # halo rows / columns) are read through one L2, and an XCD's next round
    # continues right after its current one.
    xcd: bool = False
    # Chunked slots (needs k4w, 3-wide filter): the tile's 32 columns are 4
    # slots of 8 output columns over the flattened (image, 8-column chunk)
    # axis, so a tile is 8 rows x 4 chunks and an output width that is a
    # multiple of 8 runs without padded columns (a 32-column tile pads 40 to
    # 64, 80 to 96). Four consecutive slots may straddle two images: the
    # input / output buffer windows span two images from the tile's first.
    chunk: bool = False
    # WIP (dgrad engine only): the weight-format launch is the t8 form of the
    # dg format (FwdRrWfmtSpec.t8); this kernel's code is unchanged (name only)
    wt8: bool = False

    @property
    def nwk(self) -> int:  # waves along K
        return 4 if self.k4w else 2

    @property
    def tp(self) -> int:  # output rows per tile
        return 8 if self.k4w else _TP

    @property
    def threads_per_block(self) -> int:
        return 8 * self.wave_size

    @property
    def tk(self) -> int:
        return 16 * self.nwk * self.kw16

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"f{p.KH}x{p.KW}",
            f"p{p.PAD}" if p.PAD_W == p.PAD else f"p{p.PAD}x{p.PAD_W}",
            "" if self.kw16 == 4 else f"k{self.tk}",
            flags={
                "oddc": self.odd_c,
                "c64": self.c64,
                "unf": self.unfold,
                "k4w": self.k4w,
                "ctail": self.c_tail,
                "onec": self.one_c,
                "grp": self.grp,
                "xcd": self.xcd,
                "chk": self.chunk,
                "wt8": self.wt8,
                "bf16": p.dtype == "bf16",
            },
        )

    def tiles(self) -> int:
        p = self.problem
        if self.chunk:
            cols = ceil_div(p.N * ceil_div(p.Wo, 8), 4)
        elif self.unfold:
            cols = ceil_div(p.N, _TQ)
        else:
            cols = p.N * ceil_div(p.Wo, _TQ)
        return cols * ceil_div(p.Ho, self.tp) * (p.total_k // self.tk)

    def grid(self) -> Tuple[int, int, int]:
        return (min(self.tiles(), PERSIST), 1, 1)

    def launch_geometry(self):
        return self.grid(), (self.threads_per_block, 1, 1)

    def workspace_bytes(self) -> int:
        return fwd_rr_weight_bytes(self.problem)


def fwd_rr_mfma_reason(spec: FwdRrMfmaSpec, arch: str = "gfx950") -> "str | None":
    p = spec.problem
    target = ArchTarget.from_gfx(arch)
    if p.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    why = direct_lds_dma_mfma_caps_reason(
        target,
        arch,
        family="fwd_rr_mfma",
        bf16=p.dtype == "bf16",
        wave_size=spec.wave_size,
    )
    if why is not None:
        return why
    if not target.fits_lds(2 * _BUF_B):
        return f"LDS {2 * _BUF_B} B > {target.lds_capacity_bytes}"
    why = problem_dims_reason(p)
    if why is not None:
        return why
    if p.groups != 1 and not spec.grp:
        return "groups must be 1 (grp takes grouped rows)"
    if spec.grp and (p.groups < 2 or p.kpg % spec.tk or spec.unfold):
        return "grp: groups >= 2, a whole number of K blocks per group, no unfold"
    if p.KH != 3 or p.KW not in (3, 1) or (p.stride, p.dil_h, p.dil_w) != (1, 1, 1):
        return "3x3 or 3x1, stride 1, dilation 1 only"
    if p.pad_w < -1 or not (0 <= p.PAD <= 2 and 0 <= p.PAD_W <= p.KW - 1):
        return (
            f"padding must be 0..2 (rows) and 0..KW-1 (columns) (got {p.PAD}x{p.PAD_W})"
        )
    if spec.c64 and p.KW == 1:
        # one step per chunk: no DMA-free step lets the lagging group's DMAs
        # land before the other group reads the buffer
        return "c64 needs at least 2 filter columns"
    if spec.unfold and (p.KW != 1 or p.W != 1):
        return "unfold needs a width-1 layer with a 3x1 filter"
    if p.KW == 1 and not spec.unfold and p.Wo <= 8:
        return f"output width {p.Wo} wastes most of the 32-column tile (unfold runs width 1)"
    if spec.unfold and 32 * 2 * p.H * p.total_c > I32_MAX:
        return "unfold: 32 images exceed the i32 buffer range"
    if spec.one_c:
        if p.cpg > _CK or p.cpg % 8:
            return f"one_c needs C <= {_CK}, a multiple of 8"
        if (p.cpg < _CK) != spec.c_tail or spec.odd_c:
            return "one_c: c_tail exactly when C < 64, no odd_c"
        nchk = 1
    elif spec.c_tail:
        if p.cpg % 8 or p.cpg % _CK == 0:
            return f"c_tail needs C a multiple of 8 but not of {_CK}"
        nchk = ceil_div(p.cpg, _CK)
    elif p.cpg % _CK:
        return f"C {p.cpg} must be a multiple of {_CK} (c_tail takes the rest)"
    else:
        nchk = p.cpg // _CK
    if spec.one_c:
        pass
    elif spec.odd_c:
        if nchk % 2 == 0 or nchk < 3:
            return f"odd_c needs an odd number (>= 3) of {_CK}-channel chunks"
    elif nchk % 2:
        return f"an odd number of {_CK}-channel chunks needs odd_c"
    if spec.kw16 not in KW16S:
        return f"kw16 must be one of {KW16S}"
    if p.total_k % spec.tk:
        return f"K {p.total_k} must be a multiple of {spec.tk}"
    for what, nbytes in (
        ("input image", 2 * p.H * p.W * p.total_c),
        ("output image", 2 * p.Ho * p.Wo * p.total_k),
        ("weights", fwd_rr_weight_bytes(p)),
    ):
        if nbytes > I32_MAX:
            return f"{what} exceeds {I32_MAX} B, the i32 buffer range"
    if spec.tiles() > I32_MAX:
        return "tile count exceeds i32"
    if spec.chunk:
        if not spec.k4w or p.KW != 3 or spec.unfold or spec.grp:
            return "chunk needs k4w and a 3-wide filter (no unfold, no grp)"
        if p.Wo <= 8:
            return f"chunk needs an output width above 8 (got {p.Wo})"
        for what, nbytes in (
            ("input", 2 * p.H * p.W * p.total_c),
            ("output", 2 * p.Ho * p.Wo * p.total_k),
        ):
            if 2 * nbytes >= I32_MAX:
                return f"chunk: two {what} images exceed the i32 buffer range"
    if spec.xcd and arch not in _XCD_ARCHES:
        return f"xcd: the XCD-local walk is built for {sorted(_XCD_ARCHES)} only"
    return None


# ---------------------------------------------------------------------------
# Weight format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FwdRrWfmtSpec:
    """The weight-format helper of :class:`FwdRrMfmaSpec` (C, K are kernargs)."""

    problem: DirectConvProblem
    name: str = "fwd_rr_wfmt"
    threads: int = 256
    kw16: int = 4  # the conv's FwdRrMfmaSpec.kw16
    fw: int = 3  # filter width (3x3 or 3x1)
    nwk: int = 2  # the conv's waves along K
    # WIP: read a dgrad's own KRSC filter (dgrad via forward): flip r, s and
    # swap C/K while formatting, so no separate filter transpose runs
    dg: bool = False
    # WIP (needs dg): one thread per 8 x 8 block (8 C rows x 8 K) of the dgrad
    # filter: eight 16-byte loads along K (lanes 8-wide along K: 128-byte
    # rows), an in-register transpose, eight 16-byte granule stores, instead
    # of one thread per granule gathering its 8 channels with 2-byte loads
    t8: bool = False

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            "" if self.kw16 == 4 else f"k{32 * self.kw16}",
            "" if self.fw == 3 else f"w{self.fw}",
            "" if self.nwk == 2 else f"wk{self.nwk}",
            "dg" if self.dg else "",
            "t8" if self.t8 else "",
            flags={"bf16": self.problem.dtype == "bf16"},
        )

    def launch_geometry(self):
        if self.t8:
            p = self.problem
            threads = (
                ceil_div(p.total_k, 64) * 8 * (ceil_div(p.cpg, _CK) * _CK // 8) * 3 * self.fw
            )
            return (ceil_div(threads, self.threads), 1, 1), (self.threads, 1, 1)
        granules = (
            self.problem.total_k
            * 3
            * self.fw
            * ceil_div(self.problem.cpg, _CK)
            * _CK
            // 8
        )
        return (ceil_div(granules, self.threads), 1, 1), (self.threads, 1, 1)


def build_fwd_rr_wfmt(spec: FwdRrWfmtSpec, *, arch: str = "gfx950") -> KernelDef:
    """One thread per 16-byte granule of the formatted weights.

    Kernargs follow :func:`conv_direct_transform_signature` with runtime
    channels: ``A`` (KRSC filter), ``D`` (formatted), their byte sizes, then
    ``p_cpg`` (C) and ``p_kpg`` (K).

    With ``dg`` the conv is a dgrad via forward: ``A`` is the dgrad's filter
    ``[C][3][fw][K]`` (its own K, C are this conv's C, K), read flipped, and
    each granule gathers its 8 channels one element at a time.
    """
    if spec.t8:
        if not spec.dg:
            raise ValueError("rr wfmt t8 needs dg")
        return _build_fwd_rr_wfmt_t8(spec)
    io_type = _io_type(spec.problem.dtype)
    dtype = spec.problem.dtype
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    src = b.param(
        "A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16
    )
    dst = b.param(
        "D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
    )
    src_bytes = b.param("A_bytes", I32)
    dst_bytes = b.param("D_bytes", I32)
    C = b.param("p_cpg", I32)
    kpg = b.param("p_kpg", I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    o = b.add(b.mul(b.block_id_x(), ci(spec.threads)), b.thread_id_x())
    n_gran = b.div(dst_bytes, ci(16))
    rest = o
    lane = b.mod(rest, ci(64))
    rest = b.div(rest, ci(64))
    KW = spec.kw16
    k4 = b.mod(rest, ci(KW))
    rest = b.div(rest, ci(KW))
    r = b.mod(rest, ci(3))
    rest = b.div(rest, ci(3))
    NWKF = spec.nwk
    wk = b.mod(rest, ci(NWKF))
    rest = b.div(rest, ci(NWKF))
    FW = spec.fw
    st = b.mod(rest, ci(2 * FW))
    rest = b.div(rest, ci(2 * FW))
    nch = b.div(b.add(C, ci(_CK - 1)), ci(_CK))
    ch = b.mod(rest, nch)
    kb = b.div(rest, nch)
    s = b.div(st, ci(2))
    half = b.mod(st, ci(2))
    m = b.mod(lane, ci(16))
    g = b.div(m, ci(4))
    chan = b.add(
        b.add(b.mul(b.mod(g, ci(2)), ci(8)), b.mul(b.div(g, ci(2)), ci(4))),
        b.mod(m, ci(4)),
    )
    k = b.add(
        b.add(b.mul(kb, ci(16 * NWKF * KW)), b.mul(wk, ci(16 * KW))),
        b.add(b.mul(k4, ci(16)), chan),
    )
    c = b.add(
        b.add(b.mul(ch, ci(_CK)), b.mul(half, ci(32))),
        b.mul(b.div(lane, ci(16)), ci(8)),
    )
    ok = b.cmp_lt(o, n_gran)
    src_rsrc = b.buffer_rsrc(src, src_bytes)
    dst_rsrc = b.buffer_rsrc(dst, dst_bytes)
    oob = ci(I32_MAX)
    if spec.dg:
        K = kpg
        rf, sf = b.sub(ci(2), r), b.sub(ci(FW - 1), s)
        vals = []
        for j in range(8):
            cj = b.add(c, ci(j))
            el = b.add(
                b.mul(b.add(b.mul(b.add(b.mul(cj, ci(3)), rf), ci(FW)), sf), K), k
            )
            vals.append(
                _buf_load_half(
                    b,
                    dtype,
                    src_rsrc,
                    b.select(b.land(ok, b.cmp_lt(cj, C)), b.mul(el, ci(2)), oob),
                    ci(0),
                )
            )
        v = b.vec_pack(vals, io_type)
    else:
        src_el = b.add(b.mul(b.add(b.mul(b.add(b.mul(k, ci(3)), r), ci(FW)), s), C), c)
        c_ok = b.cmp_lt(c, C)  # zero-pad C to a whole chunk
        v = _buf_load_vN(
            b,
            dtype,
            src_rsrc,
            b.select(b.land(ok, c_ok), b.mul(src_el, ci(2)), oob),
            ci(0),
            4,
        )
    _buf_store_vN(b, dtype, dst_rsrc, b.select(ok, b.mul(o, ci(16)), oob), ci(0), v, 4)
    return b.kernel


def _build_fwd_rr_wfmt_t8(spec: FwdRrWfmtSpec) -> KernelDef:
    """:func:`build_fwd_rr_wfmt` ``dg`` form by 8 x 8 blocks (``t8``).

    Thread ``t``: lane ``t % 8`` -> 8-K group, ``(t / 8) % 8`` -> 8-C block of a
    64-channel chunk, then (64-K group, chunk, filter tap) with the K group
    fastest. It loads the 8 C rows of its block (16 bytes = 8 K each; a wave
    reads 8 rows x 128 contiguous bytes per load), transposes in registers and
    stores the 8 granules (one per K, 8 C each). The 8 K of a block lie in one
    16-channel MFMA tile, so its granules are two runs of 4 consecutive lanes.
    Rows past C load zeros (C zero-padded to the chunk); K groups past K store
    nothing.
    """
    io_type = _io_type(spec.problem.dtype)
    dtype = spec.problem.dtype
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    src = b.param(
        "A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16
    )
    dst = b.param(
        "D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
    )
    src_bytes = b.param("A_bytes", I32)
    dst_bytes = b.param("D_bytes", I32)
    C = b.param("p_cpg", I32)
    K = b.param("p_kpg", I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    KW, NWK, FW = spec.kw16, spec.nwk, spec.fw
    t = b.add(b.mul(b.block_id_x(), ci(spec.threads)), b.thread_id_x())
    kgl = b.mod(t, ci(8))
    rest = b.div(t, ci(8))
    cbl = b.mod(rest, ci(8))
    rest = b.div(rest, ci(8))
    nkg = b.div(b.add(K, ci(63)), ci(64))
    nch = b.div(b.add(C, ci(_CK - 1)), ci(_CK))
    kgo = b.mod(rest, nkg)
    rest = b.div(rest, nkg)
    ch = b.mod(rest, nch)
    tap = b.div(rest, nch)
    ra, sa = b.div(tap, ci(FW)), b.mod(tap, ci(FW))  # source (dgrad) tap
    r, s = b.sub(ci(2), ra), b.sub(ci(FW - 1), sa)  # formatted (flipped) tap
    k0 = b.mul(b.add(b.mul(kgo, ci(8)), kgl), ci(8))
    c0 = b.add(b.mul(ch, ci(_CK)), b.mul(cbl, ci(8)))
    ok = b.land(b.cmp_lt(tap, ci(3 * FW)), b.cmp_lt(k0, K))
    src_rsrc = b.buffer_rsrc(src, src_bytes)
    dst_rsrc = b.buffer_rsrc(dst, dst_bytes)
    oob = ci(I32_MAX)
    rows = []
    for j in range(8):
        cj = b.add(c0, ci(j))
        el = b.add(b.mul(b.add(b.mul(b.add(b.mul(cj, ci(3)), ra), ci(FW)), sa), K), k0)
        rows.append(
            _buf_load_vN(
                b,
                dtype,
                src_rsrc,
                b.select(b.land(ok, b.cmp_lt(cj, C)), b.mul(el, ci(2)), oob),
                ci(0),
                4,
            )
        )
    # The wave's 64 K x 64 C block is 8 whole 1 KiB granule tiles (4 K tiles x 2
    # C halves). Each thread puts its 8 granules at their tile slots in the
    # wave's 8 KiB of LDS; then store t writes tile t: 64 lanes x 16 bytes
    # contiguous (the old per-granule form's store pattern).
    tk = 16 * NWK * KW
    lds = b.smem_alloc(io_type, [1, (spec.threads // 64) * 8 * 64 * 8], name_hint="t8")
    lane = b.mod(b.thread_id_x(), ci(64))
    wbase = b.mul(b.div(b.thread_id_x(), ci(64)), ci(8 * 64 * 8))
    q, mbase = b.div(kgl, ci(2)), b.mul(b.mod(kgl, ci(2)), ci(4))  # _chan: bits 2, 3 swapped
    half, lq = b.div(cbl, ci(4)), b.mod(cbl, ci(4))
    slot = b.add(b.add(b.mul(b.add(b.mul(half, ci(4)), q), ci(64)), b.mul(lq, ci(16))), mbase)
    c00 = ci(0)
    for kk in range(8):
        v = b.vec_pack([b.vec_extract(rows[j], kk) for j in range(8)], io_type)
        e = b.add(wbase, b.mul(b.add(slot, ci((kk & 3) + 8 * (kk >> 2))), ci(8)))
        b.smem_store_vN(lds, [c00, e], v, 8)
    b.s_waitcnt(lgkmcnt=0)
    b.s_barrier_bare()  # also orders the LDS reads after the writes
    tvalid = b.cmp_lt(tap, ci(3 * FW))
    for t in range(8):
        kt = b.add(b.mul(kgo, ci(64)), ci(16 * (t % 4)))
        kb = b.div(kt, ci(tk))
        rem = b.mod(kt, ci(tk))
        wk = b.div(rem, ci(16 * KW))
        k4 = b.div(b.mod(rem, ci(16 * KW)), ci(16))
        st = b.add(b.mul(s, ci(2)), ci(t // 4))
        tile = b.add(
            b.mul(
                b.add(
                    b.mul(
                        b.add(
                            b.mul(b.add(b.mul(b.add(b.mul(kb, nch), ch), ci(2 * FW)), st), ci(NWK)),
                            wk,
                        ),
                        ci(3),
                    ),
                    r,
                ),
                ci(KW),
            ),
            k4,
        )
        v = b.smem_load_vN(
            lds, c00, b.add(wbase, b.mul(b.add(ci(64 * t), lane), ci(8))), dtype=io_type, n=8
        )
        o = b.add(b.mul(tile, ci(64)), lane)
        okt = b.land(tvalid, b.cmp_lt(kt, K))
        _buf_store_vN(
            b, dtype, dst_rsrc, b.select(okt, b.mul(o, ci(16)), oob), ci(0), v, 4
        )
    return b.kernel


# ---------------------------------------------------------------------------
# Main kernel
# ---------------------------------------------------------------------------


def build_fwd_rr_mfma(spec: FwdRrMfmaSpec, *, arch: str = "gfx950") -> KernelDef:
    why = fwd_rr_mfma_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid FwdRrMfmaSpec for {arch}: {why}")
    p = spec.problem
    dtype = p.dtype
    io_type = _io_type(dtype)
    KW, TK = spec.kw16, spec.tk
    PH, PW = p.PAD, p.PAD_W
    C64 = spec.c64
    FW = p.KW  # filter width: 3, or 1 (3x1)
    UNF = spec.unfold
    CHK = spec.chunk
    # staged columns (chunk: 4 slots x 8 main columns, then each slot's 2
    # halo columns at 32 + 2 * slot)
    TC = _TQ + 4 * (FW - 1) if CHK else _TQ + FW - 1
    NWK, TPV = spec.nwk, spec.tp
    TR = TPV + 2  # staged rows
    DMA_MAIN = ceil_div(TR, 2)  # row pairs (one per ping-pong group)
    if CHK:  # side DMAs: (row, slot) pairs, slot = wave % 4
        assert (4 * TR) % 8 == 0
        DMA_N = DMA_MAIN + 4 * TR // 8
    else:
        DMA_N = DMA_MAIN + (ceil_div(TR, 8) if FW == 3 else 0)
    FSTEPS = 2 * FW  # formatted-weight steps per chunk (column x half)
    NSTEP = FW if C64 else FSTEPS  # steps per chunk
    # DMAs per carrying step: spread over all but the last step
    DPS = ceil_div(DMA_N, max(1, NSTEP - 1))
    STEP_B = _step_b(KW, NWK)
    CHUNK_B = FSTEPS * STEP_B
    STORES = _stores(KW)
    SLIM = RR_SLIM and not spec.unfold and not spec.odd_c
    WIMM = RR_WIMM and not spec.unfold and not spec.odd_c
    ST_AUX = 0 if KW == 3 else _ST_NT

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads_per_block
    b.kernel.attrs["lds_alias_scopes"] = True
    b.kernel.attrs["waves_per_eu"] = 2
    params = emit_direct_params(b, io_type=io_type)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1, c2 = ci(0), ci(1), ci(2)
    oob = ci(I32_MAX)
    p_N, p_Hi, p_Wi = params["p_N"], params["p_Hi"], params["p_Wi"]
    p_Ho, p_Wo = params["p_Ho"], params["p_Wo"]
    C, K = params["p_total_c"], params["p_total_k"]
    sa_n, sa_h = params["p_A_stride_n"], params["p_A_stride_hi"]
    sd_n, sd_h, sd_w = (
        params["p_D_stride_n"],
        params["p_D_stride_ho"],
        params["p_D_stride_wo"],
    )

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave = b.readfirstlane(b.div(tid, ci(_WAVE)))
    wp = b.mod(wave, c2)
    wq = b.mod(b.div(wave, c2), c2)
    grp = b.div(wave, ci(4))  # ping-pong group
    if spec.k4w:  # 1 x 2 x 4 grid: wave = wk * 2 + wq
        wp = c0
        wq = b.mod(wave, c2)
        wk = b.div(wave, c2)
    else:  # 2 x 2 x 2 grid: the channel half is the ping-pong group
        wk = grp

    def opaque_lane() -> Value:
        # An opaque copy of the lane id: lane-derived addressing is recomputed
        # where it is used instead of being hoisted into long-lived VGPRs
        # (which would spill at K128's register pressure).
        return b.inline_asm("", "=v,0", [lane], I32, sideeffect=True)

    # ---- tile walk: t -> (k block fastest, pixel tile, row tile, image) ------
    nkb = b.div(K, ci(TK))
    n_ht = b.div(b.add(p_Ho, ci(TPV - 1)), ci(TPV))
    if CHK:  # column tiles of 4 slots over the N * Q8 (image, chunk) axis
        q8 = b.div(b.add(p_Wo, ci(7)), ci(8))
        n_wt = b.div(b.add(b.mul(p_N, q8), ci(3)), ci(4))
        T = b.mul(b.mul(n_ht, n_wt), nkb)
    elif UNF:  # column tiles of 32 images
        n_wt = b.div(b.add(p_N, ci(_TQ - 1)), ci(_TQ))
        T = b.mul(b.mul(n_ht, n_wt), nkb)
    else:
        n_wt = b.div(b.add(p_Wo, ci(_TQ - 1)), ci(_TQ))
        T = b.mul(b.mul(b.mul(p_N, n_ht), n_wt), nkb)
    GRP = spec.grp
    CPG = b.div(C, params["p_groups"]) if GRP else C  # channels per group
    KPG = b.div(K, params["p_groups"]) if GRP else K
    nch = b.div(b.add(CPG, ci(_CK - 1)), ci(_CK))
    blk = b.block_id_x()
    rounds = b.div(b.add(b.sub(T, blk), ci(PERSIST - 1)), ci(PERSIST))
    img_a = b.mul(sa_n, c2)  # bytes per input / output image
    img_d = b.mul(sd_n, c2)

    if spec.xcd:
        # slot v = blk + round * PERSIST of XCD x = v % NX, j = (v % PERSIST)
        # / NX -> tile x * per + min(x, rem) + round * (PERSIST / NX) + j
        # (per, rem = T / NX, T % NX): a bijection of [0, T) (the slots of
        # XCD x below T are exactly its per + (x < rem) tiles), so the
        # validity test t < T stays the slot's v < T.
        NX = _XCD_ARCHES[arch]
        assert PERSIST % NX == 0 and NX & (NX - 1) == 0
        x_per = b.div(T, ci(NX))
        x_rem = b.mod(T, ci(NX))

    def xcd_tile(v: Value) -> Value:
        x = b.land(v, ci(NX - 1))
        j = b.div(b.land(v, ci(PERSIST - 1)), ci(NX))
        r = b.div(v, ci(PERSIST))
        start = b.add(b.mul(x, x_per), b.smin(x, x_rem))
        return b.add(start, b.add(b.mul(r, ci(PERSIST // NX)), j))

    def decode(v: Value):
        t = xcd_tile(v) if spec.xcd else v
        kb = b.mod(t, nkb)
        rest = b.div(t, nkb)
        w0 = b.mul(b.mod(rest, n_wt), ci(_TQ))
        rest = b.div(rest, n_wt)
        h0 = b.mul(b.mod(rest, n_ht), ci(TPV))
        n = b.div(rest, n_ht)
        valid = b.cmp_lt(v, T)
        if GRP:  # the K block's group: its input channels start at g * cpg
            gc = b.mul(b.mul(b.div(b.mul(kb, ci(TK)), KPG), CPG), c2)
            return {"kb": kb, "w0": w0, "h0": h0, "n": n, "valid": valid, "gc": gc}
        if UNF:  # w0 is the first image; columns are images
            ncol = b.select(valid, b.smin(b.sub(p_N, w0), ci(_TQ)), c0)
            return {"kb": kb, "w0": c0, "h0": h0, "n": w0, "valid": valid, "ncol": ncol}
        if CHK:  # w0 = 32 * group: slot 0 is (image, chunk) pair 4 * group
            s0 = b.div(w0, ci(8))
            n0 = b.div(s0, q8)
            return {
                "kb": kb,
                "w0": c0,
                "h0": h0,
                "n": n0,
                "valid": valid,
                "c0": b.sub(s0, b.mul(n0, q8)),
            }
        return {"kb": kb, "w0": w0, "h0": h0, "n": n, "valid": valid}

    def slot_of(ctx, j: Value) -> Tuple[Value, Value, Value]:
        """Chunk mode: slot ``j``'s image step past the tile's first image (0
        or 1: 4 slots over >= 2 chunks per row span at most two images), its
        chunk in that image's row, and whether the image exists."""
        t = b.add(ctx["c0"], j)
        nx = b.select(b.cmp_ge(t, q8), c1, c0)
        cc = b.sub(t, b.mul(nx, q8))
        live = b.land(ctx["valid"], b.cmp_lt(b.add(ctx["n"], nx), p_N))
        return nx, cc, live

    def a_base(ctx):
        off = b.mul(b.zext(ctx["n"], I64), b.zext(img_a, I64))
        return b.global_ptr_offset(params["A"], off)

    def w_tile_off(ctx) -> Value:  # this wave's weights of the tile's chunk 0
        return b.mul(
            b.add(
                b.mul(b.mul(ctx["kb"], nch), ci(FSTEPS * NWK * 3 * KW)),
                b.mul(wk, ci(3 * KW)),
            ),
            ci(_TILE_B),
        )

    # ---- LDS ----------------------------------------------------------------
    elems = _BUF_B // 2
    bufs = [b.smem_alloc(io_type, [1, elems], name_hint=f"in{i}") for i in range(2)]
    addrs = [b.smem_addr_of(s) for s in bufs]

    def lds_at(i: int, byte_off: Value) -> Value:
        return b.smem_ptr_add(addrs[i], b.zext(byte_off, I64))

    # ---- DMA ------------------------------------------------------------------
    # main: lane l -> pixel column 8 * (wave % 4) + l / 8, slot l % 8, logical
    # granule (l % 8) ^ (l / 8); side: lane l -> column 32 + l / 32, dword
    # l % 32 of the pixel, slot (l % 32) / 4, granule slot ^ (l / 32).
    def dma_lanes(ctx) -> Tuple[Value, Value]:
        ln = opaque_lane()
        l8 = b.div(ln, ci(8))
        l32 = b.div(ln, ci(32))
        if CHK:
            # this wave's slot j = wave % 4: main lane l -> input column
            # 8 * chunk - PW + l / 8 at staged column 8 * j + l / 8; side lane
            # l -> input column 8 * chunk - PW + 8 + l / 32 at staged column
            # 32 + 2 * j + l / 32 (the swizzle key is the staged column % 8).
            # The slot's image step is in the lane offset (soffset: row, chunk).
            j = b.mod(wave, ci(4))
            nx, cc, live = slot_of(ctx, j)
            x0 = b.sub(b.mul(cc, ci(8)), ci(PW))
            img = b.mul(nx, img_a)
            col = b.add(x0, l8)
            gran = b.xor(b.mod(ln, ci(8)), l8)
            ok = b.land(live, b.land(b.cmp_ge(col, c0), b.cmp_lt(col, p_Wi)))
            lt = b.add(img, b.mul(b.add(b.mul(col, C), b.mul(gran, ci(8))), c2))
            scol = b.add(b.add(x0, ci(8)), l32)
            sgran = b.xor(b.div(b.mod(ln, ci(32)), ci(4)), b.add(b.mul(j, c2), l32))
            sok = b.land(live, b.land(b.cmp_ge(scol, c0), b.cmp_lt(scol, p_Wi)))
            ls = b.add(
                b.add(img, b.mul(b.add(b.mul(scol, C), b.mul(sgran, ci(8))), c2)),
                b.mul(b.mod(ln, ci(4)), ci(4)),
            )
            return b.select(ok, lt, oob), b.select(sok, ls, oob)
        # row soffset starts at w0 - sh (w0 is 0 or >= 32 > PW)
        sh = b.select(b.cmp_gt(ctx["w0"], c0), ci(PW), c0)
        col = b.add(b.mul(b.mod(wave, ci(4)), ci(8)), l8)
        gran = b.xor(b.mod(ln, ci(8)), l8)
        if UNF:  # column = image: past the tile's images the buffer range reads 0
            lt = b.add(b.mul(col, img_a), b.mul(gran, ci(16)))
            return lt, lt
        ok = b.land(
            b.cmp_ge(b.add(b.sub(ctx["w0"], ci(PW)), col), c0),
            b.cmp_lt(b.add(b.sub(ctx["w0"], ci(PW)), col), p_Wi),
        )
        lt = b.mul(
            b.add(b.mul(b.add(b.sub(col, ci(PW)), sh), C), b.mul(gran, ci(8))), c2
        )
        scol = b.add(ci(32), l32)
        sgran = b.xor(b.div(b.mod(ln, ci(32)), ci(4)), l32)
        sok = b.cmp_lt(b.add(b.sub(ctx["w0"], ci(PW)), scol), p_Wi)
        ls = b.add(
            b.mul(
                b.add(b.mul(b.add(b.sub(scol, ci(PW)), sh), C), b.mul(sgran, ci(8))), c2
            ),
            b.mul(b.mod(ln, ci(4)), ci(4)),
        )
        return b.select(ok, lt, oob), b.select(sok, ls, oob)

    def opaque_s(v: Value) -> Value:
        # a per-step copy: what is formed from it is formed where used, not
        # hoisted out of the chunk loop and held (spilled) across it
        return b.inline_asm("", "=s,0", [v], I32, sideeffect=True)

    def dma_scalars(ctx, ch: Value):
        """The per-step scalars of :func:`dma_u` (``RR_SLIM``): first halo row
        (far negative for a tile past the grid: every row check fails), the
        tile's column byte offset plus the chunk's, the row bytes, the wave's
        LDS offset of its main DMAs."""
        sh = b.select(b.cmp_gt(ctx["w0"], c0), ci(PW), c0)
        h0 = b.select(ctx["valid"], b.sub(ctx["h0"], ci(PH)), ci(-(1 << 20)))
        if CHK:  # the column is in the lane offsets
            col_b = b.mul(ch, ci(_PX_B))
        else:
            col_b = b.add(
                b.mul(b.mul(b.sub(ctx["w0"], sh), C), c2), b.mul(ch, ci(_PX_B))
            )
        if GRP:
            col_b = b.add(col_b, ctx["gc"])
        return {
            "h0": opaque_s(h0),
            "col": opaque_s(col_b),
            "row": opaque_s(b.mul(b.mul(p_Wi, C), c2)),
            "lds": opaque_s(
                b.add(b.mul(grp, ci(TC * _PX_B)), b.mul(b.mod(wave, ci(4)), ci(1024)))
            ),
        }

    def dma_u(u: int, ctx, ch: Value, buf: int, lt: Value, ls: Value, sq=None):
        """DMA ``u`` (0..11) of this wave for chunk ``ch`` of tile ``ctx``
        (``sq``: its step's :func:`dma_scalars`)."""
        if sq is not None:
            if u < DMA_MAIN:
                h = b.add(sq["h0"], b.add(grp, ci(2 * u)))
                dst = b.add(sq["lds"], ci(2 * u * TC * _PX_B))
                voff, dw, rok = lt, 4, b.cmp_ult(h, p_Hi)
            elif CHK:  # (row, slot) pair wave + 8 * (u - DMA_MAIN)
                r = b.add(b.div(wave, ci(4)), ci(2 * (u - DMA_MAIN)))
                dst = b.add(
                    b.mul(r, ci(TC * _PX_B)),
                    b.mul(b.add(ci(32), b.mul(b.mod(wave, ci(4)), c2)), ci(_PX_B)),
                )
                h = b.add(sq["h0"], r)
                voff, dw, rok = ls, 1, b.cmp_ult(h, p_Hi)
            else:
                r = b.add(wave, ci(8 * (u - DMA_MAIN)))
                real = b.cmp_lt(r, ci(TR))
                dst = b.select(
                    real,
                    b.add(b.mul(r, ci(TC * _PX_B)), ci(32 * _PX_B)),
                    b.add(ci(TR * TC * _PX_B), b.mul(b.sub(r, ci(TR)), ci(256))),
                )
                h = b.add(sq["h0"], r)
                voff, dw, rok = ls, 1, b.land(real, b.cmp_ult(h, p_Hi))
            # a row outside the image reads through a zero-size descriptor,
            # whatever its offset
            so = b.add(b.mul(h, sq["row"]), sq["col"])
            if spec.c_tail:
                voff = c_tail_voff(u, ch, voff)
            rng = b.mul(ctx["ncol"], img_a) if UNF else img_a
            if CHK:
                rng = b.mul(img_a, c2)
            rsrc = b.buffer_rsrc(a_base(ctx), b.select(rok, rng, c0))
            b.async_buffer_load_lds(rsrc, lds_at(buf, dst), voff, so, dw)
            return
        sh = b.select(b.cmp_gt(ctx["w0"], c0), ci(PW), c0)
        if u < DMA_MAIN:
            r = b.add(grp, ci(2 * u))  # < TR: TR is even
            dst = b.add(b.mul(r, ci(TC * _PX_B)), b.mul(b.mod(wave, ci(4)), ci(1024)))
            voff, dw = lt, 4
        elif CHK:
            r = b.add(b.div(wave, ci(4)), ci(2 * (u - DMA_MAIN)))
            real = None
            dst = b.add(
                b.mul(r, ci(TC * _PX_B)),
                b.mul(b.add(ci(32), b.mul(b.mod(wave, ci(4)), c2)), ci(_PX_B)),
            )
            voff, dw = ls, 1
        else:
            r = b.add(wave, ci(8 * (u - DMA_MAIN)))
            real = b.cmp_lt(r, ci(TR))
            dst = b.select(
                real,
                b.add(b.mul(r, ci(TC * _PX_B)), ci(32 * _PX_B)),
                b.add(ci(TR * TC * _PX_B), b.mul(b.sub(r, ci(TR)), ci(256))),
            )
            voff, dw = ls, 1
        h = b.add(b.sub(ctx["h0"], ci(PH)), r)
        rok = b.land(ctx["valid"], b.land(b.cmp_ge(h, c0), b.cmp_lt(h, p_Hi)))
        if u >= DMA_MAIN and real is not None:
            rok = b.land(rok, real)
        row = b.mul(b.add(b.mul(h, p_Wi), b.sub(ctx["w0"], sh)), b.mul(C, c2))
        so = b.select(rok, b.add(row, b.mul(ch, ci(_PX_B))), c0)
        if GRP:
            so = b.add(so, ctx["gc"])
        if spec.c_tail:
            voff = c_tail_voff(u, ch, voff)
        rng = b.mul(ctx["ncol"], img_a) if UNF else img_a
        if CHK:  # (w0 = 0: the column is in the lane offsets)
            rng = b.mul(img_a, c2)
        rsrc = b.buffer_rsrc(a_base(ctx), b.select(rok, rng, c0))
        b.async_buffer_load_lds(rsrc, lds_at(buf, dst), voff, so, dw)

    def c_tail_voff(u: int, ch: Value, voff: Value) -> Value:
        # lanes past C (the last chunk) read zeros
        ln = opaque_lane()
        if u < DMA_MAIN:
            lch = b.mul(b.xor(b.mod(ln, ci(8)), b.div(ln, ci(8))), ci(8))
        else:
            sg = b.xor(b.div(b.mod(ln, ci(32)), ci(4)), b.div(ln, ci(32)))
            lch = b.add(b.mul(sg, ci(8)), b.mul(b.mod(ln, ci(4)), c2))
        cok = b.cmp_lt(b.add(lch, b.mul(ch, ci(_CK))), CPG)
        return b.select(cok, voff, oob)

    # ---- weights ------------------------------------------------------------
    w_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    lane16 = b.mul(lane, ci(16))

    def load_w(soff: Value) -> List[List[Value]]:
        if WIMM:
            # tile i at soff + (i // 4) * 4 KiB plus (i % 4) KiB in the immediate
            sg = [soff] + [
                b.add(soff, ci(g * 4096)) for g in range(1, ceil_div(3 * KW, 4))
            ]
            return [
                [
                    _buf_load_vN(
                        b,
                        dtype,
                        w_rsrc,
                        b.add(lane16, ci((r * KW + k) % 4 * _TILE_B)),
                        sg[(r * KW + k) // 4],
                        4,
                    )
                    for k in range(KW)
                ]
                for r in range(3)
            ]
        return [
            [
                _buf_load_vN(
                    b, dtype, w_rsrc, lane16, b.add(soff, ci((r * KW + k) * _TILE_B)), 4
                )
                for k in range(KW)
            ]
            for r in range(3)
        ]

    # ---- LDS fragment reads: row wp * 8 + t, column wq * 16 + s + lane % 16 --
    def read_in(buf: int, s: int, half: int) -> List[Value]:
        ln = opaque_lane()
        l16, lhi = b.mod(ln, ci(16)), b.div(ln, ci(16))
        if CHK:  # pixel l16 of slot 2 * wq + l16 / 8, column l16 % 8 + s
            slot = b.add(b.mul(wq, c2), b.div(l16, ci(8)))
            i = b.add(b.mod(l16, ci(8)), ci(s))
            col = b.select(
                b.cmp_lt(i, ci(8)),
                b.add(b.mul(slot, ci(8)), i),
                b.add(b.add(ci(32 - 8), b.mul(slot, c2)), i),
            )
        else:
            col = b.add(b.add(b.mul(wq, ci(16)), ci(s)), l16)
        gran = b.xor(b.add(ci(half * 4), lhi), b.mod(col, ci(8)))
        base = b.add(
            b.mul(b.add(b.mul(wp, ci(_WP * TC)), col), ci(_CK)), b.mul(gran, ci(8))
        )
        return [
            b.smem_load_vN(
                bufs[buf], c0, b.add(base, ci(t * TC * _CK)), dtype=io_type, n=8
            )
            for t in range(_NIN)
        ]

    # ---- one 64-channel chunk -------------------------------------------------
    def chunk(
        accs,
        wpre,
        cur: int,
        dctx,
        dch: Value,
        lt,
        ls,
        wsoff: Value,
        first: bool,
        epi=None,
    ):
        """Chunk on buffer ``cur``; DMAs chunk ``dch`` of tile ``dctx`` into the
        other buffer. ``first``: the tile's first chunk (weights preloaded in
        ``wpre``). ``epi``: the tile's last chunk; ``epi()`` sets up the
        epilogue and returns its per-row store emitter, interleaved into the
        last step (the stores are left in flight)."""
        accs = list(accs)
        HALVES = (0, 1) if C64 else (None,)
        for j in range(NSTEP):
            if j > 0:
                b.s_setprio(0)
                b.s_barrier_bare()
                b.sched_barrier(0)
            wf, fr = {}, {}
            for hv in HALVES:
                # (filter column, 32-channel half) and its formatted-weight step
                s, half = (j, hv) if C64 else divmod(j, 2)
                ws = 2 * s + half
                if first and ws == 0:
                    wf[hv] = wpre[0] if C64 else wpre
                elif first and C64 and ws == 1:
                    wf[hv] = wpre[1]
                else:
                    wf[hv] = load_w(b.add(wsoff, ci(ws * STEP_B)))
            nd = max(0, min(DPS, DMA_N - j * DPS))
            sq = dma_scalars(dctx, dch) if SLIM and nd else None
            for d in range(nd):
                dma_u(j * DPS + d, dctx, dch, 1 - cur, lt, ls, sq)
            for hv in HALVES:
                s, half = (j, hv) if C64 else divmod(j, 2)
                fr[hv] = read_in(cur, s, half)
            b.s_waitcnt(vmcnt=nd, lgkmcnt=0)
            b.sched_barrier(0)
            b.s_setprio(1)
            b.s_barrier_bare()
            b.sched_barrier(0)
            if epi is not None and j == NSTEP - 1:
                # rows finish one by one; row pr - 1's epilogue rides on row
                # pr's MFMAs (fenced: the scheduler would otherwise sink the
                # stores to the end of the step)
                store_row = epi()
                for pr in range(_WP):
                    for hv in HALVES:
                        for r in range(3):
                            for k in range(KW):
                                i = pr * KW + k
                                accs[i] = _mfma(
                                    b,
                                    dtype,
                                    "16x16x32",
                                    wf[hv][r][k],
                                    fr[hv][pr + r],
                                    accs[i],
                                )
                    if pr > 0:
                        store_row(accs, pr - 1)
                        b.sched_barrier(0)
                store_row(accs, _WP - 1)
                continue
            for hv in HALVES:
                for r in range(3):
                    for k in range(KW):
                        for pr in range(_WP):
                            i = pr * KW + k
                            accs[i] = _mfma(
                                b,
                                dtype,
                                "16x16x32",
                                wf[hv][r][k],
                                fr[hv][pr + r],
                                accs[i],
                            )
        b.sched_barrier(0)
        b.s_waitcnt(vmcnt=STORES if epi is not None else 0)
        b.s_setprio(0)
        b.s_barrier_bare()
        b.sched_barrier(0)
        return accs

    # ---- epilogue -------------------------------------------------------------
    i32x2 = VectorType(I32, 2)
    half8 = VectorType(BF16 if dtype == "bf16" else F16, 8)

    def epilogue(ctx):
        """Epilogue setup for tile ``ctx``; returns ``store_row(accs, pr)``."""
        ln = opaque_lane()
        l16, lhi = b.mod(ln, ci(16)), b.div(ln, ci(16))
        # lane (px, g) stores granule 2 * (g >> 1) + (g & 1) (+ 4 for px >= 8)
        hi = b.cmp_ge(l16, ci(8))
        gran0 = b.add(b.mul(b.div(lhi, c2), c2), b.mod(lhi, c2))
        gran = b.add(gran0, b.select(hi, ci(4), c0))
        d_base = b.global_ptr_offset(
            params["D"], b.mul(b.zext(ctx["n"], I64), b.zext(img_d, I64))
        )
        if CHK:
            d_rsrc = b.buffer_rsrc(d_base, b.mul(img_d, c2))
            if KW < 4:
                return epilogue_narrow(ctx, ln, l16, lhi, d_rsrc)
            kch = b.add(
                b.add(b.mul(ctx["kb"], ci(TK)), b.mul(wk, ci(64))), b.mul(gran, ci(8))
            )
            # store 0 -> slot 2 * wq, store 1 -> slot 2 * wq + 1
            vo = []
            for e in range(2):
                nx, cc, live = slot_of(ctx, b.add(b.mul(wq, c2), ci(e)))
                col = b.add(b.mul(cc, ci(8)), b.mod(l16, ci(8)))
                pix = b.add(
                    b.add(b.mul(nx, sd_n), b.mul(ctx["h0"], sd_h)), b.mul(col, sd_w)
                )
                vo.append(
                    (b.mul(b.add(pix, kch), c2), b.land(live, b.cmp_lt(col, p_Wo)))
                )
            (voff0, ok0), (voff1, ok1) = vo
            step8 = None
        else:
            d_rsrc = b.buffer_rsrc(d_base, b.mul(ctx["ncol"], img_d) if UNF else img_d)
            col0 = b.add(b.add(ctx["w0"], b.mul(wq, ci(16))), b.mod(l16, ci(8)))
            pix0 = b.add(
                b.mul(b.add(ctx["h0"], b.mul(wp, ci(_WP))), sd_h), b.mul(col0, dcol)
            )
            # A right-edge partial tile masks its columns past Wo (rows past Ho
            # lie past the image's bytes: the buffer range drops them; unfolded
            # tiles span images, so they mask rows too).
            ok0 = b.cmp_lt(col0, ncol_of(ctx))
            ok1 = b.cmp_lt(b.add(col0, ci(8)), ncol_of(ctx))
            if KW < 4:
                return epilogue_narrow(ctx, ln, l16, lhi, d_rsrc)
            kch = b.add(
                b.add(b.mul(ctx["kb"], ci(TK)), b.mul(wk, ci(64))), b.mul(gran, ci(8))
            )
            voff0 = b.mul(b.add(pix0, kch), c2)
            step8 = b.mul(b.mul(dcol, ci(8)), c2)

        def store_row(accs, pr: int):
            v = []
            for cc in range(2):
                da = b.vec_bitcast(_trunc(accs[pr * KW + 2 * cc]), i32x2)
                db = b.vec_bitcast(_trunc(accs[pr * KW + 2 * cc + 1]), i32x2)
                lo0, hi0 = b.permlane32_swap(b.vec_extract(da, 0), b.vec_extract(db, 0))
                lo1, hi1 = b.permlane32_swap(b.vec_extract(da, 1), b.vec_extract(db, 1))
                v.append([lo0, lo1, hi0, hi1])
            n0, n1 = [], []
            for d in range(4):
                r0 = b.mov_dpp(v[1][d], row_shr=8)
                r1 = b.mov_dpp(v[0][d], row_shl=8)
                n0.append(b.select(hi, r0, v[0][d]))
                n1.append(b.select(hi, v[1][d], r1))
            if CHK:
                rstep = b.mul(b.mul(sd_h, c2), ci(pr))
                stores = (
                    (n0, b.add(voff0, rstep), ok0),
                    (n1, b.add(voff1, rstep), ok1),
                )
            else:
                voff = b.add(voff0, b.mul(b.mul(sd_h, c2), ci(pr)))
                stores = ((n0, voff, ok0), (n1, b.add(voff, step8), ok1))
            rok = row_ok(ctx, pr)
            for vals, off, ok in stores:
                if rok is not None:
                    ok = b.land(ok, rok)
                val = b.vec_bitcast(b.vec_pack(vals, I32), half8)
                _buf_store_vN(
                    b,
                    dtype,
                    d_rsrc,
                    b.select(ok, off, oob),
                    c0,
                    val,
                    4,
                    cachepolicy=ST_AUX,
                )

        return store_row

    def epilogue_narrow(ctx, ln, l16, lhi, d_rsrc):
        """K96 / K64 block (32 * kw16 channels per wave pair): lane (pixel l16,
        q = lhi) stores 8 channels of tiles 0-1 after one permlane32_swap
        (16 bytes) and, for kw16 3, the 4 channels of tile 2 it holds (8 bytes)."""
        if CHK:  # lane pixel l16: slot 2 * wq + l16 / 8, column l16 % 8
            nx, cc, live = slot_of(ctx, b.add(b.mul(wq, c2), b.div(l16, ci(8))))
            col = b.add(b.mul(cc, ci(8)), b.mod(l16, ci(8)))
            ok_c = b.land(live, b.cmp_lt(col, p_Wo))
            pix0 = b.add(
                b.add(b.mul(nx, sd_n), b.mul(ctx["h0"], sd_h)), b.mul(col, sd_w)
            )
        else:
            col = b.add(b.add(ctx["w0"], b.mul(wq, ci(16))), l16)
            ok_c = b.cmp_lt(col, ncol_of(ctx))
            pix0 = b.add(
                b.mul(b.add(ctx["h0"], b.mul(wp, ci(_WP))), sd_h), b.mul(col, dcol)
            )
        kbase = b.add(b.mul(ctx["kb"], ci(TK)), b.mul(wk, ci(16 * KW)))
        q1, q2 = b.mod(lhi, c2), b.div(lhi, c2)
        k_pair = b.add(kbase, b.add(b.mul(q2, ci(16)), b.mul(q1, ci(8))))
        k_one = b.add(kbase, b.add(ci(32), b.add(b.mul(q1, ci(8)), b.mul(q2, ci(4)))))

        def store_row(accs, pr: int):
            row = b.add(pix0, b.mul(sd_h, ci(pr)))
            rok = row_ok(ctx, pr)
            ok = ok_c if rok is None else b.land(ok_c, rok)
            da = b.vec_bitcast(_trunc(accs[pr * KW]), i32x2)
            db = b.vec_bitcast(_trunc(accs[pr * KW + 1]), i32x2)
            lo0, hi0 = b.permlane32_swap(b.vec_extract(da, 0), b.vec_extract(db, 0))
            lo1, hi1 = b.permlane32_swap(b.vec_extract(da, 1), b.vec_extract(db, 1))
            val = b.vec_bitcast(b.vec_pack([lo0, lo1, hi0, hi1], I32), half8)
            off = b.mul(b.add(row, k_pair), c2)
            _buf_store_vN(
                b, dtype, d_rsrc, b.select(ok, off, oob), c0, val, 4, cachepolicy=ST_AUX
            )
            if KW == 3:
                off = b.mul(b.add(row, k_one), c2)
                _buf_store_vN(
                    b,
                    dtype,
                    d_rsrc,
                    b.select(ok, off, oob),
                    c0,
                    _trunc(accs[pr * KW + 2]),
                    2,
                    cachepolicy=ST_AUX,
                )

        return store_row

    dcol = sd_n if UNF else sd_w  # output column stride

    def ncol_of(ctx) -> Value:
        return ctx["ncol"] if UNF else p_Wo

    def row_ok(ctx, pr: int):
        if CHK:  # the output window spans two images: mask rows past Ho
            return b.cmp_lt(b.add(ctx["h0"], ci(pr)), p_Ho)
        if not UNF:
            return None
        return b.cmp_lt(b.add(ctx["h0"], b.add(b.mul(wp, ci(_WP)), ci(pr))), p_Ho)

    def _trunc(acc: Value) -> Value:
        if dtype == "bf16":
            return b.vec_trunc_f32_to_bf16(acc)
        return b.vec_trunc_f32_to_f16(acc)

    # ---- prologue -------------------------------------------------------------
    ctx0 = decode(blk)
    lt0, ls0 = dma_lanes(ctx0)
    for u in range(DMA_N):
        dma_u(u, ctx0, c0, 0, lt0, ls0)
    w0 = load_w(w_tile_off(ctx0))
    if C64:
        w0b = load_w(b.add(w_tile_off(ctx0), ci(STEP_B)))
    b.s_waitcnt(vmcnt=0)
    b.s_barrier_bare()
    with b.scf_if(b.cmp_eq(grp, c1)):  # group 1 runs one barrier behind
        b.s_barrier_bare()
    b.sched_barrier(0)

    zero = b.zero_vec_f32(4)
    w_flat = [w0[r][k] for r in range(3) for k in range(KW)]
    if C64:
        w_flat += [w0b[r][k] for r in range(3) for k in range(KW)]
    NW = len(w_flat)
    ODD = spec.odd_c
    ONE = spec.one_c

    def tile_body(t: Value, carried, p: int):
        """One tile starting on LDS buffer ``p``; returns the next tile's
        carried state (first weights, DMA lane offsets)."""

        def unflat(v):
            return [list(v[r * KW : r * KW + KW]) for r in range(3)]

        wpre = unflat(carried[: 3 * KW])
        if C64:
            wpre = [wpre, unflat(carried[3 * KW : 6 * KW])]
        lt, ls = carried[NW], carried[NW + 1]
        ctx = decode(t)
        cn = decode(b.add(t, ci(PERSIST)))
        wsoff = w_tile_off(ctx)
        accs = [zero] * (_WP * KW)
        if ONE:  # the tile's only chunk DMAs the next tile's into buffer 1 - p
            lt_n, ls_n = dma_lanes(cn)
            chunk(
                accs,
                wpre,
                p,
                cn,
                c0,
                lt_n,
                ls_n,
                wsoff,
                True,
                epi=lambda: epilogue(ctx),
            )
            wn = load_w(w_tile_off(cn))
            nxt = [wn[r][k] for r in range(3) for k in range(KW)]
            if C64:
                wn = load_w(b.add(w_tile_off(cn), ci(STEP_B)))
                nxt += [wn[r][k] for r in range(3) for k in range(KW)]
            b.sched_barrier(0)
            return nxt + [lt_n, ls_n]
        accs = chunk(accs, wpre, p, ctx, c1, lt, ls, wsoff, True)
        mids = b.div(b.sub(nch, ci(3) if ODD else c2), c2)
        mid = b.scf_for_iter(
            c0,
            mids,
            c1,
            [(f"acc{i}", a) for i, a in enumerate(accs)],
            iv_name="pair",
            elide_trailing_barrier=False,
        )
        with mid as (pi, macc):
            ch = b.add(c1, b.mul(pi, c2))
            m = chunk(
                macc,
                None,
                1 - p,
                ctx,
                b.add(ch, c1),
                lt,
                ls,
                b.add(wsoff, b.mul(ch, ci(CHUNK_B))),
                False,
            )
            m = chunk(
                m,
                None,
                p,
                ctx,
                b.add(ch, c2),
                lt,
                ls,
                b.add(wsoff, b.mul(b.add(ch, c1), ci(CHUNK_B))),
                False,
            )
            b.scf_yield(*m)
        accs = list(mid.results)
        if ODD:  # one more chunk: the last one then lands on buffer p
            accs = chunk(
                accs,
                None,
                1 - p,
                ctx,
                b.sub(nch, c1),
                lt,
                ls,
                b.add(wsoff, b.mul(b.sub(nch, c2), ci(CHUNK_B))),
                False,
            )
        lt_n, ls_n = dma_lanes(cn)
        last = b.sub(nch, c1)
        accs = chunk(
            accs,
            None,
            p if ODD else 1 - p,
            cn,
            c0,
            lt_n,
            ls_n,
            b.add(wsoff, b.mul(last, ci(CHUNK_B))),
            False,
            epi=lambda: epilogue(ctx),
        )
        # the next tile's first weights (its first wait also drains the stores)
        wn = load_w(w_tile_off(cn))
        nxt = [wn[r][k] for r in range(3) for k in range(KW)]
        if C64:
            wn = load_w(b.add(w_tile_off(cn), ci(STEP_B)))
            nxt += [wn[r][k] for r in range(3) for k in range(KW)]
        b.sched_barrier(0)
        return nxt + [lt_n, ls_n]

    init = [(f"wp{i}", v) for i, v in enumerate(w_flat)] + [("lt", lt0), ("ls", ls0)]
    if not (ODD or ONE):
        tiles = b.scf_for_iter(
            c0, rounds, c1, init, iv_name="round", elide_trailing_barrier=False
        )
        with tiles as (rnd, carried):
            t = b.add(blk, b.mul(rnd, ci(PERSIST)))
            b.scf_yield(*tile_body(t, carried, 0))
    else:
        # An odd chunk count flips the starting buffer every tile: two tiles
        # per iteration (buffers 0 then 1), the second one guarded.
        twos = b.div(b.add(rounds, c1), c2)
        tiles = b.scf_for_iter(
            c0, twos, c1, init, iv_name="round2", elide_trailing_barrier=False
        )
        with tiles as (r2, carried):
            rnd = b.mul(r2, c2)
            t = b.add(blk, b.mul(rnd, ci(PERSIST)))
            nxt = tile_body(t, carried, 0)
            second = b.scf_if_else(
                b.cmp_lt(b.add(rnd, c1), rounds), [v.type for v in nxt]
            )
            with second as (then_ctx, else_ctx):
                with then_ctx:
                    b.scf_yield(*tile_body(b.add(t, ci(PERSIST)), nxt, 1))
                with else_ctx:
                    b.scf_yield(*nxt)
            b.scf_yield(*second.results)
    b.s_setprio(0)
    with b.scf_if(b.cmp_eq(grp, c0)):  # balance the barrier count
        b.s_barrier_bare()
    return b.kernel
