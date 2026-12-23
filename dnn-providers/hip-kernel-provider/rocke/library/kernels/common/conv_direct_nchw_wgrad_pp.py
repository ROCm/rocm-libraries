# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Row-pipelined native-NCHW wgrad: the ``pp`` mode of ``DirectNchwWgradSpec``.

Computes, for a stride-1 "same" 3x3 filter (pad 1) on NCHW tensors::

    dW[k, c, r, s] = sum_{n, ho, wo} dY[n, k, ho, wo] * X[n, c, ho + r - 1, wo + s - 1]

The design is the NHWC :mod:`kernels.common.conv_direct_wgrad_tiled` row
pipeline with NCHW operands. A workgroup owns ``tile_m`` output channels x
``tile_c`` input channels (all nine taps) and walks *segments*: one
``tile_w``-column strip (32; 64 keeps the dY rows in LDS instead of the
register ring below) of one image over a range of input rows. Per input row ``hi`` it DMAs
(``buffer_load ... lds``, no VGPR staging) the dY row ``hi + 1`` and the X row
``hi`` of the strip into one of ``n_buffers`` LDS ring slots, ``pp_depth`` rows
ahead of the MFMAs, one barrier per row:

* dY ``[k][4 chunks]`` (32 columns): W is the MFMA reduction axis and it is
  contiguous in NCHW, so an A fragment (k = lane % 16, 8 columns) is one
  ``ds_read_b128``; the dY fragments of the last three rows stay in a register
  ring (input row ``hi`` pairs with dY rows ``hi + 1 - r``).
* X ``[c][6 chunks]`` (columns ``q0 - 8 .. q0 + 40``, aligned 16-byte loads,
  each chunk wholly inside or outside the image, so the zero padding is the
  buffer's out-of-range read). The tap shift along W is one element, which no
  16-byte load can express; a B fragment reads its centre chunk
  (``ds_read_b128``) plus the neighbouring dwords and builds the shifted views
  with ``v_perm_b32`` (five byte permutes give both one-column shifts).

16-byte chunks sit at ``chunk ^ swizzle(row)`` so the 16 rows of a fragment
read hit distinct banks. With ``pp_pong`` the two halves of the waves (the
two ``waves_c`` halves) run half a row apart: one half's MFMAs cover the
other's barrier, DMA issue and fragment reads (the NHWC kernel's single-group
ping-pong, with its extra ring buffer).

gfx942 runs the same kernel with two changes: each MFMA is two
``v_mfma_f32_16x16x16`` over the fragment halves
(:class:`kernels.common.conv_direct_nchw_common.K32Mfma`), and each 16-byte
DMA is four one-dword ``buffer_load ... lds`` (its widest), lane ``l`` of the
``j``-th loading dword ``l % 4`` of the chunk lane ``16 j + l / 4`` of the
16-byte form loads, so the LDS layout (and every read of it) is the same.

The grid is the family's 1-D ``(c tiles x k tiles) x split`` (XCD-remapped);
block ``z`` of a channel tile takes segments ``z, z + split, ...``.
``tile_h`` is the rows per segment (a multiple of the unroll), or 0: the
kernel then picks, from the runtime shape and ``split``, the row blocking
whose round count times segment length is smallest (a one-round grid when
there are enough segments). Partials meet in the caller-zeroed 16-bit KCYX
dW through packed atomics (the family's numerics), each lane adding its own
nine-tap runs with the pairing picked by the parity of ``c``; with
``two_stage`` they meet in the caller-zeroed fp32 KCYX workspace instead, one
f32 atomic per tap (so C may be odd), and a cast launch writes dW.
"""

from __future__ import annotations

import dataclasses
import math
from rocke.core.ir import BF16, F16, F32, I32, I64, IRBuilder, KernelDef, PtrType, Value
from rocke.core.ir import VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_nchw_common import K32Mfma

_ATOM = 16
_VEC = 8  # 16-bit elements per 16-byte chunk
#: Largest ``pp_depth`` (rows in flight); deeper rings outgrow LDS anyway.
PP_MAX_DEPTH = 8
_WAVE = 64
_AK = 32  # MFMA reduction depth


def _chy(spec) -> int:
    """dY chunks per channel row (the strip, ``tile_w`` columns)."""
    return spec.tile_w // _VEC


def _chx(spec) -> int:
    """X chunks per channel row (the strip plus 8-column halos)."""
    return spec.tile_w // _VEC + 2


# v_perm_b32 selector: result = src1[31:16] | src0[15:0] << 16.
_SEL_SHIFT16 = 0x05040302


def pp_n_buffers(spec) -> int:
    return spec.pp_depth + (2 if spec.pp_pong else 1)


def pp_lds_ring(spec) -> bool:
    """dY rows stay in LDS for the KH steps that read them (no register
    ring): the 64-column strip, whose register ring would spill."""
    return spec.tile_w == 64


def pp_n_ybuffers(spec) -> int:
    return pp_n_buffers(spec) + (spec.problem.KH - 1 if pp_lds_ring(spec) else 0)


def pp_unroll(spec) -> int:
    return math.lcm(pp_n_buffers(spec), pp_n_ybuffers(spec), spec.problem.KH)


def pp_n_waves(spec) -> int:
    return spec.waves_m * spec.waves_c


def pp_dma_instrs(spec):
    """16-byte DMA instructions per wave and row: (dY, X)."""
    nw = pp_n_waves(spec)
    ik = ceil_div(ceil_div(spec.tile_m * _chy(spec), _WAVE), nw)
    ix = ceil_div(ceil_div(spec.tile_c * _chx(spec), _WAVE), nw)
    return ik, ix


def pp_vmcnt_saturates(spec, arch: str) -> bool:
    """Whether the row waits of ``spec`` on ``arch`` ask for more loads in flight
    than the arch's vmcnt field holds: the builder's wait count, ``pp_depth - 1``
    rows of DMA instructions (four one-dword DMAs per 16-byte lane without the
    16-byte DMA, as on gfx942), saturates, so every row wait drains every load
    and the row pipelining is lost. The kernel is still correct."""
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx(arch)
    sub = 1 if 4 in target.async_lds_dwords else 4
    ik, ix = pp_dma_instrs(spec)
    return (spec.pp_depth - 1) * (ik + ix) * sub > (1 << target.vmcnt_bits) - 1


def pp_lds_bytes(spec) -> int:
    ik, ix = pp_dma_instrs(spec)
    nb, nby = pp_n_buffers(spec), pp_n_ybuffers(spec)
    return pp_n_waves(spec) * (nby * ik + nb * ix) * _WAVE * 16


def pp_n_tiles_hw(spec):
    """(row blocks, strips): with ``tile_h`` 0 the finest blocking (one unroll)."""
    p = spec.problem
    rows = spec.tile_h or pp_unroll(spec)
    return ceil_div(p.H, rows), ceil_div(p.W, spec.tile_w)


#: The ``DirectNchwWgradSpec`` knobs of the non-pp kernel that the pp builder
#: does not read (it always remaps the 1-D grid onto the XCDs, has no
#: register prefetch, staging groups or LDS epilogue of its own). The kernel
#: name still spells them, so :func:`pp_validate` refuses any but the default:
#: a pp binary named for a knob it ignores (``noxcd`` on a kernel that remaps,
#: whose 3-D launch grid it would not decode) is never built.
PP_IGNORED_KNOBS = (
    "stage_group",
    "lds_pad",
    "waves_per_eu",
    "mfma_order",
    "prefetch",
    "xcd_remap",
    "epilogue",
    "kmap",
    "lds_wpad",
    "lds_buffers",
)


def pp_validate(spec) -> None:
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        raise ValueError(f"unsupported dtype {p.dtype!r}")
    if spec.grouped or p.groups != 1:
        raise ValueError("pp: groups must be 1")
    if (p.KH, p.KW, p.stride, p.PAD, p.PAD_W) != (3, 3, 1, 1, 1) or p.is_dilated:
        raise ValueError("pp: 3x3 stride-1 pad-1 filters only")
    if p.H != p.Ho or p.W != p.Wo:
        raise ValueError("pp: needs Ho == H and Wo == W")
    if p.W % _VEC:
        raise ValueError(f"pp: W {p.W} must be a multiple of {_VEC}")
    if spec.w_tail or spec.c_tail or spec.c_mask:
        raise ValueError("pp: no tail binaries (channel edges are masked)")
    if not spec.atomic:
        raise ValueError("pp: needs the atomic epilogue")
    if spec.tile_w not in (32, 64):
        raise ValueError("pp: tile_w must be 32 or 64")
    if spec.waves_t != 1 or spec.y_groups != 1:
        raise ValueError("pp: waves_t and y_groups must be 1")
    defaults = {f.name: f.default for f in dataclasses.fields(spec)}
    for knob in PP_IGNORED_KNOBS:
        if getattr(spec, knob) != defaults[knob]:
            raise ValueError(f"pp: ignores {knob} (leave it at the default)")
    for n, t, w in (
        ("tile_m", spec.tile_m, spec.waves_m),
        ("tile_c", spec.tile_c, spec.waves_c),
    ):
        if (
            w < 1
            or w & (w - 1)
            or t % (w * _ATOM)
            or (t // (w * _ATOM)) not in (1, 2, 4)
        ):
            raise ValueError(f"pp: {n} must be waves * 16 * (1, 2 or 4)")
    if spec.pp_depth < 1:
        raise ValueError("pp_depth must be >= 1")
    if spec.pp_depth > PP_MAX_DEPTH:
        # Before pp_unroll: its lcm of the ring depths grows with the depth.
        raise ValueError(f"pp_depth must be <= {PP_MAX_DEPTH}")
    if spec.pp_pong and pp_n_waves(spec) % 2:
        raise ValueError("pp_pong needs an even wave count")
    if spec.pp_pong and spec.waves_c % 2:
        raise ValueError("pp_pong splits the waves_c halves")
    acc = 9 * spec.mt_w * spec.ct_w * 4
    if acc > 192:
        raise ValueError(f"pp: {acc} accumulator registers (> 192)")
    u = pp_unroll(spec)
    if spec.tile_h < 0 or spec.tile_h % u:
        raise ValueError(f"pp: tile_h must be 0 or a multiple of {u}")
    if p.total_c % 2 and not spec.two_stage:
        # Two-stage adds one f32 per tap, unpaired (channel edges are masked).
        raise ValueError("pp: C must be even (packed 16-bit dW atomics)")
    big = max(2 * p.N * p.total_c * p.H * p.W, 2 * p.N * p.total_k * p.Ho * p.Wo)
    if big + 64 >= (1 << 31) - 1:
        raise ValueError("tensors must fit below the masked-load offset")


def build_direct_conv_nchw_wgrad_pp(spec, arch: str = "gfx950") -> KernelDef:
    """Build the ``pp`` kernel (see the module docstring); same kernargs as
    :func:`kernels.common.conv_direct_nchw_wgrad.direct_nchw_wgrad_signature`
    (the tile-count magic pairs are unused)."""
    from rocke.core.arch import ArchTarget

    p = spec.problem
    io = BF16 if p.dtype == "bf16" else F16
    KH, KW, PAD = p.KH, p.KW, p.PAD
    target = ArchTarget.from_gfx(arch)
    # 16-byte DMA lanes (gfx950), or four one-dword DMAs per 16-byte lane.
    DMA_DW = 4 if 4 in target.async_lds_dwords else 1
    DMA_SUB = 4 // DMA_DW
    NW = pp_n_waves(spec)
    WK16, WC16 = spec.mt_w, spec.ct_w
    BK, BC = spec.tile_m, spec.tile_c
    D = spec.pp_depth
    NB = pp_n_buffers(spec)
    NBY = pp_n_ybuffers(spec)
    LR = pp_lds_ring(spec)
    U = pp_unroll(spec)
    HPB = spec.tile_h
    AUTO = HPB == 0
    T_PRO = KH - 1
    PONG = spec.pp_pong
    STRIP = spec.tile_w
    KS = STRIP // _AK  # MFMA reduction steps per row
    _CHY, _CHX = _chy(spec), _chx(spec)
    # dY: rows per 256 bytes; the chunk XOR spreads those rows over the banks.
    SWY_SH = (16 // _CHY).bit_length() - 1
    IK, IX = pp_dma_instrs(spec)
    N_INSTR = (IK + IX) * DMA_SUB
    # vmcnt saturates: a deeper wait than the count's field waits for more.
    VMCNT = min((D - 1) * N_INSTR, (1 << target.vmcnt_bits) - 1)
    DY_ELEMS = NW * IK * _WAVE * _VEC
    X_ELEMS = NW * IX * _WAVE * _VEC

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    b.kernel.attrs["lds_alias_scopes"] = True
    b.kernel.attrs["waves_per_eu"] = (2, 8)

    dY = b.param("dY", PtrType(io, "global"), noalias=True, readonly=True, align=16)
    X = b.param("X", PtrType(io, "global"), noalias=True, readonly=True, align=16)
    # two_stage: dW is the fp32 KCYX workspace (Stage 1 of a two-stage launch).
    TS = spec.two_stage
    dW = b.param("dW", PtrType(F32 if TS else io, "global"), noalias=True, align=4)
    dY_bytes = b.param("dY_bytes", I32)
    X_bytes = b.param("X_bytes", I32)
    split = b.param("split", I32)
    N, C, K, H, W, Ho, Wo = (
        b.param(n, I32) for n in ("N", "C", "K", "H", "W", "Ho", "Wo")
    )
    for n in ("nwt_magic", "nwt_shift", "nht_magic", "nht_shift"):
        b.param(n, I32)
    num_xcds = b.param("num_xcds", I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    c0, c1, c2 = ci(0), ci(1), ci(2)
    oob = ci((1 << 31) - 1)
    HW, HoWo = b.mul(H, W), b.mul(Ho, Wo)

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave = b.readfirstlane(b.div(tid, ci(_WAVE)))
    wave_k_id = b.mod(wave, ci(spec.waves_m))
    wave_c_id = b.div(wave, ci(spec.waves_m))

    # ---- grid decode (DirectNchwWgradSpec.grid: c tiles x k tiles x split) --
    n_c_tiles = b.div(b.add(C, ci(BC - 1)), ci(BC))
    n_k_tiles = b.div(b.add(K, ci(BK - 1)), ci(BK))
    n_ch = b.mul(n_c_tiles, n_k_tiles)
    lin = b.block_id_x()
    n_blocks = b.mul(n_ch, split)
    xcd = b.mod(lin, num_xcds)
    pos = b.div(lin, num_xcds)
    per = b.div(n_blocks, num_xcds)
    rem = b.mod(n_blocks, num_xcds)
    lin = b.add(b.add(b.mul(xcd, per), b.smin(xcd, rem)), pos)
    ch_tile = b.mod(lin, n_ch)
    z = b.div(lin, n_ch)
    c_tile = b.mod(ch_tile, n_c_tiles)
    k_tile = b.div(ch_tile, n_c_tiles)
    k_blk0 = b.mul(k_tile, ci(BK))
    c_blk0 = b.mul(c_tile, ci(BC))

    # ---- segments ------------------------------------------------------------
    NWT = b.div(b.add(W, ci(STRIP - 1)), ci(STRIP))
    strips = b.mul(N, NWT)
    if AUTO:
        # Smallest (rounds x segment steps) over 1..8 row blocks per strip.
        best = rps = n_hb = None
        for cand in range(1, 9):
            rows = b.div(b.add(H, ci(cand - 1)), ci(cand))
            rows_u = b.mul(b.div(b.add(rows, ci(U - 1)), ci(U)), ci(U))
            nhb = b.div(b.add(H, b.sub(rows_u, c1)), rows_u)
            segs = b.mul(strips, nhb)
            rounds = b.div(b.add(segs, b.sub(split, c1)), split)
            cost = b.mul(rounds, b.add(rows_u, ci(T_PRO)))
            if best is None:
                best, rps, n_hb = cost, rows_u, nhb
            else:
                better = b.cmp_lt(cost, best)
                best = b.select(better, cost, best)
                rps = b.select(better, rows_u, rps)
                n_hb = b.select(better, nhb, n_hb)
        n_rb = b.div(rps, ci(U))
    else:
        rps = ci(HPB)
        n_hb = b.div(b.add(H, ci(HPB - 1)), ci(HPB))
        n_rb = ci(HPB // U)
    total_segs = b.mul(strips, n_hb)

    dy_rsrc = b.buffer_rsrc(dY, dY_bytes)
    x_rsrc = b.buffer_rsrc(X, X_bytes)

    # ---- LDS ring (one allocation per buffer: one alias scope each) ---------
    dy_bufs = [b.smem_alloc(io, [1, DY_ELEMS], name_hint=f"dy{i}") for i in range(NBY)]
    x_bufs = [b.smem_alloc(io, [1, X_ELEMS], name_hint=f"xs{i}") for i in range(NB)]
    dy_addr = [b.smem_addr_of(s) for s in dy_bufs]
    x_addr = [b.smem_addr_of(s) for s in x_bufs]

    def swz_y(row: Value) -> Value:
        return b.land(b.lshr(row, ci(SWY_SH)), ci(_CHY - 1))

    def swz_x(row: Value) -> Value:  # swaps chunk pairs of the X chunks
        return b.land(b.lshr(row, ci(3)), c1)

    # ---- DMA lanes (segment invariant) ---------------------------------------
    # Slot L = (wave * I + i) * 64 + lane: row = L / CH, physical chunk L % CH,
    # logical chunk = physical ^ swizzle(row). One-dword DMA (gfx942): the
    # sub-load d of instruction i takes the 16-byte lanes 16d .. 16d + 15,
    # four lanes each (dword lane % 4 of chunk lane 16d + lane / 4).
    if DMA_SUB == 1:
        dma_lanes, dma_bytes = [lane], [None]
    else:
        q4 = b.div(lane, ci(DMA_SUB))
        dma_lanes = [b.add(q4, ci(16 * d)) if d else q4 for d in range(DMA_SUB)]
        dma_bytes = [b.mul(b.mod(lane, ci(DMA_SUB)), ci(4))] * DMA_SUB
    dy_lanes = []
    for i in range(IK):
        for d, ln in enumerate(dma_lanes):
            slot = b.add(b.mul(b.add(b.mul(wave, ci(IK)), ci(i)), ci(_WAVE)), ln)
            row = b.div(slot, ci(_CHY))
            j = b.xor(b.mod(slot, ci(_CHY)), swz_y(row))
            k = b.add(k_blk0, row)
            ok = b.land(b.cmp_lt(slot, ci(BK * _CHY)), b.cmp_lt(k, K))
            col = b.mul(j, ci(_VEC))
            dy_lanes.append((b.add(b.mul(k, HoWo), col), col, ok, i, d))
    x_lanes = []
    for i in range(IX):
        for d, ln in enumerate(dma_lanes):
            slot = b.add(b.mul(b.add(b.mul(wave, ci(IX)), ci(i)), ci(_WAVE)), ln)
            row = b.div(slot, ci(_CHX))
            j = b.xor(b.mod(slot, ci(_CHX)), swz_x(row))
            c = b.add(c_blk0, row)
            ok = b.land(b.cmp_lt(slot, ci(BC * _CHX)), b.cmp_lt(c, C))
            col = b.sub(b.mul(j, ci(_VEC)), ci(_VEC))
            x_lanes.append((b.add(b.mul(c, HW), col), col, ok, i, d))

    def seg_lane_offsets(n0: Value, q0: Value):
        dy = []
        for off, col, ok, i, d in dy_lanes:
            wo = b.add(q0, col)
            dy.append(
                (
                    b.add(b.add(b.mul(n0, b.mul(K, HoWo)), q0), off),
                    b.land(ok, b.cmp_lt(wo, Wo)),
                    i,
                    d,
                )
            )
        xs = []
        for off, col, ok, i, d in x_lanes:
            wi = b.add(q0, col)
            xs.append(
                (
                    b.add(b.add(b.mul(n0, b.mul(C, HW)), q0), off),
                    b.land(ok, b.land(b.cmp_ge(wi, c0), b.cmp_lt(wi, W))),
                    i,
                    d,
                )
            )
        return dy, xs

    def issue_row(pos: int, t: Value, h0: Value, h_end: Value, lane_offs):
        """DMA row ``t`` (ring position ``pos``) into X slot pos % NB, dY
        slot pos % NBY."""
        xb, yb = pos % NB, pos % NBY
        dy_offs, x_offs = lane_offs
        hi = b.add(h0, b.sub(t, ci(T_PRO)))
        ho = b.add(hi, ci(PAD))
        dy_ok = b.land(b.cmp_ge(ho, c0), b.cmp_lt(ho, Ho))
        x_ok = b.land(
            b.cmp_ge(t, ci(T_PRO)), b.land(b.cmp_ge(hi, c0), b.cmp_lt(hi, h_end))
        )
        dy_row = b.mul(ho, Wo)
        x_row = b.mul(hi, W)

        def _dma(rsrc, addr, n_i, off, row, lane_ok, row_ok, i, d):
            ok = b.land(lane_ok, row_ok)
            e2 = b.mul(b.add(off, row), c2)
            if dma_bytes[d] is not None:
                e2 = b.add(e2, dma_bytes[d])
            voff = b.select(ok, e2, oob)
            slot = b.mul(b.add(b.mul(wave, ci(n_i)), ci(i)), ci(_WAVE * 16))
            if d:
                slot = b.add(slot, ci(d * _WAVE * 4))
            lds = b.smem_ptr_add(addr, b.zext(slot, I64))
            b.async_buffer_load_lds(rsrc, lds, voff, c0, DMA_DW)

        for off, ok, i, d in dy_offs:
            _dma(dy_rsrc, dy_addr[yb], IK, off, dy_row, ok, dy_ok, i, d)
        for off, ok, i, d in x_offs:
            _dma(x_rsrc, x_addr[xb], IX, off, x_row, ok, x_ok, i, d)

    # ---- fragment read indices (elements into a buffer) ----------------------
    lane_lo = b.mod(lane, ci(_ATOM))
    lane_hi = b.div(lane, ci(_ATOM))
    k_wave0 = b.mul(wave_k_id, ci(WK16 * _ATOM))
    c_wave0 = b.mul(wave_c_id, ci(WC16 * _ATOM))
    # [ks][mi] / [ks][ni]: reduction step ks reads columns 32*ks + 8*lane_hi.
    dy_idx = []
    for ks in range(KS):
        row_i = []
        for mi in range(WK16):
            row = b.add(b.add(k_wave0, ci(mi * _ATOM)), lane_lo)
            phys = b.xor(b.add(lane_hi, ci(4 * ks)), swz_y(row))
            row_i.append(b.mul(b.add(b.mul(row, ci(_CHY)), phys), ci(_VEC)))
        dy_idx.append(row_i)
    x_idx = []
    for ks in range(KS):
        row_i = []
        for ni in range(WC16):
            row = b.add(b.add(c_wave0, ci(ni * _ATOM)), lane_lo)
            sw = swz_x(row)
            base = b.mul(row, ci(_CHX))
            j0 = b.add(lane_hi, ci(4 * ks))

            def at(j: Value, e: int, base=base, sw=sw) -> Value:
                return b.add(b.mul(b.add(base, b.xor(j, sw)), ci(_VEC)), ci(e))

            row_i.append(
                (
                    at(b.add(j0, c1), 0),  # centre chunk
                    at(j0, _VEC - 2),  # last dword of the chunk before
                    at(b.add(j0, c2), 0),  # first dword of the chunk after
                )
            )
        x_idx.append(row_i)
    sel = ci(_SEL_SHIFT16)
    v4i = VectorType(I32, 4)
    v1i = VectorType(I32, 1)
    vio = VectorType(io, _VEC)

    def read_dy(buf: int):
        """dY fragments of one row: [ks * WK16 + mi]."""
        return [
            b.smem_load_vN(dy_bufs[buf], c0, dy_idx[ks][mi], dtype=io, n=_VEC)
            for ks in range(KS)
            for mi in range(WK16)
        ]

    def read_x(buf: int, ks: int):
        """Per tap column s and c atom: the B fragment shifted by s - 1."""
        out = [[None] * WC16 for _ in range(KW)]
        for ni in range(WC16):
            ic, ip, inx = x_idx[ks][ni]
            cen = b.smem_load_vN(x_bufs[buf], c0, ic, dtype=io, n=_VEC)
            prv = b.smem_load_vN(x_bufs[buf], c0, ip, dtype=io, n=2)
            nxt = b.smem_load_vN(x_bufs[buf], c0, inx, dtype=io, n=2)
            dw = b.vec_bitcast(cen, v4i)
            d = [b.vec_extract(b.vec_bitcast(prv, v1i), 0)]
            d += [b.vec_extract(dw, i) for i in range(4)]
            d += [b.vec_extract(b.vec_bitcast(nxt, v1i), 0)]
            # e[i] = columns 2i - 1, 2i of the centre chunk (i = 0..4).
            e = [b.perm_b32(d[i + 1], d[i], sel) for i in range(5)]
            out[0][ni] = mfma.operand(b.vec_bitcast(b.vec_pack(e[0:4], I32), vio))
            out[1][ni] = mfma.operand(cen)
            out[2][ni] = mfma.operand(b.vec_bitcast(b.vec_pack(e[1:5], I32), vio))
        return out

    # 16x16x32, or (gfx942) two 16x16x16 over the fragment halves.
    mfma = K32Mfma(b, arch, p.dtype)
    zero_acc = b.zero_vec_f32(4)
    zero_frag = b.zero_vec(io, _VEC)
    n_acc = KH * KW * WK16 * WC16

    def acc_index(r, s, mi, ni):
        return ((r * KW + s) * WK16 + mi) * WC16 + ni

    def wait_rows(lead: bool):
        if PONG:
            if lead:
                b.s_waitcnt(lgkmcnt=0)
            else:
                b.s_waitcnt(vmcnt=VMCNT)
        elif lead:
            b.s_waitcnt(vmcnt=VMCNT, lgkmcnt=0)
        else:
            b.s_waitcnt(lgkmcnt=0)

    def mid_barrier():
        wait_rows(False)
        b.s_barrier_bare()
        b.sched_barrier(0)

    def step(pos: int, t: Value, ring, accs, compute: bool, issue):
        """Row ``t`` at ring position ``pos`` (static: t mod the unroll)."""
        buf = pos % NB
        wait_rows(True)
        b.s_barrier_bare()
        if not PONG:
            issue(pos + D, b.add(t, ci(D)))
        if not LR:
            ring = ring[1:] + [read_dy(buf)]
        xf = read_x(buf, 0) if compute else None
        if PONG:
            b.sched_barrier(0)
            issue(pos + D, b.add(t, ci(D)))
        if not compute:
            if PONG:
                mid_barrier()
            return ring, accs
        if PONG:
            mid_barrier()
            b.s_setprio(1)
        accs = list(accs)
        for ks in range(KS):
            if ks:
                xf = read_x(buf, ks)
            for r in range(KH):
                if LR:
                    # dY row t - r is still in its slot (NBY = NB + KH - 1).
                    yb = (pos - r) % NBY
                    dyf = [
                        b.smem_load_vN(
                            dy_bufs[yb], c0, dy_idx[ks][mi], dtype=io, n=_VEC
                        )
                        for mi in range(WK16)
                    ]
                else:
                    dyf = ring[KH - 1 - r][ks * WK16 : (ks + 1) * WK16]
                dyf = [mfma.operand(v) for v in dyf]
                for s in range(KW):
                    for mi in range(WK16):
                        for ni in range(WC16):
                            i = acc_index(r, s, mi, ni)
                            accs[i] = mfma(dyf[mi], xf[s][ni], accs[i])
        if PONG:
            b.sched_barrier(0)
            b.s_setprio(0)
        else:
            b.sched_barrier(0)
        return ring, accs

    pp_grp = b.div(wave, ci(NW // 2)) if PONG else None

    def segment(accs, n0, q, h0, h_end):
        lane_offs = seg_lane_offsets(n0, b.mul(q, ci(STRIP)))

        def issue(buf, t):
            issue_row(buf, t, h0, h_end, lane_offs)

        for t in range(D):
            issue(t, ci(t))
        if PONG:
            b.s_waitcnt(vmcnt=VMCNT)
            with b.scf_if(b.cmp_eq(pp_grp, c1)):
                b.s_barrier_bare()
        ring = [[zero_frag] * (KS * WK16) for _ in range(KH)]
        for t in range(T_PRO):
            ring, accs = step(t, ci(t), ring, accs, False, issue)
        iters = [(f"a{i}", v) for i, v in enumerate(accs)]
        RW = 0 if LR else KS * WK16  # register ring width (loop carried)
        iters += [(f"r{j}c{mi}", ring[j][mi]) for j in range(1, KH) for mi in range(RW)]
        row_loop = b.scf_for_iter(
            c0, n_rb, c1, iters, iv_name="rb", elide_trailing_barrier=False
        )
        with row_loop as (rb, rc):
            accs_i = list(rc[:n_acc])
            ring_i = [[zero_frag] * RW] + [
                list(rc[n_acc + (j - 1) * RW : n_acc + j * RW]) for j in range(1, KH)
            ]
            t_base = b.add(b.mul(rb, ci(U)), ci(T_PRO))
            for u in range(U):
                ring_i, accs_i = step(
                    T_PRO + u, b.add(t_base, ci(u)), ring_i, accs_i, True, issue
                )
            b.scf_yield(*accs_i, *[v for j in range(1, KH) for v in ring_i[j]])
        accs_out = list(row_loop.results[:n_acc])
        b.s_waitcnt(vmcnt=0, lgkmcnt=0)
        b.s_barrier_bare()
        if PONG:
            with b.scf_if(b.cmp_eq(pp_grp, c0)):
                b.s_barrier_bare()
        return accs_out

    def seg_origin(seg):
        q = b.mod(seg, NWT)
        rest = b.div(seg, NWT)
        hb = b.mod(rest, n_hb)
        n0 = b.div(rest, n_hb)
        h0 = b.mul(hb, rps)
        h_end = b.smin(b.add(h0, rps), H)
        return n0, q, h0, h_end

    zero_accs = [(f"acc{i}", zero_acc) for i in range(n_acc)]
    seg_loop = b.scf_for_iter(
        z, total_segs, split, zero_accs, iv_name="seg", elide_trailing_barrier=False
    )
    with seg_loop as (seg, carried):
        accs_out = segment(list(carried), *seg_origin(seg))
        b.scf_yield(*accs_out)
    accs = list(seg_loop.results)

    # ---- epilogue: packed 16-bit atomics into KCYX dW -------------------------
    # Lane: k = lane_hi*4 + slot (+ atoms), c = lane % 16 (+ atoms); the run of
    # nine taps starts at (k*C + c)*9, whose parity is c's (C even): even c
    # adds pairs (0,1)..(6,7),(8,-), odd c (-,0),(1,2)..(7,8). Two-stage: one
    # f32 atomic per tap into the fp32 workspace, so none of the pairing (nor
    # the 16-bit values) is built.
    T = KH * KW
    zero16 = None if TS else b.vec_extract(b.zero_vec(io, 2), 0)

    def _trunc(v: Value) -> Value:
        return b.trunc_f32_to_bf16(v) if p.dtype == "bf16" else b.trunc_f32_to_f16(v)

    def _atomic(idx: Value, pk: Value) -> None:
        if p.dtype == "bf16":
            b.global_atomic_add_pk_bf16(dW, idx, pk)
        else:
            b.global_atomic_add_pk_f16(dW, idx, pk)

    with b.scf_if(b.cmp_lt(z, total_segs)):
        for ni in range(WC16):
            c = b.add(b.add(c_blk0, c_wave0), b.add(ci(ni * _ATOM), lane_lo))
            odd = None if TS else b.cmp_ne(b.land(c, c1), c0)
            c_ok = b.cmp_lt(c, C)
            for mi in range(WK16):
                for slot in range(4):
                    k = b.add(
                        b.add(k_blk0, k_wave0),
                        b.add(ci(mi * _ATOM + slot), b.mul(lane_hi, ci(4))),
                    )
                    flat0 = b.mul(b.add(b.mul(k, C), c), ci(T))
                    vals = [
                        _trunc(
                            b.vec_extract(
                                accs[acc_index(t // KW, t % KW, mi, ni)], slot
                            )
                        )
                        for t in range(0 if TS else T)
                    ]

                    def _v(t: int) -> Value:
                        return vals[t] if 0 <= t < T else zero16

                    with b.scf_if(b.land(c_ok, b.cmp_lt(k, K))):
                        if TS:
                            # One f32 atomic per tap (no pairing).
                            for t in range(T):
                                b.global_atomic_add(
                                    dW,
                                    b.add(flat0, ci(t)) if t else flat0,
                                    b.vec_extract(
                                        accs[acc_index(t // KW, t % KW, mi, ni)], slot
                                    ),
                                )
                            continue
                        for qd in range(5):
                            s_even, s_odd = 2 * qd, 2 * qd - 1
                            lo = b.select(odd, _v(s_odd), _v(s_even))
                            hi = b.select(odd, _v(s_odd + 1), _v(s_even + 1))
                            idx = b.add(flat0, b.select(odd, ci(s_odd), ci(s_even)))
                            _atomic(idx, b.vec_pack([lo, hi], io))
    return b.kernel


__all__ = [
    "PP_IGNORED_KNOBS",
    "PP_MAX_DEPTH",
    "build_direct_conv_nchw_wgrad_pp",
    "pp_lds_bytes",
    "pp_n_tiles_hw",
    "pp_unroll",
    "pp_validate",
]
