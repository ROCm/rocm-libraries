# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Native-NCHW fused Winograd F(2x2, 3x3) forward (gfx950, fp16).

A default-off family (variant ``direct_nchw_wino23``): 3x3, stride 1,
dilation 1, ``groups == 1`` (``grp`` cells: any groups, C / groups % 8 == 0),
padding 0 or 1 per axis, ``C % 8 == 0``, X NCHW
in, Y NKHW out, no transposes. Two launches per call:

* **filter transform** (``direct_nchw_wino23_filter``, shape independent):
  ``U = G g G^T`` per (k, c) in fp32, stored fp16 in the MFMA A-operand
  layout of the 16x16x32 atom: ``U[kb][cb][xi][lane][8]`` (``kb`` = 16-row
  block of K, ``cb`` = 32-channel chunk, ``xi`` = one of the 16 transform
  points, ``lane`` = ``k % 16 + 16 * ((c % 32) // 8)``, last axis ``c % 8``),
  K padded to 16 and C to 32 with zeros. Each fragment is 1 KiB contiguous.
* **main kernel**: one wave owns 16 output tiles of 2x2 (lane ``l % 16`` =
  tile, flattened over (n, tile row, tile column)) and ``16 * nb`` output
  channels. Per 32-channel chunk each lane reads its 4x4 input patch for 8
  channels straight from NCHW (one 8-byte row load per (row, channel); the
  window starts at column ``2 * tx - PAD_W``, any 2-byte alignment),
  regroups channel pairs with ``v_perm_b32`` (whose zero selector also masks
  the padding / out-of-row columns), and runs the input transform
  ``B^T d B`` on packed f16. The 16 transform points are 16 B operands
  (``k`` = channel); per 16-channel block of K the 16 MFMAs (A = U fragment)
  give the transformed products, folded straight into the 2x2 outputs
  (``A^T M A``, fp32) so only 16 accumulators per K block stay live. The
  epilogue stores the 2x2 outputs per (k, tile) with 2-byte masked stores.

Numerics: inputs and the transformed filter in fp16, products and sums in
fp32 (MFMA), output fold in fp32.

Buffer-edge reads: the row load of a window that starts one column before the
buffer (the first image's first channel, top-left tile, pad 1) is issued at
the buffer start and shifted; the one whose second dword would cross the
buffer end (the last row of the last channel when the window's third column
is the buffer's last element) takes that column with a 2-byte load.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from rocke.core.ir import F16, F32, I32, IRBuilder, KernelDef, Value, VectorType
from rocke.helpers.spec import ceil_div

from kernels.common.conv_direct_grouped import DirectConvProblem, emit_direct_params

_OOB = 0x7F000000
_SEL_EVEN = 0x05040100  # lo half of src1 (bytes 0, 1), lo half of src0 (4, 5)
_SEL_ODD = 0x07060302  # hi halves
_SEL_ZERO = 0x0C0C0C0C  # v_perm_b32 selector 12 = constant 0x00
_XI = 16  # F(2,3): 4x4 transform points


def wino23_ws_bytes(C: int, K: int) -> int:
    """Bytes of the transformed filter workspace for ``C`` x ``K``."""
    return ceil_div(K, 16) * 16 * ceil_div(C, 32) * 32 * _XI * 2


@dataclass(frozen=True)
class NchwWino23FilterSpec:
    """The shape-independent filter transform (one binary per dtype and
    ``flip``). ``flip``: the stride-1 dgrad as the forward of dY, i.e. the
    filter rotated by 180 degrees with its K and C axes swapped, read straight
    from the dgrad's own ``W[K][C][3][3]`` (the kernel's C = that K)."""

    dtype: str = "fp16"
    wino: int = 23
    flip: bool = False
    name: str = "rocke_nchw_wino23_filter"
    threads: int = 256

    def validate(self) -> None:
        if self.dtype != "fp16":
            raise ValueError("wino23 filter transform: fp16 only")
        if self.wino != 23:
            raise ValueError("wino23 filter transform: F(2,3) only")

    def kernel_name(self) -> str:
        return f"{self.name}_{self.dtype}" + ("_flip" if self.flip else "")

    def grid(self, problem) -> tuple:
        n = ceil_div(problem.total_k, 16) * 16 * ceil_div(problem.total_c, 32) * 32
        return (ceil_div(n, self.threads), 1, 1)


@dataclass(frozen=True)
class NchwWino23Spec:
    """One fused F(2,3) NCHW forward configuration."""

    problem: DirectConvProblem
    name: str = "rocke_nchw_wino23"
    nb: int = 2  # 16-channel K blocks per wave
    waves: int = 4  # waves per workgroup (16 tiles each)
    wave_size: int = 64
    waves_per_eu: int = 0
    lds_u: bool = True  # stage each chunk's U fragments in LDS (shared by the waves)
    st32: bool = True  # 2-column dword output stores
    # > 0: persistent workgroups holding up to `resident` 32-channel chunks of
    # their K tile's U in LDS (C <= 32 * resident), `occ` workgroups per CU.
    resident: int = 0
    occ: int = 1
    # ft: the filter transform in the kernel (B = the raw W, no workspace, no
    # pre-kernel); flip: B is the stride-1 dgrad's W (rotated, K/C swapped).
    ft: bool = False
    flip: bool = False
    # rowwise: transform / MFMA / fold one transform row at a time (fewer live
    # registers; pairs with waves_per_eu = 4).
    rowwise: bool = False
    # pf (resident only): prefetch the next (tile block, chunk) step's inputs
    pf: bool = False
    # blk (resident only): 1-D grid, XCD-grouped logical ids, contiguous tile
    # ranges per workgroup
    blk: bool = False
    # grp: grouped convolution (runtime groups; per group C / groups input and
    # K / groups output channels; the grid's y axis is (group, K tile); ft only)
    grp: bool = False
    # tw2: two horizontally adjacent tiles per lane; their 4x6 window is read
    # with one dword-aligned 16-byte load per (row, channel) and realigned
    # with v_alignbyte (the per-lane unaligned 8-byte loads bound the
    # address path on the large rows)
    tw2: bool = False
    # xcd (non-resident): the workgroups of one XCD (linear id % 8) take one
    # contiguous range of (tile block, K tile) ids, so vertically adjacent
    # tile blocks (their windows share two input rows) meet in one L2
    xcd: bool = False
    num_cus: int = 256

    # Run-side contract (as the other native-NCHW forward specs).
    split_c: int = 1
    weight_c_align: int = 1
    weight_layout: str = "kcyx"

    @property
    def threads_per_block(self) -> int:
        return self.waves * self.wave_size

    @property
    def workspace_bytes(self) -> int:
        if self.ft:
            return 0
        p = self.problem
        return wino23_ws_bytes(p.total_c, p.total_k)

    def n_tiles(self) -> int:
        p = self.problem
        if self.tw2:  # lane units of two tiles
            return p.N * ceil_div(p.Ho, 2) * ceil_div(ceil_div(p.Wo, 2), 2)
        return p.N * ceil_div(p.Ho, 2) * ceil_div(p.Wo, 2)

    def grid(self) -> tuple:
        p = self.problem
        n_kt = ceil_div(p.total_k, 16 * self.nb)
        if self.grp:
            n_kt = p.groups * ceil_div(p.kpg, 16 * self.nb)
        n_tb = ceil_div(self.n_tiles(), 16 * self.waves)
        if self.resident and self.blk:
            return (self.num_cus * self.occ, 1, 1)
        if self.resident:
            gp = max(self.num_cus * self.occ // n_kt, 1)
            return (min(gp, n_tb), n_kt, 1)
        return (n_tb, n_kt, 1)

    def kernel_name(self) -> str:
        p = self.problem
        wpe = f"_wpe{self.waves_per_eu}" if self.waves_per_eu else ""
        fl = ("_lu" if self.lds_u else "") + ("_s32" if self.st32 else "")
        if self.resident:
            fl += f"_r{self.resident}o{self.occ}"
        if self.ft:
            fl += "_ftf" if self.flip else "_ft"
        if self.rowwise:
            fl += "_rw"
        if self.pf:
            fl += "_pf"
        if self.blk:
            fl += "_blk"
        if self.grp:
            fl += "_g"
        if self.tw2:
            fl += "_tw2"
        if self.xcd:
            fl += "_xcd"
        return f"{self.name}_{p.dtype}_p{p.PAD}x{p.PAD_W}_nb{self.nb}_w{self.waves}{wpe}{fl}"

    def validate(self) -> None:
        p = self.problem
        if p.dtype != "fp16":
            raise ValueError("wino23: fp16 only")
        if (p.KH, p.KW, p.stride, p.dil_h, p.dil_w) != (3, 3, 1, 1, 1):
            raise ValueError("wino23: 3x3 stride 1 undilated only")
        if p.groups != 1 and not self.grp:
            raise ValueError("wino23: groups == 1 only (grp serves groups)")
        if self.grp and (not self.ft or self.blk or self.pf):
            raise ValueError("wino23: grp needs ft (no blk / pf)")
        if self.xcd and (self.resident or self.grp):
            raise ValueError("wino23: xcd is for non-resident, ungrouped cells")
        if self.tw2 and (self.grp or self.pf or self.blk):
            raise ValueError("wino23: tw2 has no grp / pf / blk form")
        if self.grp and p.cpg % 8:
            raise ValueError("wino23: grp needs C / groups % 8 == 0")
        if p.PAD not in (0, 1, 2) or p.PAD_W not in (0, 1, 2):
            raise ValueError("wino23: padding 0, 1 or 2 per axis")
        if p.total_c % 8:
            raise ValueError("wino23: C % 8 == 0")
        if self.nb not in (1, 2, 3, 4, 6, 8):
            raise ValueError("wino23: nb in 1, 2, 3, 4, 6, 8")
        if self.waves not in (1, 2, 4, 8, 12, 16):
            raise ValueError("wino23: waves in 1, 2, 4, 8, 12, 16")
        if not self.ft and (self.nb * _XI * 64) % (self.waves * 64):
            raise ValueError("wino23: U staging needs whole units per thread")
        if self.wave_size != 64:
            raise ValueError("wino23: wave64")
        if self.ft and not (self.lds_u or self.resident):
            raise ValueError("wino23: ft stages U in LDS (lds_u or resident)")
        if self.blk and (not self.resident or self.pf or (self.num_cus * self.occ) % 8):
            raise ValueError("wino23: blk needs resident (no pf), workgroups % 8 == 0")
        if self.pf and not self.resident:
            raise ValueError("wino23: pf needs resident")
        if self.resident:
            if (p.cpg if self.grp else p.total_c) > 32 * self.resident:
                raise ValueError("wino23: C exceeds the resident chunks")
            if self.resident * self.nb * _XI * 1024 > 160 * 1024:
                raise ValueError("wino23: resident U exceeds LDS")
        if p.Ho < 1 or p.Wo < 1:
            raise ValueError("wino23: empty output")
        x_bytes = p.N * p.total_c * p.H * p.W * 2
        y_bytes = p.N * p.total_k * p.Ho * p.Wo * 2
        if max(x_bytes, y_bytes) >= 0x7F000000:
            raise ValueError("wino23: tensors must fit the 32-bit buffer offsets")


def is_valid_nchw_wino23_spec(spec, arch: str = "gfx950"):
    if arch != "gfx950":
        return False, "wino23: gfx950 only"
    try:
        spec.validate()
    except ValueError as e:
        return False, str(e)
    return True, "ok"


# Searched cells: (nb, waves, waves_per_eu, lds_u, st32, resident, occ, rowwise, pf).
_AOT_CELLS = (
    (2, 4, 0, True, True, 0, 1, False, False),
    (2, 4, 0, True, True, 0, 1, True, False),
    (2, 8, 0, True, True, 3, 1, False, False),
    (2, 8, 0, True, True, 3, 1, True, False),
    (2, 8, 0, True, True, 4, 1, False, False),
    (2, 12, 3, True, True, 4, 1, True, False),
    (1, 8, 0, True, True, 8, 1, False, False),
)
# Pre-kernel filter transform cells (big C: the per-chunk in-kernel transform
# would be redone by every workgroup): (nb, waves, rowwise).
_AOT_CELLS_PRE = ((2, 4, False), (3, 4, False))


# Grouped cells (grp, ft, padding 1 forward + its dgrad view): K / groups <=
# 16 * nb in one K tile per group: (nb, waves, resident, rowwise).
_AOT_CELLS_GRP = ((4, 8, 2, False),)

# tw2 cells (two tiles per lane, aligned 16-byte window loads), every padding:
# (nb, waves, resident, ft, rowwise).
_AOT_CELLS_TW2 = ((2, 4, 0, False, False),)

# xcd cells (XCD-contiguous workgroup ids), forward only:
# (nb, waves, ft, rowwise, tw2, paddings).
_AOT_CELLS_XCD = (
    (2, 4, False, False, False, (0,)),
    (3, 4, False, False, False, (1,)),
)


_BLK = False  # blocked-walk form of the resident cells (no gain measured; off)


def nchw_wino23_knobs(pad: int):
    """Knob dicts of the AOT cells for a padding-``pad`` caps row: the
    forward (pad 0 / 1) and the stride-1 dgrad through it (``flip``; the
    dgrad's pad 1 / 0 is the forward's pad 1 / 2)."""
    for nb, w, wpe, lu, s32, res, occ, rw, pf in _AOT_CELLS:
        k = dict(nb=nb, waves=w, waves_per_eu=wpe, lds_u=lu, st32=s32, ft=True)
        if res:
            k.update(resident=res, occ=occ)
        if rw:
            k.update(rowwise=True)
        if pf:
            k.update(pf=True)
        forms = [k, dict(k, blk=True)] if (res and _BLK) else [k]
        for kf in forms:
            if pad in (0, 1):
                yield kf
            if pad in (1, 2):
                yield dict(kf, flip=True)
    for nb, w, rw in _AOT_CELLS_PRE:
        k = dict(nb=nb, waves=w, waves_per_eu=0, lds_u=True, st32=True)
        if rw:
            k.update(rowwise=True)
        if pad in (0, 1):
            yield k
        if pad in (1, 2):
            yield dict(k, flip=True)
    for nb, w, res, ft, rw in _AOT_CELLS_TW2:
        k = dict(nb=nb, waves=w, waves_per_eu=0, lds_u=True, st32=True)
        if ft:
            k.update(ft=True)
        if res:
            k.update(resident=res, occ=1)
        if rw:
            k.update(rowwise=True)
        k.update(tw2=True)
        if pad in (0, 1):
            yield k
        if pad in (1, 2):
            yield dict(k, flip=True)
    for nb, w, ft, rw, t2, pads in _AOT_CELLS_XCD:
        k = dict(nb=nb, waves=w, waves_per_eu=0, lds_u=True, st32=True)
        if ft:
            k.update(ft=True)
        if rw:
            k.update(rowwise=True)
        if t2:
            k.update(tw2=True)
        k.update(xcd=True)
        if pad in pads:
            yield k
    if pad == 1:
        for nb, w, res, rw in _AOT_CELLS_GRP:
            k = dict(nb=nb, waves=w, waves_per_eu=0, lds_u=True, st32=True, ft=True)
            if res:
                k.update(resident=res, occ=1)
            if rw:
                k.update(rowwise=True)
            k.update(grp=True)
            yield k
            yield dict(k, flip=True)


# --------------------------------------------------------------------------
# filter transform
# --------------------------------------------------------------------------


def build_nchw_wino23_filter(
    spec: NchwWino23FilterSpec, arch: str = "gfx950"
) -> KernelDef:
    """``U = G g G^T`` into the A-fragment layout (see the module doc).

    One thread per (k, c) of the zero-padded ``Kp x Cp`` (c fastest): 9
    2-byte loads, the transform in fp32, 16 2-byte stores. The ABI is the
    direct forward one: ``A`` = W, ``D`` = workspace, ``p_total_c`` /
    ``p_total_k`` the kernel's C / K.
    """
    spec.validate()
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    params = emit_direct_params(b, io_type=F16)
    C, K = params["p_total_c"], params["p_total_k"]
    c0 = b.const_i32(0)
    oob = b.const_i32(_OOB)
    w_rsrc = b.buffer_rsrc(params["A"], params["A_bytes"])
    u_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])
    n_cb = b.div(b.add(C, b.const_i32(31)), b.const_i32(32))
    cp = b.mul(n_cb, b.const_i32(32))
    gid = b.add(b.mul(b.block_id_x(), b.const_i32(spec.threads)), b.thread_id_x())
    k = b.div(gid, cp)
    c = b.mod(gid, cp)
    kp = b.mul(b.div(b.add(K, b.const_i32(15)), b.const_i32(16)), b.const_i32(16))
    in_ws = b.cmp_lt(k, kp)
    ok = b.land(b.cmp_lt(k, K), b.cmp_lt(c, C))
    if spec.flip:
        # dgrad W[K0 = C][C0 = K][3][3]: element (c, k, 2 - r, 2 - s)
        base = b.mul(b.add(b.mul(c, K), k), b.const_i32(9))
    else:
        base = b.mul(b.add(b.mul(k, C), c), b.const_i32(9))
    g = []
    for t in range(9):
        tap = 8 - t if spec.flip else t
        off = b.select(ok, b.mul(b.add(base, b.const_i32(tap)), b.const_i32(2)), oob)
        g.append(b.cast_to_f32(b.buffer_load_f16(w_rsrc, off, c0)))
    half = b.const_f32(0.5)
    rows = []  # (G g) columns: rows[s] = 4 values
    for s_ in range(3):
        g0, g1, g2 = g[s_], g[3 + s_], g[6 + s_]
        t_ = b.fmul(b.fadd(g0, g2), half)
        h = b.fmul(g1, half)
        rows.append((g0, b.fadd(t_, h), b.fsub(t_, h), g2))
    U = []
    for i in range(4):
        a0, a1, a2 = rows[0][i], rows[1][i], rows[2][i]
        t_ = b.fmul(b.fadd(a0, a2), half)
        h = b.fmul(a1, half)
        U += [a0, b.fadd(t_, h), b.fsub(t_, h), a2]
    kb = b.div(k, b.const_i32(16))
    cb = b.div(c, b.const_i32(32))
    cr = b.mod(c, b.const_i32(32))
    lane = b.add(
        b.mod(k, b.const_i32(16)), b.mul(b.div(cr, b.const_i32(8)), b.const_i32(16))
    )
    e = b.mod(cr, b.const_i32(8))
    frag0 = b.mul(b.add(b.mul(kb, n_cb), cb), b.const_i32(_XI))
    for xi in range(_XI):
        el = b.add(
            b.mul(
                b.add(b.mul(b.add(frag0, b.const_i32(xi)), b.const_i32(64)), lane),
                b.const_i32(8),
            ),
            e,
        )
        b.buffer_store_f16(
            u_rsrc,
            b.select(in_ws, b.mul(el, b.const_i32(2)), oob),
            c0,
            b.trunc_f32_to_f16(U[xi]),
        )
    return b.kernel


# --------------------------------------------------------------------------
# main kernel
# --------------------------------------------------------------------------


def _h2(b: IRBuilder, x: Value) -> Value:
    """i32 -> <2 x f16>."""
    return b.vec_bitcast(b.vec_pack([x], I32), VectorType(F16, 2))


def build_nchw_wino23(spec: NchwWino23Spec, arch: str = "gfx950") -> KernelDef:
    spec.validate()
    p = spec.problem
    PH, PW = p.PAD, p.PAD_W
    NB, WAVES = spec.nb, spec.waves
    THREADS = spec.threads_per_block
    RES = (
        spec.resident
    )  # > 0: every chunk's U of the K tile resident in LDS, persistent tile loop

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = THREADS
    if spec.waves_per_eu:
        b.kernel.attrs["waves_per_eu"] = (spec.waves_per_eu, 8)
    params = emit_direct_params(b, io_type=F16)
    N, H, W = params["p_N"], params["p_Hi"], params["p_Wi"]
    Ho, Wo = params["p_Ho"], params["p_Wo"]
    C, K = params["p_total_c"], params["p_total_k"]
    GRP = spec.grp
    Ca, Ka = C, K  # whole-tensor channel counts (X / Y planes)
    if GRP:
        # C, K below are per group; Ca / Ka address the tensors
        G_ = params["p_groups"]
        C, K = b.div(Ca, G_), b.div(Ka, G_)
    c0, c1, c2 = b.const_i32(0), b.const_i32(1), b.const_i32(2)
    oob = b.const_i32(_OOB)
    x_bytes = params["A_bytes"]
    x_rsrc = b.buffer_rsrc(params["A"], x_bytes)
    TW2 = spec.tw2
    if TW2:
        # whole dwords: the aligned dword holding the last element ends 2 bytes
        # past an X of 2 mod 4 bytes (same 4-byte word, so the same page); that
        # half is a column past the row end, masked by the selectors
        x_rsrc4 = b.buffer_rsrc(
            params["A"],
            b.mul(
                b.div(b.add(x_bytes, b.const_i32(3)), b.const_i32(4)), b.const_i32(4)
            ),
        )
    u_rsrc = b.buffer_rsrc(params["B"], params["B_bytes"])
    y_rsrc = b.buffer_rsrc(params["D"], params["D_bytes"])

    tid = b.thread_id_x()
    lane = b.mod(tid, b.const_i32(64))
    wave = b.div(tid, b.const_i32(64))
    lane_lo = b.mod(lane, b.const_i32(16))
    lane_hi = b.div(lane, b.const_i32(16))

    TW = b.div(b.add(Wo, c1), c2)
    TH = b.div(b.add(Ho, c1), c2)
    tpi = b.mul(TH, TW)
    n_tiles = b.mul(N, tpi)
    HW = b.mul(H, W)
    HoWo = b.mul(Ho, Wo)
    c_lane = b.mul(lane_hi, b.const_i32(8))
    x_end2 = b.sub(x_bytes, b.const_i32(6))  # offset whose 2nd dword straddles the end

    n_cb = b.div(b.add(C, b.const_i32(31)), b.const_i32(32))
    n_kt = b.div(b.add(K, b.const_i32(16 * NB - 1)), b.const_i32(16 * NB))
    if RES:
        # persistent: GP workgroups per K tile, K tile = block_id_y
        GP = b.smax(
            b.div(
                b.const_i32(spec.num_cus * spec.occ), b.mul(n_kt, G_) if GRP else n_kt
            ),
            c1,
        )
    if spec.blk:
        # 1-D persistent grid; workgroups on one XCD (block id % 8) take
        # consecutive logical ids, every K tile of a tile range on one XCD.
        G = spec.num_cus * spec.occ
        f = b.block_id_x()
        lg = b.add(
            b.mul(b.mod(f, b.const_i32(8)), b.const_i32(G // 8)),
            b.div(f, b.const_i32(8)),
        )
        kt = b.mod(lg, n_kt)
        lid = b.div(lg, n_kt)
        n_lid = b.div(b.const_i32(G), n_kt)
        kb0 = b.mul(kt, b.const_i32(NB))
    elif spec.xcd:
        # remap the linear workgroup id: XCD x (= id % 8) gets ids
        # [x * per, (x + 1) * per) in (tile block, K tile) order; the tail
        # beyond 8 * per keeps its id
        nt_ = b.mul(N, b.mul(TH, b.div(b.add(TW, c1), c2) if TW2 else TW))
        gx = b.div(b.add(nt_, b.const_i32(16 * WAVES - 1)), b.const_i32(16 * WAVES))
        L = b.add(b.block_id_x(), b.mul(b.block_id_y(), gx))
        per = b.div(b.mul(gx, n_kt), b.const_i32(8))
        L2 = b.add(b.mul(b.mod(L, b.const_i32(8)), per), b.div(L, b.const_i32(8)))
        L = b.select(b.cmp_lt(L, b.mul(per, b.const_i32(8))), L2, L)
        xcd_bx = b.mod(L, gx)
        kb0 = b.mul(b.div(L, gx), b.const_i32(NB))
    elif GRP:
        g_id = b.div(b.block_id_y(), n_kt)
        kb0 = b.mul(b.mod(b.block_id_y(), n_kt), b.const_i32(NB))
        gc0 = b.mul(g_id, C)  # the group's first input channel
        gk0 = b.mul(g_id, K)  # and output channel
    else:
        kb0 = b.mul(b.block_id_y(), b.const_i32(NB))
    u_lane = b.mul(lane, b.const_i32(16))
    frag_bytes = 64 * 16
    kb_stride = b.mul(n_cb, b.const_i32(_XI * frag_bytes))

    def tile_setup_tw2(tb: Value):
        """Lane unit = tiles (ty, 2u) and (ty, 2u + 1): 4x6 input window."""
        TWu = b.div(b.add(TW, c1), c2)
        upi = b.mul(TH, TWu)
        n_units = b.mul(N, upi)
        t = b.add(
            b.mul(tb, b.const_i32(16 * WAVES)),
            b.add(b.mul(wave, b.const_i32(16)), lane_lo),
        )
        t_ok = b.cmp_lt(t, n_units)
        tt = b.smin(t, b.sub(n_units, c1))
        n_img = b.div(tt, upi)
        rem = b.mod(tt, upi)
        ty = b.div(rem, TWu)
        ux = b.mod(rem, TWu)
        tx = b.mul(ux, c2)
        y0 = b.sub(b.mul(ty, c2), b.const_i32(PH))
        x0 = b.sub(b.mul(ux, b.const_i32(4)), b.const_i32(PW))
        e_base = b.add(
            b.mul(b.add(b.mul(n_img, C), c_lane), HW), b.add(b.mul(y0, W), x0)
        )
        T = dict(t_ok=t_ok, n_img=n_img, ty=ty, tx=tx, e_base=e_base)
        for r in range(4):
            y = b.add(y0, b.const_i32(r))
            T[f"row_ok{r}"] = b.land(t_ok, b.land(b.cmp_ge(y, c0), b.cmp_lt(y, H)))
        sel = []
        for j in range(6):
            x = b.add(x0, b.const_i32(j))
            ok = b.land(b.cmp_ge(x, c0), b.cmp_lt(x, W))
            sel.append(
                b.select(
                    ok,
                    b.const_i32(_SEL_ODD if j % 2 else _SEL_EVEN),
                    b.const_i32(_SEL_ZERO),
                )
            )
        TA = dict(T)
        TB = dict(T, tx=b.add(tx, c1), t_ok=b.land(t_ok, b.cmp_lt(b.add(tx, c1), TW)))
        for j in range(4):
            TA[f"sel{j}"] = sel[j]
            TB[f"sel{j}"] = sel[j + 2]
        return T, TA, TB

    def tw2_loads(T, cb: Value):
        """Per (row, channel): one dword-aligned 16-byte load covering the 6
        window columns, realigned to the 3 window dwords (p0, p1, p2)."""
        raw = []
        for r in range(4):
            row = []
            for e in range(8):
                ok, off, _ = _load_off_raw(T, cb, r, e)
                a = b.land(off, b.const_i32(3))
                aoff = b.sub(off, a)
                neg = None
                if PW >= 1 and r <= PH and (PH - r) % 2 == 0 and e == 0:
                    # the window starts before the buffer (aoff = -4)
                    neg = b.cmp_lt(aoff, c0)
                    aoff = b.smax(aoff, c0)
                v = b.buffer_load_vN(x_rsrc4, b.select(ok, aoff, oob), c0, I32, 4)
                row.append((v, a, neg))
            raw.append(row)
        dd = []
        for r in range(4):
            row = []
            for e in range(8):
                v, a, neg = raw[r][e]
                d = [b.vec_extract(v, i) for i in range(4)]
                if neg is not None:
                    d = [b.select(neg, x, y) for x, y in zip([c0] + d[:3], d)]
                row.append(tuple(b.alignbyte(d[j + 1], d[j], a) for j in range(3)))
            dd.append(row)
        return dd

    def tile_setup(tb: Value) -> Dict[str, Value]:
        t = b.add(
            b.mul(tb, b.const_i32(16 * WAVES)),
            b.add(b.mul(wave, b.const_i32(16)), lane_lo),
        )
        t_ok = b.cmp_lt(t, n_tiles)
        tt = b.smin(t, b.sub(n_tiles, c1))
        n_img = b.div(tt, tpi)
        rem = b.mod(tt, tpi)
        ty = b.div(rem, TW)
        tx = b.mod(rem, TW)
        y0 = b.sub(b.mul(ty, c2), b.const_i32(PH))
        x0 = b.sub(b.mul(tx, c2), b.const_i32(PW))
        if GRP:
            ch0 = b.add(b.add(b.mul(n_img, Ca), gc0), c_lane)
        else:
            ch0 = b.add(b.mul(n_img, C), c_lane)
        e_base = b.add(b.mul(ch0, HW), b.add(b.mul(y0, W), x0))
        T = dict(t_ok=t_ok, n_img=n_img, ty=ty, tx=tx, e_base=e_base)
        for r in range(4):
            y = b.add(y0, b.const_i32(r))
            T[f"row_ok{r}"] = b.land(t_ok, b.land(b.cmp_ge(y, c0), b.cmp_lt(y, H)))
        for j in range(4):
            x = b.add(x0, b.const_i32(j))
            ok = b.land(b.cmp_ge(x, c0), b.cmp_lt(x, W))
            T[f"sel{j}"] = b.select(
                ok,
                b.const_i32(_SEL_ODD if j % 2 else _SEL_EVEN),
                b.const_i32(_SEL_ZERO),
            )
        return T

    def _load_off_raw(T, cb: Value, r: int, e: int):
        cbase = b.mul(cb, b.const_i32(32))
        c = b.add(b.add(cbase, c_lane), b.const_i32(e))
        ok = b.land(T[f"row_ok{r}"], b.cmp_lt(c, C))
        el = b.add(
            T["e_base"],
            b.add(b.mul(b.add(cbase, b.const_i32(e)), HW), b.mul(b.const_i32(r), W)),
        )
        return ok, b.mul(el, c2), None

    def _load_off(T, cb: Value, r: int, e: int):
        cbase = b.mul(cb, b.const_i32(32))
        c = b.add(b.add(cbase, c_lane), b.const_i32(e))
        ok = b.land(T[f"row_ok{r}"], b.cmp_lt(c, C))
        el = b.add(
            T["e_base"],
            b.add(b.mul(b.add(cbase, b.const_i32(e)), HW), b.mul(b.const_i32(r), W)),
        )
        off = b.mul(el, c2)
        neg = None
        if PW >= 1 and r <= PH and (PH - r) % 2 == 0 and e == 0:
            # the window starts PW columns before the buffer (first row)
            neg = b.cmp_lt(off, c0)
            off = b.smax(off, c0)
        return ok, off, neg

    def issue_loads(T, cb: Value):
        """The raw loads of chunk cb: raw[r][e] = (<2 x i32>, h0, h)."""
        raw = []
        for r in range(4):
            row = []
            for e in range(8):
                ok, off, neg = _load_off(T, cb, r, e)
                v = b.buffer_load_vN(x_rsrc, b.select(ok, off, oob), c0, I32, 2)
                h0 = h = None
                if PW == 2 and e == 7:
                    st0 = b.cmp_eq(off, b.add(x_end2, b.const_i32(4)))
                    h0 = b.buffer_load_f16(
                        x_rsrc, b.select(b.land(ok, st0), off, oob), c0
                    )
                if e == 7:
                    st = b.cmp_eq(off, x_end2)
                    h = b.buffer_load_f16(
                        x_rsrc,
                        b.select(b.land(ok, st), b.add(off, b.const_i32(4)), oob),
                        c0,
                    )
                row.append((v, h0, h))
            raw.append(row)
        return raw

    def finish_loads(T, cb: Value, raw):
        """dd[r][e] = (pair0, pair1) i32 of rows r, channel 8*lane_hi + e,
        with the buffer-edge fixes applied."""
        dd = []
        for r in range(4):
            row = []
            for e in range(8):
                v, h0, h = raw[r][e]
                p0, p1 = b.vec_extract(v, 0), b.vec_extract(v, 1)
                if (PW >= 1 and r <= PH and (PH - r) % 2 == 0 and e == 0) or e == 7:
                    ok, off, neg = _load_off(T, cb, r, e)
                    if neg is not None:
                        if PW == 1:
                            p0n = b.shl(p0, b.const_i32(16))
                            p1n = b.alignbyte(p1, p0, c2)
                        else:
                            p0n, p1n = c0, p0
                        p0 = b.select(neg, p0n, p0)
                        p1 = b.select(neg, p1n, p1)
                    if h0 is not None:
                        # first dword crossing the buffer end: 2-byte load of col 0
                        st0 = b.cmp_eq(off, b.add(x_end2, b.const_i32(4)))
                        hv0 = b.vec_bitcast(
                            b.vec_pack([h0, b.fp16_zero()], F16), VectorType(I32, 1)
                        )
                        p0 = b.select(st0, b.vec_extract(hv0, 0), p0)
                    if h is not None:
                        # second dword crossing the buffer end: 2-byte load of col 2
                        st = b.cmp_eq(off, x_end2)
                        hv = b.vec_bitcast(
                            b.vec_pack([h, b.fp16_zero()], F16), VectorType(I32, 1)
                        )
                        p1 = b.select(st, b.vec_extract(hv, 0), p1)
                row.append((p0, p1))
            dd.append(row)
        return dd

    def load_inputs(T, cb: Value):
        return finish_loads(T, cb, issue_loads(T, cb))

    def transform(T, dd):
        """16 B fragments <8 x f16>: V[i][j] over the lane's 8 channels."""
        sels = [T[f"sel{j}"] for j in range(4)]
        Vq = []  # Vq[q][i][j] <2 x f16> for channel pair q
        for q in range(4):
            d = []
            for r in range(4):
                lo, hi = dd[r][2 * q], dd[r][2 * q + 1]
                d.append(
                    [
                        _h2(b, b.perm_b32(hi[j // 2], lo[j // 2], sels[j]))
                        for j in range(4)
                    ]
                )
            tr = [
                [b.fsub(d[0][j], d[2][j]) for j in range(4)],
                [b.fadd(d[1][j], d[2][j]) for j in range(4)],
                [b.fsub(d[2][j], d[1][j]) for j in range(4)],
                [b.fsub(d[1][j], d[3][j]) for j in range(4)],
            ]
            v = []
            for i in range(4):
                a = tr[i]
                v.append(
                    [
                        b.fsub(a[0], a[2]),
                        b.fadd(a[1], a[2]),
                        b.fsub(a[2], a[1]),
                        b.fsub(a[1], a[3]),
                    ]
                )
            Vq.append(v)
        frags = []
        for i in range(4):
            for j in range(4):
                frags.append(
                    b.vec_concat(
                        b.vec_concat(Vq[0][i][j], Vq[1][i][j]),
                        b.vec_concat(Vq[2][i][j], Vq[3][i][j]),
                    )
                )
        return frags

    zero = b.zero_vec_f32(4)
    U_UNITS = NB * _XI * 64  # 16-byte units of one chunk's K-tile fragments
    if spec.lds_u or RES:
        U_smem = b.smem_alloc(F16, [1, U_UNITS * 8 * max(RES, 1)], name_hint="lds_u")
        U_PER = U_UNITS // THREADS

    def stage_u(cb: Value, sync: bool = True) -> None:
        """Every thread moves U_PER 16-byte units of chunk cb's fragments."""
        vals = []
        for q in range(U_PER):
            u = b.add(tid, b.const_i32(q * THREADS))
            nbi = b.div(u, b.const_i32(_XI * 64))
            rest = b.mod(u, b.const_i32(_XI * 64))
            g = b.add(
                b.add(
                    b.mul(b.add(kb0, nbi), kb_stride),
                    b.mul(cb, b.const_i32(_XI * frag_bytes)),
                ),
                b.mul(rest, b.const_i32(16)),
            )
            vals.append((u, b.buffer_load_vN(u_rsrc, g, c0, F16, 8)))
        if sync:
            b.sync_lds_only()
        lbase = b.mul(cb, b.const_i32(U_UNITS * 8)) if RES else c0
        for u, v in vals:
            b.smem_store_vN(U_smem, [c0, b.add(lbase, b.mul(u, b.const_i32(8)))], v, 8)
        if sync:
            b.sync_lds_only()

    def stage_u_fused(cb0: Value, n_chunks: Value, max_chunks: int, sync: bool) -> None:
        """``ft``: the filter transform in the kernel. Every thread takes
        (chunk, k, c) items of chunks cb0 .. cb0 + n_chunks - 1 (c fastest),
        reads the 9 taps of W (KCYX; ``flip``: the dgrad's W[K][C] rotated),
        transforms them in fp32 and writes the 16 halves into the fragment
        slots. All loads of a thread are issued before any transform."""
        per_chunk = 16 * NB * 32
        n_items = ceil_div(per_chunk * max_chunks, THREADS)
        total = b.mul(n_chunks, b.const_i32(per_chunk))
        items = []
        for q in range(n_items):
            u = b.add(tid, b.const_i32(q * THREADS))
            valid = b.cmp_lt(u, total)
            if spec.flip:  # the dgrad's W[K0][C0]: k (= C0) contiguous
                kl = b.mod(u, b.const_i32(16 * NB))
                rest = b.div(u, b.const_i32(16 * NB))
                ci = b.mod(rest, b.const_i32(32))
                cbl = b.div(rest, b.const_i32(32))
            else:
                ci = b.mod(u, b.const_i32(32))
                rest = b.div(u, b.const_i32(32))
                kl = b.mod(rest, b.const_i32(16 * NB))
                cbl = b.div(rest, b.const_i32(16 * NB))
            k = b.add(b.mul(kb0, b.const_i32(16)), kl)
            c = b.add(b.mul(b.add(cb0, cbl), b.const_i32(32)), ci)
            ok = b.land(valid, b.land(b.cmp_lt(k, K), b.cmp_lt(c, C)))
            if GRP and spec.flip:  # W[group's channel c][its k]
                base = b.mul(b.add(b.mul(b.add(gc0, c), K), k), b.const_i32(9))
            elif GRP:  # W[group's output k][c]
                base = b.mul(b.add(b.mul(b.add(gk0, k), C), c), b.const_i32(9))
            elif spec.flip:
                base = b.mul(b.add(b.mul(c, K), k), b.const_i32(9))
            else:
                base = b.mul(b.add(b.mul(k, C), c), b.const_i32(9))
            g = []
            for t_ in range(9):
                tap = 8 - t_ if spec.flip else t_
                off = b.select(ok, b.mul(b.add(base, b.const_i32(tap)), c2), oob)
                g.append(b.buffer_load_f16(u_rsrc, off, c0))
            items.append((valid, ci, kl, cbl, g))
        if sync:
            b.sync_lds_only()
        half = b.const_f32(0.5)
        for valid, ci, kl, cbl, gh in items:
            g = [b.cast_to_f32(x) for x in gh]
            rows = []
            for s_ in range(3):
                g0, g1, g2 = g[s_], g[3 + s_], g[6 + s_]
                t_ = b.fmul(b.fadd(g0, g2), half)
                h = b.fmul(g1, half)
                rows.append((g0, b.fadd(t_, h), b.fsub(t_, h), g2))
            Uv = []
            for i in range(4):
                a0, a1, a2 = rows[0][i], rows[1][i], rows[2][i]
                t_ = b.fmul(b.fadd(a0, a2), half)
                h = b.fmul(a1, half)
                Uv += [a0, b.fadd(t_, h), b.fsub(t_, h), a2]
            nbi = b.div(kl, b.const_i32(16))
            ln = b.add(
                b.mod(kl, b.const_i32(16)),
                b.mul(b.div(ci, b.const_i32(8)), b.const_i32(16)),
            )
            e = b.mod(ci, b.const_i32(8))
            cbs = cbl if RES else c0
            slot0 = b.add(
                b.mul(b.add(b.mul(cbs, b.const_i32(NB)), nbi), b.const_i32(_XI * 512)),
                b.add(b.mul(ln, b.const_i32(8)), e),
            )
            with b.scf_if(valid):
                for xi in range(_XI):
                    b.smem_store_vN(
                        U_smem,
                        [c0, b.add(slot0, b.const_i32(xi * 512))],
                        b.trunc_f32_to_f16(Uv[xi]),
                        1,
                    )
        if sync:
            b.sync_lds_only()

    def u_frag(cb: Value, nbi: int, xi: int) -> Value:
        if spec.lds_u or RES:
            off = b.add(
                b.mul(lane, b.const_i32(8)), b.const_i32((nbi * _XI + xi) * 64 * 8)
            )
            if RES:
                off = b.add(off, b.mul(cb, b.const_i32(U_UNITS * 8)))
            return b.smem_load_vN(U_smem, c0, off, dtype=F16, n=8)
        base = b.add(
            b.add(
                b.mul(b.add(kb0, b.const_i32(nbi)), kb_stride),
                b.mul(cb, b.const_i32(_XI * frag_bytes)),
            ),
            u_lane,
        )
        return b.buffer_load_vN(
            u_rsrc, b.add(base, b.const_i32(xi * frag_bytes)), c0, F16, 8
        )

    def chunk(T, cb: Value, accs: List[Value], raw=None) -> List[Value]:
        dd = load_inputs(T, cb) if raw is None else finish_loads(T, cb, raw)
        if spec.lds_u and not RES:
            if spec.ft:
                stage_u_fused(cb, c1, 1, True)
            else:
                stage_u(cb)
        return compute(T, cb, dd, accs)

    def chunk_tw2(TT, cb: Value, accs: List[Value]) -> List[Value]:
        T, TA, TB = TT
        dd = tw2_loads(T, cb)
        if spec.lds_u and not RES:
            if spec.ft:
                stage_u_fused(cb, c1, 1, True)
            else:
                stage_u(cb)
        h = len(accs) // 2
        dA = [[(x[0], x[1]) for x in row] for row in dd]
        dB = [[(x[1], x[2]) for x in row] for row in dd]
        return compute(TA, cb, dA, accs[:h]) + compute(TB, cb, dB, accs[h:])

    def compute(T, cb: Value, dd, accs: List[Value]) -> List[Value]:
        out = list(accs)
        if not spec.rowwise:
            frags = transform(T, dd)
            for nbi in range(NB):
                Y = out[nbi * 4 : nbi * 4 + 4]  # Y[a*2 + bb]
                m = [
                    b.mfma_f32_16x16x32_f16(u_frag(cb, nbi, xi), frags[xi], zero)
                    for xi in range(_XI)
                ]
                for i in range(4):
                    fold_row(Y, i, m[i * 4 : i * 4 + 4])
                out[nbi * 4 : nbi * 4 + 4] = Y
            return out
        # rowwise: one transform row i at a time (its 4 B fragments), the MFMAs
        # of every K block, then that row's fold -- 16 fragment registers live.
        sels = [T[f"sel{j}"] for j in range(4)]
        dq: Dict = {}

        def drow(r):  # perm'd input row r: dq[r][q][j] <2 x f16>
            if r not in dq:
                dq[r] = [
                    [
                        _h2(
                            b,
                            b.perm_b32(
                                dd[r][2 * q + 1][j // 2], dd[r][2 * q][j // 2], sels[j]
                            ),
                        )
                        for j in range(4)
                    ]
                    for q in range(4)
                ]
            return dq[r]

        rowop = {
            0: (0, 2, b.fsub),
            1: (1, 2, b.fadd),
            2: (2, 1, b.fsub),
            3: (1, 3, b.fsub),
        }
        for i in range(4):
            ra, rb, op = rowop[i]
            A_, B_ = drow(ra), drow(rb)
            vq = []
            for q in range(4):
                a = [op(A_[q][j], B_[q][j]) for j in range(4)]
                vq.append(
                    [
                        b.fsub(a[0], a[2]),
                        b.fadd(a[1], a[2]),
                        b.fsub(a[2], a[1]),
                        b.fsub(a[1], a[3]),
                    ]
                )
            fr = [
                b.vec_concat(
                    b.vec_concat(vq[0][j], vq[1][j]), b.vec_concat(vq[2][j], vq[3][j])
                )
                for j in range(4)
            ]
            ms = [
                [
                    b.mfma_f32_16x16x32_f16(u_frag(cb, nbi, i * 4 + j), fr[j], zero)
                    for j in range(4)
                ]
                for nbi in range(NB)
            ]
            for nbi in range(NB):
                Y = out[nbi * 4 : nbi * 4 + 4]
                fold_row(Y, i, ms[nbi])
                out[nbi * 4 : nbi * 4 + 4] = Y
        return out

    def fold_row(Y: List[Value], i: int, mi: List[Value]) -> None:
        """Y (2x2 outputs, Y[a*2 + bb]) += A^T row i of M A."""
        t0 = b.fadd(b.fadd(mi[0], mi[1]), mi[2])
        t1 = b.fsub(b.fsub(mi[1], mi[2]), mi[3])
        if i == 0:
            Y[0], Y[1] = b.fadd(Y[0], t0), b.fadd(Y[1], t1)
        elif i == 1:
            Y[0], Y[1] = b.fadd(Y[0], t0), b.fadd(Y[1], t1)
            Y[2], Y[3] = b.fadd(Y[2], t0), b.fadd(Y[3], t1)
        elif i == 2:
            Y[0], Y[1] = b.fadd(Y[0], t0), b.fadd(Y[1], t1)
            Y[2], Y[3] = b.fsub(Y[2], t0), b.fsub(Y[3], t1)
        else:
            Y[2], Y[3] = b.fsub(Y[2], t0), b.fsub(Y[3], t1)

    def epilogue(T, accs: List[Value]) -> None:
        """2x2 outputs per (k, tile): one (unaligned) dword per output row
        when both columns are in, a 2-byte store of a lone first column."""
        ty, tx, n_img, t_ok = T["ty"], T["tx"], T["n_img"], T["t_ok"]
        yo0 = b.mul(ty, c2)
        xo0 = b.mul(tx, c2)
        ok_a = [
            b.land(t_ok, b.cmp_lt(b.add(yo0, b.const_i32(a)), Ho)) for a in range(2)
        ]
        ok_b = [b.cmp_lt(b.add(xo0, b.const_i32(bb)), Wo) for bb in range(2)]
        pix = b.add(b.mul(yo0, Wo), xo0)
        partial = b.lnot(ok_b[1])  # the tile's second column is past Wo
        fixes = []
        for nbi in range(NB):
            k_first = b.add(
                b.mul(b.add(kb0, b.const_i32(nbi)), b.const_i32(16)),
                b.mul(lane_hi, b.const_i32(4)),
            )
            for kk in range(4):
                k = b.add(k_first, b.const_i32(kk))
                k_ok = b.cmp_lt(k, K)
                if GRP:
                    plane = b.mul(b.add(b.add(b.mul(n_img, Ka), gk0), k), HoWo)
                else:
                    plane = b.mul(b.add(b.mul(n_img, K), k), HoWo)
                for a in range(2):
                    vals = [
                        b.trunc_f32_to_f16(
                            b.vec_extract(accs[nbi * 4 + a * 2 + bb], kk)
                        )
                        for bb in range(2)
                    ]
                    el = b.add(plane, pix)
                    if a:
                        el = b.add(el, Wo)
                    ok = b.land(k_ok, ok_a[a])
                    if spec.st32:
                        both = b.land(ok, ok_b[1])
                        b.buffer_store_vN_f16(
                            y_rsrc,
                            b.select(both, b.mul(el, c2), oob),
                            c0,
                            b.vec_pack(vals, F16),
                            1,
                        )
                        fixes.append((b.select(ok, b.mul(el, c2), oob), vals[0]))
                        continue
                    for bb in range(2):
                        okb = b.land(ok, ok_b[bb])
                        e2 = b.add(el, b.const_i32(bb)) if bb else el
                        b.buffer_store_f16(
                            y_rsrc, b.select(okb, b.mul(e2, c2), oob), c0, vals[bb]
                        )
        if fixes:
            with b.scf_if(partial):
                for off, v in fixes:
                    b.buffer_store_f16(y_rsrc, off, c0, v)

    n_acc = 4 * NB

    def tile_block(tb: Value) -> None:
        if TW2:
            TT = tile_setup_tw2(tb)
            loop = b.scf_for_iter(
                c0,
                n_cb,
                c1,
                [(f"acc{i}", zero) for i in range(2 * n_acc)],
                iv_name="cb",
            )
            with loop as (cb, carried):
                b.scf_yield(*chunk_tw2(TT, cb, list(carried)))
            res = list(loop.results)
            epilogue(TT[1], res[:n_acc])
            epilogue(TT[2], res[n_acc:])
            return
        T = tile_setup(tb)
        loop = b.scf_for_iter(
            c0, n_cb, c1, [(f"acc{i}", zero) for i in range(n_acc)], iv_name="cb"
        )
        with loop as (cb, carried):
            accs = chunk(T, cb, list(carried))
            b.scf_yield(*accs)
        epilogue(T, list(loop.results))

    if not RES:
        tile_block(xcd_bx if spec.xcd else b.block_id_x())
        return b.kernel

    # resident U: stage every chunk of this K tile once, then walk the tile blocks
    if spec.ft:
        stage_u_fused(c0, n_cb, RES, False)
    else:
        st = b.scf_for(c0, n_cb, c1, iv_name="ucb")
        with st as ucb:
            stage_u(ucb, sync=False)
    b.sync_lds_only()
    if TW2:
        n_tiles = b.mul(b.mul(N, TH), b.div(b.add(TW, c1), c2))
    n_tb = b.div(b.add(n_tiles, b.const_i32(16 * WAVES - 1)), b.const_i32(16 * WAVES))
    if spec.blk:
        # a contiguous range of tile blocks per workgroup (vertical window
        # overlap stays in this XCD's L2)
        per = b.div(b.add(n_tb, b.sub(n_lid, c1)), n_lid)
        t_lo = b.smin(b.mul(lid, per), n_tb)
        t_hi = b.smin(b.add(t_lo, per), n_tb)
        t_hi = b.select(b.cmp_lt(lid, n_lid), t_hi, t_lo)
        tl = b.scf_for(t_lo, t_hi, c1, iv_name="tb")
        with tl as tb:
            tile_block(tb)
        return b.kernel
    if not spec.pf:
        tl = b.scf_for(b.block_id_x(), n_tb, GP, iv_name="tb")
        with tl as tb:
            tile_block(tb)
        return b.kernel

    # pf: one flat loop over (tile block, chunk) steps; the next step's input
    # loads are issued before this step's transform / MFMAs / epilogue.
    TKEYS = (
        ["e_base", "n_img", "ty", "tx", "t_ok"]
        + [f"row_ok{r}" for r in range(4)]
        + [f"sel{j}" for j in range(4)]
    )
    BOOLS = {"t_ok"} | {f"row_ok{r}" for r in range(4)}

    def t_pack(T):
        return [b.select(T[k], c1, c0) if k in BOOLS else T[k] for k in TKEYS]

    def t_unpack(vals):
        return {k: (b.cmp_ne(v, c0) if k in BOOLS else v) for k, v in zip(TKEYS, vals)}

    def raw_flat(raw):
        out = []
        for r in range(4):
            for e in range(8):
                out += [x for x in raw[r][e] if x is not None]
        return out

    def raw_unflat(vals):
        it = iter(vals)
        raw = []
        for r in range(4):
            row = []
            for e in range(8):
                v = next(it)
                h0 = next(it) if (PW == 2 and e == 7) else None
                h = next(it) if e == 7 else None
                row.append((v, h0, h))
            raw.append(row)
        return raw

    bid = b.block_id_x()
    my_tb = b.div(b.add(b.sub(n_tb, bid), b.sub(GP, c1)), GP)
    steps = b.mul(my_tb, n_cb)
    T0 = tile_setup(bid)
    R0 = raw_flat(issue_loads(T0, c0))
    TP0 = t_pack(T0)
    n_r, n_t = len(R0), len(TP0)
    iters = [(f"acc{i}", zero) for i in range(n_acc)]
    iters += [(f"rw{i}", v) for i, v in enumerate(R0)]
    iters += [(f"tp{i}", v) for i, v in enumerate(TP0)]
    iters += [("ch", c0), ("tbk", bid)]
    loop = b.scf_for_iter(c0, steps, c1, iters, iv_name="stp")
    with loop as (it, carried):
        accs = list(carried[:n_acc])
        raw = raw_unflat(list(carried[n_acc : n_acc + n_r]))
        tp = list(carried[n_acc + n_r : n_acc + n_r + n_t])
        ch, tbk = carried[n_acc + n_r + n_t], carried[n_acc + n_r + n_t + 1]
        T = t_unpack(tp)
        last = b.cmp_eq(ch, b.sub(n_cb, c1))
        ch_n = b.select(last, c0, b.add(ch, c1))
        tb_n = b.select(last, b.add(tbk, GP), tbk)
        nt = b.scf_if_else(last, result_types=[v.type for v in tp])
        with nt as (then_ctx, else_ctx):
            with then_ctx:
                b.scf_yield(*t_pack(tile_setup(b.smin(tb_n, b.sub(n_tb, c1)))))
            with else_ctx:
                b.scf_yield(*tp)
        tp_n = list(nt.results)
        R_n = raw_flat(issue_loads(t_unpack(tp_n), ch_n))
        accs = chunk(T, ch, accs, raw)
        ep = b.scf_if_else(last, result_types=[zero.type] * n_acc)
        with ep as (then_ctx, else_ctx):
            with then_ctx:
                epilogue(T, accs)
                b.scf_yield(*[b.zero_vec_f32(4) for _ in range(n_acc)])
            with else_ctx:
                b.scf_yield(*accs)
        b.scf_yield(*list(ep.results), *R_n, *tp_n, ch_n, tb_n)
    return b.kernel
