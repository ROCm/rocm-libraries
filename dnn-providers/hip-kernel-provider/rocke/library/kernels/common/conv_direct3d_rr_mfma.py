# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Rows-in-registers dense 3x3x3 convolution on wave64 MFMA (gfx950).

The 3-D sibling of :mod:`kernels.common.conv_direct_fwd_rr_mfma` for NDHWC
activations and a KZYXC filter, stride 1, dilation 1:

* **Depth as reduction.** An output plane ``d`` is a 2-D 3x3 convolution over
  the channels of its three input planes: the reduction runs over a stream of
  32-channel halves ``h = z * ceil(C / 32) + c / 32``, two halves (one *chunk*)
  per pass over the filter columns. A chunk may straddle two planes (C an odd
  multiple of 32), so no channel is padded inside the stream.
* **Depth taps outside the image are not run**: the tile's stream range covers
  the taps whose plane exists (a stride-1 dgrad, which is this forward over dY
  with padding 2 and the flipped, C/K-swapped filter, has 1..3 of them).
* **Tile.** 8 waves (rows x columns x K waves) in two ping-pong groups; a wave
  owns ``wp`` rows x 16 pixels x ``16 * kw16`` channels in registers and
  reuses each LDS input row for the three filter rows. The weights come
  straight to VGPRs from a formatted copy (:func:`build_rr3d_wfmt`); LDS holds
  two input halo tiles, filled by the LDS DMA one chunk ahead.
* **Runtime buffer parity.** Tiles have any number (>= 2) of chunks, so the
  LDS buffer of a chunk is a scalar that flips every chunk, and the DMAs and
  weight loads are untracked (inline asm) with explicit counted waits.
* **Balanced walk.** The planes come centre first (falling tap count) and the
  rounds of the persistent grid alternate direction, which evens out the work
  per block.
* **Split reduction** (``split`` > 1): an item is a piece of a tile's stream
  and stores fp32 partial sums to ``[split, N * Do, Ho, Wo, K]``, which
  ``direct_split_reduce`` folds into the output (small maps, whose tiles alone
  leave most of the device idle).

AOT: batch, extents, C and K are kernargs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, F16, I32, I64, IRBuilder, KernelDef, PtrType, Value
from rocke.core.ir import VectorType
from rocke.helpers.spec import ceil_div, require_annotated_bool_fields

from kernels.common.conv_direct_fwd_rr_mfma import _chan
from kernels.common.conv_direct_grouped import (
    I32_MAX,
    _buf_load_half,
    _buf_load_vN,
    _buf_store_vN,
    _io_type,
    _mfma,
    direct_lds_dma_mfma_caps_reason,
)

__all__ = [
    "Rr3dProblem",
    "Rr3dSpec",
    "Rr3dWfmtSpec",
    "build_rr3d",
    "build_rr3d_wfmt",
    "rr3d_arg_names",
    "rr3d_reason",
    "rr3d_wfmt_arg_names",
]

_WAVE = 64
_HALF = 32  # channels per stream half
_PX_B = 128  # LDS bytes per staged pixel (64 channels)
_BUF_B = 80 * 1024
_TILE_B = 1024  # one 16 x 32 A-operand tile
_TQ = 32  # tile columns
PERSIST = 256
_ST_NT = 2


@dataclass(frozen=True)
class Rr3dProblem:
    """The forward-equivalent problem (a dgrad: dY in, dX out, C/K swapped)."""

    N: int
    Di: int
    Hi: int
    Wi: int
    C: int
    K: int
    pad: int = 0  # every axis: 0 (forward) or 2 (dgrad of a padding-0 layer)
    dtype: str = "bf16"
    # 1: the depth taps were already stacked as channels (build_rr3d_zstack):
    # every plane is an image of its own, with C <= 64 stacked channels
    kz: int = 3

    @property
    def Do(self) -> int:
        return self.Di if self.kz == 1 else self.Di + 2 * self.pad - 2

    @property
    def Ho(self) -> int:
        return self.Hi + 2 * self.pad - 2

    @property
    def Wo(self) -> int:
        return self.Wi + 2 * self.pad - 2

    @property
    def halves(self) -> int:  # stream halves per input plane
        return ceil_div(self.C, _HALF)

    @property
    def flops(self) -> int:
        """Multiply-adds x 2 of the depth taps inside the image, every
        in-plane tap counted."""
        if self.kz == 1:
            return 2 * self.N * self.Di * 9 * self.C * self.K * self.Ho * self.Wo
        taps = sum(
            min(3, self.Di + self.pad - d) - max(0, self.pad - d)
            for d in range(self.Do)
        )
        return 2 * self.N * taps * 9 * self.C * self.K * self.Ho * self.Wo


def rr3d_weight_bytes(p: Rr3dProblem, tk: int) -> int:
    """Formatted weights: K padded to tiles, the stream to whole chunks."""
    return ceil_div(p.K, tk) * tk * 9 * ceil_div(p.kz * p.halves, 2) * 2 * _HALF * 2


@dataclass(frozen=True)
class Rr3dSpec:
    problem: Rr3dProblem
    name: str = "rr3d_mfma"
    kw16: int = 3  # 16-channel MFMA tiles per wave (3 or 2; 1 with k_small)
    k4w: bool = False  # 4 waves along K and one along the rows (else 2 x 2)
    wp: int = 8  # output rows per wave
    chunk: bool = False  # columns as 4 slots of 8 columns, packed over images
    split: int = 1  # pieces of a tile's reduction (> 1: fp32 partials)
    # C an odd multiple of 32: chunks straddle planes, and a stream of an odd
    # number of halves ends in a chunk of one half
    c32: bool = False
    # K <= 16 output channels, any count: element stores of the first K tile,
    # masked by K (the weight format zero-pads the rest); K = 16 with split
    k_small: bool = False
    # one wave along K and four along the rows (k_small): no wave spends its
    # MFMAs on output channels nobody stores
    k1w: bool = False

    def __post_init__(self) -> None:
        require_annotated_bool_fields(self)

    @property
    def nwk(self) -> int:
        return 4 if self.k4w else 1 if self.k1w else 2

    @property
    def tp(self) -> int:
        return self.wp * (1 if self.k4w else 4 if self.k1w else 2)

    @property
    def tk(self) -> int:
        return 16 * self.nwk * self.kw16

    @property
    def tc(self) -> int:  # staged columns
        return 40 if self.chunk else _TQ + 2

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        p = self.problem
        return kernel_name_join(
            self.name,
            f"p{p.pad}",
            f"k{self.tk}",
            f"r{self.tp}",
            f"sc{self.split}" if self.split > 1 else "",
            flags={
                "k4w": self.k4w,
                "chk": self.chunk,
                "c32": self.c32,
                "ks": self.k_small,
                "k1w": self.k1w,
                "zs": p.kz == 1,
                "bf16": p.dtype == "bf16",
            },
        )

    def items(self) -> int:
        p = self.problem
        whole = p.pad == 0 or p.kz == 1  # every plane has all its depth taps
        packs = p.N * (p.Do if whole else 1)  # images a slot sequence spans
        rest = 1 if whole else p.Do
        cols = (
            ceil_div(packs * ceil_div(p.Wo, 8), 4)
            if self.chunk
            else packs * ceil_div(p.Wo, _TQ)
        )
        return (
            rest * cols * ceil_div(p.Ho, self.tp) * ceil_div(p.K, self.tk) * self.split
        )

    def launch_geometry(self):
        return (min(self.items(), PERSIST), 1, 1), (8 * _WAVE, 1, 1)

    def weight_bytes(self) -> int:
        return rr3d_weight_bytes(self.problem, self.tk)

    def partial_bytes(self) -> int:
        p = self.problem
        return 0 if self.split == 1 else 4 * self.split * p.N * p.Do * p.Ho * p.Wo * p.K


def rr3d_reason(spec: Rr3dSpec, arch: str = "gfx950") -> "str | None":
    p = spec.problem
    if p.dtype not in ("fp16", "bf16"):
        return "fp16/bf16 only"
    target = ArchTarget.from_gfx(arch)
    why = direct_lds_dma_mfma_caps_reason(
        target, arch, family="rr3d_mfma", bf16=p.dtype == "bf16", wave_size=_WAVE
    )
    if why is not None:
        return why
    if not target.fits_lds(2 * _BUF_B):
        return "LDS too small"
    if min(p.N, p.Di, p.Hi, p.Wi, p.C, p.K) < 1 or min(p.Do, p.Ho, p.Wo) < 1:
        return "empty tensor"
    if p.pad not in (0, 2):
        return "pad must be 0 or 2"
    if p.kz not in (1, 3):
        return "kz must be 3, or 1 (stacked depth taps)"
    if spec.k_small and (p.K > 16 or (spec.split > 1 and p.K != 16)):
        return "k_small: K <= 16, exactly 16 with split"
    if spec.k1w and (spec.k4w or not spec.k_small):
        return "k1w needs k_small and excludes k4w"
    if spec.kw16 not in ((1,) if spec.k_small else (2, 3)):
        return "kw16 must be 2 or 3 (exactly 1 with k_small)"
    if not 4 <= spec.wp <= (8 if spec.kw16 == 3 else 11):
        return "wp must be 4..11 (4..8 with kw16 3)"
    if spec.kw16 == 3 and spec.wp == 8 and (spec.chunk or not spec.k4w):
        # scratch accesses share the counter of the untracked DMAs
        return "this tile does not fit the register file"
    if _lds_bytes(spec) > _BUF_B:
        return "the halo tile exceeds an LDS buffer"
    if p.kz == 1:
        if p.C > 2 * _HALF or p.C % 8 or spec.c32 or spec.split > 1:
            return "kz 1: C <= 64, a multiple of 8, no c32 / split"
    elif p.C % _HALF or (p.halves % 2 == 1) != spec.c32:
        return "C must be a multiple of 32, c32 exactly for the odd ones"
    if p.K % spec.tk and not spec.k_small:
        return f"K {p.K} must be a multiple of {spec.tk}"
    if spec.split < 1:
        return "split must be >= 1"
    nz = 1 if p.pad else 3  # fewest depth taps of a plane
    if p.kz == 3 and (nz * p.halves + 1) // 2 // spec.split < 2:
        return "a piece needs at least two chunks"
    for what, n in (
        ("input", 2 * p.N * p.Di * p.Hi * p.Wi * p.C),
        ("output", 2 * p.N * p.Do * p.Ho * p.Wo * p.K),
        ("weights", spec.weight_bytes()),
        ("partial sums", spec.partial_bytes()),
    ):
        if n > I32_MAX:
            return f"{what} exceeds {I32_MAX} B, the i32 buffer range"
    return None


def _dma_counts(spec: Rr3dSpec) -> Tuple[int, int]:
    tr = spec.tp + 2
    return ceil_div(tr, 2), ceil_div(tr, 8)


def _lds_bytes(spec: Rr3dSpec) -> int:
    """One buffer: the halo tile plus the slots of the DMAs past its rows."""
    tr = spec.tp + 2
    main, side = _dma_counts(spec)
    pad = (4096 if 2 * main > tr else 0) + (8 * side - tr) * (
        1024 if spec.chunk else 256
    )
    return tr * spec.tc * _PX_B + pad


# ---------------------------------------------------------------------------
# Weight format
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rr3dWfmtSpec:
    """``[K / tk][stream half][column 3][wave_k][row 3][k16][lane 64]`` granules
    of 8 elements; lane ``l`` holds channels ``32 h + 8 (l / 16) ..`` of output
    channel ``_chan(l % 16)``. ``dg``: the source is a dgrad's own filter
    ``[C][3][3][3][K]``, read flipped. ``zs``: one input plane of the stacked
    channels ``z * C + c`` (``Rr3dProblem.kz`` 1; the C kernarg is the
    layer's)."""

    dtype: str = "bf16"
    kw16: int = 3
    nwk: int = 2
    dg: bool = False
    zs: bool = False
    threads: int = 256
    per: int = 4  # granules per lane
    name: str = "rr3d_wfmt"

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            f"k{16 * self.nwk * self.kw16}",
            f"wk{self.nwk}",
            f"g{self.per}" if self.per > 1 else "",
            flags={"dg": self.dg, "zs": self.zs, "bf16": self.dtype == "bf16"},
        )

    def launch_geometry(self, p: Rr3dProblem):
        tk = 16 * self.nwk * self.kw16
        gran = rr3d_weight_bytes(p, tk) // 16
        return (ceil_div(gran, self.threads * self.per), 1, 1), (self.threads, 1, 1)


def rr3d_wfmt_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("D", "d")] + [
        (n, "i32") for n in ("A_bytes", "D_bytes", "p_total_c", "p_total_k")
    ]


def build_rr3d_wfmt(spec: Rr3dWfmtSpec, *, arch: str = "gfx950") -> KernelDef:
    dtype = spec.dtype
    io_type = _io_type(dtype)
    KW, NWK = spec.kw16, spec.nwk
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    src = b.param(
        "A", PtrType(io_type, "global"), noalias=True, readonly=True, align=16
    )
    dst = b.param(
        "D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
    )
    src_bytes, dst_bytes = b.param("A_bytes", I32), b.param("D_bytes", I32)
    C, K = b.param("p_total_c", I32), b.param("p_total_k", I32)

    def ci(v: int) -> Value:
        return b.const_i32(v)

    hpp = b.div(b.add(C, ci(_HALF - 1)), ci(_HALF))
    nh = b.mul(b.div(b.add(b.mul(hpp, ci(3)), ci(1)), ci(2)), ci(2))
    if spec.zs:
        nh = ci(2)
    src_rsrc = b.buffer_rsrc(src, src_bytes)
    dst_rsrc = b.buffer_rsrc(dst, dst_bytes)
    # an out-of-range VGPR offset: loads return zero, stores are dropped
    oob = ci(I32_MAX)
    base = b.mul(b.block_id_x(), ci(spec.threads * spec.per))
    first = b.add(base, b.thread_id_x())

    def granule(o: Value) -> Tuple[Value, Value]:
        """The byte offset (masked past the end) and the elements of granule ``o``."""
        rest = b.div(o, ci(64))
        lane = b.mod(o, ci(64))

        def pop(n):
            nonlocal rest
            n = ci(n) if isinstance(n, int) else n
            v = b.mod(rest, n)
            rest = b.div(rest, n)
            return v

        k4, r, wk, s = pop(KW), pop(3), pop(NWK), pop(3)
        h, kb = pop(nh), rest
        z = b.div(h, hpp)
        m = b.mod(lane, ci(16))
        g = b.div(m, ci(4))
        chan = b.add(
            b.add(b.mul(b.mod(g, ci(2)), ci(8)), b.mul(b.div(g, ci(2)), ci(4))),
            b.mod(m, ci(4)),
        )
        k = b.add(
            b.add(b.mul(kb, ci(16 * NWK * KW)), b.mul(wk, ci(16 * KW))),
            b.add(b.mul(k4, ci(16)), chan),
        )
        c = b.add(b.mul(b.mod(h, hpp), ci(_HALF)), b.mul(b.div(lane, ci(16)), ci(8)))
        in_o = b.cmp_lt(b.mul(o, ci(16)), dst_bytes)
        ok = b.land(b.land(in_o, b.cmp_lt(z, ci(3))), b.cmp_lt(k, K))

        def tap(z_, r_, s_):
            return b.add(b.mul(b.add(b.mul(z_, ci(3)), r_), ci(3)), s_)

        if spec.dg or spec.zs:
            if spec.zs:
                c = b.add(b.mul(h, ci(_HALF)), b.mul(b.div(lane, ci(16)), ci(8)))
                ok = b.land(in_o, b.cmp_lt(k, K))
            vals = []
            for j in range(8):
                cj, zj = b.add(c, ci(j)), z
                okj = b.land(ok, b.cmp_lt(cj, b.mul(C, ci(3)) if spec.zs else C))
                if spec.zs:
                    zj = b.div(cj, C)
                    cj = b.sub(cj, b.mul(zj, C))
                if spec.dg:
                    t = tap(b.sub(ci(2), zj), b.sub(ci(2), r), b.sub(ci(2), s))
                    el = b.add(b.mul(b.add(b.mul(cj, ci(27)), t), K), k)
                else:
                    el = b.add(b.mul(b.add(b.mul(k, ci(27)), tap(zj, r, s)), C), cj)
                vals.append(
                    _buf_load_half(
                        b, dtype, src_rsrc, b.select(okj, b.mul(el, ci(2)), oob), ci(0)
                    )
                )
            v = b.vec_pack(vals, io_type)
        else:
            el = b.add(b.mul(b.add(b.mul(k, ci(27)), tap(z, r, s)), C), c)
            okc = b.land(ok, b.cmp_lt(c, C))
            v = _buf_load_vN(
                b, dtype, src_rsrc, b.select(okc, b.mul(el, ci(2)), oob), ci(0), 4
            )
        return b.select(in_o, b.mul(o, ci(16)), oob), v

    grans = [granule(b.add(first, ci(i * spec.threads))) for i in range(spec.per)]
    for off, v in grans:
        _buf_store_vN(b, dtype, dst_rsrc, off, ci(0), v, 4)
    return b.kernel


# ---------------------------------------------------------------------------
# Depth taps as channels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rr3dZstackSpec:
    """``D[n * Do + d][h][w][z * C + c] = A[n][d - pad + z][h][w][c]`` (zeros
    outside the depth and past ``3 C``) with ``cs`` stacked channels."""

    dtype: str = "bf16"
    pad: int = 0
    cs: int = 16
    threads: int = 256
    name: str = "rr3d_zstack"

    def kernel_name(self) -> str:
        from rocke.helpers.spec import kernel_name_join

        return kernel_name_join(
            self.name,
            f"p{self.pad}",
            f"c{self.cs}",
            flags={"bf16": self.dtype == "bf16"},
        )

    def launch_geometry(self, n: int, do: int, h: int, w: int):
        thr = n * do * h * w * (self.cs // 8)
        return (ceil_div(thr, self.threads), 1, 1), (self.threads, 1, 1)


def rr3d_zstack_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("D", "d")] + [
        (n, "i32") for n in "A_bytes D_bytes p_N p_Di p_Do p_Hi p_Wi p_total_c".split()
    ]


def build_rr3d_zstack(spec: Rr3dZstackSpec, *, arch: str = "gfx950") -> KernelDef:
    dtype, io_type = spec.dtype, _io_type(spec.dtype)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.threads
    src = b.param("A", PtrType(io_type, "global"), noalias=True, readonly=True, align=2)
    dst = b.param(
        "D", PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
    )
    q = {n: b.param(n, I32) for n, _ in rr3d_zstack_arg_names()[2:]}

    def ci(v: int) -> Value:
        return b.const_i32(v)

    G = spec.cs // 8
    o = b.add(b.mul(b.block_id_x(), ci(spec.threads)), b.thread_id_x())
    gran, px = b.mod(o, ci(G)), b.div(o, ci(G))
    hw = b.mul(q["p_Hi"], q["p_Wi"])
    img = b.div(px, hw)
    px = b.sub(px, b.mul(img, hw))
    n = b.div(img, q["p_Do"])
    d = b.sub(img, b.mul(n, q["p_Do"]))
    C = q["p_total_c"]
    in_o = b.cmp_lt(b.mul(o, ci(16)), q["D_bytes"])
    src_rsrc = b.buffer_rsrc(src, q["A_bytes"])
    dst_rsrc = b.buffer_rsrc(dst, q["D_bytes"])
    oob = ci(I32_MAX)  # loads return zero, stores are dropped
    vals = []
    for j in range(8):
        cj = b.add(b.mul(gran, ci(8)), ci(j))
        z = b.div(cj, C)
        ds = b.add(b.sub(d, ci(spec.pad)), z)
        ok = b.land(b.land(in_o, b.cmp_lt(z, ci(3))), b.cmp_ult(ds, q["p_Di"]))
        pl = b.add(b.mul(b.add(b.mul(n, q["p_Di"]), ds), hw), px)
        el = b.add(b.mul(pl, C), b.sub(cj, b.mul(z, C)))
        vals.append(
            _buf_load_half(
                b, dtype, src_rsrc, b.select(ok, b.mul(el, ci(2)), oob), ci(0)
            )
        )
    v = b.vec_pack(vals, io_type)
    _buf_store_vN(
        b, dtype, dst_rsrc, b.select(in_o, b.mul(o, ci(16)), oob), ci(0), v, 4
    )
    return b.kernel


# ---------------------------------------------------------------------------
# Main kernel
# ---------------------------------------------------------------------------


def rr3d_arg_names() -> List[Tuple[str, str]]:
    return [("A", "a"), ("B", "b"), ("D", "d")] + [
        (n, "i32")
        for n in (
            "A_bytes B_bytes D_bytes p_N p_Di p_Hi p_Wi p_Do p_Ho p_Wo "
            "p_total_c p_total_k"
        ).split()
    ]


def build_rr3d(spec: Rr3dSpec, *, arch: str = "gfx950") -> KernelDef:
    why = rr3d_reason(spec, arch)
    if why is not None:
        raise ValueError(f"invalid Rr3dSpec for {arch}: {why}")
    p = spec.problem
    dtype, io_type = p.dtype, _io_type(p.dtype)
    KW, NWK, WP, TP, TK = spec.kw16, spec.nwk, spec.wp, spec.tp, spec.tk
    TC, TR = spec.tc, spec.tp + 2
    CHK, SPL, C32, PAD = spec.chunk, spec.split, spec.c32, p.pad
    ONE = p.kz == 1  # stacked taps: one chunk per tile, planes are images
    KS = spec.k_small
    FWD = PAD == 0 or ONE  # every plane has all its depth taps
    NIN = WP + 2
    DMA_MAIN, DMA_SIDE = _dma_counts(spec)
    DMA_N = DMA_MAIN + DMA_SIDE
    DPS = ceil_div(DMA_N, 2)  # DMAs in each of a chunk's first two steps
    SIDE_B = 1024 if CHK else 256
    STEP_B = NWK * 3 * KW * _TILE_B
    HALF_B = 3 * STEP_B
    STORES = WP * (KW if SPL > 1 else 4 if KS else 2 if KW == 3 else 1)
    ST_AUX = 0 if KW == 3 or KS else _ST_NT
    LANE_VEC = VectorType(BF16 if dtype == "bf16" else F16, 8)
    I32X4 = VectorType(I32, 4)

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = 8 * _WAVE
    b.kernel.attrs["waves_per_eu"] = 2
    P: Dict[str, Any] = {}
    for name, kind in rr3d_arg_names():
        if kind == "i32":
            P[name] = b.param(name, I32)
        elif kind == "d":
            P[name] = b.param(
                name, PtrType(io_type, "global"), noalias=True, writeonly=True, align=16
            )
        else:
            P[name] = b.param(
                name, PtrType(io_type, "global"), noalias=True, readonly=True, align=16
            )

    def ci(v: int) -> Value:
        return b.const_i32(v)

    def asm_s(v: Value) -> Value:
        # a per-step copy: what is formed from it is formed where used, not
        # hoisted out of the chunk loop and held across it
        return b.inline_asm("", "=s,0", [v], I32, sideeffect=True)

    c0, c1, c2 = ci(0), ci(1), ci(2)
    oob = ci(I32_MAX)  # VGPR offset of a masked lane (loads 0, stores nothing)
    p_N, p_Di, p_Hi, p_Wi = P["p_N"], P["p_Di"], P["p_Hi"], P["p_Wi"]
    p_Do, p_Ho, p_Wo = P["p_Do"], P["p_Ho"], P["p_Wo"]
    C, K = P["p_total_c"], P["p_total_k"]

    tid = b.thread_id_x()
    lane = b.mod(tid, ci(_WAVE))
    wave = b.readfirstlane(b.div(tid, ci(_WAVE)))
    grp = b.div(wave, ci(4))
    if spec.k4w:
        wr, wq, wk = c0, b.mod(wave, c2), b.div(wave, c2)
    elif spec.k1w:
        wr = b.add(b.mod(wave, c2), b.mul(grp, c2))
        wq, wk = b.mod(b.div(wave, c2), c2), c0
    else:
        wr, wq, wk = b.mod(wave, c2), b.mod(b.div(wave, c2), c2), grp
    wq4 = b.mod(wave, ci(4))

    def opaque_lane() -> Value:
        return b.inline_asm("", "=v,0", [lane], I32, sideeffect=True)

    # ---- sizes ----------------------------------------------------------------
    px_a = b.mul(C, c2)
    row_a = b.mul(p_Wi, px_a)
    pln_a = b.mul(p_Hi, row_a)  # bytes of an input plane
    pxo = K  # output elements per pixel / row / plane
    rowo = b.mul(p_Wo, K)
    plno = b.mul(p_Ho, rowo)
    hpp = b.div(b.add(C, ci(_HALF - 1)), ci(_HALF))  # stream halves per plane
    nh_w = c2 if ONE else b.mul(b.div(b.add(b.mul(hpp, ci(3)), c1), c2), c2)
    kb_b = b.mul(nh_w, ci(HALF_B))
    packs = b.mul(p_N, p_Do) if FWD else p_N
    nkb = c1 if KS else b.div(K, ci(TK))
    n_ht = b.div(b.add(p_Ho, ci(TP - 1)), ci(TP))
    if CHK:
        nqc = b.div(b.add(p_Wo, ci(7)), ci(8))
        nsl = b.mul(packs, nqc)
        n_ct = b.div(b.add(nsl, ci(3)), ci(4))
    else:
        nqc = b.div(b.add(p_Wo, ci(_TQ - 1)), ci(_TQ))
        n_ct = b.mul(packs, nqc)
    per_pl = b.mul(b.mul(n_ct, n_ht), nkb)
    T = b.mul(per_pl, ci(SPL))
    if not FWD:
        T = b.mul(T, p_Do)
    blk = b.block_id_x()
    full, rem = b.lshr(T, ci(8)), b.land(T, ci(PERSIST - 1))

    def slot_item(rnd: Value) -> Value:
        """This block's item of round ``rnd``: every other round runs
        backwards. In the last, partial round only the first ``rem`` items
        exist (the caller's validity test is ``item < T``)."""
        odd = b.cmp_ne(b.land(rnd, c1), c0)
        i = b.select(odd, b.sub(ci(PERSIST - 1), blk), blk)
        return b.add(b.mul(rnd, ci(PERSIST)), i)

    rounds = b.add(full, b.select(b.cmp_lt(slot_item(full), T), c1, c0))

    def decode(v: Value) -> Dict[str, Any]:
        valid = b.cmp_lt(v, T)
        ctx: Dict[str, Any] = {"valid": valid}
        t = b.select(valid, v, c0)  # past the last item: in-range offsets
        if SPL > 1:
            piece = b.mod(t, ci(SPL))
            t = b.div(t, ci(SPL))
        ctx["kb"] = b.mod(t, nkb)
        t = b.div(t, nkb)
        ct = b.mod(t, n_ct)
        t = b.div(t, n_ct)
        ctx["h0"] = b.mul(b.mod(t, n_ht), ci(TP))
        if FWD:
            z0, z1 = c0, c1 if ONE else ci(3)
            dp = c0
        else:
            # centre first: outside-in order 0, Do-1, 1, Do-2, .. reversed
            j = b.sub(b.sub(p_Do, c1), b.div(t, n_ht))
            jh = b.lshr(j, c1)
            d = b.select(b.cmp_ne(b.land(j, c1), c0), b.sub(b.sub(p_Do, c1), jh), jh)
            z0 = b.smax(b.sub(ci(PAD), d), c0)
            z1 = b.smin(b.sub(b.add(p_Di, ci(PAD)), d), ci(3))
            dp = b.sub(d, ci(PAD))  # input plane of tap 0 (z0 brings it >= 0)
            ctx["d"] = d
        ctx["dp"] = dp
        hs, he = b.mul(z0, hpp), b.mul(z1, hpp)
        if SPL > 1:
            nt = b.lshr(b.add(b.sub(he, hs), c1), c1)
            lo = b.mul(b.div(b.mul(nt, piece), ci(SPL)), c2)
            hi = b.mul(b.div(b.mul(nt, b.add(piece, c1)), ci(SPL)), c2)
            he = b.smin(b.add(hs, hi), he)
            hs = b.add(hs, lo)
            ctx["piece"] = piece
        ctx["hs"], ctx["he"] = hs, he
        ctx["nch"] = b.lshr(b.add(b.sub(he, hs), c1), c1)
        if CHK:
            sl = [b.add(b.mul(ct, ci(4)), ci(i)) for i in range(4)]
            im = [b.div(g, nqc) for g in sl]
            ctx["sq"] = [b.mul(b.sub(g, b.mul(i, nqc)), ci(8)) for g, i in zip(sl, im)]
            ctx["sv"] = [b.cmp_lt(g, nsl) for g in sl]
        else:
            im = [b.div(ct, nqc)]
            ctx["w0"] = b.mul(b.sub(ct, b.mul(im[0], nqc)), ci(_TQ))
        # slot image -> input plane its taps count from, output plane
        if ONE:
            ctx["ia"] = ctx["io"] = im
        elif FWD:
            ns = [b.div(i, p_Do) for i in im]
            ctx["ia"] = [b.add(i, b.mul(n, c2)) for i, n in zip(im, ns)]
            ctx["io"] = im
        else:
            ctx["ia"] = [b.mul(i, p_Di) for i in im]
            ctx["io"] = [b.add(b.mul(i, p_Do), ctx["d"]) for i in im]
        return ctx

    # ---- LDS ------------------------------------------------------------------
    lds = b.smem_alloc(io_type, [1, _BUF_B], name_hint="in")  # both buffers
    lds_base = b.trunc(b.smem_addr_of(lds), I32)

    def sel4(vals, i: Value) -> Value:
        r = vals[0]
        for k in (1, 2, 3):
            r = b.select(b.cmp_eq(i, ci(k)), vals[k], r)
        return r

    # ---- input DMA ------------------------------------------------------------
    # main: lane l -> pixel column 8 * (wave % 4) + l / 8, slot l % 8, logical
    # granule (l % 8) ^ (l / 8); side: the halo columns.
    def dma_lanes(ctx) -> Tuple[Value, Value]:
        ln = opaque_lane()
        l8 = b.div(ln, ci(8))
        gran = b.xor(b.mod(ln, ci(8)), l8)
        in_c = b.cmp_lt(b.mul(gran, ci(8)), C) if ONE else None
        if CHK:
            col = b.add(b.sub(sel4(ctx["sq"], wq4), ci(PAD)), l8)
            ok = b.land(sel4(ctx["sv"], wq4), b.cmp_ult(col, p_Wi))
            lt = b.add(
                b.mul(sel4(ctx["ia"], wq4), pln_a),
                b.add(b.mul(col, px_a), b.mul(gran, ci(16))),
            )
            hs = b.div(l8, c2)
            hcol = b.add(b.sub(sel4(ctx["sq"], hs), ci(PAD - 8)), b.mod(l8, c2))
            sok = b.land(sel4(ctx["sv"], hs), b.cmp_ult(hcol, p_Wi))
            ls = b.add(
                b.mul(sel4(ctx["ia"], hs), pln_a),
                b.add(b.mul(hcol, px_a), b.mul(gran, ci(16))),
            )
            if ONE:
                ok, sok = b.land(ok, in_c), b.land(sok, in_c)
            return b.select(ok, lt, oob), b.select(sok, ls, oob)
        base = b.mul(ctx["ia"][0], pln_a)
        w0 = b.sub(ctx["w0"], ci(PAD))
        col = b.add(w0, b.add(b.mul(wq4, ci(8)), l8))
        lt = b.add(base, b.add(b.mul(col, px_a), b.mul(gran, ci(16))))
        l32 = b.div(ln, ci(32))
        scol = b.add(w0, b.add(ci(_TQ), l32))
        sgran = b.xor(b.div(b.mod(ln, ci(32)), ci(4)), l32)
        ls = b.add(
            b.add(base, b.mul(scol, px_a)),
            b.add(b.mul(sgran, ci(16)), b.mul(b.mod(ln, ci(4)), ci(4))),
        )
        ok, sok = b.cmp_ult(col, p_Wi), b.cmp_ult(scol, p_Wi)
        if ONE:
            ok = b.land(ok, in_c)
            sok = b.land(sok, b.cmp_lt(b.mul(sgran, ci(8)), C))
        return b.select(ok, lt, oob), b.select(sok, ls, oob)

    def dma_scalars(ctx, h: Value, buf: Value) -> Dict[str, Any]:
        """The scalars of the DMAs that stage the chunk at stream half ``h``."""
        z = b.add(
            b.select(b.cmp_ge(h, hpp), c1, c0),
            b.select(b.cmp_ge(h, b.mul(hpp, c2)), c1, c0),
        )
        cb = b.mul(b.sub(h, b.mul(z, hpp)), ci(2 * _HALF))
        q = {
            "h0": asm_s(
                b.select(ctx["valid"], b.sub(ctx["h0"], ci(PAD)), ci(-(1 << 20)))
            ),
            # wave-uniform, but LLVM 24 may compute it in a VGPR, which the "s"
            # operand of asm_s rejects
            "off": asm_s(
                b.readfirstlane(b.add(b.mul(b.add(ctx["dp"], z), pln_a), cb))
            ),
            "lds": asm_s(b.add(lds_base, buf)),
        }
        if C32:
            h1 = b.add(h, c1)
            q["cut"] = b.cmp_ge(h1, ctx["he"])  # no second half
            q["str"] = asm_s(  # the second half is the next plane's first
                b.select(b.cmp_eq(h1, b.mul(b.add(z, c1), hpp)), b.sub(pln_a, px_a), c0)
            )
        return q

    def half_voff(q, voff: Value, side: bool) -> Value:
        """``voff`` moved (or masked) for the lanes of the second half."""
        ln = opaque_lane()
        if side and not CHK:
            g = b.xor(b.div(b.mod(ln, ci(32)), ci(4)), b.div(ln, ci(32)))
        else:
            g = b.xor(b.mod(ln, ci(8)), b.div(ln, ci(8)))
        second = b.cmp_ge(g, ci(4))
        live = b.cmp_ne(voff, oob)
        v = b.add(voff, b.select(b.land(second, live), q["str"], c0))
        return b.select(b.land(second, q["cut"]), oob, v)

    def dma_u(u: int, q, lt: Value, ls: Value) -> None:
        side = u >= DMA_MAIN
        if not side:
            r = b.add(grp, ci(2 * u))
            real = b.cmp_lt(r, ci(TR)) if 2 * u + 1 >= TR else None
            dst = b.add(b.mul(r, ci(TC * _PX_B)), b.mul(wq4, ci(1024)))
        else:
            r = b.add(wave, ci(8 * (u - DMA_MAIN)))
            real = b.cmp_lt(r, ci(TR)) if 8 * (u - DMA_MAIN) + 7 >= TR else None
            dst = b.add(b.mul(r, ci(TC * _PX_B)), ci(_TQ * _PX_B))
            if real is not None:
                spare = TR * TC * _PX_B + (4096 if 2 * DMA_MAIN > TR else 0)
                dst = b.select(
                    real, dst, b.add(ci(spare), b.mul(b.sub(r, ci(TR)), ci(SIDE_B)))
                )
        h = b.add(q["h0"], r)
        rok = b.cmp_ult(h, p_Hi)
        if real is not None:
            rok = b.land(rok, real)
        voff = ls if side else lt
        if C32:
            voff = half_voff(q, voff, side)
        # a row outside the image reads zeros through a zero-size descriptor
        rsrc = b.buffer_rsrc(P["A"], b.select(rok, P["A_bytes"], c0))
        so = b.select(rok, b.add(b.mul(h, row_a), q["off"]), c0)
        insn = "buffer_load_dword" if side and not CHK else "buffer_load_dwordx4"
        # untracked (the explicit waits are the only ones); one wait state
        # between the M0 write and the LDS DMA that reads it
        b.inline_asm(
            f"s_mov_b32 m0, $3\n\ts_nop 0\n\t{insn} $0, $1, $2 offen lds",
            "v,s,s,s,~{m0},~{memory}",
            [voff, rsrc, b.readfirstlane(so), b.readfirstlane(b.add(q["lds"], dst))],
        )

    # ---- weights ----------------------------------------------------------------
    w_rsrc = b.buffer_rsrc(P["B"], P["B_bytes"])
    lane16 = b.mul(lane, ci(16))

    def w_base(ctx, h: Value) -> Value:
        return b.add(
            b.add(b.mul(ctx["kb"], kb_b), b.mul(h, ci(HALF_B))),
            b.mul(wk, ci(3 * KW * _TILE_B)),
        )

    def load_w(soff: Value) -> List[List[Value]]:
        """The 3 x KW A tiles at byte ``soff``. Untracked loads: they are only
        used after the step's explicit wait, and never carried through a loop
        (a register copy there would read them before they land)."""
        sg = [
            b.readfirstlane(b.add(soff, ci(4096 * i)))
            for i in range(ceil_div(3 * KW, 4))
        ]
        out = []
        for i in range(3 * KW):
            v = b.inline_asm(
                f"buffer_load_dwordx4 $0, $1, $2, $3 offen offset:{i % 4 * _TILE_B}",
                "=v,v,s,s",
                [lane16, w_rsrc, sg[i // 4]],
                I32X4,
            )
            out.append(b.vec_bitcast(v, LANE_VEC))
        return [out[r * KW : r * KW + KW] for r in range(3)]

    def load_step(wsoff: Value, s: int, hvs):
        return [load_w(b.add(wsoff, ci(hv * HALF_B + s * STEP_B))) for hv in hvs]

    # ---- LDS fragments: row wr * WP + t, column wq * 16 + s + lane % 16 ---------
    def read_in(buf: Value, s: int, half: int) -> List[Value]:
        ln = opaque_lane()
        l16, lhi = b.mod(ln, ci(16)), b.div(ln, ci(16))
        col = b.add(b.add(b.mul(wq, ci(16)), ci(s)), l16)
        if CHK and s > 0:
            j8 = b.mod(l16, ci(8))
            halo = b.add(
                b.add(b.mul(wq, ci(4)), b.mul(b.div(l16, ci(8)), c2)),
                b.add(j8, ci(32 + s - 8)),
            )
            col = b.select(b.cmp_lt(j8, ci(8 - s)), col, halo)
        gran = b.xor(b.add(ci(half * 4), lhi), b.mod(col, ci(8)))
        base = b.add(
            b.mul(b.add(b.mul(wr, ci(WP * TC)), col), ci(64)), b.mul(gran, ci(8))
        )
        base = b.add(base, b.lshr(buf, c1))
        return [
            b.smem_load_vN(lds, c0, b.add(base, ci(t * TC * 64)), dtype=io_type, n=8)
            for t in range(NIN)
        ]

    # ---- one chunk --------------------------------------------------------------
    def chunk(accs, cur, dctx, dh, lt, ls, wsoff, epi=None, hvs=(0, 1)):
        """One chunk from buffer ``cur``, its halves ``hvs``; stages the chunk
        at half ``dh`` of tile ``dctx`` into the other buffer."""
        accs = list(accs)
        for j in range(3):
            if j > 0:
                b.s_setprio(0)
                b.s_barrier_bare()
                b.sched_barrier(0)
            wf = load_step(wsoff, j, hvs)
            nd = max(0, min(DPS, DMA_N - j * DPS))
            if nd:
                q = dma_scalars(dctx, dh, b.sub(ci(_BUF_B), cur))
                for d in range(nd):
                    dma_u(j * DPS + d, q, lt, ls)
            fr = [read_in(cur, j, hv) for hv in hvs]
            b.s_waitcnt(vmcnt=nd, lgkmcnt=0)
            b.sched_barrier(0)
            b.s_setprio(1)
            b.s_barrier_bare()
            b.sched_barrier(0)

            def mm(pr, hv, r, k):
                i = pr * KW + k
                accs[i] = _mfma(
                    b, dtype, "16x16x32", wf[hv][r][k], fr[hv][pr + r], accs[i]
                )

            if epi is not None and j == 2:
                # rows finish one by one; row pr - 1's stores ride on row pr's
                # MFMAs
                store_row = epi()
                for pr in range(WP):
                    for hv in hvs:
                        for r in range(3):
                            for k in range(KW):
                                mm(pr, hv, r, k)
                    if pr > 0:
                        store_row(accs, pr - 1)
                        b.sched_barrier(0)
                store_row(accs, WP - 1)
                continue
            for hv in hvs:
                for r in range(3):
                    for k in range(KW):
                        for pr in range(WP):
                            mm(pr, hv, r, k)
        b.sched_barrier(0)
        b.s_waitcnt(vmcnt=STORES if epi is not None else 0)
        b.s_setprio(0)
        b.s_barrier_bare()
        b.sched_barrier(0)
        return accs

    # ---- epilogue -----------------------------------------------------------------
    i32x2 = VectorType(I32, 2)

    def _trunc(acc: Value) -> Value:
        if dtype == "bf16":
            return b.vec_trunc_f32_to_bf16(acc)
        return b.vec_trunc_f32_to_f16(acc)

    def epilogue(ctx):
        ln = opaque_lane()
        l16, lhi = b.mod(ln, ci(16)), b.div(ln, ci(16))
        d_rsrc = b.buffer_rsrc(P["D"], P["D_bytes"])
        if CHK:
            sa, sb = b.mul(wq, c2), b.add(b.mul(wq, c2), c1)
            up = b.cmp_ge(l16, ci(8))
            io, sq, sv = (
                b.select(up, sel4(ctx[k], sb), sel4(ctx[k], sa))
                for k in ("io", "sq", "sv")
            )
            col = b.add(sq, b.mod(l16, ci(8)))
            okc = b.land(sv, b.cmp_lt(col, p_Wo))
        else:
            io = ctx["io"][0]
            col = b.add(b.add(ctx["w0"], b.mul(wq, ci(16))), l16)
            okc = b.cmp_lt(col, p_Wo)
        row0 = b.add(ctx["h0"], b.mul(wr, ci(WP)))
        pix0 = b.add(b.add(b.mul(io, plno), b.mul(row0, rowo)), b.mul(col, pxo))
        kbase = b.add(b.mul(ctx["kb"], ci(TK)), b.mul(wk, ci(16 * KW)))
        q1, q2 = b.mod(lhi, c2), b.div(lhi, c2)

        def rowoff(pr: int, el: Value, size: int) -> Value:
            ok = b.land(okc, b.cmp_lt(b.add(row0, ci(pr)), p_Ho))
            e = b.add(b.add(pix0, b.mul(rowo, ci(pr))), el)
            return b.select(ok, b.mul(e, ci(size)), oob)

        # the 4 channels a lane holds of a 16-channel tile
        k4 = b.add(b.mul(q1, ci(8)), b.mul(q2, ci(4)))
        if SPL > 1:
            slab = b.mul(b.mul(ctx["piece"], b.mul(p_N, p_Do)), b.mul(plno, ci(4)))

            def store_part(accs, pr: int):
                for k in range(KW):
                    el = b.add(kbase, b.add(k4, ci(16 * k)))
                    off = rowoff(pr, el, 4)
                    if KS:  # K = 16: the tile's second K wave stores nothing
                        off = b.select(b.cmp_lt(el, K), off, oob)
                    b.buffer_store_vN_f32(d_rsrc, off, slab, accs[pr * KW + k], 4)

            return store_part
        if KS:

            def store_small(accs, pr: int):
                v = _trunc(accs[pr * KW])
                for j in range(4):
                    el = b.add(kbase, b.add(k4, ci(j)))
                    off = b.select(b.cmp_lt(el, K), rowoff(pr, el, 2), oob)
                    x = b.vec_pack([b.vec_extract(v, j)], io_type)
                    b.buffer_store_vN(d_rsrc, off, c0, x)

            return store_small
        k_pair = b.add(kbase, b.add(b.mul(q2, ci(16)), b.mul(q1, ci(8))))
        k_one = b.add(kbase, b.add(ci(32), k4))

        def store_row(accs, pr: int):
            da = b.vec_bitcast(_trunc(accs[pr * KW]), i32x2)
            db = b.vec_bitcast(_trunc(accs[pr * KW + 1]), i32x2)
            lo0, hi0 = b.permlane32_swap(b.vec_extract(da, 0), b.vec_extract(db, 0))
            lo1, hi1 = b.permlane32_swap(b.vec_extract(da, 1), b.vec_extract(db, 1))
            val = b.vec_bitcast(b.vec_pack([lo0, lo1, hi0, hi1], I32), LANE_VEC)
            _buf_store_vN(
                b, dtype, d_rsrc, rowoff(pr, k_pair, 2), c0, val, 4, cachepolicy=ST_AUX
            )
            if KW == 3:
                _buf_store_vN(
                    b,
                    dtype,
                    d_rsrc,
                    rowoff(pr, k_one, 2),
                    c0,
                    _trunc(accs[pr * KW + 2]),
                    2,
                    cachepolicy=ST_AUX,
                )

        return store_row

    # ---- prologue -------------------------------------------------------------------
    ctx0 = decode(slot_item(c0))
    lt0, ls0 = dma_lanes(ctx0)
    q0 = dma_scalars(ctx0, ctx0["hs"], c0)
    for u in range(DMA_N):
        dma_u(u, q0, lt0, ls0)
    b.s_waitcnt(vmcnt=0)
    b.s_barrier_bare()
    with b.scf_if(b.cmp_eq(grp, c1)):  # group 1 runs one barrier behind
        b.s_barrier_bare()
    b.sched_barrier(0)

    zero = b.zero_vec_f32(4)

    init = [("lt", lt0), ("ls", ls0), ("buf", c0)]
    tiles = b.scf_for_iter(
        c0, rounds, c1, init, iv_name="round", elide_trailing_barrier=False
    )
    flip = ci(_BUF_B)

    def one_tile(ctx, cn, lt, ls, cur) -> List[Value]:
        """A tile of a single chunk, which stages the next tile's."""
        lt_n, ls_n = dma_lanes(cn)
        zeros = [zero] * (WP * KW)
        wsoff = w_base(ctx, c0)
        chunk(zeros, cur, cn, c0, lt_n, ls_n, wsoff, epi=lambda: epilogue(ctx))
        return [lt_n, ls_n, b.sub(flip, cur)]

    def full_tile(ctx, cn, lt, ls, cur) -> List[Value]:
        hs, nch = ctx["hs"], ctx["nch"]
        wsoff = w_base(ctx, hs)
        zeros = [zero] * (WP * KW)
        accs = chunk(zeros, cur, ctx, b.add(hs, c2), lt, ls, wsoff)
        mid = b.scf_for_iter(
            c1,
            b.sub(nch, c1),
            c1,
            [(f"acc{i}", a) for i, a in enumerate(accs)] + [("mb", b.sub(flip, cur))],
            iv_name="ch",
            elide_trailing_barrier=False,
        )
        with mid as (ch, m):
            mb = m[WP * KW]
            nxt = b.add(b.add(hs, b.mul(ch, c2)), c2)
            ws = b.add(wsoff, b.mul(ch, ci(2 * HALF_B)))
            out = chunk(m[: WP * KW], mb, ctx, nxt, lt, ls, ws)
            b.scf_yield(*out, b.sub(flip, mb))
        accs, lb = list(mid.results[: WP * KW]), mid.results[WP * KW]
        lt_n, ls_n = dma_lanes(cn)
        ws = b.add(wsoff, b.mul(b.sub(nch, c1), ci(2 * HALF_B)))

        def last(hvs) -> None:
            """The last chunk: one half when the stream has an odd number of them."""
            chunk(
                accs,
                lb,
                cn,
                cn["hs"],
                lt_n,
                ls_n,
                ws,
                epi=lambda: epilogue(ctx),
                hvs=hvs,
            )

        if not C32:
            last((0, 1))
        elif FWD and SPL == 1:  # 3 x an odd number of halves
            last((0,))
        else:
            odd = b.cmp_ne(b.land(b.sub(ctx["he"], hs), c1), c0)
            with b.scf_if_else(odd) as (one, two):
                with one:
                    last((0,))
                with two:
                    last((0, 1))
        return [lt_n, ls_n, b.sub(flip, lb)]

    with tiles as (rnd, carried):
        ctx = decode(slot_item(rnd))
        cn = decode(slot_item(b.add(rnd, c1)))
        run = one_tile if ONE else full_tile
        b.scf_yield(*run(ctx, cn, *carried))
    b.s_setprio(0)
    with b.scf_if(b.cmp_eq(grp, c0)):  # balance the barrier count
        b.s_barrier_bare()
    return b.kernel
