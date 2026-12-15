# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Layout legs of the NCHW routes through the NHWC kernels (gfx950).

An NCHW wgrad served by an NHWC implicit-GEMM kernel pays per call: the ``X``
and ``dY`` transposes to NHWC, a memset of the 16-bit ``dW`` the split-K
atomics accumulate into, the GEMM, and the ``dW`` repack KYXC -> KCYX; an NCHW
dgrad served by the split-C direct dgrad pays the ``dY`` transpose, the ``W``
repack KCYX -> KYXC, the conv, its split-C fold and the ``dX`` transpose back.
On small and medium rows the separate launches cost more than their bytes.
This module fuses them (all default-off: only plans that name these kernels
use them, no existing label changes):

* :func:`build_route_tr8x2` -- the wgrad route's two input transposes
  (``[B][C][S] -> [B][S][C]``, ``S = H * W``) and the zeroing of the split-K
  ``dW`` in ONE launch (no memset launch);
* :func:`build_route_tr8wt` -- the fwd / dgrad routes' activation (``X`` /
  ``dY``) transpose and ``W`` repack KCYX -> KYXC in ONE launch;
* :func:`build_route_redt` -- the split-C fold of the direct dgrad's fp32
  workspace and the NCHW ``dX`` write in ONE launch (replaces the plan's own
  fold and the output transpose);
* :func:`build_route_tr8` / :func:`build_route_wt` -- the single-leg forms
  (a transpose + optional zeroing; a filter repack), used to check the legs.

Transposes move 8 x 8 element blocks in registers (16-byte loads and stores,
one wave per 64 x 64 tile, 8 lanes per 128-byte run on both sides; no LDS).
The ``edge`` binaries also take tensors whose channel count / map size is a
multiple of 8 but not of 64 (partial last tiles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from rocke.core.ir import BF16, F16, F32, I32, IRBuilder, KernelDef, PtrType
from rocke.helpers.spec import SignatureBuilder, ceil_div, kernel_name_join

_BLOCK = 256
_DTYPES = ("fp16", "bf16")


def _et(dtype: str):
    if dtype not in _DTYPES:
        raise ValueError(f"dtype {dtype!r}")
    return BF16 if dtype == "bf16" else F16


def _dt(dtype: str) -> str:
    return "bf16" if dtype == "bf16" else "f16"


# ---------------------------------------------------------------------------
# NCHW -> NHWC transpose (+ zero)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteTr8Spec:
    dtype: str = "fp16"
    edge: bool = False
    # unal: any channel count / map size. True: element-wise predicated 2-byte moves
    # (small tensors); "usv": channels % 8 == 0, any map size: whole 8 x 8 blocks with
    # 16-byte loads at 2-byte alignment, the row-end block element-wise ("us" = always
    # element-wise loads; "ucv": map size % 8 == 0, any channel count: 16-byte loads,
    # whole blocks store 16 bytes at 2-byte alignment, the last channel block element-wise)
    unal: object = False
    name: str = "conv_nchw_route_tr8"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, (self.unal if isinstance(self.unal, str) else "u") if self.unal else ("e" if self.edge else ""), "bf16" if self.dtype == "bf16" else "")

    @staticmethod
    def tiles(B: int, C: int, S: int) -> int:
        return B * ceil_div(C, 64) * ceil_div(S, 64)

    @classmethod
    def grid(cls, B: int, C: int, S: int, z_elems: int = 0) -> Tuple[int, int, int]:
        waves = max(cls.tiles(B, C, S), ceil_div(z_elems // 8, 64))
        return (ceil_div(waves, _BLOCK // 64), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def route_tr8_reason(C: int, S: int, edge: bool = False) -> Optional[str]:
    """Shapes the transposes serve: ``C % 64 == S % 64 == 0``, or with the
    ``edge`` binaries ``C % 8 == S % 8 == 0``."""
    m = 8 if edge else 64
    if C % m or S % m:
        return f"C % {m} and H * W % {m}"
    return None


def route_tr8_signature(spec: RouteTr8Spec) -> list:
    dt = _dt(spec.dtype)
    return (
        SignatureBuilder()
        .ptr("X", dt)
        .ptr("Y", dt)
        .ptr("Z", dt)
        .scalar("tiles", "i32")
        .scalar("C", "i32")
        .scalar("S", "i32")
        .scalar("z8", "i32")
        .build()
    )


def route_tr8_values(X, Y, Z, B: int, C: int, S: int, z_elems: int) -> dict:
    return {
        "X": int(X),
        "Y": int(Y),
        "Z": int(Z),
        "tiles": RouteTr8Spec.tiles(B, C, S),
        "C": C,
        "S": S,
        "z8": z_elems // 8,
    }


def build_route_tr8(spec: RouteTr8Spec, arch: str = "gfx950") -> KernelDef:
    """``Y[b][s][c] = X[b][c][s]``; one wave per 64 x 64 (c, s) tile, lane
    ``(lc, ls)`` = 8 x 8 elements (8 row loads of 16 bytes, 8 column stores
    of 16 bytes; 8 lanes cover 128 contiguous bytes on both sides)."""
    et = _et(spec.dtype)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    x = b.param("X", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    z = b.param("Z", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    tiles = b.param("tiles", I32)
    C = b.param("C", I32)
    S = b.param("S", I32)
    z8 = b.param("z8", I32)

    def ci(v):
        return b.const_i32(v)

    tid = b.thread_id_x()
    g = b.add(b.mul(b.block_id_x(), ci(_BLOCK)), tid)
    with b.scf_if(b.cmp_lt(g, z8)):
        b.global_store_vN(z, b.mul(g, ci(8)), b.zero_vec(et, 8), 8, align=16)
    tile = b.add(b.mul(b.block_id_x(), ci(_BLOCK // 64)), b.div(tid, ci(64)))
    with b.scf_if(b.cmp_lt(tile, tiles)):
        _emit_tr8_tile(b, et, x, y, tile, C, S, b.mod(tid, ci(64)), spec.edge or spec.unal, spec.unal)
    return b.kernel


def _emit_tr8_tile(b, et, x, y, tile, C, S, lane, edge: bool = False, unal: bool = False) -> None:
    """One wave: the 64 x 64 (c, s) tile ``tile`` of ``x [B][C][S]`` into
    ``y [B][S][C]``; lane ``(lc, ls)`` = 8 rows x 8 columns. ``edge``: the
    last tile along ``c`` / ``s`` may be partial (``C % 8 == S % 8 == 0``;
    a lane's 8 x 8 block is either whole or skipped)."""

    def ci(v):
        return b.const_i32(v)

    lc = b.mod(lane, ci(8))
    ls = b.div(lane, ci(8))
    st = b.div(b.add(S, ci(63)), ci(64)) if edge else b.div(S, ci(64))
    ct = b.div(b.add(C, ci(63)), ci(64)) if edge else b.div(C, ci(64))
    s_t = b.mod(tile, st)
    r = b.div(tile, st)
    c_t = b.mod(r, ct)
    bb = b.div(r, ct)
    c0 = b.add(b.mul(c_t, ci(64)), b.mul(lc, ci(8)))
    s0 = b.add(b.mul(s_t, ci(64)), b.mul(ls, ci(8)))

    def body():
        base = b.mul(bb, b.mul(C, S))
        src = b.add(b.add(base, b.mul(c0, S)), s0)
        rows = [b.global_load_vN(x, b.add(src, b.mul(ci(i), S)) if i else src, et, 8, align=16)
                for i in range(8)]
        dst = b.add(b.add(base, b.mul(s0, C)), c0)
        for j in range(8):
            col = b.vec_pack([b.vec_extract(rows[i], j) for i in range(8)], et)
            b.global_store_vN(y, b.add(dst, b.mul(ci(j), C)) if j else dst, col, 8, align=16)

    def body_unal():
        # any C / S: element-wise predicated 2-byte loads and stores (small tensors)
        base = b.mul(bb, b.mul(C, S))
        for i in range(8):
            c = b.add(c0, ci(i)) if i else c0
            for j in range(8):
                sj = b.add(s0, ci(j)) if j else s0
                ok = b.land(b.cmp_lt(c, C), b.cmp_lt(sj, S))
                with b.scf_if(ok):
                    v = b.global_load(x, b.add(base, b.add(b.mul(c, S), sj)), et, align=2)
                    b.global_store(y, b.add(base, b.add(b.mul(sj, C), c)), v, align=2)

    def body_us():
        # S unaligned, C % 8 == 0: clamped 2-byte loads along s, 16-byte stores along c
        base = b.mul(bb, b.mul(C, S))
        cols = []
        for j in range(8):
            sj = b.add(s0, ci(j)) if j else s0
            okj = b.cmp_lt(sj, S)
            vals = []
            for i in range(8):
                c = b.add(c0, ci(i)) if i else c0
                ok = b.land(okj, b.cmp_lt(c, C))
                idx = b.select(ok, b.add(base, b.add(b.mul(c, S), sj)), ci(0))
                vals.append(b.global_load(x, idx, et, align=2))
            cols.append((sj, okj, b.vec_pack(vals, et)))
        for sj, okj, col in cols:
            with b.scf_if(b.land(okj, b.cmp_lt(c0, C))):
                b.global_store_vN(y, b.add(base, b.add(b.mul(sj, C), c0)), col, 8, align=16)

    def body_usv():
        # S unaligned, C % 8 == 0, large maps: whole 8-column blocks use 16-byte loads at 2-byte
        # alignment (unaligned global access), the row-end block the clamped element path
        full = b.land(b.cmp_lt(c0, C), b.cmp_le(b.add(s0, ci(8)), S))
        with b.scf_if(full):
            base = b.mul(bb, b.mul(C, S))
            src = b.add(b.add(base, b.mul(c0, S)), s0)
            rows = [b.global_load_vN(x, b.add(src, b.mul(ci(i), S)) if i else src, et, 8, align=2)
                    for i in range(8)]
            dst = b.add(b.add(base, b.mul(s0, C)), c0)
            for j in range(8):
                col = b.vec_pack([b.vec_extract(rows[i], j) for i in range(8)], et)
                b.global_store_vN(y, b.add(dst, b.mul(ci(j), C)) if j else dst, col, 8, align=16)
        with b.scf_if(b.land(b.cmp_lt(c0, C), b.cmp_gt(b.add(s0, ci(8)), S))):
            body_us()

    def body_ucv():
        # C unaligned, S % 8 == 0 (an NHWC output with an odd map back to NCHW): 16-byte loads
        # along s; whole channel blocks store 16 bytes at 2-byte alignment, the last block element-wise
        base = b.mul(bb, b.mul(C, S))
        okb = b.cmp_lt(s0, S)
        with b.scf_if(b.land(okb, b.cmp_le(b.add(c0, ci(8)), C))):
            src = b.add(b.add(base, b.mul(c0, S)), s0)
            rows = [b.global_load_vN(x, b.add(src, b.mul(ci(i), S)) if i else src, et, 8, align=16)
                    for i in range(8)]
            dst = b.add(b.add(base, b.mul(s0, C)), c0)
            for j in range(8):
                col = b.vec_pack([b.vec_extract(rows[i], j) for i in range(8)], et)
                b.global_store_vN(y, b.add(dst, b.mul(ci(j), C)) if j else dst, col, 8, align=2)
        with b.scf_if(b.land(okb, b.land(b.cmp_lt(c0, C), b.cmp_gt(b.add(c0, ci(8)), C)))):
            for i in range(8):
                c = b.add(c0, ci(i)) if i else c0
                with b.scf_if(b.cmp_lt(c, C)):
                    v = b.global_load_vN(x, b.add(base, b.add(b.mul(c, S), s0)), et, 8, align=16)
                    for j in range(8):
                        b.global_store(y, b.add(base, b.add(b.mul(b.add(s0, ci(j)) if j else s0, C), c)),
                                       b.vec_extract(v, j), align=2)

    if unal == "ucv":
        body_ucv()
    elif unal == "usv":
        body_usv()
    elif unal == "us":
        body_us()
    elif unal:
        body_unal()
    elif edge:
        with b.scf_if(b.land(b.cmp_lt(c0, C), b.cmp_lt(s0, S))):
            body()
    else:
        body()


@dataclass(frozen=True)
class RouteTr8x2Spec:
    """Two NCHW -> NHWC transposes (the wgrad route's ``X`` and ``dY``) and
    the ``dW`` zeroing in ONE launch: waves ``[0, tiles1)`` take tensor 1,
    the next ``tiles2`` tensor 2 (wave-uniform branches)."""

    dtype: str = "fp16"
    edge: bool = False
    # unal: any channel count / map size. True: element-wise predicated 2-byte moves
    # (small tensors); "usv": channels % 8 == 0, any map size: whole 8 x 8 blocks with
    # 16-byte loads at 2-byte alignment, the row-end block element-wise ("us" = always
    # element-wise loads; "ucv": map size % 8 == 0, any channel count: 16-byte loads,
    # whole blocks store 16 bytes at 2-byte alignment, the last channel block element-wise)
    unal: object = False
    name: str = "conv_nchw_route_tr8x2"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, (self.unal if isinstance(self.unal, str) else "u") if self.unal else ("e" if self.edge else ""), "bf16" if self.dtype == "bf16" else "")

    @staticmethod
    def grid(tiles1: int, tiles2: int, z_elems: int = 0) -> Tuple[int, int, int]:
        waves = max(tiles1 + tiles2, ceil_div(z_elems // 8, 64))
        return (ceil_div(waves, _BLOCK // 64), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def route_tr8x2_signature(spec: RouteTr8x2Spec) -> list:
    dt = _dt(spec.dtype)
    sb = SignatureBuilder().ptr("X1", dt).ptr("Y1", dt).ptr("X2", dt).ptr("Y2", dt).ptr("Z", dt)
    for nm in ("tiles1", "C1", "S1", "tiles2", "C2", "S2", "z8"):
        sb = sb.scalar(nm, "i32")
    return sb.build()


def route_tr8x2_values(X1, Y1, BCS1, X2, Y2, BCS2, Z, z_elems: int) -> dict:
    """``BCS1`` / ``BCS2`` = ``(B, C, S)`` of the two NCHW tensors (each
    ``C % 64 == S % 64 == 0``, :func:`route_tr8_reason`)."""
    return {
        "X1": int(X1), "Y1": int(Y1), "X2": int(X2), "Y2": int(Y2), "Z": int(Z),
        "tiles1": RouteTr8Spec.tiles(*BCS1), "C1": BCS1[1], "S1": BCS1[2],
        "tiles2": RouteTr8Spec.tiles(*BCS2), "C2": BCS2[1], "S2": BCS2[2],
        "z8": z_elems // 8,
    }


def build_route_tr8x2(spec: RouteTr8x2Spec, arch: str = "gfx950") -> KernelDef:
    et = _et(spec.dtype)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    x1 = b.param("X1", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    y1 = b.param("Y1", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    x2 = b.param("X2", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    y2 = b.param("Y2", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    z = b.param("Z", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    t1 = b.param("tiles1", I32)
    C1 = b.param("C1", I32)
    S1 = b.param("S1", I32)
    t2 = b.param("tiles2", I32)
    C2 = b.param("C2", I32)
    S2 = b.param("S2", I32)
    z8 = b.param("z8", I32)

    def ci(v):
        return b.const_i32(v)

    tid = b.thread_id_x()
    g = b.add(b.mul(b.block_id_x(), ci(_BLOCK)), tid)
    with b.scf_if(b.cmp_lt(g, z8)):
        b.global_store_vN(z, b.mul(g, ci(8)), b.zero_vec(et, 8), 8, align=16)
    tile = b.add(b.mul(b.block_id_x(), ci(_BLOCK // 64)), b.div(tid, ci(64)))
    lane = b.mod(tid, ci(64))
    with b.scf_if(b.cmp_lt(tile, t1)):
        _emit_tr8_tile(b, et, x1, y1, tile, C1, S1, lane, spec.edge or spec.unal, spec.unal)
    tile2 = b.sub(tile, t1)
    with b.scf_if(b.land(b.cmp_ge(tile2, ci(0)), b.cmp_lt(tile2, t2))):
        _emit_tr8_tile(b, et, x2, y2, tile2, C2, S2, lane, spec.edge or spec.unal, spec.unal)
    return b.kernel


# ---------------------------------------------------------------------------
# Filter repack KYXC <-> KCYX in 8-channel blocks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteWtSpec:
    """``to_kcyx``: KYXC -> KCYX (wgrad dW out); else KCYX -> KYXC (dgrad W in)."""

    dtype: str = "fp16"
    YX: int = 9
    to_kcyx: bool = True
    name: str = "conv_nchw_route_wt"

    def kernel_name(self) -> str:
        return kernel_name_join(
            self.name,
            f"yx{self.YX}",
            "kcyx" if self.to_kcyx else "kyxc",
            "bf16" if self.dtype == "bf16" else "",
        )

    @staticmethod
    def grid(K: int, C: int) -> Tuple[int, int, int]:
        return (ceil_div(K * (C // 8), _BLOCK), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def route_wt_reason(C: int) -> Optional[str]:
    return "C % 8" if C % 8 else None


def route_wt_signature(spec: RouteWtSpec) -> list:
    dt = _dt(spec.dtype)
    return SignatureBuilder().ptr("A", dt).ptr("B", dt).scalar("n", "i32").scalar("C", "i32").build()


def route_wt_values(A, B, K: int, C: int) -> dict:
    return {"A": int(A), "B": int(B), "n": K * (C // 8), "C": C}


def build_route_wt(spec: RouteWtSpec, arch: str = "gfx950") -> KernelDef:
    """Thread ``g = k * C/8 + cb``: KCYX run ``[(k*C + 8cb) * YX, + 8 * YX)``
    <-> KYXC runs ``(k*YX + t) * C + 8cb`` (t < YX), 16-byte loads/stores."""
    et = _et(spec.dtype)
    YX = spec.YX
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    A = b.param("A", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    B = b.param("B", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    n = b.param("n", I32)
    C = b.param("C", I32)

    def ci(v):
        return b.const_i32(v)

    g = b.add(b.mul(b.block_id_x(), ci(_BLOCK)), b.thread_id_x())
    with b.scf_if(b.cmp_lt(g, n)):
        _emit_wt_block(b, et, A, B, g, C, YX, spec.to_kcyx)
    return b.kernel


def _emit_wt_block(b, et, A, B, g, C, YX: int, to_kcyx: bool) -> None:
    """Thread ``g = k * C/8 + cb`` of :func:`build_route_wt`."""

    def ci(v):
        return b.const_i32(v)

    cbn = b.div(C, ci(8))
    cb = b.mod(g, cbn)
    k = b.div(g, cbn)
    flat = b.mul(g, ci(8 * YX))  # KCYX run start = (k*C + 8cb) * YX
    kyxc = b.add(b.mul(b.mul(k, ci(YX)), C), b.mul(cb, ci(8)))  # (k*YX + 0) * C + 8cb
    if to_kcyx:
        runs = [b.global_load_vN(A, b.add(kyxc, b.mul(ci(t), C)) if t else kyxc, et, 8, align=16)
                for t in range(YX)]
        elems = [b.vec_extract(runs[t], i) for i in range(8) for t in range(YX)]
        for v in range(YX):
            b.global_store_vN(B, b.add(flat, ci(8 * v)) if v else flat,
                              b.vec_pack(elems[8 * v:8 * v + 8], et), 8, align=16)
    else:
        vecs = [b.global_load_vN(A, b.add(flat, ci(8 * v)) if v else flat, et, 8, align=16)
                for v in range(YX)]
        elems = [b.vec_extract(vecs[v], e) for v in range(YX) for e in range(8)]
        for t in range(YX):
            run = b.vec_pack([elems[i * YX + t] for i in range(8)], et)
            b.global_store_vN(B, b.add(kyxc, b.mul(ci(t), C)) if t else kyxc, run, 8, align=16)


@dataclass(frozen=True)
class RouteTr8WtSpec:
    """The dgrad route's two input legs in ONE launch: ``dY`` NCHW -> NHWC
    (waves ``[0, tiles)``) and ``W`` KCYX -> KYXC (``YX`` baked; the next
    ``ceil(K * C/8 / 64)`` waves, one 8-channel block per thread)."""

    dtype: str = "bf16"
    YX: int = 9
    edge: bool = False
    unal: object = False
    name: str = "conv_nchw_route_tr8wt"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, f"yx{self.YX}", (self.unal if isinstance(self.unal, str) else "u") if self.unal else ("e" if self.edge else ""),
                                "bf16" if self.dtype == "bf16" else "")

    @staticmethod
    def grid(tiles: int, K: int, C: int) -> Tuple[int, int, int]:
        waves = tiles + ceil_div(K * (C // 8), 64)
        return (ceil_div(waves, _BLOCK // 64), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def route_tr8wt_signature(spec: RouteTr8WtSpec) -> list:
    dt = _dt(spec.dtype)
    sb = SignatureBuilder().ptr("X", dt).ptr("Y", dt).ptr("A", dt).ptr("B", dt)
    for nm in ("tiles", "C", "S", "nw", "Cw"):
        sb = sb.scalar(nm, "i32")
    return sb.build()


def route_tr8wt_values(X, Y, BCS, A, B, K: int, Cw: int) -> dict:
    return {
        "X": int(X), "Y": int(Y), "A": int(A), "B": int(B),
        "tiles": RouteTr8Spec.tiles(*BCS), "C": BCS[1], "S": BCS[2],
        "nw": K * (Cw // 8), "Cw": Cw,
    }


def build_route_tr8wt(spec: RouteTr8WtSpec, arch: str = "gfx950") -> KernelDef:
    et = _et(spec.dtype)
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    x = b.param("X", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    A = b.param("A", PtrType(et, "global"), noalias=True, readonly=True, align=16)
    B = b.param("B", PtrType(et, "global"), noalias=True, writeonly=True, align=16)
    tiles = b.param("tiles", I32)
    C = b.param("C", I32)
    S = b.param("S", I32)
    nw = b.param("nw", I32)
    Cw = b.param("Cw", I32)

    def ci(v):
        return b.const_i32(v)

    tid = b.thread_id_x()
    wave = b.add(b.mul(b.block_id_x(), ci(_BLOCK // 64)), b.div(tid, ci(64)))
    lane = b.mod(tid, ci(64))
    with b.scf_if(b.cmp_lt(wave, tiles)):
        _emit_tr8_tile(b, et, x, y, wave, C, S, lane, spec.edge or spec.unal, spec.unal)
    g2 = b.add(b.mul(b.sub(wave, tiles), ci(64)), lane)
    with b.scf_if(b.land(b.cmp_ge(g2, ci(0)), b.cmp_lt(g2, nw))):
        _emit_wt_block(b, et, A, B, g2, Cw, spec.YX, False)
    return b.kernel


# ---------------------------------------------------------------------------
# split-C fold + NHWC -> NCHW in one pass (dgrad route output leg)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteRedTSpec:
    """Folds the ``split`` fp32 slabs of a packed ``[split][B][S][C]``
    workspace (a split-C direct conv's partial sums, ``S = H * W``) and
    writes the 16-bit result NCHW ``[B][C][S]`` -- the fold and the output
    transpose of the dgrad route in one launch. One wave per ``8 * px`` x 64
    (pixel, channel) tile, lane = ``px`` pixels x 8 channels (``px`` 2 puts a
    small map on four times the waves of ``px`` 8)."""

    dtype: str = "bf16"
    split: int = 4
    px: int = 2
    edge: bool = False  # partial last tiles (C % 8 == S % px == 0)
    name: str = "conv_nchw_route_redt"

    def kernel_name(self) -> str:
        return kernel_name_join(self.name, f"sc{self.split}", f"px{self.px}" if self.px != 2 else "",
                                "e" if self.edge else "", "bf16" if self.dtype == "bf16" else "")

    def tiles(self, B: int, C: int, S: int) -> int:
        return B * ceil_div(C, 64) * ceil_div(S, 8 * self.px)

    def grid(self, B: int, C: int, S: int) -> Tuple[int, int, int]:
        return (ceil_div(self.tiles(B, C, S), _BLOCK // 64), 1, 1)

    @staticmethod
    def block() -> Tuple[int, int, int]:
        return (_BLOCK, 1, 1)


def route_redt_signature(spec: RouteRedTSpec) -> list:
    dt = _dt(spec.dtype)
    sb = SignatureBuilder().ptr("WS", "f32").ptr("Y", dt)
    for nm in ("tiles", "C", "S", "slab"):
        sb = sb.scalar(nm, "i32")
    return sb.build()


def route_redt_values(WS, Y, spec: RouteRedTSpec, B: int, C: int, S: int) -> dict:
    return {"WS": int(WS), "Y": int(Y), "tiles": spec.tiles(B, C, S), "C": C, "S": S, "slab": B * S * C}


def build_route_redt(spec: RouteRedTSpec, arch: str = "gfx950") -> KernelDef:
    et = _et(spec.dtype)
    PX = spec.px
    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = _BLOCK
    ws = b.param("WS", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    y = b.param("Y", PtrType(et, "global"), noalias=True, writeonly=True, align=2 * PX)
    tiles = b.param("tiles", I32)
    C = b.param("C", I32)
    S = b.param("S", I32)
    slab = b.param("slab", I32)

    def ci(v):
        return b.const_i32(v)

    tid = b.thread_id_x()
    tile = b.add(b.mul(b.block_id_x(), ci(_BLOCK // 64)), b.div(tid, ci(64)))
    with b.scf_if(b.cmp_lt(tile, tiles)):
        lane = b.mod(tid, ci(64))
        lc = b.mod(lane, ci(8))
        ls = b.div(lane, ci(8))
        st = b.div(b.add(S, ci(8 * PX - 1)), ci(8 * PX)) if spec.edge else b.div(S, ci(8 * PX))
        ct = b.div(b.add(C, ci(63)), ci(64)) if spec.edge else b.div(C, ci(64))
        s_t = b.mod(tile, st)
        r = b.div(tile, st)
        c_t = b.mod(r, ct)
        bb = b.div(r, ct)
        c0 = b.add(b.mul(c_t, ci(64)), b.mul(lc, ci(8)))
        s0 = b.add(b.mul(s_t, ci(8 * PX)), b.mul(ls, ci(PX)))
        _redt_body(b, et, spec, ws, y, C, S, slab, bb, c0, s0)
    return b.kernel


def _redt_body(b, et, spec, ws, y, C, S, slab, bb, c0, s0) -> None:
    PX = spec.px

    def ci(v):
        return b.const_i32(v)

    def body():
        base = b.mul(bb, b.mul(C, S))
        src = b.add(b.add(base, b.mul(s0, C)), c0)  # NHWC element (b, s0, c0)
        sums = []
        for i in range(PX):
            row = b.add(src, b.mul(ci(i), C)) if i else src
            acc = None
            for sl in range(spec.split):
                o = b.add(row, b.mul(ci(sl), slab)) if sl else row
                lo = b.global_load_vN(ws, o, F32, 4, align=16)
                hi = b.global_load_vN(ws, b.add(o, ci(4)), F32, 4, align=16)
                v = b.vec_concat(lo, hi)
                acc = v if acc is None else b.vector_add(acc, v)
            sums.append(acc)
        dst = b.add(b.add(base, b.mul(c0, S)), s0)  # NCHW element (b, c0, s0)
        for j in range(8):
            col = b.vec_pack([b.vec_extract(sums[i], j) for i in range(PX)], F32)
            out = b.vec_trunc_f32_to_bf16(col) if spec.dtype == "bf16" else b.vec_trunc_f32_to_f16(col)
            b.global_store_vN(y, b.add(dst, b.mul(ci(j), S)) if j else dst, out, PX, align=2 * PX)

    if spec.edge:
        with b.scf_if(b.land(b.cmp_lt(c0, C), b.cmp_lt(s0, S))):
            body()
    else:
        body()
