# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 FP8 block-scale GEMM, data-parallel + stream-K hybrid on the pp8 body of :mod:`.gemm`.

Work-groups [0, dp) run whole 256 x 256 tiles (dp = the whole waves of tiles, ``cus`` work-groups per wave); the
tiles of the partial last wave are split along K into ``sk`` slices that run as separate work-groups (dp + sk j + s:
slice s of tail tile j), so the last wave is ``sk`` times shorter and fuller. Each slice stores its fp32 partial to a
workspace; the slice that arrives last (counter atomic) sums the ``sk`` partials in slice order 0..sk-1 and stores C
(deterministic run to run; the per-element K summation is split, so the tail tiles are not bitwise equal to the
single-pass kernel, only within tolerance). Kernel arguments: ``a, b, c, sa, sb, M, ws, cnt`` (``cnt`` zeroed once,
self-resetting).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from typing import Tuple

from rocke.core.ir import F32, I8, I32, IRBuilder, KernelDef, PtrType

from .gemm import TILE_M, TILE_N, Fp8BsSpec, _PP8, validate_spec


@dataclass(frozen=True)
class HybSpec:
    fp8: Tuple[Tuple[str, object], ...]
    sk: int = 2
    cus: int = 256

    @staticmethod
    def make(sk: int = 2, cus: int = 256, **fp8) -> "HybSpec":
        return HybSpec(tuple(sorted(fp8.items())), sk, cus)

    def base(self) -> Fp8BsSpec:
        d = dict(self.fp8)
        d.setdefault("past_k_zero", 1)
        return Fp8BsSpec(**d)


def validate_hyb(spec: HybSpec) -> Tuple[bool, str]:
    base = spec.base()
    ok, why = validate_spec(base)
    if not ok:
        return ok, why
    if base.splitk != 1 or base.persist or base.half_m or base.tail != "none" or base.merge != "none" \
            or base.epi != "lds" or base.scale_mode != "fp32":
        return False, "hyb: full-tile pp8 base (no split-K / persist / half_m / tail / merge), LDS epilogue, fp32"
    if spec.sk not in (2, 3, 4, 6, 8):
        return False, "sk in 2, 3, 4, 6, 8"
    if (base.k // 128) % (2 * spec.sk):
        return False, "every slice needs an even number of 128-K tiles"
    return True, ""


def hyb_kernel_name(spec: HybSpec) -> str:
    h = hashlib.sha1(json.dumps([list(spec.fp8), spec.sk, spec.cus], default=str).encode()).hexdigest()[:10]
    b = spec.base()
    return f"rocke_fp8bs_hyb_n{b.n}_k{b.k}_{'ps' if b.preshuffle_b else 'pl'}_{h}"


def hyb_split(spec: HybSpec, m: int) -> Tuple[int, int]:
    """(data-parallel work-groups, tail tiles)."""
    b = spec.base()
    tn = TILE_N
    t = (-(-m // TILE_M)) * (-(-b.n // tn))
    dp = (t // spec.cus) * spec.cus
    return dp, t - dp


def hyb_grid(spec: HybSpec, m: int) -> int:
    dp, tl = hyb_split(spec, m)
    return dp + spec.sk * tl


def hyb_workspace(spec: HybSpec, m: int) -> Tuple[int, int]:
    _, tl = hyb_split(spec, m)
    return max(1, tl) * spec.sk * TILE_M * TILE_N * 4, max(1, tl) * 4


def build_hyb_gemm(spec: HybSpec) -> KernelDef:
    ok, why = validate_hyb(spec)
    if not ok:
        raise ValueError(f"invalid HybSpec: {why}")
    base = spec.base()
    top = _PP8(base)
    b = IRBuilder(hyb_kernel_name(spec))
    top.b = b
    k = b.kernel
    k.attrs["max_workgroup_size"] = 512
    k.attrs["waves_per_eu"] = 2
    pa = b.param("a", PtrType(I8, "global"))
    pb = b.param("b", PtrType(I8, "global"))
    pc = b.param("c", PtrType(top.out_t, "global"))
    psa = b.param("sa", PtrType(F32, "global"))
    psb = b.param("sb", PtrType(F32, "global"))
    M = b.param("M", I32)
    p_ws = b.param("ws", PtrType(F32, "global"))
    p_cnt = b.param("cnt", PtrType(I32, "global"))
    c = b.const_i32
    s = b.to_sgpr_u32
    npm = s(b.div(b.add(M, c(TILE_M - 1)), c(TILE_M)))
    npn_i = -(-base.n // TILE_N)
    t = s(b.mul(npm, c(npn_i)))
    dp = s(b.mul(b.div(t, c(spec.cus)), c(spec.cus)))
    bid = s(b.block_id_x())
    shared = dict(pa=pa, pb=pb, pc=pc, psa=psa, psb=psb, M=M)
    with b.scf_if(b.cmp_lt(bid, dp)):
        full = _PP8(base)
        full.b = b
        for nm, v in shared.items():
            setattr(full, nm, v)
        full.grid_override = dp
        full._setup()
        full._prologue()
        full._mainloop()
        full._drain()
        full._epilogue()
    with b.scf_if(b.cmp_ge(bid, dp)):
        sk = _PP8(replace(base, splitk=spec.sk))
        sk.b = b
        for nm, v in shared.items():
            setattr(sk, nm, v)
        sk.p_ws, sk.p_cnt = p_ws, p_cnt
        j = s(b.sub(bid, dp))
        jt = s(b.div(j, c(spec.sk)))
        sk.split = s(b.mod(j, c(spec.sk)))
        sk.tile_id = jt
        tile = s(b.add(dp, jt))
        g = int(top.p["group_m"])
        if g == 1:
            pm = s(b.div(tile, c(npn_i)))
            pn = s(b.mod(tile, c(npn_i)))
        else:
            nig = c(g * npn_i)
            gid = s(b.div(tile, nig))
            first = s(b.mul(gid, c(g)))
            rem = s(b.sub(npm, first))
            gsm = s(b.select(b.cmp_lt(rem, c(g)), rem, c(g)))
            r = s(b.mod(tile, nig))
            pm = s(b.add(first, b.mod(r, gsm)))
            pn = s(b.div(r, gsm))
        sk.pid_override = (pm, pn)
        sk._setup()
        sk._prologue()
        sk._mainloop()
        sk._drain()
        last = sk._splitk_fixup()
        with b.scf_if(last):
            sk._splitk_reduce()
            sk._epilogue()
    b.ret()
    return k
