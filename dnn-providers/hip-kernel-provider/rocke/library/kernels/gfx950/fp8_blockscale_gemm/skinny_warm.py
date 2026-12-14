# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Skinny kernel (:mod:`.skinny`) with a cache warm-up ("touch") phase.

Right after setup every wave issues one dword load per 128-byte line of the operand bytes its work-group will read:
- ``warm`` 1: its B rows and a 1 / waves share of the work-group's A rows;
- ``warm`` 2: B only;
- ``warm`` 3: A only.
All the cold DRAM misses of the K loop then overlap in one batch instead of one dependent miss per K tile; the loop
reads lines that are already in L2 / MALL. The loaded values stay live until the end of the kernel, where they are
OR-ed into one store at an out-of-range offset, which the hardware drops. So the loads are never dead code, and their
registers are never reused while a load is in flight.

At most ``cap`` loads per lane (from the start of the region): bandwidth-bound shapes warm only a prefix. The results
are bitwise identical to the base kernel; only the timing changes.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import List

from rocke.core.ir import I32, KernelDef, Value

from .skinny import SkinnySpec, _Skinny, skinny_name, validate_skinny

LINE = 128


@dataclass(frozen=True)
class SkinnyWSpec:
    base: SkinnySpec
    warm: int = 1
    cap: int = 32
    stride: int = 128  # bytes between the touches of one lane: 128 (every line) | 65536 (one per 64 KiB page: TLB)


def validate_skinny_warm(spec: SkinnyWSpec):
    ok, why = validate_skinny(spec.base)
    if not ok:
        return ok, why
    if spec.warm not in (0, 1, 2, 3):
        return False, "warm in 0..3"
    if spec.cap not in (8, 16, 32, 48):
        return False, "cap in 8, 16, 32, 48"
    if spec.stride not in (128, 65536):
        return False, "stride 128 | 65536"
    if spec.base.splitk != 1:
        return False, "warm: split-K kernels read a K slice of every row (not one contiguous region)"
    return True, ""


def skinny_warm_name(spec: SkinnyWSpec) -> str:
    return f"{skinny_name(spec.base)}_w{spec.warm}c{spec.cap}" + ("" if spec.stride == 128 else f"s{spec.stride}")


def spec_dict(spec: SkinnyWSpec) -> dict:
    d = {f.name: getattr(spec.base, f.name) for f in fields(spec.base)}
    d.update(warm=spec.warm, cap=spec.cap, stride=spec.stride)
    return d


def from_dict(d: dict) -> SkinnyWSpec:
    d = dict(d)
    warm, cap, stride = d.pop("warm"), d.pop("cap", 32), d.pop("stride", 128)
    return SkinnyWSpec(SkinnySpec(**d), warm, cap, stride)


class _SkinnyW(_Skinny):
    def __init__(self, wspec: SkinnyWSpec):
        super().__init__(wspec.base)
        self.wspec = wspec
        self.b.kernel.name = skinny_warm_name(wspec)
        self._touch: List[Value] = []

    def _setup(self) -> None:
        super()._setup()
        w, spec = self.wspec.warm, self.spec
        if not w:
            return
        b, c = self.b, self.c32
        lane_off = b.mul(self.lane, c(self.wspec.stride))
        step = 64 * self.wspec.stride
        left = self.wspec.cap
        if w in (1, 2):
            nb = 16 * spec.nt * self.K
            rs = b.buffer_rsrc(self.b_base, self.b_nrec)
            for i in range(min(-(-nb // step), left)):
                self._touch.append(b.buffer_load_vN(rs, b.add(lane_off, c(i * step)), c(0), I32, 1))
            left -= min(-(-nb // step), left)
        if w in (1, 3) and left > 0:
            nw = spec.waves * spec.kw * spec.wm
            na = 16 * spec.mt * self.K
            chunks = -(-na // step)
            per = -(-chunks // nw)
            rs = b.buffer_rsrc(self.a_base, self.a_nrec)
            wv = self.s(b.lshr(b.thread_id_x(), c(6))) if nw > 1 else c(0)
            wbase = b.add(lane_off, b.mul(wv, c(step)))
            for i in range(min(per, left)):
                self._touch.append(b.buffer_load_vN(rs, b.add(wbase, c(i * nw * step)), c(0), I32, 1))

    def build(self) -> KernelDef:
        b = self.b
        orig_ret = b.ret

        def ret():
            if self._touch:
                acc = b.vec_extract(self._touch[0], 0)
                for v in self._touch[1:]:
                    acc = b.lor(acc, b.vec_extract(v, 0))
                b.buffer_store_vN(self.c_rsrc, self.c32(0x7FFFFFF0), self.c32(0), b.vec_pack([acc], I32))
            orig_ret()

        b.ret = ret
        return super().build()


def build_skinny_warm(spec: SkinnyWSpec) -> KernelDef:
    ok, why = validate_skinny_warm(spec)
    if not ok:
        raise ValueError(f"invalid SkinnyWSpec: {why}")
    return _SkinnyW(spec).build()
