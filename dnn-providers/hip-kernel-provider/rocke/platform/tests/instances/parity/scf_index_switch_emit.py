# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Native Python/C parity for ``scf_index_switch``.

Config index = case * len(ARCHES) + arch_index, with CASES below.
- "select": a switch on ``lane % 3`` with two cases and a default yields an f32
  (case 0 loads ``X[lane]``, case 1 and the default yield constants); the result
  is stored.
- "void": a switch without results and without a default, on ``lane % 2``; each
  case stores its own constant.
- "loop": a switch inside a loop carrying an i32 sum; the index is the loop counter
  (0..3), case 1 yields 1, case 2 yields 10, and the default yields the counter.
  The switch's result joins the sum.
"""

from rocke.core.ir import F32, I32, IRBuilder, PtrType

from _emit_common import run_emit

ARCHES = ("gfx942", "gfx950", "gfx1201")
CASES = ("select", "void", "loop")


def build_select(b: IRBuilder) -> None:
    x = b.param("X", PtrType(F32, "global"))
    y = b.param("Y", PtrType(F32, "global"))
    lane = b.thread_id_x()
    sw = b.scf_index_switch(
        b.mod(lane, b.const_i32(3)), 2, result_types=[F32], default=True
    )
    with sw as cases:
        with cases[0]:
            b.scf_yield(b.global_load(x, lane, F32))
        with cases[1]:
            b.scf_yield(b.const_f32(2.5))
        with cases[2]:
            b.scf_yield(b.const_f32(-1.0))
    b.global_store(y, lane, sw.results[0])
    b.ret()


def build_void(b: IRBuilder) -> None:
    z = b.param("Z", PtrType(I32, "global"))
    lane = b.thread_id_x()
    sw = b.scf_index_switch(b.mod(lane, b.const_i32(2)), 2)
    with sw as cases:
        with cases[0]:
            b.global_store(z, lane, b.const_i32(1))
        with cases[1]:
            b.global_store(z, lane, b.const_i32(2))
    b.ret()


def build_loop(b: IRBuilder) -> None:
    w = b.param("W", PtrType(I32, "global"))
    lane = b.thread_id_x()
    loop = b.scf_for_iter(
        b.const_i32(0), b.const_i32(4), b.const_i32(1), [("acc", b.const_i32(0))]
    )
    with loop as (k, (acc,)):
        sw = b.scf_index_switch(k, 2, result_types=[I32], default=True)
        with sw as cases:
            with cases[0]:
                b.scf_yield(b.const_i32(1))
            with cases[1]:
                b.scf_yield(b.const_i32(10))
            with cases[2]:
                b.scf_yield(k)
        b.scf_yield(b.add(acc, sw.results[0]))
    b.global_store(w, lane, loop.results[0])
    b.ret()


def _spec(idx):
    if not 0 <= idx < len(CASES) * len(ARCHES):
        raise SystemExit(f"unknown config index {idx}")
    return CASES[idx // len(ARCHES)], ARCHES[idx % len(ARCHES)]


def _build(spec, *, arch):
    b = IRBuilder("scf_index_switch")
    b.kernel.attrs["max_workgroup_size"] = 64
    {"select": build_select, "void": build_void, "loop": build_loop}[spec](b)
    return b.kernel


def main() -> int:
    return run_emit(_spec, _build)


if __name__ == "__main__":
    raise SystemExit(main())
