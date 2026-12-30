#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/inline_asm_rsrc_emit.py -- Python reference emitter for a
# buffer resource passed to inline asm.
#
# tile.buffer_rsrc is typed <4 x i32> in the IR and lowers to the
# `ptr addrspace(8)` that make.buffer.rsrc returns, so an inline-asm operand
# that is a resource must take the LLVM type (`ptr addrspace(8) %rsrc`), while
# any other <4 x i32> operand keeps its own. Each config is one asm buffer
# load, byte-compared against inline_asm_rsrc_emit.c: one resource; two
# resources and a plain <4 x i32> beside them; a resource sized by a kernarg.
from rocke.core.ir import F32, I32, IRBuilder, KernelDef, PtrType

from _emit_common import run_emit

# (resources, plain <4 x i32> operand?, kernarg size?, arch)
CONFIGS = [
    (1, False, False, "gfx942"),
    (2, True, False, "gfx950"),
    (1, False, True, "gfx950"),
]

_LOAD = "buffer_load_dword $0, $1, $2, 0 offen"


def _spec(idx: int):
    if not 0 <= idx < len(CONFIGS):
        raise SystemExit(f"unknown config index {idx}")
    return CONFIGS[idx][:3], CONFIGS[idx][3]


def _build(spec, *, arch: str = "gfx950") -> KernelDef:
    n_rsrc, plain, kernarg_size = spec
    b = IRBuilder("inline_asm_rsrc")
    b.kernel.attrs["max_workgroup_size"] = 64
    src = b.param("S", PtrType(F32, "global"), noalias=True, readonly=True, align=16)
    dst = b.param("D", PtrType(F32, "global"), noalias=True, align=16)
    nbytes = b.param("n_bytes", I32) if kernarg_size else b.const_i32(256)
    rsrc = b.buffer_rsrc(src, nbytes)
    tid = b.thread_id_x()
    voff = b.mul(tid, b.const_i32(4))
    v = b.inline_asm(_LOAD, "=v,v,s,~{memory}", [voff, rsrc], I32)
    if n_rsrc == 2:
        out = b.buffer_rsrc(dst, nbytes)
        ops = [v, voff, out]
        constraints = "v,v,s"
        template = "buffer_store_dword $0, $1, $2, 0 offen"
        if plain:
            ops.append(b.zero_vec(I32, 4))
            constraints += ",s"
            template += " ; $3"
        b.inline_asm(template, constraints + ",~{memory}", ops)
    else:
        b.global_store_vN(dst, voff, b.bitcast(v, F32), 1)
    b.ret()
    return b.kernel


def main() -> int:
    return run_emit(
        _spec,
        _build,
        usage="usage: inline_asm_rsrc_emit.py <config_index> [ll|ir|verify]\n",
    )


if __name__ == "__main__":
    raise SystemExit(main())
