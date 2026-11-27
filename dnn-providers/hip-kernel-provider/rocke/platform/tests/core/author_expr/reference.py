# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Live IR controls for the C++ GEMM, bias + ReLU GEMM, and row squared norm."""
from rocke import F16, F32, I32, IRBuilder, PtrType


def _build_gemm(b: IRBuilder, *, bias_relu: bool):
    fp16 = PtrType(F16, "global")
    fp32 = PtrType(F32, "global")
    a = b.param("A", fp16)
    weights = b.param("B", fp16)
    out = b.param("C", fp32)
    n = b.param("N", I32)
    k = b.param("K", I32)
    bias = b.param("Bias", fp32) if bias_relu else None
    ci = b.const_i32
    lane = b.thread_id_x()
    row0 = b.mul(b.block_id_y(), ci(32))
    col0 = b.mul(b.block_id_x(), ci(32))
    line = b.mod(lane, ci(32))
    half = b.div(lane, ci(32))
    frag = b.mul(half, ci(8))
    row = b.add(row0, line)
    col = b.add(col0, line)
    loop = b.scf_for_iter(ci(0), k, ci(16), [("acc", b.zero_vec_f32(16))],
                          iv_name="i", elide_trailing_barrier=False)
    with loop as (kt, (s,)):
        at = b.add(kt, frag)
        av = b.global_load_vN_f16(a, b.add(b.mul(row, k), at), 8, align=2)
        base = b.add(b.mul(at, n), col)
        bv = b.vec_pack([b.global_load_f16(weights, b.add(base, b.mul(ci(i), n)), align=2)
                         for i in range(8)], F16)
        b.scf_yield(b.mfma_f32_32x32x16_f16(av, bv, s))
    first = b.add(row0, b.mul(half, ci(4)))
    acc = loop.results[0]
    lanes = [b.vec_extract(acc, i) for i in range(16)]
    if bias is not None:
        offset = b.global_load(bias, col, F32, align=4)
        floor = b.const_f32(0.0)
        lanes = [b.fmax(b.fadd(x, offset), floor) for x in lanes]
    for g in range(4):
        base = b.add(b.mul(b.add(first, ci(8 * g)), n), col)
        for i in range(4):
            b.global_store(out, b.add(base, b.mul(ci(i), n)), lanes[4 * g + i], align=4)
    b.ret()


def gemm(b: IRBuilder):
    _build_gemm(b, bias_relu=False)


def gemm_bias_relu(b: IRBuilder):
    _build_gemm(b, bias_relu=True)


def energy(b: IRBuilder):
    ptr = PtrType(F32, "global")
    x = b.param("X", ptr)
    y = b.param("Y", ptr)
    row = b.add(b.mul(b.block_id_x(), b.const_i32(64)), b.thread_id_x())
    v = b.global_load_vN(x, b.mul(row, b.const_i32(4)), F32, 4)
    squares = []
    for i in range(4):
        t = b.vec_extract(v, i)
        squares.append(b.fmul(t, t))
    packed = b.vec_pack(squares, F32)
    total = b.vec_extract(packed, 0)
    for i in range(1, 4):
        total = b.fadd(total, b.vec_extract(packed, i))
    b.global_store(y, row, total)
    b.ret()


def check_parity(executable):
    import difflib
    import hashlib
    from itertools import islice
    from pathlib import Path
    import subprocess
    import sys
    import tempfile

    from rocke.core.ir_serialize import serialize

    sys.path.insert(0, str(Path(__file__).resolve().parent / "attention_ref"))
    from kernel_p1 import build_attn_p1
    from kernel_p2 import build_attn_p2

    kernels = []
    for fn in (gemm, gemm_bias_relu, energy):
        b = IRBuilder(fn.__name__)
        fn(b)
        kernels.append(b.kernel)
    kernels.extend((build_attn_p1(), build_attn_p2()))
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([Path(executable).resolve(), "--dump", tmp], check=True)
        for k in kernels:
            expected = serialize(k).encode()
            actual = (Path(tmp) / (k.name + ".ir")).read_bytes()
            if expected != actual:
                diff = difflib.unified_diff(expected.decode().splitlines(), actual.decode().splitlines(),
                                            fromfile="Python", tofile="C++", lineterm="")
                raise ValueError(f"{k.name}: serialized IR differs\n" + "\n".join(islice(diff, 40)))
            print(f"{k.name}: {hashlib.sha256(actual).hexdigest()} Python/C++ identical")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check Python/C++ serialized IR byte parity.")
    parser.add_argument("executable")
    check_parity(parser.parse_args().executable)
