# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compile native-authored LLVM IR with COMGR and check all five kernels on gfx950."""
import argparse
import ctypes
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from rocke.core.arch import base_arch_from_target_id, compiler_target_from_target_id
from rocke.runtime.comgr import build_hsaco_from_llvm_ir, comgr_child_env
from rocke.runtime.hip_module import Runtime, get_device_target_id
from rocke.runtime.host_buffers import as_u8_buffer


def launch(rt, fn, args, output, grid, block):
    # Upload the NaN-filled output too: an unwritten lane must not pass as zero.
    with ExitStack() as buffers:
        params = []
        for arg in args:
            if isinstance(arg, np.ndarray):
                ptr = rt.alloc(arg.nbytes)
                buffers.callback(rt.free, ptr)
                rt.memcpy_h2d(ptr, as_u8_buffer(arg), arg.nbytes)
                params.append(ctypes.c_void_p(ptr))
            else:
                params.append(ctypes.c_int32(arg))
        rt.launch_kernelparams(fn, grid, (block, 1, 1), params)
        rt.sync()
        arr = args[output]
        rt.memcpy_d2h(as_u8_buffer(arr), params[output].value, arr.nbytes)


def numbers(shape, seed):
    i = np.arange(np.prod(shape)).reshape(shape)
    return ((i * 13 + (i // 7) * 3 + seed) % 5) - 2


def check_gemm(rt, fn, fused):
    for m, n, k in ((32, 32, 16), (64, 96, 80)):
        a = numbers((m, k), 1).astype(np.float16)
        b = numbers((k, n), 4).astype(np.float16)
        out = np.full((m, n), np.nan, np.float32)
        args = [a, b, out, n, k]
        expected = (a.astype(np.int32) @ b.astype(np.int32)).astype(np.float32)
        if fused:
            bias = ((2 * np.arange(n) + 1 - n) * 0.125).astype(np.float32)
            args.append(bias)
            expected = np.maximum(0, expected + bias)
            if not 0 < np.count_nonzero(expected) < expected.size:
                raise ValueError("fixture must exercise both ReLU branches")
        launch(rt, fn, args, 2, (n // 32, m // 32, 1), 64)
        np.testing.assert_array_equal(out, expected)
        print(f"GEMM{' bias + ReLU' if fused else ''}: {m=} {n=} {k=} all outputs exact")


def check_energy(rt, fn):
    for rows in (64, 320):
        x = (numbers((rows, 4), 3) * 0.25).astype(np.float32)
        out = np.full(rows, np.nan, np.float32)
        launch(rt, fn, [x, out], 1, (rows // 64, 1, 1), 64)
        np.testing.assert_array_equal(out, (x * x).sum(axis=1))
        print(f"energy: {rows=} all outputs exact")


def check_attention(rt, kernels, inputs):
    rng = np.random.default_rng(3549)
    shapes = (("one_tile", 128, 32), ("several_tiles", 384, 160)) if inputs is None else (
        ("small", 256, 256), ("bench", 4096, 4096))
    for shape, sq, sk in shapes:
        q, k, v = [rng.normal(size=(rows, 64)).astype("<f2") if inputs is None else
                   np.fromfile(inputs / f"{key}_{shape}.bin", "<f2").reshape(rows, 64)
                   for key, rows in (("q", sq), ("k", sk), ("v", sk))]
        outputs = []
        for name, waves in (("attn_p1", 1), ("attn_p2", 4)):
            out = np.full_like(q, np.nan)
            launch(rt, kernels[name], [q, k, v, out, sk], 3, (sq // (32 * waves), 1, 1), 64 * waves)
            outputs.append(out)
        q, k, v = (a.astype(np.float64) for a in (q, k, v))
        for start in range(0, sq, 128):
            scores = q[start:start + 128] @ k.T / 8.0
            weights = np.exp(scores - scores.max(axis=1, keepdims=True))
            ref = (weights / weights.sum(axis=1, keepdims=True)) @ v
            for phase, out in enumerate(outputs, 1):
                np.testing.assert_allclose(out[start:start + 128], ref, atol=3e-4, rtol=5e-3,
                                           equal_nan=False, err_msg=f"{shape}, phase {phase}, row {start}")
        print(f"attention: {sq=} {sk=} both phases passed ({sq * 64} elements each)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("executable", type=Path)
    ap.add_argument("--study-inputs", type=Path)
    ap.add_argument("--require-device", action="store_true", help="fail rather than skip without gfx950")
    args = ap.parse_args()
    target = get_device_target_id()
    if target is None or base_arch_from_target_id(target) != "gfx950":
        print(f"requires gfx950 (got {target})", file=sys.stderr)
        return 1 if args.require_device else 77
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as modules:
        # Native lowering resolves AUTO against the very COMGR which consumes its text.
        subprocess.run([args.executable.resolve(), "--llvm", tmp], check=True, env=comgr_child_env())
        compiler_target = compiler_target_from_target_id(target)
        rt = Runtime()
        kernels = {}
        for name in ("gemm", "gemm_bias_relu", "energy", "attn_p1", "attn_p2"):
            ll = (Path(tmp) / (name + ".ll")).read_text()
            hsaco, _ = build_hsaco_from_llvm_ir(ll, isa=f"amdgcn-amd-amdhsa--{compiler_target}")
            module = rt.load_module(hsaco)
            modules.callback(module.unload)
            kernels[name] = module.get_function(name)
        check_gemm(rt, kernels["gemm"], False)
        check_gemm(rt, kernels["gemm_bias_relu"], True)
        check_energy(rt, kernels["energy"])
        check_attention(rt, kernels, args.study_inputs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
