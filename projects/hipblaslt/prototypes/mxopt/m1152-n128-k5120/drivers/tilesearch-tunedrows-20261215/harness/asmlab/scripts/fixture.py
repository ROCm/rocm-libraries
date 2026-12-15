# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""asmlab fixtures: GEMM-only FlyDSL / hipb_mm calls on T=32, H1=5120, H2=1152.

PyTorch X[T,H1] @ W[H2,H1].T = Y[T,H2]. hipBLASLt descriptor m = H2 (A = weight),
n = T, k = H1. FlyDSL calls the activation "A"/M and the weight "B"/N.

Same call boundary as exp1/asm (`exp1_common.build_variants`): activation quantized
once outside the timed call; the GEMM-only call is the production `hipb_mm` call
(hipbmm.py) or `rocm_block32_gemm._aiter_gemm` (rocm_native FlyDSL route). Layers are
built by the production vLLM kernel classes (`coda_benchmark.mxfp8_linear`).

Data:
  accepted : `create_case` seed-0 fixture (randn*0.5 activations, 32x32-block weights)
  probe    : strict probe; every (row, 32-K block) of X and of W (hipbmm: per row; FlyDSL:
             per 32x32 block, its scale format) gets a random scale exponent offset in
             [-4, 4], so a wrong scale row/column/K-block or a dropped/duplicated K block
             changes the output far beyond BF16 rounding.
"""
from __future__ import annotations

import os

import torch

# s4096: shape from the environment (defaults are the original T=32 H1=5120 H2=1152 case).
T = int(os.environ.get("ASMLAB_T", "32"))
H1 = int(os.environ.get("ASMLAB_H1", "5120"))
H2 = int(os.environ.get("ASMLAB_H2", "1152"))
ROTATION_BYTES = 400 * 1024**2


def slots() -> int:
    return -(-ROTATION_BYTES // (H1 * H2))


def setup_environment() -> None:
    os.environ.update(
        VLLM_ROCM_USE_AITER="1",
        VLLM_ROCM_USE_AITER_LINEAR="1",
        VLLM_ROCM_USE_AITER_LINEAR_HIPBMM="1",
        VLLM_BATCH_INVARIANT="0",
        HIP_ONLINE_TUNING="0",
    )
    import aiter  # noqa: F401
    import vllm  # noqa: F401
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx950

    os.environ["HIP_ONLINE_TUNING"] = "0"
    assert on_gfx950() and torch.cuda.device_count() == 1
    rocm_aiter_ops.refresh_env_variables()
    torch.set_default_dtype(torch.bfloat16)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.preferred_blas_library('hipblas')


def _quant_blocks(w: torch.Tensor, block_rows: int):
    n, k = w.shape
    blocks = w.view(n // block_rows, block_rows, k // 32, 32)
    amax = blocks.abs().amax(dim=(1, 3)).clamp(min=torch.finfo(torch.float32).tiny)
    bits = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    values = blocks * torch.exp2(127.0 - bits)[:, None, :, None]
    return (values.view(n, k).to(torch.float8_e4m3fn),
            bits.to(torch.uint8).repeat_interleave(block_rows, 0))


def logical_inputs(data: str, backend: str):
    """BF16 activation x and logical weight (fp8 values, per-row expanded E8M0 scales)."""
    from coda_benchmark.mxfp8_linear import LinearShape, make_weight

    torch.manual_seed(0)
    x = torch.randn(T, H1, device="cuda", dtype=torch.bfloat16) * 0.5
    if data == "accepted":
        w, ws = make_weight(LinearShape("asmlab", T, H2, H1, 32), "cuda")
        return x, w, ws
    assert data == "probe", data
    g = torch.Generator(device="cuda").manual_seed(1234)
    ex = torch.randint(-4, 5, (T, H1 // 32), device="cuda", generator=g).float()
    x = (x.float().view(T, H1 // 32, 32) * torch.exp2(ex)[:, :, None]).view(T, H1).to(torch.bfloat16)
    rows = 32 if backend == "flydsl" else 1
    ew = torch.randint(-4, 5, (H2 // rows, H1 // 32), device="cuda", generator=g).float()
    ew = ew.repeat_interleave(rows, 0)
    w = torch.randn(H2, H1, device="cuda", dtype=torch.float32) * 0.05
    w = (w.view(H2, H1 // 32, 32) * torch.exp2(ew)[:, :, None]).view(H2, H1)
    wq, ws = _quant_blocks(w, rows)
    return x, wq, ws


def build(backend: str, data: str, nslots: int, solution_index: int = -1):
    """Return (calls, roles(slot) -> {role: tensor}, reference FP32 [T,H2], info)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        dequant_mxfp8_to_bf16,
        mxfp8_e4m3_quantize,
    )
    from coda_benchmark import mxfp8_linear as bench
    from coda_benchmark.mxfp8_linear import LinearShape

    x, weight, scale = logical_inputs(data, backend)
    shape = LinearShape("asmlab", T, H2, H1, 32)
    xq, xs = mxfp8_e4m3_quantize(x)
    reference = (dequant_mxfp8_to_bf16(xq, xs).float()
                 @ dequant_mxfp8_to_bf16(weight, scale).float().T)
    x2d = x.reshape(-1, H1)
    if backend == "hipbmm":
        from aiter import HipblasLtMatmulScaleMode
        from vllm.model_executor.kernels.linear.mxfp8.hipbmm import _quantize_mxfp8_gfx950

        full, cls = bench.create_hipbmm_functions(shape, x, weight, scale, nslots)
        layers = [f.__defaults__[0] for f in full]
        hxq, hxs = _quantize_mxfp8_gfx950(x2d)
        mode = HipblasLtMatmulScaleMode.BLK32_UE8M0_32_8_EXT

        def make(layer):
            def call():
                return torch.ops.aiter.hipb_mm(
                    hxq, layer.weight.mT, solution_index=solution_index, bias=None,
                    out_dtype=x.dtype, scaleA=hxs, scaleB=layer.weight_scale_hipbmm,
                    scaleA_mode=mode, scaleB_mode=mode)
            return call

        def roles(i):
            return {"X": hxq, "SX": hxs, "W": layers[i].weight,
                    "SW": layers[i].weight_scale_hipbmm}
    elif backend == "flydsl":
        from vllm.model_executor.kernels.linear.mxfp8 import rocm_block32_gemm as rb

        full, cls = bench.create_rocm_native_flydsl_functions(shape, x, weight, scale, nslots)
        layers = [f.__defaults__[0] for f in full]
        fxq, fxs = rb.mxfp8_e4m3_quantize(x2d)

        def make(layer):
            def call():
                out = torch.empty((T, H2), dtype=x.dtype, device=x.device)
                rb._aiter_gemm(fxq, fxs, layer.weight_preshuffled, layer.weight_scale, out)
                return out
            return call

        def roles(i):
            return {"X": fxq, "SX": fxs, "W": layers[i].weight_preshuffled,
                    "SW": layers[i].weight_scale}
    else:
        raise ValueError(backend)
    info = {"backend": backend, "data": data, "class": cls, "solution_index": solution_index}
    return [make(layer) for layer in layers], roles, reference, info


def strict_check(out: torch.Tensor, ref: torch.Tensor) -> dict:
    """rel L2 < 5e-3 and every element within 2^-7 |ref| + 2^-10 rms(ref)."""
    o = out.float()
    err = (o - ref).abs()
    rel = ((o - ref).norm() / ref.norm()).item()
    rms = ref.pow(2).mean().sqrt()
    bound = ref.abs() * 2.0**-7 + rms * 2.0**-10
    bad = int((err > bound).sum().item())
    ok = bool(out.shape == ref.shape and torch.isfinite(o).all().item() and rel < 5e-3 and bad == 0)
    return {"ok": ok, "rel_l2": rel, "bad_elems": bad,
            "max_err_over_bound": (err / bound).max().item()}
