# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Reference W4A4 GEMM of the target VLA prefix model (Hadamard-rotated int4 x int4, int32 accumulate)."""
import math

import torch

ROT_REGS = {1024: 4, 2048: 8, 16384: 64}  # R of quant_rot_rb<K, R>: stages done in fp32 registers


def fwht_unnormalized(x, fp16_from_stage_size=None):
    """Natural-order (Sylvester) Walsh-Hadamard transform H_K x along the last dim, no 1/sqrt(K).

    fp16_from_stage_size=R emulates the activation kernel: the first log2(R) stages run in fp32,
    the result is rounded to fp16, and every later stage rounds its (a+b, a-b) to fp16.
    None = pure fp32 (what the weight packer does).
    """
    n = x.shape[-1]
    assert n & (n - 1) == 0
    out, h = x.float().clone(), 1
    while h < n:
        o = out.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = o[..., 0, :], o[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape[:-1], n)
        h *= 2
        if fp16_from_stage_size is not None and h >= fp16_from_stage_size:
            out = out.half().float()
    return out


def quant_weight(w, rotate=True):
    """w [N,K] float -> (q [N,K] int32 in [-7,7], scale [N] fp32). Mirrors pack.pack_linear_weight."""
    n, k = w.shape
    w = w.float()
    if rotate:
        w = fwht_unnormalized(w) * (1.0 / math.sqrt(k))
    scale = w.abs().amax(dim=-1).clamp_min(1e-12) / 7.0
    q = torch.round(w / scale[:, None]).clamp(-7, 7).to(torch.int32)  # round-half-to-even
    return q, scale


def quant_act(x, rotate=True, emulate_kernel_fp16=True):
    """x [M,K] fp16 -> (q [M,K] int32 in [-7,7], sa [M] fp32). Mirrors quant_rot_rb / quant_rows."""
    m, k = x.shape
    xf = x.float()
    if rotate:
        xf = fwht_unnormalized(xf, ROT_REGS[k] if emulate_kernel_fp16 else None)
    sdiv = xf.abs().amax(dim=-1) / 7.0 + 1e-12
    q = torch.round(xf / sdiv[:, None]).clamp(-7, 7).to(torch.int32)  # lrintf = half-to-even
    sa = sdiv * (1.0 / math.sqrt(k)) if rotate else sdiv
    return q, sa


def int_gemm(qa, qw):
    """Exact int32 accumulation: |acc| <= 7*7*K = 802816 for K=16384, exactly representable in fp64."""
    return (qa.double() @ qw.double().T).round().to(torch.int32)


def gelu_tanh(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def ref_gemm(x, q_w, s_w, rotate=True, emulate_kernel_fp16=True):
    """D[M,N] fp16 = (acc_int32 -> fp32) * sa[m] * sw[n]; same operation order as the kernel."""
    qa, sa = quant_act(x, rotate, emulate_kernel_fp16)
    acc = int_gemm(qa, q_w).float()
    return (acc * sa[:, None] * s_w[None, :]).half()


def ref_geglu(x, qg, sg, qu, su, rotate=True, emulate_kernel_fp16=True):
    """D[M,N] fp16 = gelu_tanh(x Wg^T) * (x Wu^T); one activation quantization shared by both."""
    qa, sa = quant_act(x, rotate, emulate_kernel_fp16)
    g = int_gemm(qa, qg).float() * sa[:, None] * sg[None, :]
    u = int_gemm(qa, qu).float() * sa[:, None] * su[None, :]
    return (gelu_tanh(g) * u).half()


def ref_dequant_gemm(x, q_w, s_w, rotate=True, emulate_kernel_fp16=True):
    """Same result written as dequantize-then-matmul in fp64 (no integer GEMM); equals ref_gemm up to fp32 rounding."""
    qa, sa = quant_act(x, rotate, emulate_kernel_fp16)
    a_hat = qa.double() * sa.double()[:, None]
    w_hat = q_w.double() * s_w.double()[:, None]
    return (a_hat @ w_hat.T).half()


def pack_k_order(q):
    """q [R,K] int32 in [-8,7] -> uint8 [R,K/2]; element 2j in the low nibble of byte j (two's complement).

    Byte-identical to the int32 packing of pack.pack_nibbles viewed as bytes (little endian)."""
    nib = q & 0xF
    return (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
