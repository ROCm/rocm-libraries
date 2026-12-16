# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Correctness of the hipBLASLt int4 x int4 GEMM against the W4A4 PyTorch reference.

Run with HIPBLASLT_LIB pointing at the built libhipblaslt.so and HIPBLASLT_TENSILE_LIBPATH at
its library/<arch> directory. Acceptance: fed the same Qa, sa, Qw, sw, D is
within 1 fp16 ulp of fp16(float(acc) * sa * sw).
"""
import math

import pytest
import torch

from w4a4_hipblaslt import HIP_R_32I, HIPBLAS_COMPUTE_32F, HIPBLAS_COMPUTE_32I, W4A4Error, W4A4Gemm

HIPBLAS_STATUS_INVALID_VALUE = 3
SCALE_VEC32_16F_EXT = 1012
INT4_ENCODING_UNSIGNED_BIAS8_EXT = 1
from w4a4_ref import ROT_REGS, int_gemm, pack_k_order, quant_act, quant_weight

SHAPES = [(2560, 2048), (2048, 2048), (16384, 2048), (2048, 16384)]  # (N, K): qkv, o, gate|up, down
TOKENS = [1, 17, 528, 560, 576]
# Grid points the model shapes do not reach (solutions 4 and 8 of the selection table, and
# a token count between grid points).
EXTRA = [(128, 2048, 2048), (200, 2560, 2048), (17, 32768, 2048), (128, 16384, 2048)]


def _inputs(m, n, k, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(m, k, generator=g)
    x[:, torch.randperm(k, generator=g)[:8]] *= 30.0  # outlier channels
    w = torch.randn(n, k, generator=g) * (1.0 / math.sqrt(k))
    rotate = k in ROT_REGS  # the reference Hadamard needs K in {1024, 2048, 16384}
    qa, sa = quant_act(x.half(), rotate=rotate)
    qw, sw = quant_weight(w, rotate=rotate)
    return qa, sa.float(), qw, sw.float()


def _ulp_diff(a, b):
    """Distance in fp16 ulps between same-shape fp16 tensors (sign-magnitude ordered)."""
    def ordered(t):
        i = t.view(torch.int16).to(torch.int32)
        return torch.where(i < 0, -(i & 0x7FFF), i)
    return (ordered(a) - ordered(b)).abs()


@pytest.mark.parametrize("compute", [HIPBLAS_COMPUTE_32I, HIPBLAS_COMPUTE_32F], ids=["c32i", "c32f"])
@pytest.mark.parametrize("n,k", SHAPES, ids=[f"n{n}k{k}" for n, k in SHAPES])
@pytest.mark.parametrize("m", TOKENS)
def test_plain_epilogue(m, n, k, compute):
    if compute == HIPBLAS_COMPUTE_32F and (n, k) != (2048, 2048):
        pytest.skip("compute type only changes validation; one shape is enough")
    qa, sa, qw, sw = _inputs(m, n, k, seed=m * 7 + n + k)
    ref = (int_gemm(qa, qw).float() * sa[:, None] * sw[None, :]).half()

    gemm = W4A4Gemm(m, n, k, compute=compute)
    try:
        out = gemm.run(pack_k_order(qa).cuda(), sa.cuda(), pack_k_order(qw).cuda(), sw.cuda())
        torch.cuda.synchronize()
    finally:
        gemm.close()
    out = out.cpu()
    assert torch.isfinite(out).all()
    ulps = _ulp_diff(out, ref)
    exact = (ulps == 0).float().mean().item()
    assert ulps.max().item() <= 1, f"max {ulps.max().item()} ulp, exact {exact:.4%}"
    # Guards a vacuous pass: the result must not be (near) zero everywhere.
    assert ref.abs().max() > 0 and exact > 0.99


@pytest.mark.parametrize("m,n,k", EXTRA)
def test_other_grid_points(m, n, k):
    qa, sa, qw, sw = _inputs(m, n, k, seed=3)
    ref = (int_gemm(qa, qw).float() * sa[:, None] * sw[None, :]).half()
    gemm = W4A4Gemm(m, n, k)
    try:
        out = gemm.run(pack_k_order(qa).cuda(), sa.cuda(), pack_k_order(qw).cuda(), sw.cuda()).cpu()
    finally:
        gemm.close()
    ulps = _ulp_diff(out, ref)
    assert ulps.max().item() <= 1 and (ulps == 0).float().mean().item() > 0.99


@pytest.mark.parametrize("m", [33, 560])
def test_extreme_values(m):
    """All +-7 operands (the reference quantizers clamp to [-7, 7]): |acc| = 49 * K."""
    n, k = 2048, 16384
    g = torch.Generator().manual_seed(1)
    qa = (torch.randint(0, 2, (m, k), generator=g) * 14 - 7).to(torch.int32)
    qw = (torch.randint(0, 2, (n, k), generator=g) * 14 - 7).to(torch.int32)
    qa[0] = 7
    qw[0] = 7  # acc[0, 0] = 49 * K
    qw[1] = -7  # acc[0, 1] = -49 * K
    sa = torch.full((m,), 1e-4)
    sw = torch.full((n,), 1e-3)
    ref = (int_gemm(qa, qw).float() * sa[:, None] * sw[None, :]).half()
    gemm = W4A4Gemm(m, n, k)
    try:
        out = gemm.run(pack_k_order(qa).cuda(), sa.cuda(), pack_k_order(qw).cuda(), sw.cuda()).cpu()
    finally:
        gemm.close()
    assert int_gemm(qa[:1], qw[:2]).tolist() == [[49 * k, -49 * k]]
    assert _ulp_diff(out, ref).max().item() <= 1


def _padded(q, ld):
    """pack_k_order(q) as a [rows, K/2] view of a buffer with row stride ld/2 bytes."""
    p = pack_k_order(q)
    buf = torch.full((p.shape[0], ld // 2), 0x77, dtype=torch.uint8)  # garbage past K
    buf[:, : p.shape[1]] = p
    return buf.cuda()[:, : p.shape[1]]


@pytest.mark.parametrize("m,n,k,lda,ldb", [
    (560, 2048, 2050, None, None),    # K tail: byte K = 1025 is not a multiple of DepthU
    (560, 2048, 2176, None, None),    # K tail: 1088 bytes
    (528, 2500, 2048, None, None),    # BLAS-M edge tile (2500 % 128 != 0)
    (544, 2048, 16384, None, None),   # down grid point on the 64x112 tile
    (551, 2048, 16384, None, None),   # 64x112 tile with a token edge tile (551 % 112 != 0)
    (560, 2048, 2048, 2056, 2048),    # weight rows padded like the existing [N, K/8+1] pack
    (17, 2560, 2048, 2304, 2080),     # both padded
])
def test_tails_edges_strides(m, n, k, lda, ldb):
    qa, sa, qw, sw = _inputs(m, n, k, seed=11)
    ref = (int_gemm(qa, qw).float() * sa[:, None] * sw[None, :]).half()
    gemm = W4A4Gemm(m, n, k, lda=lda, ldb=ldb)
    try:
        out = gemm.run(_padded(qa, gemm.ldb), sa.cuda(), _padded(qw, gemm.lda), sw.cuda()).cpu()
    finally:
        gemm.close()
    ulps = _ulp_diff(out, ref)
    assert ulps.max().item() <= 1 and (ulps == 0).float().mean().item() > 0.99


def _matmul_status(m, n, k, **kw):
    """Status of hipblasLtMatmul for a variant problem run with the algo planned for the valid
    (m, n, 2048) problem: hipblasLtMatmul must check the problem itself, not only the heuristic."""
    good = W4A4Gemm(m, n, 2048)
    bad = W4A4Gemm(m, n, k, algo=good.algo, **kw)
    qa = torch.zeros(m, bad.ldb // 2, dtype=torch.uint8, device="cuda")[:, : k // 2]
    qw = torch.zeros(n, bad.lda // 2, dtype=torch.uint8, device="cuda")[:, : k // 2]
    try:
        bad.run(qa, torch.ones(m, device="cuda"), qw, torch.ones(n, device="cuda"))
        torch.cuda.synchronize()
        return 0
    except W4A4Error as e:
        return e.status
    finally:
        bad.close()
        good.close()


def test_rejects_odd_k():
    # A byte holds two K elements: an odd K gets no solution and hipblasLtMatmul refuses it.
    W4A4Gemm(560, 2048, 2048).close()
    with pytest.raises(W4A4Error) as e:
        W4A4Gemm(560, 2048, 2047, lda=2048, ldb=2048)
    assert e.value.status is None  # heuristic: zero candidates
    assert _matmul_status(560, 2048, 2048, lda=2048) == 0  # control: the forced path works
    assert _matmul_status(560, 2048, 2046) == 0  # even K with the same algo is accepted
    assert _matmul_status(560, 2048, 2047, lda=2048, ldb=2048) == HIPBLAS_STATUS_INVALID_VALUE


@pytest.mark.parametrize("kw,expect", [
    ({"lda": 2050, "ldb": 2049}, HIPBLAS_STATUS_INVALID_VALUE),     # odd ldb
    # validateW4A4Args says not implemented; hipblasLtMatmul reports that as an internal error.
    ({"compute": HIPBLAS_COMPUTE_32I, "scale_type": HIP_R_32I}, None),
], ids=["odd_ldb", "int32_scale_type"])
def test_rejects_invalid(kw, expect):
    with pytest.raises(W4A4Error):
        W4A4Gemm(560, 2048, 2048, **kw)
    st = _matmul_status(560, 2048, 2048, **kw)
    assert st != 0 if expect is None else st == expect


@pytest.mark.parametrize("kw", [
    {"a_scale_mode": SCALE_VEC32_16F_EXT},                    # w4a16 group scales on A
    {"int4_encoding": INT4_ENCODING_UNSIGNED_BIAS8_EXT},      # unsigned int4 A
], ids=["group_scale", "unsigned_bias8"])
def test_no_solution_for_unsupported_modes(kw):
    """These must not fall through to the signed, outer-vector W4A4 kernels."""
    with pytest.raises(W4A4Error):
        W4A4Gemm(560, 2048, 2048, **kw)


@pytest.mark.parametrize("m", [17, 560])
def test_alpha_beta(m):
    """D = alpha * (acc * sa * sw) + beta * C, C = D in place: the int32 -> fp32 conversion and the
    scale vectors must apply once also when alpha != 1 and C is read."""
    n, k = 2560, 2048
    qa, sa, qw, sw = _inputs(m, n, k, seed=5)
    c = (torch.randn(m, n) * 2).half()
    ref = ((int_gemm(qa, qw).double() * sa[:, None].double() * sw[None, :].double()) * 0.5
           + 1.5 * c.double())
    gemm = W4A4Gemm(m, n, k)
    try:
        out = c.cuda()
        gemm.run(pack_k_order(qa).cuda(), sa.cuda(), pack_k_order(qw).cuda(), sw.cuda(), out=out,
                 alpha=0.5, beta=1.5)
        out = out.cpu()
    finally:
        gemm.close()
    err = (out.double() - ref).abs()
    # fp32 epilogue then one fp16 rounding: within 1 ulp of the fp64 value (+ tiny slack).
    tol = ref.abs() * 2.0 ** -10 + 1e-3
    assert (err <= tol).all(), f"max err {err.max().item()}"
    assert (out.double() - 1.5 * c.double()).abs().max() > 0.1  # the GEMM term is not lost
