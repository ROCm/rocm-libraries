# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward varlen bitwise-vs-N-dense oracle, BHSS varlen bias, and dual-LSE dead-row tests."""

from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
import sys
import hipdnn_sdpa
import pytest
import torch


_AOTRITON_DIR = Path(__file__).resolve().parent.parent / "aotriton"
if (
    importlib.util.find_spec("conformance_contract") is None
    and str(_AOTRITON_DIR) not in sys.path
):
    sys.path.append(str(_AOTRITON_DIR))
import conformance_contract as contract
from adversarial._ref import (
    Mask,
    Varlen,
    assert_fwd_matches_ref,
    fwd_with_ref_fallback,
    manual_fp32_attention_fwd_bwd,
)


@pytest.mark.parametrize("head_mode", ["mha", "gqa"])
@pytest.mark.parametrize("layout", ["padded", "compact", "strided"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_varlen_bitwise_vs_dense_oracle(sdpa_device, head_mode, layout, dtype):
    torch.manual_seed(1414 + len(layout) + len(head_mode))
    seq_q = [17, 33, 19]
    seq_k = [23, 19, 31]
    z_count = len(seq_q)
    hq = 4
    hk = 4 if head_mode == "mha" else 2
    d = 64
    scale = 1.0 / math.sqrt(d)
    max_sq, max_sk = max(seq_q), max(seq_k)

    qs = [torch.randn((1, hq, sq, d), dtype=dtype, device=sdpa_device) for sq in seq_q]
    ks = [torch.randn((1, hk, sk, d), dtype=dtype, device=sdpa_device) for sk in seq_k]
    vs = [torch.randn((1, hk, sk, d), dtype=dtype, device=sdpa_device) for sk in seq_k]
    dos = [torch.randn((1, hq, sq, d), dtype=dtype, device=sdpa_device) for sq in seq_q]

    seq_len_q = torch.tensor(seq_q, dtype=torch.int32, device=sdpa_device)
    seq_len_kv = torch.tensor(seq_k, dtype=torch.int32, device=sdpa_device)

    if layout == "padded":
        q_v = torch.zeros((z_count, hq, max_sq, d), dtype=dtype, device=sdpa_device)
        k_v = torch.zeros((z_count, hk, max_sk, d), dtype=dtype, device=sdpa_device)
        v_v = torch.zeros((z_count, hk, max_sk, d), dtype=dtype, device=sdpa_device)
        do_v = torch.zeros((z_count, hq, max_sq, d), dtype=dtype, device=sdpa_device)
        for z in range(z_count):
            q_v[z : z + 1, :, : seq_q[z], :].copy_(qs[z])
            k_v[z : z + 1, :, : seq_k[z], :].copy_(ks[z])
            v_v[z : z + 1, :, : seq_k[z], :].copy_(vs[z])
            do_v[z : z + 1, :, : seq_q[z], :].copy_(dos[z])
        varlen = Varlen(
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            pos_q=None,
            pos_kv=None,
            max_sq=max_sq,
            max_sk=max_sk,
        )
    else:
        gap = 13 if layout == "strided" else 0
        pos_q_list, pos_k_list = [0], [0]
        for z in range(z_count):
            pos_q_list.append(pos_q_list[-1] + seq_q[z] + gap)
            pos_k_list.append(pos_k_list[-1] + seq_k[z] + gap)
        total_q = pos_q_list[-1]
        total_k = pos_k_list[-1]

        def _alloc_packed(h_dim, total, fill):
            # Sequence-outermost [1, H, T, D] -> stride (H*T*D, D, H*D, 1)
            buf = torch.full(
                (1, total, h_dim, d), fill, dtype=dtype, device=sdpa_device
            )
            return buf.transpose(1, 2)

        fill_val = float("nan") if layout == "strided" else 0.0
        q_v = _alloc_packed(hq, total_q, fill_val)
        k_v = _alloc_packed(hk, total_k, fill_val)
        v_v = _alloc_packed(hk, total_k, fill_val)
        do_v = _alloc_packed(hq, total_q, fill_val)
        for z in range(z_count):
            q_v[:, :, pos_q_list[z] : pos_q_list[z] + seq_q[z], :].copy_(qs[z])
            k_v[:, :, pos_k_list[z] : pos_k_list[z] + seq_k[z], :].copy_(ks[z])
            v_v[:, :, pos_k_list[z] : pos_k_list[z] + seq_k[z], :].copy_(vs[z])
            do_v[:, :, pos_q_list[z] : pos_q_list[z] + seq_q[z], :].copy_(dos[z])
        varlen = Varlen(
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            pos_q=torch.tensor(pos_q_list, dtype=torch.int32, device=sdpa_device),
            pos_kv=torch.tensor(pos_k_list, dtype=torch.int32, device=sdpa_device),
            max_sq=max(pos_q_list[i + 1] - pos_q_list[i] for i in range(z_count)),
            max_sk=max(pos_k_list[i + 1] - pos_k_list[i] for i in range(z_count)),
        )

    o_v = torch.empty_like(q_v)
    if layout == "padded":
        stats_v = torch.empty(
            (z_count, hq, max_sq, 1), dtype=torch.float32, device=sdpa_device
        )
    else:
        stats_buf = torch.empty(
            (1, q_v.shape[2], hq, 1), dtype=torch.float32, device=sdpa_device
        )
        stats_v = stats_buf.transpose(1, 2)

    if (
        fwd_with_ref_fallback(
            q_v, k_v, v_v, o=o_v, stats=stats_v, scale=scale, varlen=varlen
        )
        is not None
    ):
        for z in range(z_count):
            if layout == "padded":
                o_z = o_v[z : z + 1, :, : seq_q[z], :]
                stats_z = stats_v[z : z + 1, :, : seq_q[z], :]
            else:
                pq = pos_q_list[z]
                o_z = o_v[:, :, pq : pq + seq_q[z], :]
                stats_z = stats_v[:, :, pq : pq + seq_q[z], :]
            assert_fwd_matches_ref(
                qs[z], ks[z], vs[z], o=o_z, stats=stats_z, scale=scale
            )

    dq_v = torch.full_like(q_v, float("nan"))
    dk_v = torch.full_like(k_v, float("nan"))
    dv_v = torch.full_like(v_v, float("nan"))
    try:
        bwd_eng = hipdnn_sdpa.sdpa_bwd(
            q_v,
            k_v,
            v_v,
            o_v,
            do_v,
            stats_v,
            dq=dq_v,
            dk=dk_v,
            dv=dv_v,
            scale=scale,
            varlen=varlen,
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")
    varlen_call = hipdnn_sdpa.last_call("bwd")
    varlen_kernel = getattr(varlen_call, "kernel", "") if varlen_call else ""

    if layout == "strided":
        for z in range(z_count):
            assert torch.isnan(
                dq_v[:, :, pos_q_list[z] + seq_q[z] : pos_q_list[z + 1], :]
            ).all(), f"strided varlen overwrote dQ gap after seq {z}"
            assert torch.isnan(
                dk_v[:, :, pos_k_list[z] + seq_k[z] : pos_k_list[z + 1], :]
            ).all(), f"strided varlen overwrote dK gap after seq {z}"
            assert torch.isnan(
                dv_v[:, :, pos_k_list[z] + seq_k[z] : pos_k_list[z + 1], :]
            ).all(), f"strided varlen overwrote dV gap after seq {z}"

    cand_env = contract.CANDIDATE_ENV["bwd"]
    prev_candidate = os.environ.pop(cand_env, None)
    inner_bwd = getattr(
        hipdnn_sdpa.sdpa_bwd, "_sdpa_conformance_inner", hipdnn_sdpa.sdpa_bwd
    )
    dense_outs = []
    dense_kernels = []
    try:
        for z in range(z_count):
            if layout == "padded":
                o_z = o_v[z : z + 1, :, : seq_q[z], :].contiguous()
                stats_z = stats_v[z : z + 1, :, : seq_q[z], :].contiguous()
            else:
                pq = pos_q_list[z]
                o_z = o_v[:, :, pq : pq + seq_q[z], :].contiguous()
                stats_z = stats_v[:, :, pq : pq + seq_q[z], :].contiguous()
            dq_z = torch.empty_like(qs[z])
            dk_z = torch.empty_like(ks[z])
            dv_z = torch.empty_like(vs[z])
            try:
                inner_bwd(
                    qs[z],
                    ks[z],
                    vs[z],
                    o_z,
                    dos[z],
                    stats_z,
                    dq=dq_z,
                    dk=dk_z,
                    dv=dv_z,
                    scale=scale,
                    engine=bwd_eng,
                )
            except hipdnn_sdpa.EngineDeclined as exc:
                pytest.skip(f"declined: {exc.direction} {exc.reason}")
            d_call = hipdnn_sdpa.last_call("bwd")
            dense_kernels.append(getattr(d_call, "kernel", "") if d_call else "")
            dense_outs.append((dq_z, dk_z, dv_z))
    finally:
        if prev_candidate is not None:
            os.environ[cand_env] = prev_candidate

    varlen_dqs = []
    same_kernel = bool(varlen_kernel) and all(k == varlen_kernel for k in dense_kernels)
    strict_bitwise = (
        head_mode == "mha"
        and not prev_candidate
        and "AttentionGeneralBwd" not in bwd_eng
        and "ASM_SDPA" not in bwd_eng
        and (same_kernel or "flydsl_sdpa_bwd_merged" not in bwd_eng)
    )
    for z in range(z_count):
        if layout == "padded":
            v_dq = dq_v[z : z + 1, :, : seq_q[z], :]
            v_dk = dk_v[z : z + 1, :, : seq_k[z], :]
            v_dv = dv_v[z : z + 1, :, : seq_k[z], :]
        else:
            pq, pk = pos_q_list[z], pos_k_list[z]
            v_dq = dq_v[:, :, pq : pq + seq_q[z], :]
            v_dk = dk_v[:, :, pk : pk + seq_k[z], :]
            v_dv = dv_v[:, :, pk : pk + seq_k[z], :]
        varlen_dqs.append(v_dq)

        if strict_bitwise:
            assert torch.equal(
                v_dq, dense_outs[z][0]
            ), f"seq {z} dQ mismatch vs dense oracle"
            assert torch.equal(
                v_dk, dense_outs[z][1]
            ), f"seq {z} dK mismatch vs dense oracle"
            assert torch.equal(
                v_dv, dense_outs[z][2]
            ), f"seq {z} dV mismatch vs dense oracle"
        else:
            oracle_tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
            torch.testing.assert_close(
                v_dq, dense_outs[z][0], atol=oracle_tol, rtol=oracle_tol
            )
            torch.testing.assert_close(
                v_dk, dense_outs[z][1], atol=oracle_tol, rtol=oracle_tol
            )
            torch.testing.assert_close(
                v_dv, dense_outs[z][2], atol=oracle_tol, rtol=oracle_tol
            )
            _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
                qs[z], ks[z], vs[z], dos[z], scale
            )
            ref_tol = 5e-2 if dtype == torch.bfloat16 else 2e-2
            torch.testing.assert_close(
                v_dq, ref_dq.to(dtype), atol=ref_tol, rtol=ref_tol
            )
            torch.testing.assert_close(
                v_dk, ref_dk.to(dtype), atol=ref_tol, rtol=ref_tol
            )
            torch.testing.assert_close(
                v_dv, ref_dv.to(dtype), atol=ref_tol, rtol=ref_tol
            )

    # Non-vacancy gate: sequence slots must be distinct
    assert not torch.equal(varlen_dqs[0], varlen_dqs[1][:, :, : seq_q[0], :])


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_varlen_bhss_bias(sdpa_device, dtype):
    torch.manual_seed(1515)
    seq_q = [17, 29]
    seq_k = [23, 19]
    z_count, hq, hk, d = 2, 4, 2, 64
    max_sq, max_sk = max(seq_q), max(seq_k)
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((z_count, hq, max_sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((z_count, hk, max_sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((z_count, hk, max_sk, d), dtype=dtype, device=sdpa_device)
    do = torch.randn((z_count, hq, max_sq, d), dtype=dtype, device=sdpa_device)
    bias = torch.randn((z_count, hq, max_sq, max_sk), dtype=dtype, device=sdpa_device)

    varlen = Varlen(
        seq_len_q=torch.tensor(seq_q, dtype=torch.int32, device=sdpa_device),
        seq_len_kv=torch.tensor(seq_k, dtype=torch.int32, device=sdpa_device),
        pos_q=None,
        pos_kv=None,
        max_sq=max_sq,
        max_sk=max_sk,
    )
    o = torch.empty_like(q)
    stats = torch.empty(
        (z_count, hq, max_sq, 1), dtype=torch.float32, device=sdpa_device
    )
    if (
        fwd_with_ref_fallback(
            q, k, v, o=o, stats=stats, scale=scale, bias=bias, varlen=varlen
        )
        is not None
    ):
        for z, (sq, sk) in enumerate(zip(seq_q, seq_k)):
            assert_fwd_matches_ref(
                q[z : z + 1, :, :sq, :],
                k[z : z + 1, :, :sk, :],
                v[z : z + 1, :, :sk, :],
                o=o[z : z + 1, :, :sq, :],
                stats=stats[z : z + 1, :, :sq, :],
                scale=scale,
                bias=bias[z : z + 1, :, :sq, :sk],
            )

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dbias = torch.empty_like(bias)

    try:
        hipdnn_sdpa.sdpa_bwd(
            q,
            k,
            v,
            o,
            do,
            stats,
            dq=dq,
            dk=dk,
            dv=dv,
            scale=scale,
            dbias=dbias,
            bias=bias,
            varlen=varlen,
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    for z, (sq, sk) in enumerate(zip(seq_q, seq_k)):
        _, _, ref_dq, ref_dk, ref_dv, ref_db = manual_fp32_attention_fwd_bwd(
            q[z : z + 1, :, :sq, :],
            k[z : z + 1, :, :sk, :],
            v[z : z + 1, :, :sk, :],
            do[z : z + 1, :, :sq, :],
            scale,
            bias=bias[z : z + 1, :, :sq, :sk],
        )
        torch.testing.assert_close(
            dq[z : z + 1, :, :sq, :], ref_dq.to(dtype), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            dk[z : z + 1, :, :sk, :], ref_dk.to(dtype), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            dv[z : z + 1, :, :sk, :], ref_dv.to(dtype), atol=atol, rtol=rtol
        )
        torch.testing.assert_close(
            dbias[z : z + 1, :, :sq, :sk], ref_db.to(dtype), atol=atol, rtol=rtol
        )


@pytest.mark.parametrize("dead_lse", [float("inf"), 0.0])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_dual_lse_dead_rows(sdpa_device, dead_lse, dtype):
    """Dual-LSE dead-row check: mask logic alone must zero dQ/dK/dV for both +inf and 0.0 LSE."""
    torch.manual_seed(1616)
    b, h, sq, sk, d = 2, 4, 128, 64, 64
    scale = 1.0 / math.sqrt(d)
    mask = Mask(alignment="br", left=None, right=0)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    o = torch.empty((b, h, sq, d), dtype=dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)

    dq = torch.full_like(q, float("nan"))
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, mask=mask)
        is not None
    ):
        assert torch.all(
            o[:, :, : sq - sk, :] == 0
        ), "hipDNN forward O non-zero on dead prefix"
        assert_fwd_matches_ref(
            q, k, v, o=o, stats=stats, scale=scale, mask=mask, allow_dead_rows=True
        )
    o[:, :, : sq - sk, :].fill_(0.0)
    stats[:, :, : sq - sk, :].fill_(dead_lse)

    try:
        hipdnn_sdpa.sdpa_bwd(
            q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale, mask=mask
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    for name, grad in (("dQ", dq), ("dK", dk), ("dV", dv)):
        assert torch.isfinite(grad).all(), f"{name} non-finite for dead_lse={dead_lse}"
    assert torch.all(
        dq[:, :, : sq - sk, :] == 0
    ), f"dQ non-zero on dead prefix for dead_lse={dead_lse}"

    _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, mask=mask
    )
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(
        dq[:, :, sq - sk :, :],
        ref_dq[:, :, sq - sk :, :].to(dtype),
        atol=atol,
        rtol=atol,
    )
    torch.testing.assert_close(dk, ref_dk.to(dtype), atol=atol, rtol=atol)
    torch.testing.assert_close(dv, ref_dv.to(dtype), atol=atol, rtol=atol)
