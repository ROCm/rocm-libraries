# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward tests with NaN-poisoned ceil8(D)/ceil8(Sk)+8 slack and NaN-initialized gradients."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import (
    assert_fwd_matches_ref,
    fwd_with_ref_fallback,
    manual_fp32_attention_fwd_bwd,
)


def _ceil8(x: int) -> int:
    return ((x + 7) // 8) * 8


@pytest.mark.parametrize("d", [24, 29, 53, 65, 121])
@pytest.mark.parametrize("sk", [17, 33, 65])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_bwd_head_and_seq_slack_nan_poisoned(sdpa_device, d, sk, dtype, with_bias):
    torch.manual_seed(1111 + d + sk)
    b, h, sq = 2, 4, 19
    d_pad = _ceil8(d) + 8
    sk_pad = _ceil8(sk) + 8
    sq_pad = _ceil8(sq) + 8
    scale = 1.0 / math.sqrt(d)

    q_buf = torch.full(
        (b, h, sq_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    k_buf = torch.full(
        (b, h, sk_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    v_buf = torch.full(
        (b, h, sk_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    do_buf = torch.full(
        (b, h, sq_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    bias_buf = (
        torch.full(
            (b, h, sq_pad, sk_pad), float("nan"), dtype=dtype, device=sdpa_device
        )
        if with_bias
        else None
    )
    q = q_buf[:, :, :sq, :d]
    k = k_buf[:, :, :sk, :d]
    v = v_buf[:, :, :sk, :d]
    do = do_buf[:, :, :sq, :d]
    bias = bias_buf[:, :, :sq, :sk] if bias_buf is not None else None

    q.copy_(torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device))
    k.copy_(torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device))
    v.copy_(torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device))
    do.copy_(torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device))
    if bias is not None:
        bias.copy_(torch.randn((b, h, sq, sk), dtype=dtype, device=sdpa_device))

    o_buf = torch.full(
        (b, h, sq_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    o = o_buf[:, :, :sq, :d]
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)
    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
        is not None
    ):
        assert torch.isnan(
            o_buf[:, :, :, d:]
        ).all(), "O trailing col slack overwritten by fwd"
        assert torch.isnan(
            o_buf[:, :, sq:, :]
        ).all(), "O trailing seq slack overwritten by fwd"
        assert_fwd_matches_ref(q, k, v, o=o, stats=stats, scale=scale, bias=bias)

    dq_buf = torch.full(
        (b, h, sq_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    dk_buf = torch.full(
        (b, h, sk_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    dv_buf = torch.full(
        (b, h, sk_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    db_buf = (
        torch.full(
            (b, h, sq_pad, sk_pad), float("nan"), dtype=dtype, device=sdpa_device
        )
        if with_bias
        else None
    )

    dq = dq_buf[:, :, :sq, :d]
    dk = dk_buf[:, :, :sk, :d]
    dv = dv_buf[:, :, :sk, :d]
    dbias = db_buf[:, :, :sq, :sk] if db_buf is not None else None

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
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    checks = [
        ("dQ", dq, dq_buf, sq, d),
        ("dK", dk, dk_buf, sk, d),
        ("dV", dv, dv_buf, sk, d),
    ]
    if dbias is not None:
        checks.append(("dB", dbias, db_buf, sq, sk))
    for name, active, buf, s_lim, d_lim in checks:
        assert torch.isfinite(active).all(), f"{name} contains NaN/inf"
        assert torch.isnan(
            buf[:, :, :, d_lim:]
        ).all(), f"{name} trailing col slack overwritten"
        assert torch.isnan(
            buf[:, :, s_lim:, :]
        ).all(), f"{name} trailing seq slack overwritten"

    _, _, ref_dq, ref_dk, ref_dv, ref_db = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, bias=bias
    )
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(dtype), atol=atol, rtol=rtol)
    if dbias is not None:
        torch.testing.assert_close(dbias, ref_db.to(dtype), atol=atol, rtol=rtol)
