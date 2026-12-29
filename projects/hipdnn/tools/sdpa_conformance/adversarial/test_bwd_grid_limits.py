# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward grid-limit boundary tests at batch/heads = 65536 and 65537."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import (
    assert_fwd_matches_ref,
    manual_fp32_attention_fwd_bwd,
    record_fwd_ref,
    reference_attention,
)


@pytest.mark.parametrize(
    "batch,heads", [(65536, 1), (65537, 1), (1, 65536), (1, 65537)]
)
def test_bwd_grid_limits(sdpa_device, batch, heads):
    sq, sk, d = 16, 16, 64
    scale = 1.0 / math.sqrt(d)
    dtype = torch.float16

    torch.manual_seed(1717 + batch + heads)
    base_q = torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device)
    base_k = torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device)
    base_v = torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device)
    base_do = torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device)

    q = base_q.repeat(batch, heads, 1, 1)
    k = base_k.repeat(batch, heads, 1, 1)
    v = base_v.repeat(batch, heads, 1, 1)
    do = base_do.repeat(batch, heads, 1, 1)

    for sl in ((slice(0, 1), slice(0, 1)), (slice(-1, None), slice(-1, None))):
        q[sl].copy_(torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device))
        k[sl].copy_(torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device))
        v[sl].copy_(torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device))
        do[sl].copy_(torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device))

    o = torch.full((batch, heads, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (batch, heads, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )

    fwd_ran = True
    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        fwd_ran = False
        base_o, base_lse = reference_attention(base_q, base_k, base_v, scale)
        o.copy_(base_o.expand(batch, heads, -1, -1))
        stats.copy_(base_lse[..., None].expand(batch, heads, -1, -1))
        for sl in ((slice(0, 1), slice(0, 1)), (slice(-1, None), slice(-1, None))):
            sl_o, sl_lse = reference_attention(q[sl], k[sl], v[sl], scale)
            o[sl].copy_(sl_o)
            stats[sl].copy_(sl_lse[..., None])
        record_fwd_ref(exc.reason)
    if fwd_ran:
        try:
            assert torch.isfinite(o).all(), "grid-limit forward output contains NaN/inf"
            assert torch.isfinite(
                stats
            ).all(), "grid-limit forward stats contains NaN/inf"
            for sl in ((slice(0, 1), slice(0, 1)), (slice(-1, None), slice(-1, None))):
                assert_fwd_matches_ref(
                    q[sl], k[sl], v[sl], o=o[sl], stats=stats[sl], scale=scale
                )
        except BaseException:
            del q, k, v, o, do, stats
            raise
    dq = torch.full_like(q, float("nan"))
    dk = torch.full_like(k, float("nan"))
    dv = torch.full_like(v, float("nan"))

    try:
        hipdnn_sdpa.sdpa_bwd(q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        del q, k, v, o, do, stats, dq, dk, dv
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    try:
        assert torch.isfinite(dq).all(), "grid-limit backward dQ contains NaN/inf"
        assert torch.isfinite(dk).all(), "grid-limit backward dK contains NaN/inf"
        assert torch.isfinite(dv).all(), "grid-limit backward dV contains NaN/inf"
        for sl in ((slice(0, 1), slice(0, 1)), (slice(-1, None), slice(-1, None))):
            _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
                q[sl], k[sl], v[sl], do[sl], scale
            )
            torch.testing.assert_close(dq[sl], ref_dq.to(dtype), atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dk[sl], ref_dk.to(dtype), atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(dv[sl], ref_dv.to(dtype), atol=2e-2, rtol=2e-2)
    finally:
        del q, k, v, o, do, stats, dq, dk, dv
