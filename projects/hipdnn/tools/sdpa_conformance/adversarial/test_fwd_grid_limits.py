# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward grid-limit boundary tests at batch/heads = 65536 and 65537."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import reference_attention


@pytest.mark.parametrize(
    "batch,heads", [(65536, 1), (65537, 1), (1, 65536), (1, 65537)]
)
def test_fwd_grid_limits(sdpa_device, batch, heads):
    sq, sk, d = 16, 16, 64
    scale = 1.0 / math.sqrt(d)
    dtype = torch.float16

    torch.manual_seed(707 + batch + heads)
    base_q = torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device)
    base_k = torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device)
    base_v = torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device)

    q = base_q.repeat(batch, heads, 1, 1)
    k = base_k.repeat(batch, heads, 1, 1)
    v = base_v.repeat(batch, heads, 1, 1)

    q[0:1, 0:1].copy_(torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device))
    q[-1:, -1:].copy_(torch.randn((1, 1, sq, d), dtype=dtype, device=sdpa_device))
    k[-1:, -1:].copy_(torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device))
    v[-1:, -1:].copy_(torch.randn((1, 1, sk, d), dtype=dtype, device=sdpa_device))

    o = torch.full((batch, heads, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (batch, heads, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        del q, k, v, o, stats
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    try:
        assert torch.isfinite(o).all(), "grid-limit forward output contains NaN/inf"
        assert torch.isfinite(stats).all(), "grid-limit forward stats contains NaN/inf"
        for sl in ((slice(0, 1), slice(0, 1)), (slice(-1, None), slice(-1, None))):
            ref_o, ref_lse = reference_attention(q[sl], k[sl], v[sl], scale)
            torch.testing.assert_close(o[sl], ref_o, atol=5e-3, rtol=5e-3)
            torch.testing.assert_close(
                stats[sl].squeeze(-1), ref_lse, atol=1e-2, rtol=1e-2
            )
    finally:
        del q, k, v, o, stats
