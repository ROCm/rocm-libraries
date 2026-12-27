# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward fast-math (-inf) mask stress tests against manual FP32 reference."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import Mask, reference_attention


@pytest.mark.parametrize(
    "pattern",
    ["scattered_ninf", "single_live_tail", "dead_rows_cols", "dead_plane"],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_infinite_additive_bias(sdpa_device, pattern, dtype):
    torch.manual_seed(202 + len(pattern))
    b, h, sq, sk, d = 2, 4, 67, 73, 64
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    bias = torch.zeros((b, h, sq, sk), dtype=dtype, device=sdpa_device)

    if pattern == "scattered_ninf":
        mask_ninf = torch.rand((b, h, sq, sk), device=sdpa_device) > 0.35
        bias.masked_fill_(mask_ninf, float("-inf"))
    elif pattern == "single_live_tail":
        bias.fill_(float("-inf"))
        bias[:, :, :, -1] = 0.0
    elif pattern == "dead_rows_cols":
        bias[:, :, ::3, :] = float("-inf")
        bias[:, :, :, 1::4] = float("-inf")
    elif pattern == "dead_plane":
        bias[0, :, :, :] = float("-inf")

    o = torch.full((b, h, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (b, h, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    ref_o, ref_lse = reference_attention(q, k, v, scale, bias=bias)
    assert not torch.isnan(o).any(), "forward output has NaN on -inf bias"
    assert not torch.isnan(stats).any(), "forward stats has NaN on -inf bias"
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=rtol)
    live = torch.isfinite(ref_lse)
    if live.any():
        torch.testing.assert_close(
            stats.squeeze(-1)[live], ref_lse[live], atol=1e-2, rtol=1e-2
        )
    dead = ~torch.isfinite(ref_lse)
    if dead.any():
        assert torch.all(o[dead] == 0), "dead row output must be 0"
        assert torch.isinf(stats.squeeze(-1)[dead]).all(), "dead row stats must be inf"


@pytest.mark.parametrize(
    "mask",
    [
        Mask(alignment="br", left=None, right=0),
        Mask(alignment="tl", left=16, right=0),
        Mask(alignment="br", left=8, right=4),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_infinite_band_masks(sdpa_device, mask, dtype):
    torch.manual_seed(303)
    b, h, sq, sk, d = 2, 4, 325, 67, 64
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    o = torch.full((b, h, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (b, h, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale, mask=mask)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    ref_o, ref_lse = reference_attention(q, k, v, scale, mask=mask)
    assert not torch.isnan(o).any(), "forward output has NaN on band mask"
    assert not torch.isnan(stats).any(), "forward stats has NaN on band mask"
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=rtol)
    live = torch.isfinite(ref_lse)
    if live.any():
        torch.testing.assert_close(
            stats.squeeze(-1)[live], ref_lse[live], atol=1e-2, rtol=1e-2
        )
    dead = ~torch.isfinite(ref_lse)
    if dead.any():
        assert torch.all(o[dead] == 0), "dead row output must be 0"
        assert torch.isinf(stats.squeeze(-1)[dead]).all(), "dead row stats must be inf"
