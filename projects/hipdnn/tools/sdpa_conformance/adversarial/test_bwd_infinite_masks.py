# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward fast-math (-inf) mask stress tests against manual FP32 reference."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import (
    Mask,
    assert_fwd_matches_ref,
    fwd_with_ref_fallback,
    manual_fp32_attention_fwd_bwd,
)


@pytest.mark.parametrize(
    "pattern",
    ["scattered_ninf", "single_live_tail", "dead_rows_cols", "dead_plane"],
)
@pytest.mark.parametrize("sk", [72, 73])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_infinite_additive_bias(sdpa_device, pattern, sk, dtype):
    torch.manual_seed(1212 + len(pattern) + sk)
    b, h, sq, d = 2, 4, 67, 64
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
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
    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
        is not None
    ):
        assert_fwd_matches_ref(
            q, k, v, o=o, stats=stats, scale=scale, bias=bias, allow_dead_rows=True
        )

    dq = torch.full_like(q, float("nan"))
    dk = torch.full_like(k, float("nan"))
    dv = torch.full_like(v, float("nan"))

    try:
        hipdnn_sdpa.sdpa_bwd(
            q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale, bias=bias
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    for name, grad in (("dQ", dq), ("dK", dk), ("dV", dv)):
        assert not torch.isnan(grad).any(), f"{name} has NaN on -inf bias ({pattern})"

    _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, bias=bias
    )
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "mask",
    [
        Mask(alignment="br", left=None, right=0),
        Mask(alignment="tl", left=16, right=0),
        Mask(alignment="br", left=8, right=4),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_infinite_band_masks(sdpa_device, mask, dtype):
    torch.manual_seed(1313)
    b, h, sq, sk, d = 2, 4, 325, 67, 64
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)

    o = torch.full((b, h, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (b, h, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )
    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, mask=mask)
        is not None
    ):
        assert_fwd_matches_ref(
            q, k, v, o=o, stats=stats, scale=scale, mask=mask, allow_dead_rows=True
        )

    dq = torch.full_like(q, float("nan"))
    dk = torch.full_like(k, float("nan"))
    dv = torch.full_like(v, float("nan"))

    try:
        hipdnn_sdpa.sdpa_bwd(
            q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale, mask=mask
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    for name, grad in (("dQ", dq), ("dK", dk), ("dV", dv)):
        assert not torch.isnan(grad).any(), f"{name} has NaN on band mask"

    _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, mask=mask
    )
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(dtype), atol=atol, rtol=rtol)
