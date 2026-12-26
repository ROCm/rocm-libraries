# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward numerical hazard tests: lazy_rescale drift, null-stats dead tiles, and bf16 P truncation bias."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import Mask, reference_attention


@pytest.mark.parametrize("s", [289, 512])
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_stats", [True, False])
def test_fwd_lazy_rescale_unit_scale(sdpa_device, s, d, dtype, with_stats):
    """lazy_rescale: ``sm_scale=1.0`` catches lazy running-max fp16 infs and ~2x bf16 max error."""
    torch.manual_seed(404 + d)
    b, h = 1, 4
    scale = 1.0
    q = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    v = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device).uniform_(-1.0, 1.0)
    o = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device)
    stats = (
        torch.empty((b, h, s, 1), dtype=torch.float32, device=sdpa_device)
        if with_stats
        else None
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    assert torch.isfinite(o).all(), "lazy_rescale: non-finite output at sm_scale=1.0"
    ref_o, _ = reference_attention(
        q, k, v, scale, work_dtype=torch.float64, out_dtype=torch.float64
    )
    max_err = (o.to(torch.float64) - ref_o).abs().max().item()
    q_f64 = q.to(torch.float64)
    k_f64 = k.to(torch.float64)
    v_f64 = v.to(torch.float64)
    scores_f64 = (q_f64 @ k_f64.transpose(-1, -2)) * scale
    scores_f64 = scores_f64 - scores_f64.max(dim=-1, keepdim=True).values
    p_f64 = torch.exp(scores_f64)
    p_f64 = p_f64 / p_f64.sum(dim=-1, keepdim=True)
    clean_o = (p_f64.to(dtype).to(torch.float64) @ v_f64).to(dtype).to(torch.float64)
    floor = (clean_o - ref_o).abs().max().item()
    bound = max(1.8 * floor, 1.5 * torch.finfo(dtype).eps)
    assert (
        max_err <= bound
    ), f"lazy_rescale max |err|={max_err:.6g} exceeds bound {bound:.6g}"


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_stats", [True, False])
def test_fwd_lazy_rescale_skip_branch_drift(sdpa_device, d, dtype, with_stats):
    """lazy_rescale skip branch: monotonic +2.25/64-key-chunk (+4.5/128-key-tile) score shifts keep (m_tile - m_row)*log2(e) <= 8.0."""
    torch.manual_seed(454 + d)
    b, h, s = 1, 4, 512
    scale = 1.0 / math.sqrt(d)

    q = 0.25 * torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    k = 0.25 * torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    q[:, :, :, 0] = math.sqrt(d)
    for tile_idx in range(s // 64):
        k[:, :, tile_idx * 64 : (tile_idx + 1) * 64, 0] = 2.25 * tile_idx
    v = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device).uniform_(-1.0, 1.0)
    o = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device)
    stats = (
        torch.empty((b, h, s, 1), dtype=torch.float32, device=sdpa_device)
        if with_stats
        else None
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    assert torch.isfinite(o).all(), "lazy_rescale skip branch: non-finite output"
    ref_o, _ = reference_attention(
        q, k, v, scale, work_dtype=torch.float64, out_dtype=torch.float64
    )
    max_err = (o.to(torch.float64) - ref_o).abs().max().item()
    bound = 1.4e-2 if dtype is torch.bfloat16 else 2.0e-3
    assert (
        max_err <= bound
    ), f"lazy_rescale skip branch max |err|={max_err:.6g} exceeds bound {bound:.6g}"


@pytest.mark.parametrize("d", [64, 128, 192, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_stats", [True, False])
def test_fwd_causal_wave_row_independence(sdpa_device, d, dtype, with_stats):
    """Causal wave-row independence: perturbing key k_idx must not change output rows 0..k_idx-1.

    Probes both an interior diagonal key (287, inside the dual-wave SWP main loop on
    BLOCK_M=256/BLOCK_N=64) and the final key (s-1, inside the epilogue / RDNA final tile).
    """
    torch.manual_seed(484 + d)
    b, h, s = 1, 2, 512
    scale = 1.0 / math.sqrt(d)
    mask = Mask(alignment="tl", left=None, right=0)

    q = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    o1 = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device)
    o2 = torch.empty((b, h, s, d), dtype=dtype, device=sdpa_device)
    stats1 = (
        torch.empty((b, h, s, 1), dtype=torch.float32, device=sdpa_device)
        if with_stats
        else None
    )
    stats2 = (
        torch.empty((b, h, s, 1), dtype=torch.float32, device=sdpa_device)
        if with_stats
        else None
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o1, stats=stats1, scale=scale, mask=mask)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    for k_idx in (287, s - 1):
        k2 = k.clone()
        k2[:, :, k_idx, :] = 16.0 * torch.where(q[:, :, k_idx, :] >= 0, 1.0, -1.0).to(
            dtype
        )
        try:
            hipdnn_sdpa.sdpa_fwd(q, k2, v, o=o2, stats=stats2, scale=scale, mask=mask)
        except hipdnn_sdpa.EngineDeclined as exc:
            pytest.skip(f"declined: {exc.direction} {exc.reason}")
        assert torch.equal(
            o1[:, :, :k_idx, :], o2[:, :, :k_idx, :]
        ), f"causal rows 0..{k_idx - 1} changed when only key {k_idx} was perturbed"
        if with_stats:
            assert torch.equal(stats1[:, :, :k_idx, :], stats2[:, :, :k_idx, :]), (
                f"causal stats rows 0..{k_idx - 1} changed when only key {k_idx} "
                "was perturbed"
            )


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_null_stats_dead_tiles(sdpa_device, dtype):
    """null-stats dead-tile: ``stats=None`` on wholly-masked dead tiles must output finite zeros."""
    torch.manual_seed(505)
    b, h, sq, sk, d = 2, 4, 384, 64, 64
    scale = 1.0 / (d**0.5)
    mask = Mask(alignment="br", left=None, right=0)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    o = torch.full((b, h, sq, d), float("nan"), dtype=dtype, device=sdpa_device)

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=None, scale=scale, mask=mask)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    assert torch.isfinite(
        o
    ).all(), "null-stats dead-tile: NaN/inf on dead tiles with stats=None"
    assert torch.all(
        o[:, :, : sq - sk, :] == 0
    ), "null-stats dead-tile: non-zero output on wholly-masked dead prefix"
    ref_o, _ = reference_attention(q, k, v, scale, mask=mask)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=atol)


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_null_stats_dead_tiles_bshd_bias(sdpa_device, d, dtype):
    """null-stats dead-tile for rocKE dense: BSHD layout + stats=None + fp32 -inf bias on rows 0..63."""
    torch.manual_seed(555 + d)
    b, h, sq, sk = 2, 4, 128, 64
    scale = 1.0 / (d**0.5)

    q = torch.randn((b, sq, h, d), dtype=dtype, device=sdpa_device).transpose(1, 2)
    k = torch.randn((b, sk, h, d), dtype=dtype, device=sdpa_device).transpose(1, 2)
    v = torch.randn((b, sk, h, d), dtype=dtype, device=sdpa_device).transpose(1, 2)
    o = torch.full(
        (b, sq, h, d), float("nan"), dtype=dtype, device=sdpa_device
    ).transpose(1, 2)
    bias = torch.zeros((b, h, sq, sk), dtype=torch.float32, device=sdpa_device)
    bias[:, :, :64, :] = float("-inf")

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=None, scale=scale, bias=bias)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    assert torch.isfinite(
        o
    ).all(), "null-stats dead-tile BSHD+bias: NaN/inf with stats=None"
    assert torch.all(
        o[:, :, :64, :] == 0
    ), "null-stats dead-tile BSHD+bias: non-zero output on masked rows 0..63"
    ref_o, _ = reference_attention(q, k, v, scale, bias=bias)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(
        o[:, :, 64:, :], ref_o[:, :, 64:, :], atol=atol, rtol=atol
    )


@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("with_stats", [True, False])
def test_fwd_bf16_one_signed_values_mean_bias(sdpa_device, d, with_stats):
    """bf16 P truncation: one-signed ``V ~ U[0, 1)`` catches bf16 ``P`` truncation bias."""
    torch.manual_seed(606 + d)
    b, h, sq, sk = 2, 4, 128, 128
    scale = 1.0 / (d**0.5)

    q = torch.randn((b, h, sq, d), dtype=torch.bfloat16, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=torch.bfloat16, device=sdpa_device)
    v = torch.rand((b, h, sk, d), dtype=torch.bfloat16, device=sdpa_device)
    o = torch.empty((b, h, sq, d), dtype=torch.bfloat16, device=sdpa_device)
    stats = (
        torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)
        if with_stats
        else None
    )

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    ref_o, _ = reference_attention(
        q, k, v, scale, work_dtype=torch.float64, out_dtype=torch.float64
    )
    ref_f64 = ref_o.to(torch.float64)
    mean_bias = (o.to(torch.float64) - ref_f64).mean().abs().item()
    eps_bf16 = torch.finfo(torch.bfloat16).eps
    bound = (eps_bf16 / 8.0) * ref_f64.abs().mean().item()
    assert (
        mean_bias <= bound
    ), f"bf16 P truncation signed mean bias {mean_bias:.6g} > {bound:.6g}"
