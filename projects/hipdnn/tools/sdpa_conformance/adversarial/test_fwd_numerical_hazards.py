# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward numerical hazard tests: Mistake 17 (lazy_rescale), Mistake 15 (null stats), Mistake 16 (P bias)."""

from __future__ import annotations

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import Mask, reference_attention


@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_stats", [True, False])
def test_fwd_lazy_rescale_unit_scale(sdpa_device, d, dtype, with_stats):
    """Mistake 17: ``sm_scale=1.0`` catches lazy running-max fp16 infs and ~2x bf16 max error."""
    torch.manual_seed(404 + d)
    b, h, s = 1, 4, 289
    scale = 1.0

    q = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, s, d), dtype=dtype, device=sdpa_device)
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

    assert torch.isfinite(o).all(), "Mistake 17: non-finite output at sm_scale=1.0"
    ref_o, _ = reference_attention(
        q, k, v, scale, work_dtype=torch.float64, out_dtype=torch.float64
    )
    max_err = (o.to(torch.float64) - ref_o).abs().max().item()
    bound = 1.4e-2 if dtype is torch.bfloat16 else 2.5e-3
    assert (
        max_err <= bound
    ), f"Mistake 17 max |err|={max_err:.6g} exceeds bound {bound:.6g}"


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_null_stats_dead_tiles(sdpa_device, dtype):
    """Mistake 15: ``stats=None`` on wholly-masked dead tiles must output finite zeros."""
    torch.manual_seed(505)
    b, h, sq, sk, d = 2, 4, 128, 64, 64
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

    assert torch.isfinite(o).all(), "Mistake 15: NaN/inf on dead tiles with stats=None"
    assert torch.all(
        o[:, :, : sq - sk, :] == 0
    ), "Mistake 15: non-zero output on wholly-masked dead prefix"
    ref_o, _ = reference_attention(q, k, v, scale, mask=mask)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=atol)


@pytest.mark.parametrize("d", [64, 128])
def test_fwd_bf16_one_signed_values_mean_bias(sdpa_device, d):
    """Mistake 16: one-signed ``V ~ U[0, 1)`` catches bf16 ``P`` truncation bias."""
    torch.manual_seed(606 + d)
    b, h, sq, sk = 2, 4, 128, 128
    scale = 1.0 / (d**0.5)

    q = torch.randn((b, h, sq, d), dtype=torch.bfloat16, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=torch.bfloat16, device=sdpa_device)
    v = torch.rand((b, h, sk, d), dtype=torch.bfloat16, device=sdpa_device)
    o = torch.empty((b, h, sq, d), dtype=torch.bfloat16, device=sdpa_device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)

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
    ), f"Mistake 16 signed mean bias {mean_bias:.6g} > {bound:.6g}"
