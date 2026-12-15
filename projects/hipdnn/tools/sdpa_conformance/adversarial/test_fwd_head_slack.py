# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward tests with NaN-poisoned ceil8(D) / ceil8(Sk)+8 padding slack and NaN-init outputs."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import reference_attention


def _ceil8(x: int) -> int:
    return ((x + 7) // 8) * 8


@pytest.mark.parametrize("d", [24, 29, 53, 56, 65, 72, 120, 121])
@pytest.mark.parametrize("sk", [17, 33, 65, 129])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fwd_head_and_seq_slack_nan_poisoned(sdpa_device, d, sk, dtype):
    torch.manual_seed(101 + d + sk)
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

    q = q_buf[:, :, :sq, :d]
    k = k_buf[:, :, :sk, :d]
    v = v_buf[:, :, :sk, :d]
    q.copy_(torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device))
    k.copy_(torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device))
    v.copy_(torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device))

    o_buf = torch.full(
        (b, h, sq_pad, d_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    stats_buf = torch.full(
        (b, h, sq_pad, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )
    o = o_buf[:, :, :sq, :d]
    stats = stats_buf[:, :, :sq, :]

    try:
        hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    except hipdnn_sdpa.EngineDeclined as exc:
        pytest.skip(f"declined: {exc.direction} {exc.reason}")

    assert torch.isfinite(o).all(), "active output contains NaN/inf from slack"
    assert torch.isfinite(stats).all(), "active stats contains NaN/inf from slack"
    assert torch.isnan(o_buf[:, :, :, d:]).all(), "output head-dim slack overwritten"
    assert torch.isnan(o_buf[:, :, sq:, :]).all(), "output seq-dim slack overwritten"
    assert torch.isnan(stats_buf[:, :, sq:, :]).all(), "stats seq-dim slack overwritten"

    ref_o, ref_lse = reference_attention(q, k, v, scale)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=rtol)
    torch.testing.assert_close(stats.squeeze(-1), ref_lse, atol=1e-2, rtol=1e-2)
