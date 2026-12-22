# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Forward guard-page OOB tests on ragged seqlen_k tails."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import reference_attention
from adversarial._subprocess import run_in_subprocess


def _child_fwd_kv_bounds(payload: dict) -> None:
    sk = int(payload["sk"])
    d = int(payload["d"])
    dtype = getattr(torch, payload["dtype"])
    device_name = payload["device"]
    device = torch.device(device_name)

    torch.manual_seed(42 + sk + d)
    b, h, sq = 1, 1, 200
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=device)
    k_host = torch.randn((b, h, sk, d), dtype=dtype, device=device)
    v_host = torch.randn((b, h, sk, d), dtype=dtype, device=device)

    if device.type == "cuda":
        from adversarial.guard_page import guarded_copy

        k = guarded_copy(k_host)
        v = guarded_copy(v_host)
    else:
        k, v = k_host, v_host

    o = torch.empty((b, h, sq, d), dtype=dtype, device=device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=device)

    hipdnn_sdpa.sdpa_fwd(q, k, v, o=o, stats=stats, scale=scale)
    if device.type == "cuda":
        torch.cuda.synchronize()

    ref_o, ref_lse = reference_attention(q, k_host, v_host, scale)
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o, atol=atol, rtol=rtol)
    torch.testing.assert_close(stats.squeeze(-1), ref_lse, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("sk", [17, 63, 129, 250, 257])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_fwd_kv_bounds_guarded(vmm_guard_canary, sdpa_device, fake_mode, sk, d, dtype):
    run_in_subprocess(
        "adversarial.test_fwd_kv_bounds:_child_fwd_kv_bounds",
        fake_mode=fake_mode,
        direction="fwd",
        payload={"sk": sk, "d": d, "dtype": dtype, "device": str(sdpa_device)},
    )
