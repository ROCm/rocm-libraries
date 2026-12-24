# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward guard-page OOB tests on ragged seqlen_k tails."""

from __future__ import annotations

import math
from pathlib import Path
import tempfile

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import (
    assert_fwd_matches_ref,
    fwd_with_ref_fallback,
    manual_fp32_attention_fwd_bwd,
)
from adversarial._subprocess import run_in_subprocess


def _child_bwd_kv_bounds(payload: dict) -> None:
    if "tensors_pt" in payload:
        data = torch.load(
            payload["tensors_pt"], map_location=payload["device"], weights_only=True
        )
    else:
        data = payload["tensors"]
    q_in, k_in, v_in = data["q"], data["k"], data["v"]
    o, do_in, stats = data["o"], data["do"], data["stats"]
    scale = float(payload["scale"])
    device = q_in.device

    if device.type == "cuda":
        from adversarial.guard_page import guarded_copy

        q = guarded_copy(q_in)
        k = guarded_copy(k_in)
        v = guarded_copy(v_in)
        do = guarded_copy(do_in)
        dk = guarded_copy(torch.empty_like(k_in))
        dv = guarded_copy(torch.empty_like(v_in))
    else:
        q, k, v, do = q_in, k_in, v_in, do_in
        dk = torch.empty_like(k_in)
        dv = torch.empty_like(v_in)
    dq = torch.empty_like(q_in)

    hipdnn_sdpa.sdpa_bwd(q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale)
    if device.type == "cuda":
        torch.cuda.synchronize()

    _, _, ref_dq, ref_dk, ref_dv, _ = manual_fp32_attention_fwd_bwd(
        q_in, k_in, v_in, do_in, scale
    )
    atol = 5e-2 if q.dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if q.dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(q.dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(q.dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(q.dtype), atol=atol, rtol=rtol)


@pytest.mark.parametrize("sk", [17, 63, 129, 250, 257])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_bwd_kv_bounds_guarded(vmm_guard_canary, sdpa_device, fake_mode, sk, d, dtype):
    torch_dtype = getattr(torch, dtype)
    torch.manual_seed(808 + sk + d)
    b, h, sq = 1, 1, 200
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=torch_dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=torch_dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    o = torch.empty((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)

    if fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale) is not None:
        assert_fwd_matches_ref(q, k, v, o=o, stats=stats, scale=scale)

    tensors = {"q": q, "k": k, "v": v, "o": o, "do": do, "stats": stats}
    if fake_mode:
        run_in_subprocess(
            "adversarial.test_bwd_kv_bounds:_child_bwd_kv_bounds",
            fake_mode=True,
            direction="bwd",
            payload={"tensors": tensors, "scale": scale, "device": str(sdpa_device)},
        )
        return

    with tempfile.NamedTemporaryFile(
        suffix=".pt", prefix="sdpa_bwd_kv_", delete=False
    ) as tf:
        pt_path = Path(tf.name)
    try:
        torch.save({k_: t.cpu() for k_, t in tensors.items()}, pt_path)
        run_in_subprocess(
            "adversarial.test_bwd_kv_bounds:_child_bwd_kv_bounds",
            fake_mode=False,
            direction="bwd",
            payload={
                "tensors_pt": str(pt_path),
                "scale": scale,
                "device": str(sdpa_device),
            },
        )
    finally:
        pt_path.unlink(missing_ok=True)
