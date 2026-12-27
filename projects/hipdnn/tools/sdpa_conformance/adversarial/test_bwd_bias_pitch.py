# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward tight/odd-pitch bias and dB guard-page and NaN-slack tests."""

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


def _ceil8(x: int) -> int:
    return ((x + 7) // 8) * 8


def _child_bwd_bias_pitch(payload: dict) -> None:
    if "tensors_pt" in payload:
        data = torch.load(
            payload["tensors_pt"], map_location=payload["device"], weights_only=True
        )
    else:
        data = payload["tensors"]
    q, k, v = data["q"], data["k"], data["v"]
    o, do, stats, bias_in = data["o"], data["do"], data["stats"], data["bias"]
    scale = float(payload["scale"])
    with_dbias = bool(payload.get("with_dbias", True))
    device = q.device

    if device.type == "cuda":
        from adversarial.guard_page import guarded_copy

        bias = guarded_copy(bias_in)
        dbias = guarded_copy(torch.empty_like(bias_in)) if with_dbias else None
    else:
        bias = bias_in
        dbias = torch.empty_like(bias_in) if with_dbias else None

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

    hipdnn_sdpa.sdpa_bwd(
        q, k, v, o, do, stats, dq=dq, dk=dk, dv=dv, scale=scale, dbias=dbias, bias=bias
    )
    if device.type == "cuda":
        torch.cuda.synchronize()

    _, _, ref_dq, ref_dk, ref_dv, ref_db = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, bias=bias_in
    )
    atol = 5e-2 if q.dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if q.dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(q.dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(q.dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(q.dtype), atol=atol, rtol=rtol)
    if with_dbias:
        torch.testing.assert_close(dbias, ref_db.to(q.dtype), atol=atol, rtol=rtol)


def _run_bwd_bias_pitch_guarded(
    sdpa_device,
    fake_mode: bool,
    sk: int,
    dtype: str,
    *,
    with_dbias: bool,
    seed_base: int,
) -> None:
    torch_dtype = getattr(torch, dtype)
    torch.manual_seed(seed_base + sk)
    b, h, sq, d = 2, 4, 19, 64
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=torch_dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=torch_dtype, device=sdpa_device)
    bias = torch.randn((b, h, sq, sk), dtype=torch_dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    o = torch.empty((b, h, sq, d), dtype=torch_dtype, device=sdpa_device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)

    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
        is not None
    ):
        assert_fwd_matches_ref(q, k, v, o=o, stats=stats, scale=scale, bias=bias)

    tensors = {"q": q, "k": k, "v": v, "o": o, "do": do, "stats": stats, "bias": bias}
    if fake_mode:
        run_in_subprocess(
            "adversarial.test_bwd_bias_pitch:_child_bwd_bias_pitch",
            fake_mode=True,
            direction="bwd",
            payload={
                "tensors": tensors,
                "scale": scale,
                "device": str(sdpa_device),
                "with_dbias": with_dbias,
            },
        )
        return

    with tempfile.NamedTemporaryFile(
        suffix=".pt", prefix="sdpa_bwd_bias_", delete=False
    ) as tf:
        pt_path = Path(tf.name)
    try:
        torch.save({k_: t.cpu() for k_, t in tensors.items()}, pt_path)
        run_in_subprocess(
            "adversarial.test_bwd_bias_pitch:_child_bwd_bias_pitch",
            fake_mode=False,
            direction="bwd",
            payload={
                "tensors_pt": str(pt_path),
                "scale": scale,
                "device": str(sdpa_device),
                "with_dbias": with_dbias,
            },
        )
    finally:
        pt_path.unlink(missing_ok=True)


@pytest.mark.parametrize("sk", [17, 33, 65, 131])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_bwd_bias_odd_pitch_guarded(
    vmm_guard_canary, sdpa_device, fake_mode, sk, dtype
):
    _run_bwd_bias_pitch_guarded(
        sdpa_device, fake_mode, sk, dtype, with_dbias=False, seed_base=909
    )


@pytest.mark.parametrize("sk", [16, 24, 64, 136])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_bwd_dbias_tight_pitch_guarded(
    vmm_guard_canary, sdpa_device, fake_mode, sk, dtype
):
    _run_bwd_bias_pitch_guarded(
        sdpa_device, fake_mode, sk, dtype, with_dbias=True, seed_base=950
    )


@pytest.mark.parametrize("sk", [17, 33, 65])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_bias_nan_slack_preserved(sdpa_device, sk, dtype):
    torch.manual_seed(1010 + sk)
    b, h, sq, d = 2, 4, 19, 64
    sk_pad = _ceil8(sk) + 8
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    v = torch.randn((b, h, sk, d), dtype=dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)

    bias_buf = torch.full(
        (b, h, sq, sk_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    db_buf = torch.full(
        (b, h, sq, sk_pad), float("nan"), dtype=dtype, device=sdpa_device
    )
    bias = bias_buf[:, :, :, :sk]
    bias.copy_(torch.randn((b, h, sq, sk), dtype=dtype, device=sdpa_device))
    dbias = db_buf[:, :, :, :sk]

    o = torch.empty((b, h, sq, d), dtype=dtype, device=sdpa_device)
    stats = torch.empty((b, h, sq, 1), dtype=torch.float32, device=sdpa_device)
    if (
        fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
        is not None
    ):
        assert_fwd_matches_ref(q, k, v, o=o, stats=stats, scale=scale, bias=bias)

    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)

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

    assert torch.isfinite(dbias).all(), "active dB contains NaN/inf"
    assert torch.isnan(db_buf[:, :, :, sk:]).all(), "dB slack past Sk overwritten"

    _, _, ref_dq, ref_dk, ref_dv, ref_db = manual_fp32_attention_fwd_bwd(
        q, k, v, do, scale, bias=bias
    )
    atol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    rtol = 5e-2 if dtype == torch.bfloat16 else 2e-2
    torch.testing.assert_close(dq, ref_dq.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dk, ref_dk.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dv, ref_dv.to(dtype), atol=atol, rtol=rtol)
    torch.testing.assert_close(dbias, ref_db.to(dtype), atol=atol, rtol=rtol)
