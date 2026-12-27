# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared FP32/FP64 reference math and hipDNN fallback helpers for adversarial tests."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
from pathlib import Path
import sys

import hipdnn_sdpa
import torch


@dataclass(frozen=True)
class _FallbackMask:
    alignment: str
    left: int | None
    right: int | None


@dataclass(frozen=True, eq=False)
class _FallbackVarlen:
    seq_len_q: torch.Tensor
    seq_len_kv: torch.Tensor
    pos_q: torch.Tensor | None
    pos_kv: torch.Tensor | None
    max_sq: int
    max_sk: int


@dataclass(frozen=True, eq=False)
class _FallbackDropout:
    p: float
    seed: torch.Tensor
    offset: torch.Tensor


Mask = getattr(hipdnn_sdpa, "Mask", _FallbackMask)
Varlen = getattr(hipdnn_sdpa, "Varlen", _FallbackVarlen)
Dropout = getattr(hipdnn_sdpa, "Dropout", _FallbackDropout)


def record_fwd_ref(reason: str) -> None:
    """Record a reference-forward fallback with the active conformance plugin, if loaded."""
    plugin = sys.modules.get("hipdnn_aotriton_plugin")
    if plugin is not None and hasattr(plugin, "record"):
        plugin.record("fwd", "ref", reason)


def _load_reference_module():
    if "reference_attention" in sys.modules:
        return sys.modules["reference_attention"]
    try:
        return importlib.import_module("reference_attention")
    except ModuleNotFoundError as exc:
        if exc.name != "reference_attention":
            raise
    path = Path(__file__).resolve().parents[1] / "aotriton" / "reference_attention.py"
    spec = importlib.util.spec_from_file_location("reference_attention", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reference_attention"] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop("reference_attention", None)
        raise
    return module


_ref_mod = _load_reference_module()
band_keep = _ref_mod.band_keep
reference_attention = _ref_mod.reference_attention
reference_forward_into = _ref_mod.reference_forward_into


def manual_fp32_attention_fwd_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    *,
    mask=None,
    bias: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Manual FP32 forward+backward attention avoiding autograd ``-inf - (-inf)`` NaNs.

    Returns ``(O_fp32, LSE_fp32, dQ_fp32, dK_fp32, dV_fp32, dB_fp32_or_None)``.
    """
    if bias is not None and bias.ndim > 4:
        raise ValueError(f"bias must have at most 4 dimensions, got {bias.ndim}")
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    dof = do.to(torch.float32)
    hq, hk = qf.shape[1], kf.shape[1]
    group = hq // hk
    kf_exp = kf.repeat_interleave(group, dim=1) if group > 1 else kf
    vf_exp = vf.repeat_interleave(group, dim=1) if group > 1 else vf

    scores = (qf @ kf_exp.transpose(-1, -2)) * scale
    if bias is not None:
        scores = scores + bias.to(torch.float32)
    if mask is not None:
        visible = band_keep(mask, qf.shape[2], kf_exp.shape[2], q.device)
        scores = scores.masked_fill(~visible, float("-inf"))

    row_max = scores.max(dim=-1, keepdim=True).values
    dead = torch.isneginf(row_max)
    safe_scores = torch.where(dead, torch.zeros_like(scores), scores)
    safe_max = torch.where(dead, torch.zeros_like(row_max), row_max)
    exp_scores = torch.where(
        dead, torch.zeros_like(scores), torch.exp(safe_scores - safe_max)
    )
    denom = exp_scores.sum(dim=-1, keepdim=True)
    probs = torch.where(
        denom > 0,
        exp_scores / torch.where(denom > 0, denom, torch.ones_like(denom)),
        torch.zeros_like(exp_scores),
    )
    o = probs @ vf_exp
    lse_finite = row_max.squeeze(-1) + torch.log(denom.squeeze(-1))
    lse = torch.where(
        dead.squeeze(-1),
        torch.full_like(lse_finite, float("inf")),
        lse_finite,
    )

    dv_exp = probs.transpose(-1, -2) @ dof
    dp = dof @ vf_exp.transpose(-1, -2)
    delta = (dof * o).sum(dim=-1, keepdim=True)
    ds = probs * (dp - delta)
    dq = (ds @ kf_exp) * scale
    dk_exp = (ds.transpose(-1, -2) @ qf) * scale

    if group > 1:
        b_sz, _, sk, dv_dim = vf.shape
        dk = dk_exp.view(b_sz, hk, group, sk, kf.shape[-1]).sum(dim=2)
        dv = dv_exp.view(b_sz, hk, group, sk, dv_dim).sum(dim=2)
    else:
        dk, dv = dk_exp, dv_exp

    db = None
    if bias is not None:
        pad = 4 - bias.ndim
        reduce_dims = list(range(pad))
        for i, size in enumerate(bias.shape):
            if size == 1 and ds.shape[pad + i] != 1:
                reduce_dims.append(pad + i)
        db = ds.sum(dim=tuple(reduce_dims), keepdim=True) if reduce_dims else ds
        db = db.reshape(bias.shape)

    return o, lse, dq, dk, dv, db


def fwd_with_ref_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    o: torch.Tensor,
    stats: torch.Tensor,
    scale: float,
    bias: torch.Tensor | None = None,
    mask=None,
    dropout=None,
    varlen=None,
) -> str | None:
    """Run ``hipdnn_sdpa.sdpa_fwd``; on ``EngineDeclined``, compute FP32 ref and record ``fwd:ref``."""
    try:
        return hipdnn_sdpa.sdpa_fwd(
            q,
            k,
            v,
            o=o,
            stats=stats,
            scale=scale,
            bias=bias,
            mask=mask,
            dropout=dropout,
            varlen=varlen,
        )
    except hipdnn_sdpa.EngineDeclined as exc:
        reference_forward_into(
            q,
            k,
            v,
            o=o,
            stats=stats,
            scale=scale,
            bias=bias,
            mask=mask,
            varlen=varlen,
        )
        record_fwd_ref(exc.reason)
        return None


def assert_fwd_matches_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    o: torch.Tensor,
    stats: torch.Tensor,
    scale: float,
    bias: torch.Tensor | None = None,
    mask=None,
    allow_dead_rows: bool = False,
) -> None:
    """Validate hipDNN forward ``o`` and ``stats`` against FP32 ``reference_attention``."""
    if allow_dead_rows:
        assert not torch.isnan(o).any(), "hipDNN forward O contains NaN"
        assert not torch.isnan(stats).any(), "hipDNN forward stats contains NaN"
    else:
        assert torch.isfinite(o).all(), "hipDNN forward O contains NaN/inf"
        assert torch.isfinite(stats).all(), "hipDNN forward stats contains NaN/inf"

    ref_o, ref_lse = reference_attention(q, k, v, scale, bias=bias, mask=mask)
    tol = 2e-2 if q.dtype == torch.bfloat16 else 5e-3
    torch.testing.assert_close(o, ref_o.to(o.dtype), atol=tol, rtol=tol)
    ref_stats = ref_lse[..., None]
    if allow_dead_rows:
        live = torch.isfinite(ref_stats)
        if live.any():
            torch.testing.assert_close(stats[live], ref_stats[live], atol=tol, rtol=tol)
        dead = ~live
        if dead.any():
            assert torch.all(
                o[dead.expand_as(o)] == 0
            ), "hipDNN forward O non-zero on dead rows"
            assert torch.isinf(
                stats[dead]
            ).all(), "hipDNN forward stats must be +/-inf on dead rows (not finite garbage or NaN)"
    else:
        torch.testing.assert_close(stats, ref_stats, atol=tol, rtol=tol)
