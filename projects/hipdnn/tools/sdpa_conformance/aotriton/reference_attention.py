# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pure-PyTorch FP32/FP64 reference attention shared by AOTriton shim and adversarial tests."""

from __future__ import annotations

import torch

_HEAD_SLICE_WIDTH = 32


def _matmul_head_slices(probs: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    """Multiply ``probs @ vf`` in contiguous 32-column head-dim slices.

    Wide GPU FP32 SGEMMs (for example N=384/512 on gfx1201) can partition the N
    dimension across tiles with different K-reduction orders, causing columns 32
    apart to differ by 1 ULP even when every column of V is identical. Slicing V
    into contiguous 32-column blocks gives every 32-column tile the same BLAS
    geometry and keeps the reference forward bitwise 32-column invariant for
    ``test_head_dim_slices`` under ``mode=ref-fwd``.
    """
    d = vf.shape[-1]
    if d <= _HEAD_SLICE_WIDTH:
        return torch.matmul(probs, vf)
    out = torch.empty((*probs.shape[:-1], d), dtype=probs.dtype, device=probs.device)
    for c in range(0, d, _HEAD_SLICE_WIDTH):
        end = min(c + _HEAD_SLICE_WIDTH, d)
        out[..., c:end] = torch.matmul(probs, vf[..., c:end].contiguous())
    return out


def band_keep(mask, sq: int, sk: int, device) -> torch.Tensor:
    """Boolean [sq, sk] of positions a ``Mask`` leaves visible (cuDNN band convention)."""
    if mask.left is not None and (mask.left == 0 or mask.left < -1):
        raise ValueError(f"invalid mask.left={mask.left} (SEM-005)")
    if mask.right is not None and mask.right < -1:
        raise ValueError(f"invalid mask.right={mask.right}")
    q_idx = torch.arange(sq, device=device)[:, None]
    k_idx = torch.arange(sk, device=device)[None, :]
    diagonal = k_idx - q_idx if mask.alignment == "tl" else (k_idx - sk) - (q_idx - sq)
    keep = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if mask.right is not None and mask.right != -1:
        keep &= diagonal <= mask.right
    if mask.left is not None and mask.left != -1:
        keep &= diagonal > -mask.left
    return keep


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    mask=None,
    bias: torch.Tensor | None = None,
    keep: torch.Tensor | None = None,
    p: float | None = 0.0,
    *,
    work_dtype: torch.dtype | None = None,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Manual FP32/FP64 forward attention over 4-D ``[B, H, S, D]`` tensors.

    Returns ``(O, LSE_fp32)`` where dead rows (all ``-inf`` scores) produce
    ``O = 0.0`` and ``LSE = +inf`` without NaNs. ``keep`` (``[B, Hq, Sq, Sk]``
    bool) is the dropout keep mask; kept probabilities are scaled by ``1 / (1 - p)``.
    """
    if work_dtype is None:
        work_dtype = (
            torch.float32
            if q.dtype in (torch.float16, torch.bfloat16)
            else torch.float64
        )
    qf, kf, vf = q.to(work_dtype), k.to(work_dtype), v.to(work_dtype)
    hq, hk = qf.shape[1], kf.shape[1]
    if hq != hk:
        kf = kf.repeat_interleave(hq // hk, dim=1)
        vf = vf.repeat_interleave(hq // hk, dim=1)
    scores = (qf @ kf.transpose(-1, -2)) * scale
    if bias is not None:
        scores = scores + bias.to(work_dtype)
    if mask is not None:
        visible = band_keep(mask, qf.shape[2], kf.shape[2], q.device)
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
    if keep is not None:
        probs = probs * keep / (1.0 - p)
    out = _matmul_head_slices(probs, vf).to(q.dtype if out_dtype is None else out_dtype)
    lse_finite = row_max.squeeze(-1) + torch.log(denom.squeeze(-1))
    lse = torch.where(
        dead.squeeze(-1),
        torch.full_like(lse_finite, float("inf")),
        lse_finite,
    )
    return out, lse.to(torch.float32)


def reference_forward_into(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    o: torch.Tensor,
    stats: torch.Tensor,
    scale: float,
    bias: torch.Tensor | None = None,
    mask=None,
    keep: torch.Tensor | None = None,
    p: float | None = 0.0,
    varlen=None,
) -> None:
    """Populate caller-allocated ``o`` and ``stats`` with FP32 reference forward."""
    if varlen is None:
        out, lse = reference_attention(
            q, k, v, scale, mask=mask, bias=bias, keep=keep, p=p
        )
        o.copy_(out)
        stats.copy_(lse[..., None])
        return
    if bias is not None:
        while bias.ndim < 4:
            bias = bias.unsqueeze(0)
    seq_q = varlen.seq_len_q.tolist()
    seq_k = varlen.seq_len_kv.tolist()
    pos_q = None if varlen.pos_q is None else varlen.pos_q.tolist()
    pos_k = None if varlen.pos_kv is None else varlen.pos_kv.tolist()
    for z, (sq, sk) in enumerate(zip(seq_q, seq_k)):
        if pos_q is None:
            qs = (slice(z, z + 1), slice(None), slice(0, sq))
            ks = (slice(z, z + 1), slice(None), slice(0, sk))
        else:
            qs = (slice(None), slice(None), slice(pos_q[z], pos_q[z] + sq))
            ks = (slice(None), slice(None), slice(pos_k[z], pos_k[z] + sk))
        kz = None if keep is None else keep[z : z + 1, :, :sq, :sk]
        if bias is None:
            bz = None
        else:
            b0 = slice(None) if bias.shape[0] == 1 else slice(z, z + 1)
            b2 = slice(None) if bias.shape[2] == 1 else slice(0, sq)
            b3 = slice(None) if bias.shape[3] == 1 else slice(0, sk)
            bz = bias[b0, slice(None), b2, b3]
        out, lse = reference_attention(
            q[qs], k[ks], v[ks], scale, mask=mask, bias=bz, keep=kz, p=p
        )
        o[qs] = out
        stats[qs] = lse[..., None]
