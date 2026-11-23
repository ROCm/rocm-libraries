# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""hipDNN-backed replacement for AOTriton's ``aotriton_flash.py``.

The vendored suite reaches the GPU only through this module's ``attn_fwd``, ``attn_bwd``,
``attn_fwd_varlen`` and ``attn_bwd_varlen``. Each translates AOTriton's arguments into the
``hipdnn_sdpa`` contract (``Mask``, ``Varlen``, ``Dropout``, bias, stats views) and calls
``hipdnn_sdpa.sdpa_fwd`` / ``sdpa_bwd`` as module attributes at call time.

* A forward that hipDNN declines runs a pure-torch reference forward instead, so the hipDNN
  backward still receives O and the logsumexp (mode ``ref-fwd``).
* A backward decline propagates as ``EngineDeclined``; the plugin turns it into a skip.
* The plugin wraps ``sdpa_fwd`` / ``sdpa_bwd`` to record hipDNN calls and declines; the shim records
  only ``ref:`` entries (``hipdnn_aotriton_plugin.record``) for the reference fallback.

Engine pinning comes from ``HIPDNN_FWD_ENGINE`` / ``HIPDNN_BWD_ENGINE``. ``HIPDNN_FWD_ENGINE=reference``
(``conformance_contract.REFERENCE_PIN``) skips hipDNN for the forward: the reference forward runs and
the call records ``ref`` with the reason ``pinned reference``, so a backward can be tested on a forward
no hipDNN engine produced. With
``HIPDNN_SDPA_CONFORMANCE_FWD_NO_STATS`` set, the forward asks hipDNN for no Stats and fills the M buffer
with zeros: AOTriton's wrapper rejects NaN in M under ``is_testing``, and ``test_forward.py`` compares
only O. The reference fallback still fills M with the real LSE.

Three differences from AOTriton's own wrapper, all visible to the vendored tests:

* With dropout, ``encoded_softmax`` is filled from this tool's own Philox mask (``hipdnn_sdpa.philox_mask``,
  ``_keep_mask``): +0.5 where kept, -0.5 where dropped. It is not the value AOTriton's kernel writes, and
  the mask is the one hipDNN's backward reproduces, not one read back from a forward kernel.
* ``pyaotriton.hipGetLastError`` is a stub that always returns ``hipSuccess``. The vendored
  ``is_testing`` check after each call and the illegal-address handlers therefore never fire; a GPU
  fault surfaces only through the exception hipDNN or torch raises.
* A sliding window hipDNN's band cannot express declines in both directions before any hipDNN call
  (``EngineDeclined`` with an ``adapter:`` reason, ``_window_mask``): a negative numeric bound such as
  ``(-1, 3)``, which leaves the diagonal out, or a numeric left beside a right sentinel of the other
  diagonal. AOTriton runs both.
"""

import os
import sys

import conformance_contract as contract
import torch

from pyaotriton import hipError_t, hipGetLastError  # noqa: F401  (re-exported)

IGNORE_BACKWARD_IMPORT = False
AOTRITON_TORCH_ONLY_USE_CPU = False
HipMemory = None


class CausalType:
    NONE = 0
    TOP_LEFT = 1
    BOTTOM_RIGHT = 2
    WINDOWED = 3


class WindowValue:
    NONE = 0
    TOP_LEFT_ALIGNED = -2147483647
    BOTTOM_RIGHT_ALIGNED = -2147483646


class attn_options:
    """Carries ``force_backend_index`` for callers that set it; hipDNN pins by engine name."""

    def __init__(self):
        self.force_backend_index = None


def _sdpa():
    import hipdnn_sdpa

    return hipdnn_sdpa


def _record(direction, kind, detail):
    plugin = sys.modules.get("hipdnn_aotriton_plugin")
    if plugin is not None:
        plugin.record(direction, kind, detail)


def _fwd_no_stats():
    return bool(os.environ.get(contract.FWD_NO_STATS_ENV))


def _engine(direction):
    return os.environ.get(contract.ENGINE_ENV[direction]) or None


# --------------------------------------------------------------------------- mapping


_SENTINEL_ALIGNMENT = {
    WindowValue.TOP_LEFT_ALIGNED: "tl",
    WindowValue.BOTTOM_RIGHT_ALIGNED: "br",
}


def _window_mask(window, direction):
    """``Mask`` for AOTriton's window ``(left, right)`` or ``(left, right, p)``.

    AOTriton keeps key j for query i iff ``i - L <= j <= i + R`` (``_common_test.resolve_window``).
    The principal diagonal ``p`` (0 when absent) measures a numeric bound from the top-left
    diagonal (0) or from the bottom-right one (1), so it picks the alignment. A sentinel left is
    unbounded; a sentinel right is 0 from the diagonal it names; sentinels ignore ``p``. cuDNN's left
    bound counts the diagonal, so ``left = L + 1``. hipDNN's band always holds the diagonal and has one
    alignment, so a negative numeric bound, or a numeric left beside a right sentinel of the other
    diagonal, declines.
    """
    assert len(window) in (2, 3), f"unsupported causal value {window!r}"
    p = window[2] if len(window) == 3 else 0
    assert p in (0, 1), f"principal diagonal must be 0 or 1, got {p!r}"
    sdpa = _sdpa()
    left, right = int(window[0]), int(window[1])
    alignment = "br" if p else "tl"
    if right in _SENTINEL_ALIGNMENT:
        if left in _SENTINEL_ALIGNMENT:
            return sdpa.Mask(_SENTINEL_ALIGNMENT[right], None, 0)
        if _SENTINEL_ALIGNMENT[right] != alignment:
            raise sdpa.EngineDeclined(
                direction,
                f"adapter: window {window!r}: a numeric left and a right sentinel measured from "
                "different diagonals; a hipDNN mask has one alignment",
            )
        right = 0
    if right < 0 or (left < 0 and left not in _SENTINEL_ALIGNMENT):
        raise sdpa.EngineDeclined(
            direction,
            f"adapter: window {window!r}: a negative bound; hipDNN's band always keeps the diagonal",
        )
    return sdpa.Mask(
        alignment, None if left in _SENTINEL_ALIGNMENT else left + 1, right
    )


def _mask(causal, direction):
    sdpa = _sdpa()
    if isinstance(causal, tuple):
        return _window_mask(causal, direction)
    if isinstance(causal, bool):
        return sdpa.Mask("tl", None, 0) if causal else None
    if causal == CausalType.NONE:
        return None
    if causal == CausalType.TOP_LEFT:
        return sdpa.Mask("tl", None, 0)
    if causal == CausalType.BOTTOM_RIGHT:
        return sdpa.Mask("br", None, 0)
    raise AssertionError(f"unsupported causal value {causal!r}")


def _bias(b):
    return None if b is None or b.numel() == 0 else b


def _dense_mask_and_bias(causal, direction, q, k, bias):
    """Express a dense window as a band, or an exact broadcast additive mask.

    The band API cannot describe a window that excludes its own diagonal.
    Use a same-dtype bias for backward, which preserves 0 and -inf exactly.
    The metadata audit calls this on meta tensors.
    """
    bias = _bias(bias)
    try:
        return _mask(causal, direction), bias
    except _sdpa().EngineDeclined:
        if not isinstance(causal, tuple) or bias is not None:
            raise
    left, right = causal[:2]
    sq, sk = q.shape[2], k.shape[2]
    delta = sk - sq
    shift = delta if len(causal) == 3 and causal[2] else 0
    left = sq if left in _SENTINEL_ALIGNMENT else left - shift
    if right in _SENTINEL_ALIGNMENT:
        right = delta if _SENTINEL_ALIGNMENT[right] == "br" else 0
    else:
        right += shift
    # Give the backward bias the same padded K pitch as a matrix bias from
    # the conformance fixtures. Extra columns are outside its logical shape.
    pitch = (sk + 7) // 8 * 8
    relative = torch.arange(pitch, device=q.device) - torch.arange(sq, device=q.device)[:, None]
    visible = (relative >= -left) & (relative <= right)
    dtype = torch.float32 if direction == "fwd" else q.dtype
    bias = torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, float("-inf"))
    return None, bias[None, None, :, :sk]


def _dropout(dropout_p, philox_seed, philox_offset1, philox_offset2):
    if not dropout_p > 0.0:
        return None
    seed = philox_seed.view(torch.int64)
    offset = philox_offset1.view(torch.int64) + int(philox_offset2)
    return _sdpa().Dropout(float(dropout_p), seed, offset)


def _dense_stats(M, q):
    B, H, Sq, _ = q.shape
    assert M.shape == (B * H, Sq), f"unexpected M shape {tuple(M.shape)}"
    return M.as_strided((B, H, Sq, 1), (H * Sq, Sq, 1, 1), M.storage_offset())


def _varlen_stats(M, q, padded, lse_layout):
    """View AOTriton's compact logsumexp buffer as a 4-D FP32 stats tensor."""
    B_or_1, H, S, _ = q.shape
    if lse_layout == "HT":
        shape, strides = (B_or_1, H, S, 1), (H * S, S, 1, 1)
        want = (B_or_1 * H, S) if padded else (H, S)
    else:
        shape, strides = (B_or_1, H, S, 1), (S * H, 1, H, 1)
        want = (B_or_1 * S, H) if padded else (S, H)
    assert tuple(M.shape) == want, f"unexpected M shape {tuple(M.shape)}, wanted {want}"
    return M.as_strided(shape, strides, M.storage_offset())


def _slot_max(pos):
    return int(torch.diff(pos).max())


def _varlen(
    varlen_type,
    seqinfo_q0,
    seqinfo_k0,
    max_seqlen_q,
    max_seqlen_k,
    seqinfo_q1,
    seqinfo_k1,
    q,
    k,
):
    Varlen = _sdpa().Varlen
    if varlen_type == "compact":
        return Varlen(
            torch.diff(seqinfo_q0),
            torch.diff(seqinfo_k0),
            seqinfo_q0,
            seqinfo_k0,
            int(max_seqlen_q),
            int(max_seqlen_k),
        )
    if varlen_type == "padded":
        return Varlen(
            torch.diff(seqinfo_q0),
            torch.diff(seqinfo_k0),
            None,
            None,
            q.shape[2],
            k.shape[2],
        )
    if varlen_type == "strided":
        return Varlen(
            torch.diff(seqinfo_q0),
            torch.diff(seqinfo_k0),
            seqinfo_q1,
            seqinfo_k1,
            _slot_max(seqinfo_q1),
            _slot_max(seqinfo_k1),
        )
    if varlen_type == "seqused":
        return Varlen(
            torch.diff(seqinfo_q0),
            seqinfo_k0,
            seqinfo_q0,
            seqinfo_k1,
            int(max_seqlen_q),
            _slot_max(seqinfo_k1),
        )
    raise AssertionError(f"unknown varlen_type {varlen_type!r}")


def _packed_operand(tensor, positions):
    """Adapt the vendored fixture to RFC-0014 without changing logical values."""
    if positions is None:
        return tensor
    _, heads, _, width = tensor.shape
    _, sh, st, sd = tensor.stride()
    if st > 0 and 1 + (heads - 1) * sh + (width - 1) * sd <= st:
        return tensor
    return tensor.transpose(1, 2).contiguous().transpose(1, 2)


def _packed_qkv(q, k, v, varlen):
    return (
        _packed_operand(q, varlen.pos_q),
        _packed_operand(k, varlen.pos_kv),
        _packed_operand(v, varlen.pos_kv),
    )


def _copy_staged_output(original, staged):
    if original is not staged:
        original.copy_(staged)


# --------------------------------------------------------------------------- reference


def _band_keep(mask, sq, sk, device):
    """Boolean [sq, sk] of positions a ``Mask`` leaves visible (cuDNN band convention)."""
    i = torch.arange(sq, device=device)[:, None]
    j = torch.arange(sk, device=device)[None, :]
    diagonal = j - i - (sk - sq if mask.alignment == "br" else 0)
    keep = torch.ones(sq, sk, dtype=torch.bool, device=device)
    if mask.right is not None:
        keep &= diagonal <= mask.right
    if mask.left is not None:
        keep &= diagonal > -mask.left
    return keep


def reference_attention(q, k, v, scale, mask=None, bias=None, keep=None, p=0.0):
    """Forward attention in FP32 (FP64 for FP32 inputs) over 4-D ``[B, H, S, D]`` tensors.

    Returns ``(O, LSE)`` with O in ``q.dtype`` and LSE ``[B, Hq, Sq]`` natural-log FP32. A query
    row with no visible key gets O = 0 and LSE = +inf. ``keep`` (``[B, Hq, Sq, Sk]`` bool) is
    the dropout keep mask; kept probabilities are scaled by ``1 / (1 - p)``.
    """
    work = (
        torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else torch.float64
    )
    qf, kf, vf = q.to(work), k.to(work), v.to(work)
    hq, hk = qf.shape[1], kf.shape[1]
    if hq != hk:
        kf = kf.repeat_interleave(hq // hk, dim=1)
        vf = vf.repeat_interleave(hq // hk, dim=1)
    s = (qf @ kf.transpose(-1, -2)) * scale
    if bias is not None:
        s = s + bias.to(work)
    if mask is not None:
        visible = _band_keep(mask, qf.shape[2], kf.shape[2], q.device)
        s = s.masked_fill(~visible, float("-inf"))
    lse = torch.logsumexp(s, dim=-1)
    dead = torch.isneginf(lse)
    probs = torch.exp(s - torch.where(dead, torch.zeros_like(lse), lse)[..., None])
    if keep is not None:
        probs = probs * keep / (1.0 - p)
    out = (probs @ vf).to(q.dtype)
    lse = torch.where(dead, torch.full_like(lse, float("inf")), lse)
    return out, lse.to(torch.float32)


def _reference_forward(q, k, v, bias, scale, mask, keep, p, o, stats, varlen):
    if varlen is None:
        out, lse = reference_attention(q, k, v, scale, mask, bias, keep, p)
        o.copy_(out)
        stats.copy_(lse[..., None])
        return
    seq_q = varlen.seq_len_q.tolist()
    seq_k = varlen.seq_len_kv.tolist()
    pos_q = None if varlen.pos_q is None else varlen.pos_q.tolist()
    pos_k = None if varlen.pos_kv is None else varlen.pos_kv.tolist()
    for z, (sq, sk) in enumerate(zip(seq_q, seq_k)):
        if pos_q is None:
            qs, ks = (slice(z, z + 1), slice(None), slice(0, sq)), (
                slice(z, z + 1),
                slice(None),
                slice(0, sk),
            )
        else:
            qs = (slice(None), slice(None), slice(pos_q[z], pos_q[z] + sq))
            ks = (slice(None), slice(None), slice(pos_k[z], pos_k[z] + sk))
        kz = None if keep is None else keep[z : z + 1, :, :sq, :sk]
        out, lse = reference_attention(q[qs], k[ks], v[ks], scale, mask, None, kz, p)
        o[qs] = out
        stats[qs] = lse[..., None]


# --------------------------------------------------------------------------- forward


def _keep_mask(dropout, B, Hq, max_sq, max_sk, device):
    seed, offset = (int(t.item()) for t in (dropout.seed, dropout.offset))
    return _sdpa().philox_mask(B, Hq, max_sq, max_sk, dropout.p, seed, offset, device)


def _forward(
    q,
    k,
    v,
    *,
    bias,
    scale,
    o,
    stats,
    mask,
    dropout,
    varlen,
    seed_out,
    offset_out,
    encoded_softmax,
):
    sdpa = _sdpa()
    no_stats = _fwd_no_stats()
    pin = _engine("fwd")
    try:
        if pin == contract.REFERENCE_PIN:  # a decline that never reaches hipDNN
            raise sdpa.EngineDeclined("fwd", "pinned reference")
        sdpa.sdpa_fwd(
            q,
            k,
            v,
            o=o,
            stats=None if no_stats else stats,
            scale=scale,
            bias=bias,
            mask=mask,
            dropout=dropout,
            varlen=varlen,
            engine=pin,
        )
        if no_stats:
            stats.zero_()
        ran_reference = False
    except sdpa.EngineDeclined as declined:
        _record("fwd", "ref", declined.reason)
        ran_reference = True
    keep = None
    if dropout is not None and (ran_reference or encoded_softmax is not None):
        batch = q.shape[0] if varlen is None else varlen.seq_len_q.shape[0]
        max_sq = q.shape[2] if varlen is None else varlen.max_sq
        max_sk = k.shape[2] if varlen is None else varlen.max_sk
        keep = _keep_mask(dropout, batch, q.shape[1], max_sq, max_sk, q.device)
    if ran_reference:
        _reference_forward(
            q,
            k,
            v,
            bias,
            scale,
            mask,
            keep,
            None if dropout is None else dropout.p,
            o,
            stats,
            varlen,
        )
    if dropout is not None:
        if encoded_softmax is not None:
            rows = min(encoded_softmax.shape[2], keep.shape[2])
            cols = min(encoded_softmax.shape[3], keep.shape[3])
            encoded_softmax[:, :, :rows, :cols] = torch.where(
                keep[:, :, :rows, :cols], 0.5, -0.5
            ).to(encoded_softmax.dtype)
        if seed_out is not None and seed_out.numel() != 0:
            seed_out.view(torch.int64).copy_(dropout.seed)
        if offset_out is not None and offset_out.numel() != 0:
            offset_out.view(torch.int64).copy_(dropout.offset)
    return hipError_t.hipSuccess


def attn_fwd(
    q,
    k,
    v,
    b,
    sm_scale,
    M,
    o,
    dropout_p,
    philox_seed,
    philox_offset1,
    philox_offset2,
    philox_seed_output,
    philox_offset_output,
    encoded_softmax,
    causal,
    atomic,
    extargs=None,
):
    mask, bias = _dense_mask_and_bias(causal, "fwd", q, k, b)
    return _forward(
        q,
        k,
        v,
        bias=bias,
        scale=float(sm_scale),
        o=o,
        stats=_dense_stats(M, q),
        mask=mask,
        dropout=_dropout(dropout_p, philox_seed, philox_offset1, philox_offset2),
        varlen=None,
        seed_out=philox_seed_output,
        offset_out=philox_offset_output,
        encoded_softmax=encoded_softmax,
    )


def attn_fwd_varlen(
    q,
    k,
    v,
    seqinfo_q0,
    seqinfo_k0,
    max_seqlen_q,
    max_seqlen_k,
    seqinfo_q1,
    seqinfo_k1,
    b,
    sm_scale,
    M,
    o,
    dropout_p,
    philox_seed,
    philox_offset1,
    philox_offset2,
    philox_seed_output,
    philox_offset_output,
    encoded_softmax,
    causal,
    atomic,
    varlen_type,
    lse_layout="HT",
    extargs=None,
):
    varlen = _varlen(
        varlen_type,
        seqinfo_q0,
        seqinfo_k0,
        max_seqlen_q,
        max_seqlen_k,
        seqinfo_q1,
        seqinfo_k1,
        q,
        k,
    )
    stats = _varlen_stats(M, q, varlen_type == "padded", lse_layout)
    staged_o = _packed_operand(o, varlen.pos_q)
    staged_stats = _packed_operand(stats, varlen.pos_q)
    q, k, v = _packed_qkv(q, k, v, varlen)
    result = _forward(
        q,
        k,
        v,
        bias=_bias(b),
        scale=float(sm_scale),
        o=staged_o,
        stats=staged_stats,
        mask=_mask(causal, "fwd"),
        dropout=_dropout(dropout_p, philox_seed, philox_offset1, philox_offset2),
        varlen=varlen,
        seed_out=philox_seed_output,
        offset_out=philox_offset_output,
        encoded_softmax=encoded_softmax,
    )
    _copy_staged_output(o, staged_o)
    _copy_staged_output(stats, staged_stats)
    return result


# --------------------------------------------------------------------------- backward


def _backward(
    q, k, v, o, do, stats, *, dq, dk, dv, scale, b, db, mask, dropout, varlen
):
    sdpa = _sdpa()
    bias = _bias(b)
    dbias = db if bias is not None and db is not None and b.requires_grad else None
    sdpa.sdpa_bwd(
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
        mask=mask,
        dropout=dropout,
        varlen=varlen,
        engine=_engine("bwd"),
    )
    return hipError_t.hipSuccess


def attn_bwd(
    q,
    k,
    v,
    b,
    sm_scale,
    o,
    dout,
    dq,
    dk,
    dv,
    db,
    dq_acc,
    L,
    delta,
    dropout_p,
    philox_seed,
    philox_offset1,
    philox_offset2,
    causal,
    extargs=None,
):
    mask, bias = _dense_mask_and_bias(causal, "bwd", q, k, b)
    return _backward(
        q,
        k,
        v,
        o,
        dout,
        _dense_stats(L, q),
        dq=dq,
        dk=dk,
        dv=dv,
        scale=float(sm_scale),
        b=bias,
        db=db,
        mask=mask,
        dropout=_dropout(dropout_p, philox_seed, philox_offset1, philox_offset2),
        varlen=None,
    )


def attn_bwd_varlen(
    q,
    k,
    v,
    seqinfo_q0,
    seqinfo_k0,
    max_seqlen_q,
    max_seqlen_k,
    seqinfo_q1,
    seqinfo_k1,
    b,
    sm_scale,
    o,
    dout,
    dq,
    dk,
    dv,
    db,
    dq_acc,
    L,
    delta,
    dropout_p,
    philox_seed,
    philox_offset1,
    philox_offset2,
    causal,
    varlen_type,
    lse_layout="HT",
    extargs=None,
):
    varlen = _varlen(
        varlen_type,
        seqinfo_q0,
        seqinfo_k0,
        max_seqlen_q,
        max_seqlen_k,
        seqinfo_q1,
        seqinfo_k1,
        q,
        k,
    )
    stats = _varlen_stats(L, q, varlen_type == "padded", lse_layout)
    q, k, v = _packed_qkv(q, k, v, varlen)
    staged_dq = _packed_operand(dq, varlen.pos_q)
    staged_dk = _packed_operand(dk, varlen.pos_kv)
    staged_dv = _packed_operand(dv, varlen.pos_kv)
    result = _backward(
        q,
        k,
        v,
        _packed_operand(o, varlen.pos_q),
        _packed_operand(dout, varlen.pos_q),
        _packed_operand(stats, varlen.pos_q),
        dq=staged_dq,
        dk=staged_dk,
        dv=staged_dv,
        scale=float(sm_scale),
        b=b,
        db=db,
        mask=_mask(causal, "bwd"),
        dropout=_dropout(dropout_p, philox_seed, philox_offset1, philox_offset2),
        varlen=varlen,
    )
    _copy_staged_output(dq, staged_dq)
    _copy_staged_output(dk, staged_dk)
    _copy_staged_output(dv, staged_dv)
    return result


# --------------------------------------------------------------------------- misc


def debug_simulate_encoded_softmax(
    R, dropout_p, philox_seed, philox_offset1, philox_offset2
):
    dropout = _dropout(dropout_p, philox_seed, philox_offset1, philox_offset2)
    keep = _keep_mask(dropout, R.shape[0], R.shape[1], R.shape[2], R.shape[3], R.device)
    R.copy_(torch.where(keep, 0.5, -0.5).to(R.dtype))
    return hipError_t.hipSuccess


def lazy_dq_acc(dq):
    return torch.empty(0, device=dq.device)


def lazy_delta(L):
    return torch.empty(0, device=L.device)
