# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The reference forward (mode ref-fwd) against ATen's math SDPA on CPU."""

import math

import pytest
import torch

from aotriton_flash import _reference_forward, reference_attention
from conftest import Mask, Varlen

B, HQ, SQ, SK, D = 2, 4, 9, 11, 16


def additive(visible):
    return torch.zeros(visible.shape, dtype=torch.float64).masked_fill(
        ~visible, float("-inf")
    )


def band(mask, sq=SQ, sk=SK):
    """Visible positions from the AOTriton definitions, not from the shim's own band function."""
    i = torch.arange(sq)[:, None]
    j = torch.arange(sk)[None, :]
    if mask.alignment == "tl" and mask.left is None and mask.right == 0:
        return j <= i  # causal, top-left
    if mask.alignment == "br" and mask.left is None and mask.right == 0:
        return j - (sk - sq) <= i  # causal, bottom-right
    left, right = mask.left - 1, mask.right  # window (l, r): i - l <= j <= i + r
    return (j >= i - left) & (j <= i + right)


def aten(
    q, k, v, attn_mask=None, dropout_p=0.0, dropout_mask=None, scale=None, gqa=False
):
    return torch.ops.aten._scaled_dot_product_attention_math(
        q,
        k,
        v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=False,
        dropout_mask=dropout_mask,
        scale=scale,
        enable_gqa=gqa,
    )[0]


def scores_lse(q, k, scale, add):
    kk = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    return torch.logsumexp(q @ kk.transpose(-1, -2) * scale + add, dim=-1)


@pytest.fixture
def qkv():
    torch.manual_seed(3)
    return (
        torch.randn(B, HQ, SQ, D, dtype=torch.float64),
        torch.randn(B, HQ, SK, D, dtype=torch.float64),
        torch.randn(B, HQ, SK, D, dtype=torch.float64),
    )


@pytest.mark.parametrize(
    "mask",
    [
        None,
        Mask("tl", None, 0),
        Mask("br", None, 0),
        Mask("tl", 4, 2),  # window (3, 2)
        Mask("tl", 1, 0),  # window (0, 0)
        Mask("tl", 6, 8),
    ],
)
def test_matches_aten_for_every_mask_form(qkv, mask):
    q, k, v = qkv
    scale = 0.25  # exactly representable: ATen applies sqrt(scale) to Q and K
    visible = torch.ones(SQ, SK, dtype=torch.bool) if mask is None else band(mask)
    add = additive(visible)
    out, lse = reference_attention(q, k, v, scale, mask)
    live = visible.any(-1)
    want = aten(q, k, v, attn_mask=add, scale=scale)
    assert torch.allclose(out[:, :, live], want[:, :, live], atol=1e-12)
    assert torch.allclose(
        lse[:, :, live].double(), scores_lse(q, k, scale, add)[:, :, live], atol=1e-5
    )


def test_rows_without_visible_keys_are_dead(qkv):
    """Bottom-right causal with Sq > Sk: the first Sq - Sk rows see nothing: O = 0, LSE = +inf."""
    q, k, v = qkv
    k, v = k[:, :, :5], v[:, :, :5]
    out, lse = reference_attention(q, k, v, 0.25, Mask("br", None, 0))
    dead = SQ - 5
    assert dead > 0
    assert (out[:, :, :dead] == 0).all() and torch.isposinf(lse[:, :, :dead]).all()
    assert torch.isfinite(lse[:, :, dead:]).all()
    visible = band(Mask("br", None, 0), SQ, 5)
    want = aten(q, k, v, attn_mask=additive(visible), scale=0.25)
    assert torch.allclose(out[:, :, dead:], want[:, :, dead:], atol=1e-12)


def test_bias_added_before_masking(qkv):
    q, k, v = qkv
    bias = torch.randn(B, HQ, SQ, SK, dtype=torch.float64)
    out, lse = reference_attention(q, k, v, 0.25, None, bias=bias)
    assert torch.allclose(out, aten(q, k, v, attn_mask=bias, scale=0.25), atol=1e-12)
    assert torch.allclose(lse.double(), scores_lse(q, k, 0.25, bias), atol=1e-5)


def test_gqa_maps_query_head_h_to_kv_head_h_over_group(qkv):
    q, k, v = qkv
    k, v = k[:, :2], v[:, :2]
    out, lse = reference_attention(q, k, v, 0.25, Mask("tl", None, 0))
    add = additive(band(Mask("tl", None, 0)))
    assert torch.allclose(
        out, aten(q, k, v, attn_mask=add, scale=0.25, gqa=True), atol=1e-12
    )
    assert torch.allclose(lse.double(), scores_lse(q, k, 0.25, add), atol=1e-5)
    assert torch.allclose(
        out[:, 1],
        reference_attention(q[:, 1:2], k[:, :1], v[:, :1], 0.25, Mask("tl", None, 0))[
            0
        ][:, 0],
    )


def test_dropout_keeps_scaled_probabilities_and_undropped_lse(qkv):
    q, k, v = qkv
    p = 0.3
    keep = torch.rand(B, HQ, SQ, SK, generator=torch.Generator().manual_seed(1)) > p
    out, lse = reference_attention(q, k, v, 0.25, None, keep=keep, p=p)
    want = aten(q, k, v, scale=0.25, dropout_p=p, dropout_mask=keep)
    assert torch.allclose(out, want, atol=1e-12)
    assert torch.allclose(lse.double(), scores_lse(q, k, 0.25, 0.0), atol=1e-5)


def test_low_precision_inputs_accumulate_in_fp32_and_cast_back():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 8, 16, dtype=torch.float16) for _ in range(3))
    out, lse = reference_attention(q, k, v, 1 / math.sqrt(16), Mask("tl", None, 0))
    assert out.dtype == torch.float16 and lse.dtype == torch.float32
    want = aten(
        q.double(),
        k.double(),
        v.double(),
        attn_mask=additive(band(Mask("tl", None, 0), 8, 8)),
        scale=1 / math.sqrt(16),
    )
    assert torch.allclose(out.double(), want, atol=2e-3)


@pytest.mark.parametrize(
    "bias_kind",
    [
        "none",
        "dense",
        "size1_b",
        "size1_h",
        "size1_q",
        "size1_k",
        "size1_all",
        "expand_b",
        "expand_h",
        "expand_q",
        "expand_k",
        "expand_bhqk",
        "2d_qk",
        "3d_hqk",
    ],
)
def test_varlen_reference_forward_preserves_bias_broadcast_forms(bias_kind):
    torch.manual_seed(7)
    Z, Hq, Hk, max_sq, max_sk, D = 2, 4, 2, 5, 6, 8
    seq_q = [3, 5]
    seq_k = [4, 2]
    q = torch.randn(Z, Hq, max_sq, D, dtype=torch.float32)
    k = torch.randn(Z, Hk, max_sk, D, dtype=torch.float32)
    v = torch.randn(Z, Hk, max_sk, D, dtype=torch.float32)
    o = torch.zeros_like(q)
    stats = torch.zeros(Z, Hq, max_sq, 1, dtype=torch.float32)
    varlen = Varlen(
        seq_len_q=torch.tensor(seq_q, dtype=torch.int32),
        seq_len_kv=torch.tensor(seq_k, dtype=torch.int32),
        pos_q=None,
        pos_kv=None,
        max_sq=max_sq,
        max_sk=max_sk,
    )

    if bias_kind == "none":
        bias = None
    elif bias_kind == "dense":
        bias = torch.randn(Z, Hq, max_sq, max_sk, dtype=torch.float32)
    elif bias_kind == "size1_b":
        bias = torch.randn(1, Hq, max_sq, max_sk, dtype=torch.float32)
    elif bias_kind == "size1_h":
        bias = torch.randn(Z, 1, max_sq, max_sk, dtype=torch.float32)
    elif bias_kind == "size1_q":
        bias = torch.randn(Z, Hq, 1, max_sk, dtype=torch.float32)
    elif bias_kind == "size1_k":
        bias = torch.randn(Z, Hq, max_sq, 1, dtype=torch.float32)
    elif bias_kind == "size1_all":
        bias = torch.randn(1, 1, 1, 1, dtype=torch.float32)
    elif bias_kind == "expand_b":
        bias = torch.randn(1, Hq, max_sq, max_sk, dtype=torch.float32).expand(
            Z, Hq, max_sq, max_sk
        )
    elif bias_kind == "expand_h":
        bias = torch.randn(Z, 1, max_sq, max_sk, dtype=torch.float32).expand(
            Z, Hq, max_sq, max_sk
        )
    elif bias_kind == "expand_q":
        bias = torch.randn(Z, Hq, 1, max_sk, dtype=torch.float32).expand(
            Z, Hq, max_sq, max_sk
        )
    elif bias_kind == "expand_k":
        bias = torch.randn(Z, Hq, max_sq, 1, dtype=torch.float32).expand(
            Z, Hq, max_sq, max_sk
        )
    elif bias_kind == "2d_qk":
        bias = torch.randn(max_sq, max_sk, dtype=torch.float32)
    elif bias_kind == "3d_hqk":
        bias = torch.randn(Hq, max_sq, max_sk, dtype=torch.float32)
    else:
        bias = torch.randn(1, 1, 1, 1, dtype=torch.float32).expand(
            Z, Hq, max_sq, max_sk
        )

    scale = 0.25
    _reference_forward(q, k, v, bias, scale, None, None, 0.0, o, stats, varlen)

    for z, (sq, sk) in enumerate(zip(seq_q, seq_k)):
        if bias is None:
            add = 0.0
            bz_double = None
        else:
            b4 = bias
            while b4.ndim < 4:
                b4 = b4.unsqueeze(0)
            b0 = slice(None) if b4.shape[0] == 1 else slice(z, z + 1)
            b2 = slice(None) if b4.shape[2] == 1 else slice(0, sq)
            b3 = slice(None) if b4.shape[3] == 1 else slice(0, sk)
            bz_double = b4[b0, :, b2, b3].double()
            add = bz_double
        want = aten(
            q[z : z + 1, :, :sq].double(),
            k[z : z + 1, :, :sk].double(),
            v[z : z + 1, :, :sk].double(),
            attn_mask=bz_double,
            scale=scale,
            gqa=True,
        )
        want_lse = scores_lse(
            q[z : z + 1, :, :sq].double(),
            k[z : z + 1, :, :sk].double(),
            scale,
            add,
        )
        assert torch.allclose(o[z : z + 1, :, :sq].double(), want, atol=1e-5)
        assert torch.allclose(stats[z : z + 1, :, :sq, 0].double(), want_lse, atol=1e-5)
        if sq < max_sq:
            assert (o[z, :, sq:] == 0).all()
            assert (stats[z, :, sq:] == 0).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_work_dtype_and_out_dtype_overrides(dtype):
    torch.manual_seed(11)
    q = torch.randn(B, HQ, SQ, D, dtype=dtype)
    k = torch.randn(B, HQ, SK, D, dtype=dtype)
    v = torch.randn(B, HQ, SK, D, dtype=dtype)
    out, lse = reference_attention(
        q, k, v, 0.25, work_dtype=torch.float64, out_dtype=torch.float64
    )
    assert out.dtype == torch.float64
    assert lse.dtype == torch.float32
    want = aten(q.double(), k.double(), v.double(), scale=0.25)
    assert torch.allclose(out, want, atol=1e-12)


@pytest.mark.parametrize("d_head", [32, 40, 128, 384])
def test_wide_head_dim_slices_pv_in_contiguous_32_col_chunks(d_head, monkeypatch):
    """Wide probs @ V multiplies in contiguous <=32-column chunks, defeating N-tile BLAS skew."""
    torch.manual_seed(19 + d_head)
    q = torch.randn(1, 2, 7, d_head, dtype=torch.float16)
    col = torch.randn(1, 2, 9, 1, dtype=torch.float16)
    k = col.expand(1, 2, 9, d_head).contiguous()
    v = col.expand(1, 2, 9, d_head).contiguous()

    real_matmul = torch.matmul
    seen_pv_widths = []

    def skewed_wide_matmul(a, b):
        res = real_matmul(a, b)
        seen_pv_widths.append((b.shape[-1], b.is_contiguous()))
        if b.shape[-1] > 32:
            # Simulate a wide-N BLAS kernel whose N>=256 tile rounds differently.
            res = res.clone()
            res[..., 32:] = res[..., 32:] + 1e-2
        return res

    monkeypatch.setattr(torch, "matmul", skewed_wide_matmul)
    out, _ = reference_attention(q, k, v, 1.0 / math.sqrt(d_head))

    assert seen_pv_widths
    assert all(width <= 32 and contig for width, contig in seen_pv_widths)
    want = aten(q.double(), k.double(), v.double(), scale=1.0 / math.sqrt(d_head))
    assert torch.allclose(out.double(), want, atol=2e-3)
    if d_head % 32 == 0:
        tiles = out.unflatten(-1, (d_head // 32, 32))
        assert int((tiles != tiles[..., :1, :]).flatten(-2).any(dim=-1).sum()) == 0
