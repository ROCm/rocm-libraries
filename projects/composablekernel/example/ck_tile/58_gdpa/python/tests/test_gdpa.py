# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from ck_tile_gdpa import gdpa_func, gdpa_infer, gdpa_varlen_func


def is_gfx125():
    return torch.cuda.is_available() and torch.cuda.get_device_properties(0).gcnArchName.startswith(
        "gfx125"
    )


pytestmark = pytest.mark.skipif(not is_gfx125(), reason="GDPA is gfx1250 forward")


def offsets(lengths, device):
    return torch.tensor(
        [0] + torch.tensor(lengths).cumsum(0).tolist(), dtype=torch.int32, device=device
    )


ACTIVATIONS = {
    "raw": lambda x: x,
    "gelu": F.gelu,
    "gelu_approx": lambda x: F.gelu(x, approximate="tanh"),
    "fast_gelu": lambda x: F.gelu(x, approximate="tanh"),
    "leaky_relu": lambda x: F.leaky_relu(x, 0.01),
    "relu": F.relu,
    "fast_gelu_bf16": lambda x: 0.5 * x * (1 + torch.tanh(0.796875 * (x + 0.044715 * x**3))),
    "silu": F.silu,
    "fast_silu": F.silu,
    "hardswish": F.hardswish,
    "relu_square": lambda x: F.relu(x) ** 2,
}


# (activations: one for every head, or one a query head)
def gdpa_ref(q, k, v, q_lens, k_lens, scale, activations=("fast_gelu",)):
    """fp32 act(scale q k^T) v per batch, P rounded to q's dtype as the kernel rounds it."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    group = q.shape[1] // k.shape[1]
    qs, ks = 0, 0
    for lq, lk in zip(q_lens, k_lens):
        if lq and lk:
            qb = q[qs : qs + lq].float().transpose(0, 1)
            kb = k[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            vb = v[ks : ks + lk].float().transpose(0, 1).repeat_interleave(group, 0)
            s = scale * qb @ kb.transpose(-1, -2)
            acts = list(activations) * (q.shape[1] if len(activations) == 1 else 1)
            p = torch.stack([ACTIVATIONS[a](s[h]) for h, a in enumerate(acts)])
            p = p.to(q.dtype).float()
            out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def tolerance(dtype):
    return 2e-3 if dtype == torch.float16 else 1e-2


def jagged(q_lens, k_lens, nheads, nheads_k, dtype, d=128):
    q = torch.randn(sum(q_lens), nheads, d, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(sum(k_lens), nheads_k, d, device="cuda", dtype=dtype)
    return q, k, v


# GDPA has d128 kernels only (other head dims have no kernel)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "q_lens, k_lens",
    [
        ([5, 0, 70, 33], [256, 256, 256, 256]),  # short queries
        ([600, 517, 640], [256, 200, 300]),  # several query tiles per workgroup, partial key tiles
        ([1030, 2047, 129], [64, 33, 512]),  # one key tile, a partial one
        ([300, 129, 260], [1024, 2000, 0]),  # many keys, an empty key set
    ],
)
def test_gdpa_varlen(q_lens, k_lens, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    # rows of a batch with no keys are 0
    for i, lk in enumerate(k_lens):
        if lk == 0:
            start = sum(q_lens[:i])
            assert out[start : start + q_lens[i]].abs().max().item() == 0
    # gdpa_infer's group mode runs the same kernel
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=scale), out)


# gfx1250 has a second GDPA kernel, with K and V resident in LDS (one workgroup a WGP), which
# dispatch takes when the batches hold up to 384 keys (max_seqlen_k) and the grid fills the GPU
# twice over: enough (batch, head) pairs for it, ragged query lengths. max_seqlen_k is a hint to
# it: a batch longer than it says is staged a chunk of 384 keys at a time.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "gqa"])
@pytest.mark.parametrize(
    "k_len, hint",
    [
        (256, 256),  # the resident kernel's keys
        (384, 384),  # the LDS full
        (100, 100),  # a partial key tile
        (1000, 384),  # longer than the hint: three chunks
    ],
)
def test_gdpa_varlen_resident(k_len, hint, mha_type, dtype):
    torch.random.manual_seed(0)
    nheads = 6
    nheads_k = nheads if mha_type == "mha" else 2
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = -(-2 * cus // nheads) + 3
    q_lens = torch.randint(1, 400, (b,)).tolist()
    q_lens[1] = 128 * 96 + 5  # past the workgroup's 96 query tiles
    k_lens = [k_len] * b
    q, k, v = jagged(q_lens, k_lens, nheads, nheads_k, dtype)
    scale = 128**-0.5
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, max(q_lens), hint, scale=scale)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, scale)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(gdpa_infer(q, k, v, qo, ko, max(q_lens), hint, scale=scale), out)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("b, s_q, s_k", [(3, 700, 256), (2, 33, 100), (1, 1024, 512)])
def test_gdpa_batch(b, s_q, s_k, dtype):
    torch.random.manual_seed(0)
    q = torch.randn(b, s_q, 4, 128, device="cuda", dtype=dtype) * 0.5
    k = torch.randn(b, s_k, 2, 128, device="cuda", dtype=dtype) * 0.5
    v = torch.randn(b, s_k, 2, 128, device="cuda", dtype=dtype)
    out = gdpa_func(q, k, v, scale=0.125)
    ref = gdpa_ref(
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), [s_q] * b, [s_k] * b, 0.125
    ).view(q.shape)
    assert out.shape == q.shape and out.dtype == dtype
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(gdpa_infer(q, k, v, scale=0.125), out)
    buf = torch.empty_like(q)
    assert gdpa_infer(q, k, v, scale=0.125, out=buf) is buf and torch.equal(buf, out)


@pytest.mark.parametrize("d", [64, 96, 112, 256])
def test_gdpa_other_head_dims_raise(d):
    q = torch.randn(10, 2, d, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(q, q, q, qo, qo, 10, 10)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", [a for a in ACTIVATIONS if a != "fast_gelu"])
def test_gdpa_activations(activation, dtype):
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [200, 64, 129]
    q, k, v = jagged(q_lens, k_lens, 4, 2, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, 200, scale=1 / 16, activation=activation)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, (activation,))
    assert rel_l2(out, ref) < tolerance(dtype)
    assert torch.equal(
        gdpa_infer(q, k, v, qo, ko, 300, 200, scale=1 / 16, activation=activation), out
    )


def test_gdpa_ensemble_activation_list():
    # the first heads take the list's activations (ids or names), the others `activation`
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 129]
    q, k, v = jagged(q_lens, k_lens, 4, 4, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 200, scale=1 / 16, ensemble_activation_list=[5, "silu", 1]
    )
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, ("relu", "silu", "gelu", "fast_gelu"))
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("keys", [100, 300])
def test_gdpa_plain_call_and_listed_default_agree(fused, keys):
    # a list of the default activation takes the kernel of the calls with run-time arguments:
    # the same values as the plain call's kernel, to the activation's rounding
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [keys, 64, keys - 1]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    norms = dict(fused_rms_norm=fused, fused_q_residual_add=fused, fused_layernorm=fused)
    plain = gdpa_varlen_func(q, k, v, qo, ko, 300, keys, scale=1 / 16, **norms)
    listed = gdpa_varlen_func(
        q, k, v, qo, ko, 300, keys, scale=1 / 16, ensemble_activation_list=["fast_gelu"] * 3, **norms
    )
    assert rel_l2(listed, plain) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("per_head", [False, True])
def test_gdpa_q_encoding_tables(per_head):
    # each table adds its row of a query's bucket to the query, ahead of the attention
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 1, 130], [200, 64, 129]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    n = q.shape[0]
    shape = (7, 3, 128) if per_head else (7, 128)
    ts = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    pos = torch.randn((5,) + shape[1:], device="cuda", dtype=torch.bfloat16)
    ts_b = torch.randint(0, 7, (n,), device="cuda", dtype=torch.int32)
    pos_b = torch.randint(0, 5, (n,), device="cuda", dtype=torch.int32)
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 200, scale=1 / 16,
        ts_encoding_params=ts, ts_encoding_bucket_values=ts_b,
        pos_emb_params=pos, pos_emb_bucket_values=pos_b,
    )
    add = ts[ts_b.long()].float().view(n, -1, 128) + pos[pos_b.long()].float().view(n, -1, 128)
    q_enc = (q.float() + add).to(q.dtype)
    assert torch.equal(out, gdpa_varlen_func(q_enc, k, v, qo, ko, 300, 200, scale=1 / 16))
    assert rel_l2(out, gdpa_ref(q_enc, k, v, q_lens, k_lens, 1 / 16)) < tolerance(q.dtype)


def test_gdpa_q_encoding_table_needs_its_buckets():
    q = torch.randn(10, 3, 128, device="cuda", dtype=torch.bfloat16)
    qo = offsets([10], "cuda")
    table = torch.randn(4, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        gdpa_varlen_func(q, q, q, qo, qo, 10, 10, pos_emb_params=table)


def test_gdpa_fused_norms_with_an_activation_a_head():
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 129]
    q, k, v = jagged(q_lens, k_lens, 5, 5, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    acts = ("relu", "fast_gelu", "silu", "gelu", "hardswish")
    out = gdpa_varlen_func(
        q,
        k,
        v,
        qo,
        ko,
        300,
        200,
        scale=1 / 16,
        activation="hardswish",
        ensemble_activation_list=list(acts[:4]),
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
    )
    n, c = q.shape[0], 5 * 128
    qn = F.layer_norm(q.view(n, c).float(), [c]).to(q.dtype).view(q.shape)
    x = gdpa_ref(qn, k, v, q_lens, k_lens, 1 / 16, acts).view(n, c) + qn.view(n, c).float()
    ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("activation", ["fast_gelu", "relu", "silu"])
def test_gdpa_out_scale(activation, dtype):
    # a scale past the activation; also where the keys stay resident and under the fused norms
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 130], [200, 100]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    args = (q, k, v, qo, ko, 300, 200)
    out = gdpa_varlen_func(*args, scale=1 / 16, activation=activation, out_scale=0.25)
    ref = 0.25 * gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16, (activation,))
    assert rel_l2(out, ref) < tolerance(dtype)
    out = gdpa_varlen_func(
        *args, scale=1 / 16, activation=activation, out_scale=0.25,
        fused_rms_norm=True, fused_q_residual_add=True,
    )
    n, c = q.shape[0], 3 * 128
    x = ref.view(n, c) + q.view(n, c).float()
    norm = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, norm) < tolerance(dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window", [0, 5, 200])
@pytest.mark.parametrize("k_len", [100, 700])
def test_gdpa_window_size(k_len, window, dtype):
    # query i takes the keys j with |i - j| <= window; the K/V-resident kernel too (many
    # batches of up to 384 keys)
    torch.random.manual_seed(0)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = -(-2 * cus // 3) + 3 if k_len <= 384 else 3
    q_lens, k_lens = [300] * (b - 1) + [129], [k_len] * b
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(q, k, v, qo, ko, 300, k_len, scale=1 / 16, window_size=window)
    ref = torch.zeros(q.shape, dtype=torch.float32, device="cuda")
    qs = ks = 0
    for lq, lk in zip(q_lens, k_lens):
        qb = q[qs : qs + lq].float().transpose(0, 1)
        kb, vb = (x[ks : ks + lk].float().transpose(0, 1) for x in (k, v))
        s = qb @ kb.transpose(-1, -2) / 16
        i, j = torch.arange(lq, device="cuda")[:, None], torch.arange(lk, device="cuda")[None]
        p = F.gelu(s.masked_fill((i - j).abs() > window, 0), approximate="tanh")
        ref[qs : qs + lq] = (p.to(dtype).float() @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    assert rel_l2(out, ref) < tolerance(dtype)


def masked_ref(q, k, v, q_lens, k_lens, scale, allowed):
    """gdpa_ref with a mask: allowed(i, j, lq, lk) of a batch's query and key indices."""
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    qs = ks = 0
    for lq, lk in zip(q_lens, k_lens):
        qb = q[qs : qs + lq].float().transpose(0, 1)
        kb, vb = (x[ks : ks + lk].float().transpose(0, 1) for x in (k, v))
        i = torch.arange(lq, device=q.device)[:, None]
        j = torch.arange(lk, device=q.device)[None]
        s = (scale * qb @ kb.transpose(-1, -2)).masked_fill(~allowed(i, j, lq, lk), 0)
        p = F.gelu(s, approximate="tanh").to(q.dtype).float()
        out[qs : qs + lq] = (p @ vb).transpose(0, 1)
        qs, ks = qs + lq, ks + lk
    return out


@pytest.mark.parametrize(
    "window, causal",
    [((None, 0), False), (None, True), ((40, None), False), ((30, 10), True), ((5, 70), False)],
)
@pytest.mark.parametrize("fused", [False, True])
def test_gdpa_causal_and_windows(window, causal, fused):
    # (left, right) windows aligned at a batch's last query and key, causal among them; under
    # the fused norms too
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 129, 40], [300, 200, 100]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 300, 300, scale=1 / 16, window_size=window, causal=causal,
        fused_rms_norm=fused, fused_q_residual_add=fused,
    )
    left, right = window if window is not None else (None, 0)
    right = 0 if causal else right

    def allowed(i, j, lq, lk):
        d = j - (i + lk - lq)
        ok = torch.ones_like(d, dtype=torch.bool)
        if left is not None:
            ok &= d >= -left
        if right is not None:
            ok &= d <= right
        return ok

    ref = masked_ref(q, k, v, q_lens, k_lens, 1 / 16, allowed)
    if fused:
        n, c = q.shape[0], 3 * 128
        x = ref.view(n, c) + q.view(n, c).float()
        ref = (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_qkv_and_kv():
    # k (and v) None: q's (k's) last dim holds them one after another
    torch.random.manual_seed(0)
    lens = [200, 130]
    q, k, v = jagged(lens, lens, 2, 2, torch.bfloat16)
    o = offsets(lens, "cuda")
    ref = gdpa_varlen_func(q, k, v, o, o, 200, 200, scale=1 / 16)
    qkv = torch.cat([q, k, v], dim=-1)
    assert torch.equal(gdpa_varlen_func(qkv, None, None, o, o, 200, 200, scale=1 / 16), ref)
    kv = torch.cat([k, v], dim=-1)
    assert torch.equal(gdpa_varlen_func(q, kv, None, o, o, 200, 200, scale=1 / 16), ref)


def test_gdpa_batches_share_keys():
    # ad_to_request_offset: several query batches on one batch of keys
    torch.random.manual_seed(0)
    q_lens, kb_lens, to_kb = [200, 1, 130, 64], [100, 257], [1, 0, 0, 1]
    q, k, v = jagged(q_lens, kb_lens, 4, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(kb_lens, "cuda")
    out = gdpa_varlen_func(
        q, k, v, qo, ko, 200, 257, scale=1 / 16,
        ad_to_request_offset=torch.tensor(to_kb, dtype=torch.int32, device="cuda"),
    )
    kos = [0] + torch.tensor(kb_lens).cumsum(0).tolist()
    k2 = torch.cat([k[kos[b] : kos[b + 1]] for b in to_kb])
    v2 = torch.cat([v[kos[b] : kos[b + 1]] for b in to_kb])
    ref = gdpa_ref(q, k2, v2, q_lens, [kb_lens[b] for b in to_kb], 1 / 16)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_broadcast_q_and_output_offset():
    # one batch of queries against every batch of keys; the output's batches where
    # output_offset says
    torch.random.manual_seed(0)
    lq, k_lens = 150, [100, 257, 64]
    q, k, v = jagged([lq], k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets([lq], "cuda"), offsets(k_lens, "cuda")
    ref = gdpa_ref(q.repeat(3, 1, 1), k, v, [lq] * 3, k_lens, 1 / 16)
    out = gdpa_varlen_func(q, k, v, qo, ko, lq, 257, scale=1 / 16, broadcast_q=True)
    assert out.shape == (3 * lq, 2, 128) and rel_l2(out, ref) < tolerance(torch.bfloat16)
    order = [2, 0, 1]
    out = gdpa_varlen_func(
        q, k, v, qo, ko, lq, 257, scale=1 / 16, broadcast_q=True,
        output_offset=torch.tensor([o * lq for o in order], dtype=torch.int32, device="cuda"),
    )
    moved = torch.cat([ref[order.index(i) * lq : (order.index(i) + 1) * lq] for i in range(3)])
    assert rel_l2(out, moved) < tolerance(torch.bfloat16)


def test_gdpa_start_end_offsets():
    # (start, end) pairs: batches of keys that overlap
    torch.random.manual_seed(0)
    q_lens = [200, 130]
    q, k, v = jagged(q_lens, [300], 2, 2, torch.bfloat16)
    q_pairs = torch.tensor([0, 200, 200, 330], dtype=torch.int32, device="cuda")
    k_pairs = torch.tensor([0, 200, 100, 300], dtype=torch.int32, device="cuda")
    out = gdpa_varlen_func(
        q, k, v, q_pairs, k_pairs, 200, 200, scale=1 / 16,
        use_start_end_offsets=True, total_num_objects=330,
    )
    k2, v2 = torch.cat([k[0:200], k[100:300]]), torch.cat([v[0:200], v[100:300]])
    ref = gdpa_ref(q, k2, v2, q_lens, [200, 200], 1 / 16)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_queries_past_max_seqlen_q_are_left_out():
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 100], [64, 64]
    q, k, v = jagged(q_lens, k_lens, 2, 2, torch.bfloat16)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    out = torch.full_like(q, 7)
    gdpa_infer(q, k, v, qo, ko, 200, 64, scale=1 / 16, out=out)
    ref = gdpa_ref(q, k, v, q_lens, k_lens, 1 / 16)
    assert rel_l2(out[:200], ref[:200]) < tolerance(torch.bfloat16)
    assert rel_l2(out[300:], ref[300:]) < tolerance(torch.bfloat16)
    assert (out[200:300] == 7).all()


def test_gdpa_rejects_unknown_activation():
    q = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    lens = offsets([64], "cuda")
    with pytest.raises(RuntimeError, match="activation must be"):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="tanh")
    with pytest.raises(ValueError, match="softmax is the fmha_"):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="softmax")
    with pytest.raises(ValueError, match="softmax is the fmha_"):
        gdpa_infer(q, q, q, lens, lens, 64, 64, activation="softmax")


def test_gdpa_is_forward_only():
    q = torch.randn(10, 2, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(20, 2, 128, device="cuda", dtype=torch.bfloat16)
    qo, ko = offsets([10], "cuda"), offsets([20], "cuda")
    with pytest.raises(NotImplementedError, match="forward only"):
        gdpa_varlen_func(q, k, k, qo, ko, 10, 20)
    with pytest.raises(NotImplementedError, match="forward only"):
        gdpa_infer(q, k, k, qo, ko, 10, 20)
    with torch.no_grad():
        assert gdpa_varlen_func(q, k, k, qo, ko, 10, 20).shape == q.shape


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_out_strided(dtype):
    """gdpa_infer(out=...) writes a caller's tensor, also a non-contiguous one (a view into a
    wider buffer): the result lands in it and nothing outside it changes."""
    torch.random.manual_seed(0)
    q_lens, k_lens = [300, 129, 260], [256, 200, 300]
    q, k, v = jagged(q_lens, k_lens, 4, 2, dtype)
    qo, ko = offsets(q_lens, "cuda"), offsets(k_lens, "cuda")
    expected = gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=0.125)
    wide = torch.full((q.shape[0], 4, 2 * 128), 7.0, device="cuda", dtype=dtype)
    out = wide[..., :128]
    assert not out.is_contiguous()
    res = gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), scale=0.125, out=out)
    assert res is out and torch.equal(out, expected)
    assert (wide[..., 128:] == 7).all()
    with pytest.raises(RuntimeError, match="out must match"):
        gdpa_infer(q, k, v, qo, ko, max(q_lens), max(k_lens), out=out[:-1])


def test_gdpa_softmax_raises():
    q = torch.randn(64, 2, 128, device="cuda", dtype=torch.bfloat16)
    lens = offsets([64], "cuda")
    for call in (
        lambda: gdpa_varlen_func(q, q, q, lens, lens, 64, 64, activation="softmax"),
        lambda: gdpa_infer(q, q, q, lens, lens, 64, 64, activation="softmax"),
        lambda: gdpa_func(q[None], q[None], q[None], activation="softmax"),
    ):
        with pytest.raises(ValueError, match="softmax"):
            call()


def test_gdpa_fp8_raises():
    q = torch.randn(64, 2, 128, device="cuda").to(torch.float8_e4m3fn)
    lens = offsets([64], "cuda")
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(q, q, q, lens, lens, 64, 64)
    with pytest.raises(NotImplementedError):
        gdpa_infer(q, q, q, lens, lens, 64, 64)


def norms_ref(
    q,
    k,
    v,
    q_lens,
    k_lens,
    scale,
    q_residual,
    layernorm,
    rms_w,
    ln_w,
    ln_b,
    residual,
    rms_eps=1e-5,
    ln_eps=1e-5,
):
    """The fused norms on the reference GDPA, each over a row's nheads * d values."""
    n, c = q.shape[0], q.shape[1] * q.shape[2]
    if layernorm:
        q = (
            F.layer_norm(
                q.view(n, c).float(),
                [c],
                None if ln_w is None else ln_w.float().view(c),
                None if ln_b is None else ln_b.float().view(c),
                ln_eps,
            )
            .to(q.dtype)
            .view(q.shape)
        )
    x = gdpa_ref(q, k, v, q_lens, k_lens, scale).view(n, c)
    if q_residual:
        x = x + q.view(n, c).float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + rms_eps)
    if rms_w is not None:
        y = y * rms_w.float().view(c)
    if residual is not None:
        y = y + residual.float().view(n, c)
    return y.view(q.shape)


# The fused norms on three query heads, a workgroup's; up to 128 keys a batch staged, more
# streaming.
# with_args "q": the residual is q itself (the kernel keeps q for it instead of reading it)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("q_residual", [False, True])
@pytest.mark.parametrize("layernorm", [False, True])
@pytest.mark.parametrize("with_args", [False, True, "q"])
@pytest.mark.parametrize("keys", [100, 300])
def test_gdpa_fused_norms(dtype, q_residual, layernorm, with_args, keys):
    torch.manual_seed(0)
    q_lens, k_lens = [700, 1, 129, 300], [keys, keys - 1, 1, keys - 37]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    c = q.shape[1] * q.shape[2]
    rms_w = ln_w = ln_b = residual = None
    if with_args:
        rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        residual = (
            q.view(q.shape[0], c)
            if with_args == "q"
            else torch.randn(q.shape[0], c, device="cuda", dtype=dtype)
        )
        if layernorm:
            ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
            ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=q_residual,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    ref = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, q_residual, layernorm, rms_w, ln_w, ln_b, residual
    )
    assert rel_l2(out, ref) < tolerance(dtype)
    # gdpa_infer takes the same arguments, and writes out
    buf = torch.empty_like(q)
    res = gdpa_infer(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        out=buf,
        fused_rms_norm=True,
        fused_q_residual_add=q_residual,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    assert res is buf and torch.equal(buf, out)


# Other head counts than the kernel's three teams: fewer leave teams out, more are a cluster
# of workgroups (4 and 12: two and four of them, 7: the last one not full). The norms are over
# a row's nheads * d values.
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("nheads", [1, 2, 4, 5, 7, 12])
@pytest.mark.parametrize(
    "keys, layernorm, with_args", [(100, True, False), (300, True, True), (300, False, "q")]
)
def test_gdpa_fused_norms_fewer_heads(dtype, nheads, keys, layernorm, with_args):
    torch.manual_seed(0)
    q_lens, k_lens = [700, 1, 129, 300], [keys, keys - 1, 1, keys - 37]
    q, k, v = jagged(q_lens, k_lens, nheads, 1, dtype)
    c = q.shape[1] * q.shape[2]
    rms_w = ln_w = ln_b = residual = None
    if with_args:
        rms_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
        residual = (
            q.view(q.shape[0], c)
            if with_args == "q"
            else torch.randn(q.shape[0], c, device="cuda", dtype=dtype)
        )
        if layernorm:
            ln_w = (1 + 0.5 * torch.rand(c, device="cuda")).to(dtype)
            ln_b = (0.25 * torch.randn(c, device="cuda")).to(dtype)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        max(q_lens),
        max(k_lens),
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=layernorm,
        rms_norm_weight=rms_w,
        layernorm_weight=ln_w,
        layernorm_bias=ln_b,
        residual=residual,
    )
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, layernorm, rms_w, ln_w, ln_b, residual)
    assert rel_l2(out, ref) < tolerance(dtype)


def test_gdpa_fused_norms_many_heads_fill_the_gpu():
    # enough batches for the clusters of workgroups to run side by side
    torch.manual_seed(0)
    cus = torch.cuda.get_device_properties(0).multi_processor_count
    b = cus // 2 + 3
    q_lens, k_lens = [130] * b, [96] * b
    q, k, v = jagged(q_lens, k_lens, 6, 2, torch.bfloat16)
    out = gdpa_varlen_func(
        q,
        k,
        v,
        offsets(q_lens, q.device),
        offsets(k_lens, q.device),
        130,
        96,
        scale=1 / 16,
        fused_rms_norm=True,
        fused_q_residual_add=True,
        fused_layernorm=True,
    )
    ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_norms_batch_mode():
    torch.manual_seed(0)
    q = torch.randn(4, 200, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(4, 96, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(4, 96, 3, 128, device="cuda", dtype=torch.bfloat16)
    out = gdpa_func(q, k, v, scale=1 / 16, fused_rms_norm=True, fused_q_residual_add=True)
    ref = norms_ref(
        q.reshape(800, 3, 128),
        k.reshape(384, 3, 128),
        v.reshape(384, 3, 128),
        [200] * 4,
        [96] * 4,
        1 / 16,
        True,
        False,
        None,
        None,
        None,
        None,
    )
    assert rel_l2(out.reshape(800, 3, 128), ref) < tolerance(torch.bfloat16)


def test_gdpa_fused_norms_eps():
    # the two eps, different and large enough to show in the result: one taken for the
    # other, or dropped, fails
    torch.manual_seed(0)
    q_lens, k_lens = [300, 129], [200, 64]
    q, k, v = jagged(q_lens, k_lens, 3, 3, torch.bfloat16)
    q = q * 0.05
    args = (q, k, v, offsets(q_lens, q.device), offsets(k_lens, q.device), 300, 200)
    kwargs = dict(scale=1 / 16, fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True)
    out = gdpa_varlen_func(*args, **kwargs, rms_norm_eps=0.5, layernorm_eps=0.02)
    ref = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.5, 0.02
    )
    swapped = norms_ref(
        q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, None, 0.02, 0.5
    )
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)
    assert rel_l2(out, swapped) > 3 * tolerance(torch.bfloat16)


def test_gdpa_fused_layernorm_of_nearly_constant_rows():
    # a row of nearly one value: its variance is far below the squares it is made of; no NaN
    n = 256
    x = torch.full((1, n, 3, 128), 27.0, device="cuda", dtype=torch.bfloat16)
    x[:, :, 0, 0] = 27.125
    kv = torch.randn(1, 64, 3, 128, device="cuda", dtype=torch.bfloat16) * 0.01
    for kwargs in (dict(), dict(residual=x)):
        out = gdpa_func(
            x, kv, kv, fused_rms_norm=True, fused_q_residual_add=True, fused_layernorm=True, **kwargs
        )
        assert torch.isfinite(out.float()).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("keys", [64, 300])
def test_gdpa_fused_layernorm_matches_layer_norm_on_nearly_constant_rows(dtype, keys):
    # rows of large values that differ little: the variance is far below what
    # E[x^2] - E[x]^2 resolves in fp32, and the layer norm still has layer_norm's value
    torch.manual_seed(0)
    q_lens, k_lens = [300, 129], [keys, keys]
    q, k, v = jagged(q_lens, k_lens, 3, 3, dtype)
    base = 900.0 if dtype == torch.float16 else 27.0
    step = 0.5 if dtype == torch.float16 else 0.125
    q = (base + step * torch.randint(0, 3, q.shape, device=q.device)).to(dtype)
    args = (q, k, v, offsets(q_lens, q.device), offsets(k_lens, q.device), 300, keys)
    for residual in (None, q):
        out = gdpa_varlen_func(
            *args,
            scale=1 / 16,
            fused_rms_norm=True,
            fused_q_residual_add=True,
            fused_layernorm=True,
            residual=residual,
        )
        ref = norms_ref(q, k, v, q_lens, k_lens, 1 / 16, True, True, None, None, None, residual)
        assert rel_l2(out, ref) < tolerance(dtype), residual is None


def test_gdpa_fused_norms_forward_only():
    # a norm argument that needs a gradient raises, as q, k and v do
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    lens = offsets([64], q.device)
    w = torch.ones(3 * 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    r = torch.zeros_like(q).requires_grad_()
    for kwargs in (dict(rms_norm_weight=w), dict(residual=r)):
        with pytest.raises(NotImplementedError):
            gdpa_varlen_func(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)
        with pytest.raises(NotImplementedError):
            gdpa_infer(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)
        with torch.no_grad():
            gdpa_infer(q, k, v, lens, lens, 64, 64, fused_rms_norm=True, **kwargs)


def test_gdpa_fused_q_residual_scale_0():
    # the Q residual on a scale next to 0 has no kernel (some would overflow): it raises
    q, k, v = jagged([300], [300], 3, 3, torch.bfloat16)
    lens = offsets([300], q.device)
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(
            q, k, v, lens, lens, 300, 300, scale=0.0, fused_rms_norm=True, fused_q_residual_add=True
        )
    out = gdpa_varlen_func(q, k, v, lens, lens, 300, 300, scale=0.0, fused_rms_norm=True)
    assert torch.isfinite(out.float()).all()


def test_gdpa_batch_mode_without_keys_or_queries():
    q = torch.randn(2, 100, 3, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(2, 0, 3, 128, device="cuda", dtype=torch.bfloat16)
    for f in (gdpa_func, gdpa_infer):
        out = f(q, k, k)
        assert out.shape == q.shape and (out == 0).all()
        assert f(q[:, :0], q, q).shape == (2, 0, 3, 128)
    # ... the norms of no keys' O: the RMS norm of q with the Q residual
    out = gdpa_func(q, k, k, fused_rms_norm=True, fused_q_residual_add=True)
    ref = F.rms_norm(q.float().view(200, 384), [384], None, 1e-5).view(q.shape)
    assert rel_l2(out, ref) < tolerance(torch.bfloat16)


def test_gdpa_infer_out_not_16_byte_aligned():
    # (copied to: the kernels write O in 16-byte vectors)
    torch.manual_seed(0)
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    lens = offsets([64], q.device)
    ref = gdpa_infer(q, k, v, lens, lens, 64, 64)
    buf = torch.empty(q.numel() + 3, device="cuda", dtype=torch.bfloat16)
    out = buf[3:].view(q.shape)
    assert out.data_ptr() % 16 != 0
    assert gdpa_infer(q, k, v, lens, lens, 64, 64, out=out) is out
    assert torch.equal(out, ref)


def test_gdpa_fused_norms_arguments():
    q, k, v = jagged([64], [64], 3, 3, torch.bfloat16)
    args = (q, k, v, offsets([64], q.device), offsets([64], q.device), 64, 64)
    w = torch.ones(3 * 128, device="cuda", dtype=torch.bfloat16)
    # the norms' options and arguments come with their norm
    for kwargs in (
        dict(fused_q_residual_add=True),
        dict(fused_layernorm=True),
        dict(rms_norm_weight=w),
        dict(residual=torch.zeros_like(q)),
        dict(fused_rms_norm=True, layernorm_weight=w),
        dict(fused_rms_norm=True, rms_norm_weight=w[:-1].contiguous()),
        dict(fused_rms_norm=True, rms_norm_weight=w.float()),
    ):
        with pytest.raises(RuntimeError):
            gdpa_varlen_func(*args, **kwargs)
    # the fused norms take up to 48 query heads
    q2, k2, v2 = jagged([64], [64], 49, 49, torch.bfloat16)
    with pytest.raises(NotImplementedError):
        gdpa_varlen_func(
            q2,
            k2,
            v2,
            offsets([64], q.device),
            offsets([64], q.device),
            64,
            64,
            fused_rms_norm=True,
        )
