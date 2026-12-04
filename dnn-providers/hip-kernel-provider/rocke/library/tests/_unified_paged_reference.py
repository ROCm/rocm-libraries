# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FP32 paged reference and random paged inputs shared by the unified-attention
numeric tests (LSE, ALiBi)."""

import itertools

import torch


def paged_reference(
    q,
    k_cache,
    v_cache,
    q_lens,
    kv_lens,
    block_table,
    scale,
    softcap=0.0,
    sliding_window=0,
    additive_bias=None,
    *,
    slopes=None,
    top_left=False,
    sinks=None,
):
    """FP32 O and natural-log LSE with the unified bottom-right causal mask
    (key k visible to query p iff k <= diag, diag = p + kv_len - q_len; the
    top-left one, diag = p, when ``top_left``) and, when ``sliding_window`` > 0,
    diag - k < sliding_window. ``slopes`` adds ALiBi ``slope * (k - diag)``
    after scale. A sink logit joins each row's denominator with no ALiBi term
    and no value (SEM-022). Rows with no key get O = 0 and LSE = -inf."""
    hq, d = q.shape[1], q.shape[2]
    hkv, bs = k_cache.shape[2], k_cache.shape[1]
    outs, lses, start = [], [], 0
    for i, (ql, kl) in enumerate(zip(q_lens, kv_lens)):
        qi = q[start : start + ql].float().transpose(0, 1)  # [hq, ql, d]
        nblk = (kl + bs - 1) // bs
        blocks = block_table[i, :nblk].long()
        k = k_cache[blocks].reshape(-1, hkv, d)[:kl].float()
        v = v_cache[blocks].reshape(-1, hkv, d)[:kl].float()
        k = k.transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        v = v.transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        s = torch.matmul(qi, k.transpose(-1, -2)) * scale
        if softcap > 0:
            s = softcap * torch.tanh(s / softcap)
        if additive_bias is not None:
            # [seq, q_head, q_row, key], added after softcap, as the kernels do.
            s = s + additive_bias[i, :, :ql, :kl]
        p = torch.arange(ql, device=q.device).view(-1, 1)
        kk = torch.arange(kl, device=q.device).view(1, -1)
        diag = p if top_left else p + (kl - ql)
        if slopes is not None:
            s = s + slopes.float().view(hq, 1, 1) * (kk - diag)
        visible = kk <= diag
        if sliding_window > 0:
            visible = visible & (diag - kk < sliding_window)
        s = s.masked_fill(~visible, float("-inf"))
        if sinks is not None:
            sink_col = sinks.float().view(hq, 1, 1).expand(hq, ql, 1)
            lse = torch.logsumexp(torch.cat([s, sink_col], dim=-1), dim=-1)
        else:
            lse = torch.logsumexp(s, dim=-1)  # [hq, ql]
        has = torch.isfinite(lse)
        prob = torch.exp(s - torch.where(has, lse, 0.0).unsqueeze(-1))
        prob = torch.where(has.unsqueeze(-1), prob, 0.0)
        outs.append(torch.matmul(prob, v).transpose(0, 1))
        lses.append(lse.transpose(0, 1))
        start += ql
    return torch.cat(outs), torch.cat(lses).unsqueeze(-1)


def paged_inputs(q_lens, kv_lens, hq, hkv, d, bs, dtype, seed):
    """Random paged Q/K/V with a shuffled block table (catches any block-table
    indexing shortcut). Returns the generator for further draws."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    tdt = torch.float16 if dtype == "fp16" else torch.bfloat16
    total_q, num_seqs = sum(q_lens), len(q_lens)
    max_blocks = max(1, max((kl + bs - 1) // bs for kl in kv_lens))
    num_blocks = num_seqs * max_blocks + 3
    q = torch.randn(total_q, hq, d, device="cuda", dtype=tdt, generator=g)
    k_cache = torch.randn(num_blocks, bs, hkv, d, device="cuda", dtype=tdt, generator=g)
    v_cache = torch.randn(num_blocks, bs, hkv, d, device="cuda", dtype=tdt, generator=g)
    perm = torch.randperm(num_blocks, device="cuda", generator=g)[
        : num_seqs * max_blocks
    ]
    block_table = perm.view(num_seqs, max_blocks).to(torch.int32).contiguous()
    cu = torch.tensor(
        [0, *itertools.accumulate(q_lens)], dtype=torch.int32, device="cuda"
    )
    seqused = torch.tensor(kv_lens, dtype=torch.int32, device="cuda")
    return g, tdt, q, k_cache, v_cache, block_table, cu, seqused, num_blocks
