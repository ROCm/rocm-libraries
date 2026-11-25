# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch

from bwd_kernel import bwd_kernel_dk_dv, bwd_kernel_dq, bwd_preprocess


def _require_gfx1250():
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx1250"):
        pytest.skip("requires gfx1250")


def test_fp16_ds_above_fp16_range():
    _require_gfx1250()

    q = torch.tensor([[2**-10]], device="cuda", dtype=torch.float16)
    k = q.new_zeros((2, 1))
    v = q.new_tensor([[1024], [-1024]])
    do = q.new_tensor([[256]])
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    # Base-2 LSE is 1 for two zero logits; O and Delta are zero.
    lse = q.new_ones((1,), dtype=torch.float32)
    delta = torch.zeros_like(lse)
    bwd_kernel_dk_dv[(1, 1, 1)](
        q, k, v, 1.0, do, dk, dv, lse, delta,
        *((0, 0, 1) * 6), 1, 1, 1, 2, 1, 1,
        HEAD_DIM_MAX=32, CAUSAL_TYPE=0, BLOCK=32, num_warps=4,
    )
    torch.testing.assert_close(dk, q.new_tensor([[128], [-128]]), atol=0, rtol=0)


@pytest.mark.parametrize("dtype,dq,dv,causal,padded", [
    (torch.float16, 203, 203, 0, False),
    (torch.float16, 59, 111, 1, True),
    (torch.bfloat16, 111, 111, 0, True),
    (torch.bfloat16, 111, 59, 2, True),
])
def test_odd_width_gradient(dtype, dq, dv, causal, padded):
    _require_gfx1250()
    b, hq, hkv, sq, sk = 3, 4, 2, 39, 43
    q_lengths = [sq, 35, 0] if padded else [sq] * b
    kv_lengths = [21, sk, 7] if padded else [sk] * b
    scale = dq**-0.5
    rng = torch.Generator().manual_seed(7)

    def data(h, s, d):
        # Packed BSHD storage viewed as BHSD, with physically unaligned
        # head and row strides and no extra elements after the real width.
        return torch.randn((b, s, h, d), generator=rng).to(dtype).transpose(1, 2)

    q, k, v, do = data(hq, sq, dq), data(hkv, sk, dq), data(hkv, sk, dv), data(hq, sq, dv)
    o = torch.full_like(do, torch.nan)
    stats = torch.full((b, hq, sq), torch.nan)
    expected = [torch.zeros_like(x, dtype=torch.float32) for x in (q, k, v)]
    dq_ref, dk_ref, dv_ref = expected
    for i, (q_len, kv_len) in enumerate(zip(q_lengths, kv_lengths)):
        # Nonfinite padding must not enter any gradient calculation.
        q[i, :, q_len:] = torch.nan
        do[i, :, q_len:] = torch.nan
        k[i, :, kv_len:] = torch.nan
        v[i, :, kv_len:] = torch.nan
        if not q_len:
            continue
        for h in range(hq):
            kh = h // (hq // hkv)
            qi, ki = q[i, h, :q_len].float(), k[i, kh, :kv_len].float()
            vi, doi = v[i, kh, :kv_len].float(), do[i, h, :q_len].float()
            logits = (qi @ ki.T) * scale
            if causal:
                shift = kv_len - q_len if causal == 2 else 0
                invisible = torch.arange(kv_len) > torch.arange(q_len)[:, None] + shift
                logits.masked_fill_(invisible, -torch.inf)
            lse = logits.logsumexp(dim=1)
            p = (logits - lse[:, None]).exp().nan_to_num()
            o[i, h, :q_len] = p @ vi
            stats[i, h, :q_len] = lse
            delta = (o[i, h, :q_len].float() * doi).sum(dim=1)
            ds = p * ((doi @ vi.T) - delta[:, None])
            dq_ref[i, h, :q_len] = (ds @ ki) * scale
            dk_ref[i, kh, :kv_len] += (ds.T @ qi) * scale
            dv_ref[i, kh, :kv_len] += p.T @ doi

    q, k, v, o, do, stats = (x.cuda() for x in (q, k, v, o, do, stats))
    dq_out, dk_out, dv_out = (torch.full_like(x, torch.nan) for x in (q, k, v))
    lse, delta = torch.full_like(stats, torch.nan), torch.full_like(stats, torch.nan)
    prep_lengths = {}
    grad_lengths = {}
    if padded:
        prep_lengths["QLengths"] = torch.tensor(q_lengths, dtype=torch.int32, device="cuda")
        grad_lengths = prep_lengths | {
            "KvLengths": torch.tensor(kv_lengths, dtype=torch.int32, device="cuda")
        }

    def strides(*tensors):
        return tuple(s for x in tensors for s in x.stride()[:3])

    width = 1 << (max(dq, dv) - 1).bit_length()
    block = 16 if width == 256 else 32
    bwd_preprocess[((sq + 31) // 32, hq, b)](
        o, do, stats, lse, delta, *strides(o, do, stats), sq, dv,
        HEAD_DIM_MAX=width, NATURAL_STATS=False, num_warps=4, **prep_lengths,
    )
    bwd_kernel_dk_dv[((sk + block - 1) // block, hkv, b)](
        q, k, v, scale, do, dk_out, dv_out, lse, delta,
        *strides(q, k, v, do, dk_out, dv_out), hq, hkv, sq, sk, dq, dv,
        HEAD_DIM_MAX=width, CAUSAL_TYPE=causal, BLOCK=block, num_warps=4, **grad_lengths,
    )
    bwd_kernel_dq[((sq + block - 1) // block, hq, b)](
        q, k, v, scale, do, dq_out, lse, delta,
        *strides(q, k, v, do, dq_out), hq, hkv, sq, sk, dq, dv,
        HEAD_DIM_MAX=width, CAUSAL_TYPE=causal, BLOCK=block, num_warps=4, **grad_lengths,
    )
    for out, ref, lengths in zip(
        (dq_out, dk_out, dv_out), expected, (q_lengths, kv_lengths, kv_lengths)
    ):
        out = out.cpu().float()
        torch.testing.assert_close(out, ref, atol=0.005, rtol=0.02)
        for i, length in enumerate(lengths):
            assert torch.count_nonzero(out[i, :, length:]).item() == 0
