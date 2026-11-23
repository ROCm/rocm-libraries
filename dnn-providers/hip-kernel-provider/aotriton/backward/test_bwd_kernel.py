# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest
import torch

from bwd_kernel import bwd_kernel_dk_dv


def test_fp16_ds_above_fp16_range():
    if not torch.cuda.is_available() or not getattr(
        torch.cuda.get_device_properties(0), "gcnArchName", ""
    ).startswith("gfx1250"):
        pytest.skip("requires gfx1250")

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
