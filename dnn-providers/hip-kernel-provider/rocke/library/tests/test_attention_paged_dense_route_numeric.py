# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU check of the paged sliding-window prefill route on gfx942 and gfx950.

An unpinned request in the cohort dispatches to the paged dense grid body, binds
the unified paged operands (packed Q/O, ``cu_seqlens_q``, ``seqused_k``,
``block_table``) and launches. Its output, and the unified default's on the same
operands, must match the float64 reference on the stored values element by
element (``attention_tolerance``). The cache is scattered over permuted pages of
a NaN-filled pool and the outputs start as NaN, so a wrong page, a wrong in-page
row or a skipped element fails.

Run standalone:

    python -m pytest tests/test_attention_paged_dense_route_numeric.py
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from rocke.runtime.device_array import DeviceArray
from rocke.tests.gpu import current_device_arch_in

from dispatch.attention import AttentionRequest, dispatch_attention
from dispatch.attention.common import attention_problem
from dispatch.attention.paged_dense_route import PAGED_DENSE_ROUTE_CANDIDATE

from ._attention_tiled_launch import launch_unified
from ._attention_tolerance import attention_tolerance
from ._dense_numeric_gpu import (
    assert_close,
    dense_reference,
    filled,
    operand,
    paged_cache,
    values,
)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,seqlen,heads_q,heads_k,head_size,window,block_size",
    [
        pytest.param("bf16", 2048, 16, 4, 128, 1024, 16, id="bf16-d128-w1024-bs16"),
        pytest.param("fp16", 1024, 32, 8, 128, 128, 64, id="fp16-d128-w128-bs64"),
        pytest.param("fp16", 512, 32, 8, 64, 256, 32, id="fp16-d64-w256-bs32"),
    ],
)
def test_routed_paged_prefill_matches(
    dtype, seqlen, heads_q, heads_k, head_size, window, block_size
):
    arch = current_device_arch_in(
        tuple(PAGED_DENSE_ROUTE_CANDIDATE), subject="the paged dense window route"
    )
    request = AttentionRequest(
        batch=1,
        nhead_q=heads_q,
        nhead_k=heads_k,
        seqlen_q=seqlen,
        seqlen_k=seqlen,
        hdim_q=head_size,
        hdim_v=head_size,
        arch=arch,
        mask_type=1,
        dtype=dtype,
        sliding_window=window,
        kv_block_size=block_size,
    )
    result = dispatch_attention(request)
    assert result.candidate.name == PAGED_DENSE_ROUTE_CANDIDATE[arch]

    rng = np.random.default_rng(0)
    q = operand(rng, (seqlen, heads_q, head_size), dtype)
    k = operand(rng, (1, seqlen, heads_k, head_size), dtype)
    v = operand(rng, k.shape, dtype)
    k_cache, v_cache, block_table, seqused_k = paged_cache(rng, k, v, block_size)
    scale = 1.0 / math.sqrt(head_size)

    routed = filled(q.shape, dtype)
    result.bind_torch(
        {
            "q": q,
            "k": k_cache,
            "v": v_cache,
            "out": routed,
            "cu_seqlens_q": DeviceArray(np.array([0, seqlen], dtype=np.int32)),
            "seqused_k": seqused_k,
            "block_table": block_table,
        },
        softmax_scale=scale,
    ).launch()
    unified = launch_unified(
        replace(attention_problem(request), num_kv_blocks=k_cache.shape[0]),
        q,
        k_cache,
        v_cache,
        block_table,
        scale,
        q_lens=[seqlen],
        kv_lens=[seqlen],
    )

    ref, _ = dense_reference(
        values(q).reshape(1, *q.shape), k, v, scale, causal=True, window=window
    )
    tolerance = attention_tolerance(dtype)
    assert_close(values(routed), ref[0], tolerance, "routed paged dense")
    assert_close(unified, ref[0], tolerance, "unified default")
