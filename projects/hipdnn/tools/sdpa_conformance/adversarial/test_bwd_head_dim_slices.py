# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Backward 32-column head-dim slice bitwise invariance for 2-shard (D=128) and 4-shard (D=256)."""

from __future__ import annotations

import math

import hipdnn_sdpa
import pytest
import torch

from adversarial._ref import fwd_with_ref_fallback


def _ragged_rows_32(t: torch.Tensor) -> int:
    """Count rows whose 32-column tiles are not bitwise identical along the head dim."""
    tiles = t.unflatten(-1, (t.shape[-1] // 32, 32))
    return int((tiles != tiles[..., :1, :]).flatten(-2).any(dim=-1).sum())


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_bwd_head_dim_slices_bitwise(sdpa_device, d, dtype):
    """Equal-column K/V must produce 32-column-periodic O and dQ across QK contraction shards.

    Extends upstream ``test_head_dim_slices`` (which omits ``D=256``, the 4-shard RDNA
    ``sdpa_bwd_dq`` policy rung) without modifying locked ``aotriton/vendor/``.
    """
    torch.manual_seed(1484 + d)
    # 8,000 rows (2*4*1000) reliably trigger even rare bf16 2-shard FMA contraction skews;
    # sk=520 (65*8) is 16-byte aligned for vector bias/dBias while exercising KV tails.
    b, h, sq, sk = 2, 4, 1000, 520
    scale = 1.0 / math.sqrt(d)

    q = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    k = (
        torch.randn((b, h, sk, 1), dtype=dtype, device=sdpa_device)
        .expand(b, h, sk, d)
        .contiguous()
    )
    v = (
        torch.randn((b, h, sk, 1), dtype=dtype, device=sdpa_device)
        .expand(b, h, sk, d)
        .contiguous()
    )
    bias = torch.randn((b, h, sq, sk), dtype=dtype, device=sdpa_device)
    do = torch.randn((b, h, sq, d), dtype=dtype, device=sdpa_device)
    o = torch.full((b, h, sq, d), float("nan"), dtype=dtype, device=sdpa_device)
    stats = torch.full(
        (b, h, sq, 1), float("nan"), dtype=torch.float32, device=sdpa_device
    )

    fwd_with_ref_fallback(q, k, v, o=o, stats=stats, scale=scale, bias=bias)
    assert bool(torch.isfinite(o).all()), "O has non-finite elements"
    assert bool((o != 0).any()), "O is all zeros"
    ragged_o = _ragged_rows_32(o)
    assert (
        ragged_o == 0
    ), f"{ragged_o} rows of O differ along the head dim although V's columns are equal"

    runs = []
    for _ in range(2):
        dq = torch.full_like(q, float("nan"))
        dk = torch.full_like(k, float("nan"))
        dv = torch.full_like(v, float("nan"))
        dbias = torch.full_like(bias, float("nan"))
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
                bias=bias,
                dbias=dbias,
            )
        except hipdnn_sdpa.EngineDeclined as exc:
            pytest.skip(f"declined: {exc.direction} {exc.reason}")
        runs.append((dq, dk, dv, dbias))

    for name, tensor in zip(("dQ", "dK", "dV", "dB"), runs[0]):
        assert bool(torch.isfinite(tensor).all()), f"{name} has non-finite elements"
        assert bool((tensor != 0).any()), f"{name} is all zeros"

    ragged_dq = _ragged_rows_32(runs[0][0])
    assert (
        ragged_dq == 0
    ), f"{ragged_dq} rows of dQ differ along the head dim although K's columns are equal"

    for name, a, c in zip(("dQ", "dK", "dV", "dB"), runs[0], runs[1]):
        ndiff = int((a.view(torch.int16) != c.view(torch.int16)).sum())
        assert ndiff == 0, f"run 1: {ndiff} elements of {name} differ from run 0"
