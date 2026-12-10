# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A ramp bias on the gfx950 dense D128 kernel: every KV tile reads its own bias tile.

The kernel issues the bias loads of tile ``j`` as a group ahead of QK (see
``test_attention_dense_bias_gfx950_load_grouping.py`` for the code shape). It does not
prefetch: the group holds the current tile's loads, so a wrong tile index, a wrong
batch, head or query-row offset, or a lane mix-up inside a group shows as a wrong
output, most plainly at the last tile, where the ramp is largest.

The bias is a per-key ramp over the whole key axis, steep enough that each KV tile
weighs several times the one before it, with a different ramp per batch (reversed on
odd batches) and head, plus a per-row key pattern, so none of the three strides can be
wrong unseen. The pattern is what makes a row offset visible: a term that is constant
along a row cancels in the softmax, and a pattern that differs between rows does not.
The kernel runs at the catalog's 128/64 tile with Hq != Hkv, B = 1 and 2, at the
dispatch factory's block order and at the catalog candidate's (qb-minor), non-causal and
causal. Each launch is checked against the float64 oracle (relative L2 < 1e-2) and
bitwise against the same kernel on the ragged body, which reads the same keys with
masked scalar loads at tile-multiple lengths (the existing
``test_vector_bias_loads_match_the_scalar_path_bitwise`` relation). The oracle must
also tell a tile shift and a row shift from the right answer, or the check is vacuous.

Set ``ROCKE_REQUIRE_GFX950=1`` to fail instead of skip without a gfx950.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace

import numpy as np
import pytest

from _dense_bias_common import make_inputs, reference
from dispatch.attention import AttentionRequest, attention_tuning_spec
from rocke.runtime.hip_module import get_device_arch

from .test_attention_dense_bias_gfx950_gpu import _launch

pytestmark = pytest.mark.gpu

_DTYPE, _D, _HQ, _HKV, _S = "bf16", 128, 8, 2, 1024
_BLOCK_N = 64
# Logits per key: one KV tile is 64 * _RAMP = 1.28 logits above the one before it.
_RAMP = 0.02
_REL_L2_TOL = 1e-2
_MASK_TYPES = {"none": 0, "top_left": 1}


@pytest.fixture(scope="module", autouse=True)
def gfx950():
    arch = get_device_arch()
    if arch == "gfx950":
        return
    if os.environ.get("ROCKE_REQUIRE_GFX950") == "1":
        pytest.fail(f"ROCKE_REQUIRE_GFX950=1 but the device is {arch or 'absent'}")
    pytest.skip("needs a gfx950 GPU")


def _spec(spec_id, *, batch, mask):
    req = AttentionRequest(
        batch=batch,
        nhead_q=_HQ,
        nhead_k=_HKV,
        seqlen_q=_S,
        seqlen_k=_S,
        hdim_q=_D,
        hdim_v=_D,
        arch="gfx950",
        mask_type=_MASK_TYPES[mask],
        dtype=_DTYPE,
        use_attn_bias=True,
    )
    spec = attention_tuning_spec(
        req, spec_id, knobs={"block_m": 128, "block_n": _BLOCK_N}
    ).kernel_spec
    assert spec.runtime_shape and not spec.ragged and spec.use_additive_bias
    assert (spec.head_size, spec.block_m, spec.block_n) == (_D, 128, _BLOCK_N)
    return spec


def _ramp_bias(batch):
    """fp32 ``[B, Hq, Sq, Skv]``: ramp over the keys, reversed on odd batches, steeper
    on higher heads, plus a per-row key pattern (period 5, shifted by 7 keys per row)
    that tells one query row's bias from another's."""
    keys = np.arange(_S)[None, :]
    rows = np.arange(_S)[:, None]
    row_pattern = 0.3 * ((7 * rows + keys) % 5)
    ramp_keys = _RAMP * np.arange(_S, dtype=np.float32)
    bias = np.empty((batch, _HQ, _S, _S), np.float32)
    for b in range(batch):
        ramp = ramp_keys[::-1] if b % 2 else ramp_keys
        for h in range(_HQ):
            bias[b, h] = (1.0 + 0.1 * h) * ramp[None, :] + row_pattern
    return bias


def _rel_l2(out, ref):
    out, ref = np.asarray(out, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(out - ref) / np.linalg.norm(ref))


@pytest.mark.parametrize("spec_id", ["gfx950_dense_grid", "gfx950_dense_qbminor"])
@pytest.mark.parametrize("mask", list(_MASK_TYPES))
@pytest.mark.parametrize("batch", [1, 2])
def test_every_kv_tile_reads_its_own_bias_tile(batch, mask, spec_id):
    spec = _spec(spec_id, batch=batch, mask=mask)
    q, k, v, _ = make_inputs(_DTYPE, _D, _HQ, _HKV, batch, _S, _S, (1,))
    bias = _ramp_bias(batch)
    scale = 1.0 / math.sqrt(_D)

    ref, _ = reference(q, k, v, scale, bias, mask)
    # The oracle tells the right bias from the same bias one KV tile off, from the
    # same bias one query row off, and from no bias.
    tile_off, _ = reference(q, k, v, scale, np.roll(bias, _BLOCK_N, axis=-1), mask)
    assert _rel_l2(tile_off, ref) > 10 * _REL_L2_TOL
    row_off, _ = reference(q, k, v, scale, np.roll(bias, 1, axis=-2), mask)
    assert _rel_l2(row_off, ref) > 10 * _REL_L2_TOL
    plain, _ = reference(q, k, v, scale, None, mask)
    assert _rel_l2(plain, ref) > 10 * _REL_L2_TOL

    out, _ = _launch(spec, q, k, v, bias, scale)
    assert _rel_l2(out, ref) < _REL_L2_TOL
    # Same keys through the ragged body's masked scalar loads (no grouping): bitwise.
    scalar, _ = _launch(replace(spec, ragged=True), q, k, v, bias, scale)
    np.testing.assert_array_equal(out, scalar)
