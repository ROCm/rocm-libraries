# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GDN decode kernel forms its element offsets in i32 (only the pool slot
base is 64-bit), so ``validate_inputs`` refuses a launch whose span would wrap,
as the chunkwise KDA / GDN prefill launches do. CPU only: nothing compiles."""

from __future__ import annotations

import re

import numpy as np
import pytest

from builders.gfx950.gdn import gdn_decode
from builders.gfx950.gdn.gdn_decode import make_inputs, validate_inputs
from kernels.gfx950.gdn_decode import GdnDecodeSpec, is_valid_spec


def _wide(num_v_heads):
    return GdnDecodeSpec(
        num_k_heads=1, num_v_heads=num_v_heads, head_k_dim=256, head_v_dim=256
    )


def test_a_state_slot_past_i32_is_refused_before_upload():
    """HV * DV * DK = 32768 * 256 * 256 = 2**31: the in-slot offset hv*DV*DK
    wraps. is_valid_spec admits the spec, so the launch has to refuse it. An
    empty pool and batch keep the fixture tiny."""
    spec = _wide(32768)
    assert is_valid_spec(spec)[0]
    inp = make_inputs(spec, 0, pool_depth=0)
    with pytest.raises(ValueError, match=re.escape("state slot [Hv, DV, DK] span")):
        validate_inputs(spec, inp, 0)
    # One head fewer is 2**31 - 2**16 and fits.
    spec = _wide(32767)
    gdn_decode._check_i32_spans(spec, make_inputs(spec, 0, pool_depth=0), 0)


@pytest.mark.parametrize(
    "name, fields",
    [
        ("query/key [B, Hk, DK]", dict(num_k_heads=64)),
        ("value/out [B, Hv, DV]", dict(num_v_heads=64)),
        # head_v_dim 64 so a [B, Hv, DK] alone reaches 2**31
        ("a [B, Hv, DK]", dict(num_v_heads=64, gate_kind="kda", head_v_dim=64)),
        ("mixed_qkv rows", dict(fuse_conv=True)),
        ("out_gate rows", dict(fuse_out_norm=True)),
    ],
)
def test_batch_spans_are_refused_at_the_i32_boundary(name, fields):
    spec = GdnDecodeSpec(**{"head_k_dim": 128, "head_v_dim": 128, **fields})
    batch = 1 << 18
    stride = (1 << 31) // batch  # batch * stride == 2**31, one past I32_MAX
    inp = {"state": np.zeros(0, np.uint16), "qkv_stride": stride, "og_stride": stride}
    with pytest.raises(ValueError, match=re.escape(name)):
        gdn_decode._check_i32_spans(spec, inp, batch)
    # At half the batch every span fits.
    gdn_decode._check_i32_spans(spec, inp, batch // 2)
