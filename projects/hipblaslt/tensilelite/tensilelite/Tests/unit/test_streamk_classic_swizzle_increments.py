# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Stream-K with a classic (DirectToVgpr) SwizzleTensorA: the A address steps MatrixInstM rows per K step."""

import os
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "characterization",
    "_codegen",
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "streamk_classic_swizzle_a.yaml",
)

# From the config: BF16 (2 bytes), DepthU 64, 16x16x32 MFMA.
_BPE, _DEPTH_U, _MI_M = 2, 64, 16

_INC_A = re.compile(r"^s_mov_b32 s\[sgprGlobalReadIncsA\+0\], (\d+)\s.*incrA", re.M)
_TILE_START = re.compile(
    r"^s_mul_i32 s\w+, s\[sgprStreamKLocalStart\], (\d+)\s.*StreamK tile start offset\n"
    r"^s_mul_hi_u32 s\w+, s\w+, constStride(A|B)L\b",
    re.M,
)


def test_streamk_classic_swizzle_a_k_steps_span_mi_rows():
    """Persistent kernels take GSUOff.graIncrements, and a work item that starts mid-tile offsets
    its K start in StreamK._preShuffleRows. The swizzled A layout stores MatrixInstM rows per K
    step, so both the per-iteration increment and the mid-tile K start of A have to include that
    factor (B is not swizzled and keeps DepthU); without it every iteration after the first reads
    the wrong K slice."""
    results = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx950")
    assert len(results) == 1
    base, source, error = results[0]
    assert error == 0, base
    assert "sgprStreamKLocalStart" in source, f"{base}: not a Stream-K kernel"

    increments = [int(v) for v in _INC_A.findall(source)]
    assert increments, f"{base}: no A unroll increment"
    assert set(increments) == {_DEPTH_U * _BPE * _MI_M}, (
        f"{base}: A unroll increment {increments}, expected DepthU*bpe*MatrixInstM = {_DEPTH_U * _BPE * _MI_M}")

    starts = {operand: int(value) for value, operand in _TILE_START.findall(source)}
    assert set(starts) == {"A", "B"}, f"{base}: Stream-K tile start offsets found for {sorted(starts)}"
    assert starts["A"] == _DEPTH_U * _MI_M, (
        f"{base}: A mid-tile K start scaled by {starts['A']}, expected DepthU*MatrixInstM = {_DEPTH_U * _MI_M}")
    assert starts["B"] == _DEPTH_U, f"{base}: B mid-tile K start scaled by {starts['B']}, expected DepthU"
