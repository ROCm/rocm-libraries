# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""emit_mfma stops generation when it reads an A or B vgpr less than two wait states after emit_mask_k wrote it."""

import contextlib
import itertools
import re
from types import SimpleNamespace

import pytest

from tensilelite.Components.Subtile.LogicalScheduler import MaskKOp
from test_WmmaSourceCacheOpt import _init_rocisa, _make_emitter, _make_placement, _mock_dtype  # noqa: F401


def _tail_step(numA, numB, numBytes=2, zigzag=False, mfmaZigzag=None):
    """The text of one tail K step: the masks, then the MFMAs of the A x B tiles."""
    em = _make_emitter(numA, numB)
    caps = em.writer.states.asmCaps
    caps["HasWMMA_V3"] = zigzag  # gfx1250's MFMA order, else gfx950's
    em.writer.states.laneSGPRCount = 2
    em.writer.allocTmpSgpr = lambda *a, **k: contextlib.nullcontext(SimpleNamespace(idx=80))
    em._tail_vDiff, em._tail_boundaryMask = 500, [501, 502, 503, 504]
    placement = _make_placement(numA, numB)
    types = em.kernel["ProblemType"]
    data, types["DataTypeA"] = types["DataTypeA"], _mock_dtype(numBytes)
    masks = em.emit_mask_k(MaskKOp(subIterK=0, vgpr_tile_map=placement.vgpr_tile_maps))
    types["DataTypeA"] = data
    caps["HasWMMA_V3"] = zigzag if mfmaZigzag is None else mfmaZigzag
    return [str(i) for i in masks + em.emit_mfma(placement)]


def _order(step):
    return "".join(k for k, _ in itertools.groupby(m[1] for m in (re.search(r"mask ([AB])\[", s) for s in step) if m))


@pytest.mark.parametrize("numBytes", [2, 1])  # BF16, FP8 without scales
@pytest.mark.parametrize("numA, numB, zigzag, order", [
    (29, 1, False, "BA"), (31, 1, False, "BA"), (29, 2, False, "BA"), (3, 1, False, "BA"), (2, 2, False, "BA"),
    (2, 29, False, "AB"), (1, 32, False, "AB"), (1, 3, False, "AB"), (3, 3, False, "AB"),
    (2, 2, True, "AB"), (3, 2, True, "AB"), (2, 3, True, "AB"), (3, 1, True, "BA"),
])
def test_last_mask_has_two_wait_states(numA, numB, zigzag, order, numBytes):
    step = _tail_step(numA, numB, numBytes, zigzag)  # emit_mfma would stop a late one
    assert _order(step) == order
    assert not any("s_nop" in s for s in step)


@pytest.mark.parametrize("numBytes", [2, 1])
@pytest.mark.parametrize("zigzag", [False, True])
@pytest.mark.parametrize("numA, numB", [(1, 1), (1, 2), (2, 1)])
def test_waits_when_either_order_is_late(numA, numB, zigzag, numBytes):
    kinds = [k for k, _ in itertools.groupby(s.split()[0] for s in _tail_step(numA, numB, numBytes, zigzag))]
    assert kinds[-3:-1] == ["v_and_b32", "s_nop"] and kinds[-1].startswith("v_wmma")


@pytest.mark.parametrize("zigzag", [False, True])
def test_late_mask_stops_generation(zigzag):
    """Masks ordered for one MFMA order, MFMAs issued in the other: the last mask is 1 wait state before its read."""
    with pytest.raises(AssertionError, match="wait states from its K-mask"):
        _tail_step(2, 2, zigzag=zigzag, mfmaZigzag=not zigzag)
