# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``_mfma_32x32_c_row_elem_offset`` still equals the shared row helper's delta.

Two formulas state one fact about the ``32x32x16`` C layout:

* ``kernels/common/_attention_tiled_shared.mfma_32x32_c_row`` derives the
  lane-varying row from CK Tile's C-warp distribution
  (``C32_DIST.calculate_x``).
* ``kernels/gfx950/attention_tiled_2d._mfma_32x32_c_row_elem_offset`` restates
  its lane-invariant difference as the closed form ``(i // 4) * 8 + (i % 4)``,
  because the shared module carries no lane-invariant form and the C++ twin
  (``rocke__mfma_32x32_c_row_elem_offset``) needs the integer one.

They were thirty lines apart in one module until the shared-helper move split
them across two, and nothing else pins them to each other. The equivalence is
load-bearing rather than cosmetic: the gfx950 dense ``SCALAR_MASK_KEY`` path
mixes both inside one expression tree, subtracting ``mfma_32x32_c_row(b, lane,
0)`` from the key threshold while adding ``_mfma_32x32_c_row_elem_offset(i)``
to the key, so a drift between them mis-masks scores with no IR golden to
notice (the two paths emit different IR by design, so a re-bless would simply
absorb it).

Enumerating all 64 lanes by 16 elements costs milliseconds on a CPU, so the
claim is checked rather than asserted in a docstring.
"""

from __future__ import annotations

import pytest

from kernels.common._attention_tiled_shared import mfma_32x32_c_row
from kernels.gfx950.attention_tiled_2d import _mfma_32x32_c_row_elem_offset
from rocke.core.ir import IRBuilder

_LANES = 64
_ELEMS = 16


def _fold(value):
    """Evaluate a constant-only integer DAG built by the helper.

    The helper emits only ``constant``/``add``/``mul``/``div``/``mod`` over a
    constant lane, so the result is a pure integer expression. An unexpected op
    fails loudly instead of being guessed at, which is what keeps this from
    silently degrading into a tautology if the helper is rewritten.
    """
    op = getattr(value, "op", None)
    assert op is not None, f"expected an op-backed value, got {value!r}"
    name = op.name
    if name == "arith.constant":
        return int(op.attrs["value"])
    operands = [_fold(x) for x in op.operands]
    if name == "arith.add":
        return operands[0] + operands[1]
    if name == "arith.mul":
        return operands[0] * operands[1]
    if name == "arith.div":
        return operands[0] // operands[1]
    if name == "arith.mod":
        return operands[0] % operands[1]
    raise AssertionError(
        f"mfma_32x32_c_row emitted {name}, which this evaluator does not model; "
        "extend _fold rather than loosening the assertion"
    )


def _row(lane: int, elem_idx: int) -> int:
    b = IRBuilder("mfma_c_row_offset_parity")
    return _fold(mfma_32x32_c_row(b, b.const_i32(lane), elem_idx))


@pytest.mark.parametrize("elem_idx", range(_ELEMS))
def test_the_closed_form_matches_the_distribution_delta(elem_idx):
    expected = _mfma_32x32_c_row_elem_offset(elem_idx)
    for lane in range(_LANES):
        delta = _row(lane, elem_idx) - _row(lane, 0)
        assert delta == expected, (
            f"lane {lane}, elem {elem_idx}: the C-warp distribution gives a row "
            f"delta of {delta} but _mfma_32x32_c_row_elem_offset says {expected}. "
            "The gfx950 dense SCALAR_MASK_KEY path mixes the two, so they must agree."
        )


def test_the_delta_is_lane_invariant():
    """The closed form takes no lane, so the delta must not depend on one."""
    for elem_idx in range(_ELEMS):
        deltas = {_row(lane, elem_idx) - _row(lane, 0) for lane in range(_LANES)}
        assert len(deltas) == 1, (
            f"elem {elem_idx}: row delta varies by lane ({sorted(deltas)}), so a "
            "lane-invariant closed form cannot represent it"
        )


def test_the_evaluator_is_not_vacuous():
    """A mismatch must be detectable, or the parametrized test proves nothing."""
    rows = {(lane, i): _row(lane, i) for lane in range(_LANES) for i in range(_ELEMS)}
    assert len(set(rows.values())) > 1, "every row folded to the same value"
    assert _row(0, 0) == 0, "elem 0 of lane 0 should sit at row 0"
    # The two halves of the wave address different 32-row blocks.
    assert _row(32, 0) != _row(0, 0), "lanes 0 and 32 should differ in row"
