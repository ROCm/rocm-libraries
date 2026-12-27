# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""Embed one logical K16 step into native gfx1250 K32 WMMA."""

import flydsl.expr as fx
from flydsl._mlir.dialects import rocdl
from flydsl.expr.typing import Vector as Vec

from ._fragment_layout import ACCUMULATOR_ELEMS, OPERAND_ELEMS


def wmma_k16(elem_dtype, a, b, acc, *, a_hi=None, b_hi=None):
    # Native K = 16 * (slot // 8) + 8 * (lane // 16) + slot % 8:
    # the low fragment covers K=0..15 across the two lane halves. The upper
    # half is normally zero but can carry a second term of the same dot
    # product. The C/D layout does not change.
    zero = Vec.filled(OPERAND_ELEMS, 0.0, elem_dtype)
    a16 = (
        Vec(a).shuffle(zero if a_hi is None else Vec(a_hi), list(range(16))).ir_value()
    )
    b16 = (
        Vec(b).shuffle(zero if b_hi is None else Vec(b_hi), list(range(16))).ir_value()
    )
    wmma = (
        rocdl.wmma_f32_16x16x32_f16
        if elem_dtype is fx.Float16
        else rocdl.wmma_f32_16x16x32_bf16
    )
    return wmma(
        Vec.make_type(ACCUMULATOR_ELEMS, fx.Float32),
        a16,
        b16,
        Vec(acc).ir_value(),
        reuseA=False,
        reuseB=False,
    ).result
