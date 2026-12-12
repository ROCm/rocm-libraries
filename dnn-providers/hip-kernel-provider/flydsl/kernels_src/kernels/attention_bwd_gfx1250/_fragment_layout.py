# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

"""gfx1250 wave32 backward WMMA lane and fragment coordinates.

A K16 step occupies the low eight entries of each native K32 operand.
Lanes 0..15 supply K 0..7; lanes 16..31 supply K 8..15. The
accumulator has eight consecutive rows per lane, with the same half-wave
ordering, so feeding P/dS into another operand or storing the transposed
gradient needs no exchange.
"""

WAVE_SIZE = 32
OPERAND_ELEMS = 8
ACCUMULATOR_ELEMS = 8
ACCUMULATOR_HALF_STRIDE = 8


def operand_origin(k_origin, half):
    return k_origin + OPERAND_ELEMS * half


def lds_rowmajor_operand(base, stride, row, k_origin, half):
    return base + row * stride + operand_origin(k_origin, half)


def lds_transposed_operand(base, stride, col, k_origin, half):
    k0 = operand_origin(k_origin, half)
    return [base + (k0 + i) * stride + col for i in range(OPERAND_ELEMS)]


def acc_row(r, half):
    return ACCUMULATOR_HALF_STRIDE * half + r


def rows8_origin(half):
    return ACCUMULATOR_HALF_STRIDE * half


def dropout_slot(r):
    """Philox group within a half-wave and slot within its four randoms."""
    return divmod(r, 4)
