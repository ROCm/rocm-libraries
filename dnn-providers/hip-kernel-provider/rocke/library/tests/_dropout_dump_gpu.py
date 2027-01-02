# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GPU check of the dropout dump kernel the per-arch numeric tests share: the
dump equals the oracle's keep mask bit for bit, and nothing outside it moves."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from kernels.common.attention_dropout_dump import run_dropout_dump

from ._dense_dropout_gpu import dropout_args, keep_mask
from ._dense_numeric_gpu import guard_intact, guarded, values

_GUARD = -7.0


class Case(NamedTuple):
    name: str
    mask_shape: tuple  # (B, Hq, Sq, Skv)
    p: float
    form: str  # how seed and offset reach the kernel (_dense_dropout_gpu.FORMS)


# Skv % 4 == 3 and == 1 (the last Philox call of a row reaches past Skv), rows
# wider than one workgroup step (Skv > 4 * 256), and hipDNN's common shape.
CASES = [
    Case("skv_tail3", (2, 3, 70, 203), 0.35, "value"),
    Case("skv_1", (1, 2, 5, 1), 0.5, "device"),
    Case("wide_rows", (1, 2, 3, 1029), 0.2, "mixed"),
    Case("square", (2, 8, 64, 64), 0.1, "device"),
]


def check_dump(case: Case, arch: str) -> None:
    dump = guarded(case.mask_shape, "fp32", float("nan"), guard_fill=_GUARD)
    run_dropout_dump(dump, arch=arch, **dropout_args(case.form, case.p))
    got = values(dump)
    expected = keep_mask(*case.mask_shape, case.p).astype(np.float64)
    assert guard_intact(dump, _GUARD), "the dump kernel wrote outside rng_dump"
    mismatch = np.argwhere(got != expected)
    assert mismatch.size == 0, (
        f"{len(mismatch)} of {got.size} dump elements differ from the oracle; "
        f"first at {tuple(mismatch[0])}: {got[tuple(mismatch[0])]}"
    )
