# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# benchmarks/common/conv_det_check.py --output-init poison: an element the
# launch left at the all-0xFF poison counts as unwritten, in every output
# dtype. Host-only.

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.common.conv_det_check import count_unwritten


@pytest.mark.parametrize(
    "dtype,half",
    [(np.uint16, 0x3F00), (np.float16, 0.5), (np.float32, 0.5)],
    ids=["bf16", "fp16", "fp32"],
)
def test_count_unwritten(dtype, half):
    # bf16 is held as uint16 bits: 0x3F00 is 0.5.
    t = np.empty((2, 3, 5), dtype=dtype)
    t.view(np.uint8)[...] = 0xFF
    assert count_unwritten(t) == t.size
    t[...] = half
    assert count_unwritten(t) == 0
    elements = t.reshape(-1).view(np.uint8).reshape(-1, t.itemsize)
    elements[3] = 0xFF
    assert count_unwritten(t) == 1
    # A partly written element (one byte changed) is written.
    elements[3, 0] = 0
    assert count_unwritten(t) == 0


def test_poison_refused_with_fresh(capsys):
    from benchmarks.common.conv_det_check import main

    with pytest.raises(SystemExit) as e:
        main(
            [
                "--cache",
                "unused",
                "--miopen-cmd",
                "unused",
                "--kernel",
                "unused",
                "--fresh",
                "--output-init",
                "poison",
            ]
        )
    assert e.value.code == 2
    assert "steady-state" in capsys.readouterr().err
