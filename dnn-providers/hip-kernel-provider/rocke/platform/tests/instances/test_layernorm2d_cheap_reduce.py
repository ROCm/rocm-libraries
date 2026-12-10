# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``cheap_reduce`` computes ``var = E[X^2] - E[X]^2``, which rounding can push
below zero for a large-mean, small-variance row; ``rsqrt`` of that is NaN. The
kernel clamps the variance at 0 before ``rsqrt``. The Welford path needs no
clamp (its M2 is a sum of squares), so the clamp ``fmax`` is the one IR
difference this test pins: removing it fails here, not only in a golden."""

from __future__ import annotations

import unittest

from rocke.core.verify import verify
from rocke.instances.common.layernorm2d import LayerNorm2DSpec, build_layernorm2d


def _fmax_count(**kw) -> int:
    spec = LayerNorm2DSpec(n_per_block=4096, block_size=256, vec=8, dtype="f16", **kw)
    kernel = build_layernorm2d(spec)
    assert not verify(kernel)
    return str(kernel).count("fmax")


class CheapReduceClampTest(unittest.TestCase):
    def test_cheap_variance_is_clamped_before_rsqrt(self):
        for fast in (False, True):
            with self.subTest(fast_reduce=fast):
                self.assertEqual(_fmax_count(fast_reduce=fast), 0)
                self.assertGreaterEqual(
                    _fmax_count(cheap_reduce=True, fast_reduce=fast), 1
                )


if __name__ == "__main__":
    unittest.main()
