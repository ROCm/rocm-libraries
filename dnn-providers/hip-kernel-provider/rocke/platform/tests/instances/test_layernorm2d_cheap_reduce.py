# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``cheap_reduce`` computes ``var = E[X^2] - E[X]^2``, which rounding can push
below zero for a large-mean, small-variance row; ``rsqrt`` of that is NaN. The
kernel clamps the variance at 0 before ``rsqrt``. The Welford path needs no
clamp (its M2 is a sum of squares), so the clamp ``fmax`` is the one IR
difference this test pins: removing it fails here, not only in a golden."""

from __future__ import annotations

import unittest

from types import SimpleNamespace

from rocke.core.verify import verify
from rocke.helpers.reduction import block_lds_reduce_pair_with_wave_prologue
from rocke.instances.common.layernorm2d import (
    LayerNorm2DSpec,
    build_layernorm2d,
    is_valid_spec,
)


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


class LeverRefusalTest(unittest.TestCase):
    def test_fast_reduce_needs_block_size_divisible_by_wave_size(self):
        spec = LayerNorm2DSpec(
            n_per_block=2048, block_size=64, vec=4, wave_size=48, fast_reduce=True
        )
        ok, why = is_valid_spec(spec)
        self.assertFalse(ok)
        self.assertRegex(
            why, r"fast_reduce requires block_size 64 divisible by wave_size 48"
        )
        # Without the lever the same spec is fine: only fast_reduce uses the wave.
        ok, why = is_valid_spec(
            LayerNorm2DSpec(n_per_block=2048, block_size=64, vec=4, wave_size=48)
        )
        self.assertTrue(ok, why)

    def test_wave_prologue_pair_reduce_takes_f32_only(self):
        value = SimpleNamespace(type=SimpleNamespace(name="f16"))
        f32 = SimpleNamespace(type=SimpleNamespace(name="f32"))
        for a, c in ((value, f32), (f32, value)):
            with self.assertRaisesRegex(
                ValueError, "block_lds_reduce_pair_with_wave_prologue expects f32"
            ):
                block_lds_reduce_pair_with_wave_prologue(
                    None, a, c, None, None, None, block_size=64
                )


if __name__ == "__main__":
    unittest.main()
