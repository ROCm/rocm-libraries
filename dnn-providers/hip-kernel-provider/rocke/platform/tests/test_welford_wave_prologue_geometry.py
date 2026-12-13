# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# CPU contract for welford_block_reduce_stable_wave_prologue's geometry
# refusals. A wave_size of 0 passes a bare power-of-two test (0 & -1 == 0) and
# then divides by zero; a block_size that is not a whole number (at least one)
# of waves silently drops the partial wave's lanes or leaves the cross-warp
# fold with no operand. The helper must refuse all three with ValueError; the
# C++ twin refuses the same geometries with the same texts
# (tests/core/test_welford_wave_prologue_geometry.cpp). The same file pins the
# same geometry refusals of block_lds_reduce_with_wave_prologue.
import unittest

from rocke.core.ir import F32, IRBuilder
from rocke.helpers.reduction import (
    block_lds_reduce_with_wave_prologue,
    welford_block_reduce_stable_wave_prologue,
)
from rocke.helpers.tensor_view import make_lds_view


def _call(block_size, wave_size):
    b = IRBuilder("welford_wave_prologue_geometry")
    v = b.const_f32(1.0)
    lds = [
        make_lds_view(
            b, dtype=F32, shape=(max(block_size, 1),), name_hint=f"lds{i}"
        ).base
        for i in range(3)
    ]
    return welford_block_reduce_stable_wave_prologue(
        b,
        v,
        v,
        v,
        *lds,
        b.thread_id_x(),
        block_size=block_size,
        wave_size=wave_size,
    )


class WelfordWavePrologueGeometry(unittest.TestCase):
    def test_refuses_non_positive_wave_size(self):
        for wave in (0, -64):
            with self.subTest(wave=wave), self.assertRaisesRegex(
                ValueError, f"wave_size {wave} must be positive"
            ):
                _call(256, wave)

    def test_refuses_non_power_of_two_wave_size(self):
        with self.assertRaisesRegex(ValueError, "wave_size 48 is not a power of two"):
            _call(192, 48)

    def test_refuses_block_smaller_than_a_wave(self):
        with self.assertRaisesRegex(
            ValueError, "block_size 32 is smaller than wave_size 64"
        ):
            _call(32, 64)

    def test_refuses_block_not_a_whole_number_of_waves(self):
        with self.assertRaisesRegex(
            ValueError, "block_size 96 is not a multiple of wave_size 64"
        ):
            _call(96, 64)

    def test_accepts_whole_waves(self):
        for block, wave in ((64, 64), (256, 64), (32, 32), (96, 32)):
            with self.subTest(block=block, wave=wave):
                mean, var = _call(block, wave)
                self.assertIsNotNone(mean)
                self.assertIsNotNone(var)


def _block_lds(block_size, wave_size):
    b = IRBuilder("block_lds_wave_prologue_geometry")
    lds = make_lds_view(b, dtype=F32, shape=(max(block_size, 1),), name_hint="lds").base
    return block_lds_reduce_with_wave_prologue(
        b,
        b.const_f32(1.0),
        lds,
        b.thread_id_x(),
        block_size=block_size,
        wave_size=wave_size,
    )


class BlockLdsWavePrologueGeometry(unittest.TestCase):
    # The older wave-prologue reduction refuses the same geometries, with the
    # same texts, as the Welford one: a wave_size of 0 must not divide by zero
    # and a block_size that is not a whole number of waves must not drop lanes.
    def test_refuses_non_positive_wave_size(self):
        for wave in (0, -32):
            with self.subTest(wave=wave), self.assertRaisesRegex(
                ValueError, f"wave_size {wave} must be positive"
            ):
                _block_lds(256, wave)

    def test_refuses_non_power_of_two_wave_size(self):
        with self.assertRaisesRegex(ValueError, "wave_size 48 is not a power of two"):
            _block_lds(192, 48)

    def test_refuses_block_smaller_than_a_wave(self):
        with self.assertRaisesRegex(
            ValueError, "block_size 32 is smaller than wave_size 64"
        ):
            _block_lds(32, 64)

    def test_refuses_block_not_a_whole_number_of_waves(self):
        with self.assertRaisesRegex(
            ValueError, "block_size 96 is not a multiple of wave_size 64"
        ):
            _block_lds(96, 64)

    def test_accepts_whole_waves(self):
        for block, wave in ((64, 64), (256, 64), (32, 32), (96, 32)):
            with self.subTest(block=block, wave=wave):
                self.assertIsNotNone(_block_lds(block, wave))


if __name__ == "__main__":
    unittest.main()
