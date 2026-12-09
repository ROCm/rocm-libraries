# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""No-GPU tests for ``TraitSpec.peel_ktail`` (opt-in peeled K-tail mask).

The trait moves the K-tail mask of the compv4 double-buffered K loop out of the
loop body and onto the last tile only. Its numerics are checked on hardware; these
tests cover what the builder can refuse without a GPU: the prerequisites that make
the rewrite legal, and the kernel name that keeps a peeled kernel from sharing a
symbol with the masked one.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from rocke.instances.common.gemm_universal import (
    DataSpec,
    TileSpec,
    TraitSpec,
    UniversalGemmSpec,
    build_universal_gemm,
)

ARCH = "gfx950"


def _decode_spec(**trait) -> UniversalGemmSpec:
    """The decode tile (16x64x32, compv4) as the dispatcher builds it."""
    base = dict(
        pipeline="compv4",
        scheduler="intrawave",
        epilogue="default",
        pad_m=True,
        pad_n=True,
        pad_k=True,
    )
    base.update(trait)
    return UniversalGemmSpec(
        name="peel_test",
        tile=TileSpec(16, 64, 32, 1, 4, 1, 16, 16, 32),
        data=DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="bf16", layout="RCR"),
        wave_size=64,
        trait=TraitSpec(**base),
    )


class TestPeelKtailPrerequisites(unittest.TestCase):
    def test_builds_with_pad_k_on_the_double_buffered_loop(self):
        kernel = build_universal_gemm(_decode_spec(peel_ktail=True), arch=ARCH)
        self.assertIsNotNone(kernel)

    def test_refuses_without_pad_k(self):
        # Without the mask there is nothing to peel; a silent no-op would hide a
        # misconfigured arm, so the builder refuses.
        with self.assertRaisesRegex(ValueError, "peel_ktail needs pad_k"):
            build_universal_gemm(_decode_spec(pad_k=False, peel_ktail=True), arch=ARCH)

    def test_refuses_off_the_double_buffered_loop(self):
        with self.assertRaisesRegex(ValueError, "peel_ktail needs pad_k"):
            build_universal_gemm(
                _decode_spec(pipeline="mem", peel_ktail=True), arch=ARCH
            )


class TestPeelKtailKernelName(unittest.TestCase):
    def test_default_name_is_unchanged(self):
        self.assertNotIn("_ktp", _decode_spec().kernel_name())

    def test_peeled_kernel_has_its_own_name(self):
        plain = _decode_spec()
        peeled = replace(plain, trait=replace(plain.trait, peel_ktail=True))
        self.assertNotEqual(plain.kernel_name(), peeled.kernel_name())
        self.assertIn("_ktp", peeled.kernel_name())


if __name__ == "__main__":
    unittest.main()
