# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only tests for the TDM gather load of the wavelet A tile (gfx1250).

``tdm_gather`` loads the im2col A tile of the forward / data-gradient wavelet
pipelines with ``tensor_load_to_lds`` in gather mode instead of staging it
through registers. Covered here, without a GPU:

  - off by default, so no existing kernel name or IR changes;
  - the validator rules (pipeline, arch, dtype, tile and channel divisibility,
    LDS layout) and their messages;
  - the kernel name carries the flag;
  - the shape of the emitted IR: one gather per 8 rows per load wave, in both
    the prologue and the K loop, waited for with ``s_wait_tensorcnt``, the
    register-staged A path gone and the barrier count of the register-staged
    wavelet kernel unchanged.

The numeric check needs a gfx1250 device and lives with the correctness suites.
"""

from __future__ import annotations

import re
import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import (
    ConvProblem,
    TdmGatherLoader,
)
from kernels.common.conv_implicit_gemm import (
    ImplicitGemmConvSpec,
    build_implicit_gemm_conv,
    is_valid_spec,
    is_valid_spec_for_problem,
)
from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
    is_valid_dgrad_spec,
)
from rocke.core.lower_llvm import lower_kernel_to_llvm

_ARCH = "gfx1250"


def _problem(**kw):
    args = dict(N=1, Hi=8, Wi=8, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    args.update(kw)
    return ConvProblem(**args)


def _fwd(**kw) -> ImplicitGemmConvSpec:
    args = dict(
        problem=_problem(),
        tile_m=64,
        tile_n=32,
        tile_k=32,
        warp_m=2,
        warp_n=1,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=32,
        pipeline="wavelet",
        epilogue="cshuffle",
        num_load_waves=2,
    )
    args.update(kw)
    return ImplicitGemmConvSpec(**args)


def _dgrad(**kw) -> DgradConvSpec:
    args = dict(
        problem=_problem(),
        tile_m=64,
        tile_n=32,
        tile_k=32,
        warp_m=2,
        warp_n=1,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=32,
        wave_size=32,
        pipeline="wavelet",
        epilogue="default",
        vector_size_c=1,
        num_load_waves=2,
    )
    args.update(kw)
    return DgradConvSpec(**args)


def _llvm(kernel) -> str:
    """The kernel's LLVM IR on the compiler rocKE discovered; a gather kernel
    skips where that compiler has no tensor data mover lowering."""
    try:
        return lower_kernel_to_llvm(kernel, arch=_ARCH)
    except ValueError as exc:
        if "tensor_load_to_lds requires" in str(exc):
            raise unittest.SkipTest(str(exc)) from exc
        raise


def _barriers(llvm: str) -> int:
    return len(re.findall(r"call void @llvm\.amdgcn\.s\.barrier", llvm))


def _gathers(llvm: str) -> int:
    return len(re.findall(r"call void @llvm\.amdgcn\.tensor\.load\.to\.lds\(", llvm))


class TestTdmGatherLoader(unittest.TestCase):
    def test_geometry(self):
        loader = TdmGatherLoader(
            tile_rows=64,
            tile_cols=32,
            num_waves=2,
            wave_size=32,
            elem_bytes=2,
            row_pitch_elems=40,
        )
        self.assertEqual(loader.rows_per_wave, 32)
        self.assertEqual(loader.num_insts, 4)
        self.assertEqual(loader.num_slots, 1)
        # 64 B rows padded by 16 B: a power-of-two dword interval, biased log2.
        self.assertEqual(loader.pad_fields(), (3, 3))

    def test_wide_tile_needs_several_row_slots(self):
        loader = TdmGatherLoader(
            tile_rows=128,
            tile_cols=64,
            num_waves=2,
            wave_size=32,
            elem_bytes=2,
            row_pitch_elems=72,
        )
        self.assertEqual(loader.rows_per_wave, 64)
        self.assertEqual(loader.num_slots, 2)

    def test_unpadded_rows_enable_no_pad(self):
        loader = TdmGatherLoader(
            tile_rows=64,
            tile_cols=8,
            num_waves=2,
            wave_size=32,
            elem_bytes=2,
            row_pitch_elems=8,
        )
        self.assertEqual(loader.pad_fields(), (None, 0))

    def test_unencodable_pad_is_rejected(self):
        # 48 elements of 2 B = 24 dwords: not a power of two.
        loader = TdmGatherLoader(
            tile_rows=64,
            tile_cols=48,
            num_waves=2,
            wave_size=32,
            elem_bytes=2,
            row_pitch_elems=56,
        )
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            loader.pad_fields()


class TestFwdTdmGatherPolicy(unittest.TestCase):
    def test_off_by_default_and_name_unchanged(self):
        spec = _fwd()
        self.assertFalse(spec.tdm_gather)
        self.assertEqual(
            replace(spec, tdm_gather=True).kernel_name(), spec.kernel_name() + "_tdm"
        )

    def test_valid_on_gfx1250_wavelet(self):
        ok, why = is_valid_spec(_fwd(tdm_gather=True), _ARCH)
        self.assertTrue(ok, why)

    def test_rejections(self):
        cases = (
            (dict(pipeline="mem"), "requires pipeline='wavelet'"),
            (dict(num_load_waves=3), "divisible by 8 rows \\* num_load_waves 3"),
            (dict(problem=_problem(C=48, K=48)), "channels per group 48 divisible"),
        )
        for overrides, message in cases:
            with self.subTest(message=message):
                ok, why = is_valid_spec(_fwd(tdm_gather=True, **overrides), _ARCH)
                self.assertFalse(ok)
                self.assertRegex(why, message)

    def test_needs_the_tensor_data_mover(self):
        ok, why = is_valid_spec(_fwd(tdm_gather=True, wave_size=64), "gfx950")
        self.assertFalse(ok)

    def test_problem_channels_must_fill_the_k_tile(self):
        spec = _fwd(tdm_gather=True)
        ok, why = is_valid_spec_for_problem(spec, _problem(C=48, K=48), _ARCH)
        self.assertFalse(ok)
        self.assertRegex(why, "channels per group 48 divisible by tile_k 32")


class TestFwdTdmGatherIr(unittest.TestCase):
    def setUp(self):
        self.plain = _llvm(build_implicit_gemm_conv(_fwd(), arch=_ARCH))
        self.gather = _llvm(build_implicit_gemm_conv(_fwd(tdm_gather=True), arch=_ARCH))

    def test_a_tile_is_loaded_by_gathers(self):
        self.assertEqual(_gathers(self.plain), 0)
        # 64 rows over 2 load waves, 8 per instruction = 4 per wave, issued in
        # the prologue and in the K loop.
        self.assertEqual(_gathers(self.gather), 2 * 4)

    def test_gathers_are_waited_for(self):
        self.assertNotIn("s.wait.tensorcnt", self.plain)
        self.assertEqual(
            self.gather.count("call void @llvm.amdgcn.s.wait.tensorcnt(i16 0)"), 2
        )

    def test_gather_bit_and_out_of_bounds_index(self):
        # Group 0 word 0: count 1 | gather_index_size | gather_mode.
        self.assertIn("i32 -1073741823", self.gather)
        # A row that is out of bounds gets 0xFFFFFFFF (-1).
        self.assertRegex(self.gather, r"select i1 %\w+, i32 %\w+, i32 -1")

    def test_barrier_protocol_unchanged(self):
        self.assertEqual(_barriers(self.gather), _barriers(self.plain))


class TestDgradTdmGather(unittest.TestCase):
    def test_off_by_default_and_name(self):
        spec = _dgrad()
        self.assertFalse(spec.tdm_gather)
        self.assertEqual(
            replace(spec, tdm_gather=True).kernel_name(), spec.kernel_name() + "_tdm"
        )

    def test_valid_and_rejections(self):
        ok, why = is_valid_dgrad_spec(_dgrad(tdm_gather=True), _ARCH)
        self.assertTrue(ok, why)
        cases = (
            (dict(pipeline="mem"), "requires pipeline='wavelet'"),
            (dict(problem=_problem(C=48, K=48)), "output channels per group 48"),
            (dict(num_load_waves=3), "num_load_waves 3"),
        )
        for overrides, message in cases:
            with self.subTest(message=message):
                ok, why = is_valid_dgrad_spec(
                    _dgrad(tdm_gather=True, **overrides), _ARCH
                )
                self.assertFalse(ok)
                self.assertRegex(why, message)

    def test_ir(self):
        plain = _llvm(build_implicit_gemm_conv_dgrad(_dgrad(), arch=_ARCH))
        gather = _llvm(
            build_implicit_gemm_conv_dgrad(_dgrad(tdm_gather=True), arch=_ARCH)
        )
        self.assertEqual(_gathers(plain), 0)
        self.assertEqual(_gathers(gather), 2 * 4)
        self.assertEqual(
            gather.count("call void @llvm.amdgcn.s.wait.tensorcnt(i16 0)"), 2
        )
        self.assertEqual(_barriers(gather), _barriers(plain))


if __name__ == "__main__":
    unittest.main()
