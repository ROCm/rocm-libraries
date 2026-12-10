# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Cross-engine describe test for the RDNA4 implicit-GEMM dgrad knobs.

The C++ engine (``rocke_library_engine``) must build the WMMA tap-outer K loop,
its dY halo mode, the dilated tap-outer loop and the register-transpose B load
(``reg_transpose`` / ``regt_addr_step``) from the Python spec dict byte for
byte, give the same kernel name, and refuse the same specs with the same
reason. Skipped where the binding is not built. The fixed two-engine corpus is
configs 71 onward of the dgrad parity emitters.
"""

from __future__ import annotations

import dataclasses
import unittest


def _dgrad(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    problem = kw.pop("problem", None) or ConvProblem(
        N=2, Hi=12, Wi=12, C=64, K=64, Y=3, X=3, pH=1, pW=1
    )
    base = dict(
        problem=problem,
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
        tile_m=64,
        tile_n=64,
        tile_k=32,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        pipeline="mem",
        epilogue="cshuffle",
    )
    base.update(kw)
    return DgradConvSpec(**base)


def _cp(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    base = dict(N=2, Hi=12, Wi=12, C=64, K=64, Y=3, X=3, pH=1, pW=1)
    base.update(kw)
    return ConvProblem(**base)


def _bf16():
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec

    return ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16")


def _lower(spec, arch):
    from kernels.common.conv_implicit_gemm_dgrad import build_implicit_gemm_conv_dgrad
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    return _lower_kernel_to_llvm_python(
        build_implicit_gemm_conv_dgrad(spec, arch=arch), arch=arch
    )


class _CrossEngine(unittest.TestCase):
    def setUp(self):
        from rocke.core import BackendError, import_engine

        from kernels.conv.engine_bridge import ENGINE_MODULE

        try:
            self.eng = import_engine(ENGINE_MODULE)
        except BackendError as e:
            self.skipTest(f"C++ engine not importable: {e}")
        if not hasattr(self.eng, "conv_dgrad_lower_llvm"):
            self.skipTest("C++ engine predates the implicit-GEMM dgrad binding")

    @staticmethod
    def _dict(spec):
        d = {
            f.name: getattr(spec, f.name)
            for f in dataclasses.fields(spec)
            if f.name not in ("problem", "data", "acc_epilogue", "lds_layout")
        }
        d = {k: v for k, v in d.items() if v is not None}
        d["problem"] = {
            k: v for k, v in dataclasses.asdict(spec.problem).items() if v is not None
        }
        d["dtype_a"] = spec.data.dtype_a
        d["dtype_b"] = spec.data.dtype_b
        d["dtype_d"] = spec.data.dtype_d
        return d

    def assert_same(self, cases, arch="gfx1201"):
        for kw in cases:
            kw = dict(kw)
            case_arch = kw.pop("arch", arch)
            with self.subTest(arch=case_arch, **{k: str(v) for k, v in kw.items()}):
                spec = _dgrad(**kw)
                d = self._dict(spec)
                self.assertEqual(self.eng.conv_dgrad_kernel_name(d), spec.kernel_name())
                self.assertEqual(
                    tuple(self.eng.conv_dgrad_is_valid_spec(d, case_arch)), (True, "ok")
                )
                self.assertEqual(
                    self.eng.conv_dgrad_lower_llvm(d, case_arch),
                    _lower(spec, case_arch),
                )

    def assert_rejected_alike(self, cases, arch="gfx1201"):
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

        for kw in cases:
            kw = dict(kw)
            case_arch = kw.pop("arch", arch)
            with self.subTest(arch=case_arch, **{k: str(v) for k, v in kw.items()}):
                spec = _dgrad(**kw)
                ok, why = is_valid_dgrad_spec(spec, arch=case_arch)
                self.assertFalse(ok)
                c_ok, c_why = self.eng.conv_dgrad_is_valid_spec(
                    self._dict(spec), case_arch
                )
                self.assertFalse(c_ok)
                # Same reason text from both validators.
                self.assertEqual(c_why, why)
                with self.assertRaises(ValueError) as py:
                    _lower(spec, case_arch)
                with self.assertRaises(RuntimeError) as cc:
                    self.eng.conv_dgrad_lower_llvm(self._dict(spec), case_arch)
                self.assertIn(str(py.exception).split(": ", 1)[-1], str(cc.exception))


class TestDgradTapOuterWmmaCrossEngine(_CrossEngine):
    """WMMA tap-outer K loop, its dY halo mode and the dilated tap-outer loop."""

    def test_identical_ir(self):
        self.assert_same(
            (
                dict(tap_outer_k=True),
                dict(tap_outer_k=True, data=_bf16(), epilogue="default"),
                # Grouped: the group's channel base in both descriptors.
                dict(problem=_cp(C=128, K=128, groups=2), tap_outer_k=True),
                # Dilated: the dilation read at run time.
                dict(
                    problem=_cp(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2), tap_outer_k=True
                ),
                # dY halo on WMMA: the A fragment rows through the halo row map.
                dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16, tile_m=128),
                dict(
                    problem=_cp(Hi=9, Wi=20, Y=5, X=5, pH=2, pW=2),
                    tap_outer_k=True,
                    dy_halo=1,
                    halo_max_wo=32,
                    tile_m=128,
                    data=_bf16(),
                ),
                dict(arch="gfx1200", tap_outer_k=True, dy_halo=2, halo_max_wo=16),
            )
        )

    def test_rejected_alike(self):
        self.assert_rejected_alike(
            (
                # Stride 2: a tap is not a plain pixel shift.
                dict(problem=_cp(sH=2, sW=2), tap_outer_k=True),
                # kpg = 48 is not a multiple of tile_k = 32.
                dict(problem=_cp(K=48), tap_outer_k=True),
                # The staged halo is the tile shifted by whole pixels.
                dict(
                    problem=_cp(Hi=14, Wi=14, pH=2, pW=2, dH=2, dW=2),
                    tap_outer_k=True,
                    dy_halo=2,
                    halo_max_wo=16,
                ),
                dict(dy_halo=2, halo_max_wo=16),
            )
        )


class TestDgradRegTransposeCrossEngine(_CrossEngine):
    """reg_transpose B load and its stepped address decode (regt_addr_step)."""

    def test_identical_ir(self):
        self.assert_same(
            (
                # Tilde (strided) path, run-descriptor B loads.
                dict(problem=_cp(sH=2, sW=2), reg_transpose=True, regt_addr_step=True),
                dict(problem=_cp(sH=2, sW=2), reg_transpose=True, data=_bf16()),
                # Stride 1, explicit width 4; grouped with the stepped decode.
                dict(reg_transpose=True, vector_size_b=4),
                dict(
                    problem=_cp(C=128, K=128, groups=2),
                    reg_transpose=True,
                    regt_addr_step=True,
                ),
                # Pointwise: the step predicate is not built.
                dict(
                    problem=_cp(Y=1, X=1, pH=0, pW=0),
                    reg_transpose=True,
                    regt_addr_step=True,
                ),
                # The split tap-outer and halo loops take the same loader.
                dict(reg_transpose=True, regt_addr_step=True, tap_outer_k=True),
                dict(
                    reg_transpose=True,
                    tap_outer_k=True,
                    dy_halo=2,
                    halo_max_wo=16,
                    tile_m=128,
                ),
                dict(reg_transpose=True, uniform_k_decode=True),
                dict(arch="gfx1200", reg_transpose=True, regt_addr_step=True),
            )
        )

    def test_rejected_alike(self):
        self.assert_rejected_alike(
            (
                dict(regt_addr_step=True),
                # cpg = 12 is not a multiple of the width 8.
                dict(problem=_cp(C=12), reg_transpose=True, vector_size_b=8),
                # Width 8 splits the 96 x 32 B tile into 48 micro-tiles: no
                # whole waves of the 128 threads.
                dict(tile_n=96, reg_transpose=True, vector_size_b=8),
                # MFMA targets keep the LDS transpose path.
                dict(
                    arch="gfx950",
                    wave_size=64,
                    warp_tile_m=32,
                    warp_tile_n=32,
                    reg_transpose=True,
                ),
            )
        )


class TestDgradRdna3CrossEngine(_CrossEngine):
    """gfx11 RDNA: the RDNA4 paths on gfx11-generic, and the register-prefetch
    tap-outer loop (regt_prefetch, gfx11 only)."""

    def test_identical_ir(self):
        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        self.assert_same(
            (
                dict(tap_outer_k=True, reg_transpose=True, regt_addr_step=True),
                dict(tap_outer_k=True, dy_halo=2, halo_max_wo=16, tile_m=128),
                dict(rtp, regt_addr_step=True),
                dict(
                    rtp,
                    problem=_cp(
                        Hi=14, Wi=14, C=128, K=128, groups=2, pH=2, pW=2, dH=2, dW=2
                    ),
                    data=_bf16(),
                    epilogue="default",
                ),
                dict(rtp, vector_size_b=2, tile_m=128),
                dict(rtp, arch="gfx1100"),
            ),
            arch="gfx11-generic",
        )

    def test_rejected_alike(self):
        rtp = dict(reg_transpose=True, tap_outer_k=True, regt_prefetch=3)
        self.assert_rejected_alike(
            (
                dict(rtp, arch="gfx1201"),
                dict(reg_transpose=True, regt_prefetch=3),
                dict(tap_outer_k=True, regt_prefetch=3),
                dict(rtp, regt_prefetch=1),
                dict(rtp, dy_halo=2, halo_max_wo=16, tile_m=128),
            ),
            arch="gfx11-generic",
        )


if __name__ == "__main__":
    unittest.main()
