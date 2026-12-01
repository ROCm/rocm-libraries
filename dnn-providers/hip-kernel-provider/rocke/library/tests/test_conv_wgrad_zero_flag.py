# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``WgradConvSpec.zero_flag``: the atomic split-K wgrad kernel clears dW itself.

Host-side: the name and label tags, the kernarg ABI, the validity gates, the
ready-word buffer size, the launch tokens and the AOT twin. GPU: numerics of
the one-launch kernel (dW and the ready words start as garbage, and a second
launch must clear rather than add), against the same reference the other
wgrad numerics use.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_implicit_gemm_wgrad import (
    WgradConvSpec,
    is_valid_wgrad_spec,
    wgrad_zero_flag_workspace_nbytes,
    zero_flag_tokens,
)

_P = ConvProblem(N=2, Hi=9, Wi=11, C=96, K=3, Y=1, X=1)


def _spec(problem=_P, **kw) -> WgradConvSpec:
    base = dict(
        problem=problem,
        data=ConvDataSpec("fp32", "fp32", "fp32"),
        tile_m=16,
        tile_n=64,
        tile_k=32,
        warp_m=1,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=4,
        pipeline="compv3",
        split_k=2,
        prefetch_addr=True,
        lds_k_outer=True,
        zero_flag=True,
    )
    base.update(kw)
    return WgradConvSpec(**base)


class TestWgradZeroFlagHost(unittest.TestCase):
    def test_name_and_abi(self):
        from kernels.common.conv_abi import conv_arg_names

        spec = _spec()
        self.assertTrue(spec.kernel_name().endswith("_zf"))
        self.assertFalse(replace(spec, zero_flag=False).kernel_name().endswith("_zf"))
        plain = conv_arg_names(direction="wgrad")
        zf = conv_arg_names(direction="wgrad", zero_flag=True)
        self.assertEqual(zf[: len(plain)], plain)
        self.assertEqual(
            zf[len(plain) :],
            [("zf_flags", "i32*"), ("zf_tok_lo", "i32"), ("zf_tok_hi", "i32")],
        )
        with self.assertRaises(ValueError):
            conv_arg_names(direction="wgrad", two_stage=True, zero_flag=True)
        with self.assertRaises(ValueError):
            conv_arg_names(direction="fwd", zero_flag=True)

    def test_gates(self):
        self.assertTrue(is_valid_wgrad_spec(_spec(), "gfx950")[0])
        self.assertFalse(is_valid_wgrad_spec(_spec(), "gfx942")[0])
        bad = [
            dict(split_k=1),
            dict(two_stage=True),
            dict(chiplet_swizzle=True),
            dict(data=ConvDataSpec("fp16", "fp16", "fp16"), warp_tile_k=16),
        ]
        for kw in bad:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    _spec(**kw).validate()

    def test_workspace_and_tokens(self):
        # One pair of words per (group, m tile, n tile): 1 x 1 x 2 tiles here.
        self.assertEqual(wgrad_zero_flag_workspace_nbytes(_P, 16, 64), 2 * 8)
        p = ConvProblem(N=1, Hi=4, Wi=4, C=64, K=40, Y=3, X=3, pH=1, pW=1, groups=2)
        self.assertEqual(
            wgrad_zero_flag_workspace_nbytes(p, 16, 64), 2 * 2 * 5 * 8
        )
        a, b = zero_flag_tokens(2)
        self.assertNotEqual(a["zf_tok_lo"], b["zf_tok_lo"])
        self.assertEqual(a["zf_tok_hi"], b["zf_tok_hi"])
        for t in (a, b):
            for v in t.values():
                self.assertTrue(-(2**31) <= v < 2**31)

    def test_aot_twin(self):
        from kernels.conv.aot_jobs import job_for_identity
        from kernels.conv.kernel_identity import KernelIdentity

        plain = KernelIdentity.from_label(
            "wgrad-implicit_gemm-fp32-2d-t16x64x32-w1x4-a16x16x4-v1x4x1-compv3-"
            "default-grp-kouter-sk2-pfa-wave64-gfx950-llvm23"
        )
        twin = replace(plain, zero_flag=True)
        self.assertIn("-pfa-zf-", twin.label())
        self.assertEqual(KernelIdentity.from_label(twin.label()), twin)
        job = job_for_identity(twin)
        self.assertTrue(job.spec_kwargs["zero_flag"])
        # Only the narrow-M atomic split-K kernels get a twin.
        with self.assertRaises(LookupError):
            job_for_identity(replace(twin, tile_m=128, warp_m=4))
        with self.assertRaises(LookupError):
            job_for_identity(replace(twin, two_stage=True, ws_replicas=8))


try:
    from tests.test_conv_wgrad_correctness import (
        _SKIP_REASON,
        GPU_ARCH,
        _run_tf32,
        _tf32_rel_err,
    )
except Exception as e:  # noqa: BLE001 - no GPU / torch: host tests only
    _SKIP_REASON = f"wgrad GPU harness unavailable: {e}"
    GPU_ARCH = None


@unittest.skipUnless(not _SKIP_REASON, _SKIP_REASON or "no GPU")
class TestWgradZeroFlagNumerics(unittest.TestCase):
    def _check(self, label, spec, tol=1e-5):
        with self.subTest(case=label):
            ok, why = is_valid_wgrad_spec(spec, GPU_ARCH)
            if not ok:
                self.skipTest(f"{label}: {why}")
            out, ref = _run_tf32(spec, GPU_ARCH)
            rel = _tf32_rel_err(out, ref)
            self.assertLess(rel, tol, f"{label}: rel_err={rel:.3e}")

    def test_shapes(self):
        # A ragged N edge (C=96 over tile_n=64), several M tiles with an edge
        # (K=40 over tile_m=16), deep splits, and a 3x3 filter.
        self._check("1x1/K3/spk2", _spec())
        self._check("1x1/K3/spk7", _spec(split_k=7))
        self._check(
            "1x1/K40/spk5",
            _spec(problem=replace(_P, K=40), split_k=5),
        )
        self._check(
            "3x3/K18/spk3",
            _spec(
                problem=ConvProblem(N=2, Hi=7, Wi=7, C=32, K=18, Y=3, X=3, pH=1, pW=1),
                tile_m=32,
                warp_m=2,
                warp_n=2,
                split_k=3,
            ),
        )

    def test_epilogues_and_tf32(self):
        self._check(
            "cshuffle",
            _spec(epilogue="cshuffle", warp_tile_m=16, warp_tile_n=16, split_k=4),
        )
        self._check(
            "tf32",
            _spec(
                data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
                warp_tile_k=32,
                split_k=3,
            ),
            tol=1e-4,
        )


if __name__ == "__main__":
    unittest.main()
