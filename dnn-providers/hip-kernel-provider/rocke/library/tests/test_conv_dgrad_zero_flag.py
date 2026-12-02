# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``DgradConvSpec.zero_flag``: the atomic split-K dgrad kernel clears dX itself.

Host-side: the name tag, the kernarg ABI, the validity gates, the ready-word
buffer size and the AOT twin. GPU: numerics of the one-launch kernel (dX and
the ready words start as garbage, and a second launch must clear rather than
add) at stride 1 (the folded record) and stride 2 (the tilde records), grouped,
fp32 and TF32, cshuffle and the default atomic epilogue, each launched on a
problem other than its build probe, as an AOT binary is.
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    dgrad_zero_flag_workspace_nbytes,
    is_valid_dgrad_spec,
)

_FP32 = ConvDataSpec("fp32", "fp32", "fp32")
_TF32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")


def _problem(N=2, H=10, C=64, K=96, stride=1, pad=1, groups=1, Y=3):
    return ConvProblem(
        N=N, Hi=H, Wi=H + 1, C=C, K=K, Y=Y, X=Y, sH=stride, sW=stride,
        pH=pad, pW=pad, groups=groups,
    )  # fmt: skip


def _spec(problem=None, **kw) -> DgradConvSpec:
    base = dict(
        problem=problem or _problem(),
        data=_FP32,
        tile_m=32,
        tile_n=32,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=4,
        pipeline="mem",
        epilogue="cshuffle",
        lds_k_outer=True,
        lds_k_pad=4,
        vector_size_a=4,
        vector_size_b=4,
        vector_size_c=1,
        uniform_k_decode=True,
        split_k=8,
        zero_flag=True,
    )
    base.update(kw)
    return DgradConvSpec(**base)


class TestDgradZeroFlagHost(unittest.TestCase):
    def test_name_and_abi(self):
        from kernels.common.conv_abi import conv_arg_names

        spec = _spec()
        self.assertTrue(spec.kernel_name().endswith("_zf"))
        self.assertFalse(replace(spec, zero_flag=False).kernel_name().endswith("_zf"))
        plain = conv_arg_names(direction="dgrad")
        zf = conv_arg_names(direction="dgrad", zero_flag=True)
        self.assertEqual(zf[: len(plain)], plain)
        self.assertEqual(
            zf[len(plain) :],
            [("zf_flags", "i32*"), ("zf_tok_lo", "i32"), ("zf_tok_hi", "i32")],
        )

    def test_gates(self):
        self.assertTrue(is_valid_dgrad_spec(_spec(), "gfx950")[0])
        self.assertTrue(is_valid_dgrad_spec(_spec(_problem(stride=2)), "gfx950")[0])
        self.assertFalse(is_valid_dgrad_spec(_spec(), "gfx942")[0])
        bad = [
            dict(split_k=1),
            dict(
                data=ConvDataSpec("fp16", "fp16", "fp16"),
                warp_tile_k=16,
                vector_size_c=2,
            ),
            dict(chiplet_swizzle=True),
        ]
        for kw in bad:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    _spec(**kw).validate()

    def test_workspace(self):
        # One word pair per (flat tile over every record, group).
        p = _problem(stride=1)
        sg = replace(_spec(), problem=p).compute_sub_gemms()
        tiles = -(-(p.N * p.Hi * p.Wi) // 32) * -(-p.C // 32)
        self.assertEqual(dgrad_zero_flag_workspace_nbytes(sg, 32, 32, 1), tiles * 8)
        p2 = _problem(stride=2, groups=2, C=128, K=128)
        sg2 = replace(_spec(), problem=p2).compute_sub_gemms()
        blocks = sum(-(-s.gemm_m // 32) * -(-s.gemm_n // 32) for s in sg2)
        self.assertEqual(
            dgrad_zero_flag_workspace_nbytes(sg2, 32, 32, 2), blocks * 2 * 8
        )

    def test_aot_twin(self):
        from kernels.conv.aot_jobs import job_for_identity
        from kernels.conv.kernel_identity import KernelIdentity

        plain = KernelIdentity.from_label(
            "dgrad-implicit_gemm-fp32-2d-t32x32x64-w2x2-a16x16x4-v4x4x1-mem-"
            "cshuffle-grp-kpad4-kouter-sk8-ukd-msg1024-wave64-gfx950-llvm23"
        )
        twin = replace(plain, zero_flag=True)
        self.assertIn("-ukd-zf-", twin.label())
        self.assertEqual(KernelIdentity.from_label(twin.label()), twin)
        self.assertTrue(job_for_identity(twin).spec_kwargs["zero_flag"])
        # Only the atomic split-K kernels get a twin.
        with self.assertRaises(LookupError):
            job_for_identity(replace(twin, split_k=1))


try:
    from tests.test_conv_dgrad_correctness import (
        _HAS_TORCH,
        ARCH,
        _dgrad_reference,
        _dgrad_run_inprocess,
    )
except Exception as e:  # noqa: BLE001 - no GPU / torch: host tests only
    ARCH, _HAS_TORCH = None, False
    _IMPORT_ERR = str(e)


@unittest.skipUnless(_HAS_TORCH and ARCH == "gfx950", "needs a gfx950 GPU + torch")
class TestDgradZeroFlagNumerics(unittest.TestCase):
    def _check(self, label, spec, problem, tol=1e-5):
        import torch

        with self.subTest(case=label):
            ok, why = is_valid_dgrad_spec(spec, ARCH)
            self.assertTrue(ok, f"{label}: {why}")
            got = _dgrad_run_inprocess(spec, "fp32", problem=problem)
            ref = _dgrad_reference(problem, "fp32")
            self.assertFalse(torch.isnan(got).any(), f"{label}: NaN in dX")
            rel = float((got - ref).abs().max() / ref.abs().max())
            self.assertLess(rel, tol, f"{label}: rel_err={rel:.3e}")

    def test_stride1(self):
        # A ragged M edge and a channel run shorter than the tile (C=72).
        self._check("s1", _spec(), _problem(N=3, H=7, C=72, K=96, pad=0))
        self._check(
            "s1/default-epilogue/sk4",
            _spec(epilogue="default", split_k=4),
            _problem(N=2, H=13, C=64, K=128),
        )

    def test_stride2_and_groups(self):
        # The tilde records (four residues of a 3x3 filter at stride 2), and
        # the strided binary launched on a stride-1 problem (one record).
        self._check(
            "s2", _spec(_problem(stride=2)), _problem(N=2, H=13, C=64, K=128, stride=2)
        )
        self._check(
            "s2-binary/s1-problem", _spec(_problem(stride=2)), _problem(N=2, H=9)
        )
        self._check(
            "s2/groups2",
            _spec(_problem(stride=2, groups=2, C=128, K=128)),
            _problem(N=4, H=10, C=128, K=128, stride=2, groups=2),
        )

    def test_tf32(self):
        self._check(
            "tf32",
            _spec(data=_TF32, warp_tile_k=32, tile_n=64, warp_m=1, warp_n=4,
                  lds_k_pad=None),
            _problem(N=2, H=10, C=128, K=128),
            tol=1e-4,
        )  # fmt: skip


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    unittest.main()
