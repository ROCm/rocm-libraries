# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for the gfx950 forward pointwise AOT twins.

No GPU: the grid walk, the identities, the labels, the serving rule and the
job count. The two-engine counterpart is configs 125-130 of the
``conv_implicit_gemm`` parity emitters; the numerical one is the A/B
``--verify`` run of the cached twins.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.conv import aot_jobs as aj
from kernels.conv.kernel_identity import KernelIdentity, identity_supports_problem


def _walk(dtype):
    from rocke.core.arch import ArchTarget

    target = ArchTarget.from_gfx("gfx950")
    return target, list(aj._fwd_jobs("gfx950", dtype, 64, "mma", target))


class TestFwdPointwiseTwins(unittest.TestCase):
    def test_twins_mirror_the_register_prefetch_kernels(self):
        for dtype in ("fp32", "tf32"):
            _, jobs = _walk(dtype)
            ids = {j.identity for j in jobs}
            src = [
                j
                for j in jobs
                if j.identity.grouped
                and j.identity.prefetch_global_regs
                and not j.identity.uniform_k_decode
                and j.identity.split_k == 1
                and not j.identity.group_merge > 1
            ]
            twins = [j for j in jobs if j.identity.is_pointwise]
            with self.subTest(dtype=dtype):
                self.assertTrue(twins)
                self.assertEqual(
                    {j.identity for j in twins},
                    {
                        replace(j.identity, grouped=False, is_pointwise=True)
                        for j in src
                    },
                )
                for j in twins:
                    self.assertEqual(j.caps, {"pointwise": True})
                    self.assertTrue(j.identity.prefetch_global_regs)
                    self.assertFalse(j.identity.uniform_k_decode)
                # Twin-less plain-loop kernels stay.
                self.assertTrue(
                    any(i.grouped and not i.prefetch_global_regs for i in ids)
                )
                for j in twins[:: max(1, len(twins) // 12)]:
                    lab = j.identity.label()
                    self.assertIn("-pw-", lab)
                    self.assertEqual(KernelIdentity.from_label(lab), j.identity)
                    self.assertEqual(
                        aj.job_for_identity(j.identity).identity, j.identity
                    )

    def test_serving_rule(self):
        _, jobs = _walk("fp32")
        ident = next(j.identity for j in jobs if j.identity.is_pointwise)
        pw = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=1, X=1)
        ok, why = identity_supports_problem(ident, pw)
        self.assertTrue(ok, why)
        for bad in (
            ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=1, X=1, sH=2, sW=2),
            ConvProblem(N=2, Hi=14, Wi=14, C=128, K=128, Y=1, X=1, groups=2),
        ):
            self.assertFalse(identity_supports_problem(ident, bad)[0])

    def test_count_jobs_matches_the_walk(self):
        for dtype in ("fp32", "tf32"):
            target, jobs = _walk(dtype)
            self.assertEqual(
                len(jobs),
                aj.count_jobs(dtype=dtype, target=target, directions=("fwd",)),
            )

    def test_other_arches_and_3d_get_none(self):
        self.assertFalse(
            aj._fwd_pointwise_twin("gfx942", dict(prefetch_global_regs=True))
        )
        self.assertFalse(aj._fwd_pointwise_twin("gfx950", dict(nontemporal_store=True)))
        self.assertFalse(
            aj._fwd_pointwise_twin(
                "gfx950", dict(prefetch_global_regs=True, uniform_k_decode=True)
            )
        )


if __name__ == "__main__":
    unittest.main()
