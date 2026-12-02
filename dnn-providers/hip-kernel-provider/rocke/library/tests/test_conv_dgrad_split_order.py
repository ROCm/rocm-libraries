# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``DgradConvSpec.split_order``: the split-slice launch order of split-K dgrad.

Host-side: the name tag, the validity gates, the emitted order against its
Python model (a bijection of the launch grid; with a degree that is a multiple
of the XCD count every XCD owns one K slice), and the AOT twins. GPU: numerics
of the reordered kernel (plain, grouped, with the in-kernel dX clear).
"""

from __future__ import annotations

import os
import sys
import unittest
from dataclasses import replace

from kernels.common import conv_implicit_gemm_dgrad as dgrad_mod
from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec, is_valid_dgrad_spec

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
        split_order=True,
    )
    base.update(kw)
    return DgradConvSpec(**base)


class TestDgradSplitOrderHost(unittest.TestCase):
    def test_name_and_gates(self):
        spec = _spec()
        self.assertTrue(spec.kernel_name().endswith("_sko"))
        self.assertNotIn("sko", replace(spec, split_order=False).kernel_name())
        self.assertTrue(is_valid_dgrad_spec(spec, "gfx950")[0])
        self.assertFalse(is_valid_dgrad_spec(spec, "gfx942")[0])
        # With the in-kernel clear: slice 0 of a tile still precedes its
        # waiters (the slices of one tile are adjacent, lowest first).
        self.assertTrue(is_valid_dgrad_spec(replace(spec, zero_flag=True), "gfx950")[0])
        bad = [
            dict(split_k=1),
            dict(problem=_problem(stride=2)),
            dict(chiplet_swizzle=True),
        ]
        for kw in bad:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                with self.assertRaises(ValueError):
                    _spec(**kw).validate()

    def test_emitted_order_is_the_model(self):
        from rocke.core.ir import I32, IRBuilder

        names = ("p_num_pid_m", "p_num_pid_n", "p_groups")
        for split_k in (2, 4, 8, 16):
            b = IRBuilder("sko_order")
            params = {n: b.param(n, I32) for n in names}
            tile, group, sl = dgrad_mod.emit_split_order(b, params, split_k=split_k)

            def div(x, y):
                return int(x / y)

            binop = {
                "arith.add": lambda x, y: x + y,
                "arith.mul": lambda x, y: x * y,
                "arith.div": div,
                "arith.mod": lambda x, y: x - div(x, y) * y,
            }

            def run(env, bid):
                vals = {params[n].name: env[n] for n in names}
                for op in b.kernel.body.ops:
                    ins = [vals.get(v.name) for v in op.operands]
                    if op.name == "arith.constant":
                        vals[op.result.name] = op.attrs["value"]
                    elif op.name == "gpu.block_id":
                        vals[op.result.name] = bid[op.attrs["axis"]]
                    elif op.name in binop:
                        vals[op.result.name] = binop[op.name](*ins)
                return vals[tile.name], vals[group.name], vals[sl.name]

            for m, n, g in ((7, 2, 1), (5, 3, 2), (1, 1, 3), (20, 8, 1)):
                seen = set()
                for bz in range(split_k):
                    for by in range(g):
                        for bx in range(m * n):
                            env = {"p_num_pid_m": m, "p_num_pid_n": n, "p_groups": g}
                            got = run(env, {"x": bx, "y": by, "z": bz})
                            want = dgrad_mod.python_split_order(
                                bx, by, bz, num_pid_m=m, num_pid_n=n, groups=g,
                                split_k=split_k,
                            )  # fmt: skip
                            self.assertEqual(got, want, (split_k, m, n, g, bx, by, bz))
                            seen.add(got)
                with self.subTest(split_k=split_k, m=m, n=n, g=g):
                    self.assertEqual(
                        seen,
                        {
                            (t, gg, s)
                            for t in range(m * n)
                            for gg in range(g)
                            for s in range(split_k)
                        },
                    )

    def test_xcd_owns_one_slice(self):
        # The hardware deals workgroups to the 8 XCDs round-robin in launch
        # order (x fastest, then y, then z): with the degree a multiple of 8
        # each XCD sees exactly one K slice; the default order puts every
        # slice on every XCD.
        m, n, g = 20, 8, 1
        for split_k in (8, 16):
            slices = {x: set() for x in range(8)}
            for bz in range(split_k):
                for by in range(g):
                    for bx in range(m * n):
                        lin = bx + m * n * (by + g * bz)
                        _, _, s = dgrad_mod.python_split_order(
                            bx, by, bz, num_pid_m=m, num_pid_n=n, groups=g,
                            split_k=split_k,
                        )  # fmt: skip
                        slices[lin % 8].add(s)
            for x in range(8):
                self.assertEqual(len(slices[x]), split_k // 8, (split_k, x))

    def test_aot_twin(self):
        from kernels.conv.aot_jobs import job_for_identity
        from kernels.conv.kernel_identity import KernelIdentity

        plain = KernelIdentity.from_label(
            "dgrad-implicit_gemm-fp32-2d-t32x32x64-w2x2-a16x16x4-v4x4x1-mem-"
            "cshuffle-grp-s1x1-d1x1-kpad4-kouter-sk8-ukd-msg1024-wave64-gfx950-llvm23"
        )
        twin = replace(plain, split_order=True)
        self.assertIn("-ukd-sko-", twin.label())
        self.assertEqual(KernelIdentity.from_label(twin.label()), twin)
        self.assertTrue(job_for_identity(twin).spec_kwargs["split_order"])
        # The default order keeps its label and hash.
        self.assertNotIn("sko", plain.label())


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
class TestDgradSplitOrderNumerics(unittest.TestCase):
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

    def test_numerics(self):
        # A ragged M edge, a channel run shorter than the tile, 1x1 and 3x3.
        self._check("sk8", _spec(), _problem(N=3, H=7, C=72, K=96, pad=0))
        self._check("sk4", _spec(split_k=4), _problem(N=2, H=13, C=64, K=128))
        self._check(
            "sk16/1x1",
            _spec(_problem(Y=1, pad=0, K=256), split_k=16),
            _problem(N=2, H=9, C=64, K=256, Y=1, pad=0),
        )
        self._check(
            "grouped",
            _spec(_problem(C=128, K=128, groups=2), split_k=8),
            _problem(N=2, H=10, C=128, K=128, groups=2),
        )
        self._check(
            "zero_flag",
            _spec(zero_flag=True),
            _problem(N=2, H=13, C=64, K=128),
        )
        self._check(
            "zero_flag/default-epilogue/grouped",
            _spec(_problem(C=128, K=128, groups=2), zero_flag=True,
                  epilogue="default", split_k=4),
            _problem(N=2, H=10, C=128, K=128, groups=2),
        )  # fmt: skip
        self._check(
            "tf32",
            _spec(data=_TF32, warp_tile_k=32, tile_n=64, warp_m=1, warp_n=4,
                  lds_k_pad=None),
            _problem(N=2, H=10, C=128, K=128),
            tol=1e-4,
        )  # fmt: skip
        self._check(
            "tile_k16",
            _spec(tile_m=64, tile_n=64, tile_k=16, lds_k_pad=None, split_k=4),
            _problem(N=2, H=10, C=64, K=128),
        )


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    unittest.main()
