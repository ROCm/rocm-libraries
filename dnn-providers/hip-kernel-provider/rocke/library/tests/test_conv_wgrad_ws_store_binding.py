# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The ``rocke_library_engine`` binding reads wgrad ``ws_store`` from a spec dict.

``conv_wgrad_build_spec`` is the one dict-to-spec reader behind
``conv_wgrad_lower_llvm`` / ``serialize_ir`` / ``verify`` / ``is_valid_spec``; a
field it does not read silently builds the default (atomic epilogue, no ``wsst``
in the name, no ws-store validation). Host-only: skips where the binding is not
built.
"""

from __future__ import annotations

import dataclasses
import unittest
from dataclasses import replace

from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

from rocke.tests.engines import skip_without_cpp_engine


def _spec(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    base = dict(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16"),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
        wave_size=64,
        pipeline="mem",
        epilogue="default",
        lds_k_outer=True,
        split_k=2,
        two_stage=True,
        ws_replicas=2,
    )
    base.update(kw)
    return WgradConvSpec(**base)


def _lower(spec, arch="gfx950") -> str:
    from kernels.common.conv_implicit_gemm_wgrad import build_implicit_gemm_conv_wgrad
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    return lower_kernel_to_llvm(
        build_implicit_gemm_conv_wgrad(spec, arch=arch), arch=arch, backend="python"
    )


class TestWsStoreBinding(unittest.TestCase):
    def setUp(self):
        from rocke.core import BackendError, import_engine

        from kernels.conv.engine_bridge import ENGINE_MODULE

        try:
            self.eng = import_engine(ENGINE_MODULE)
        except BackendError as e:
            skip_without_cpp_engine(e, f"C++ engine not importable: {e}")

    def _dict(self, spec):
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

    def test_the_binding_lowers_the_ws_store_epilogue(self):
        on = _spec(ws_store=True)
        off = replace(on, ws_store=False)
        ir_on = self.eng.conv_wgrad_lower_llvm(self._dict(on), "gfx950")
        self.assertEqual(ir_on, _lower(on))
        self.assertIn("wsst", ir_on)
        self.assertNotEqual(
            ir_on, self.eng.conv_wgrad_lower_llvm(self._dict(off), "gfx950")
        )

    def test_the_binding_validates_ws_store(self):
        # ws_store needs split_k <= ws_replicas (slice s stores into slab s).
        spec = _spec(ws_store=True)
        self.assertTrue(
            self.eng.conv_wgrad_is_valid_spec(self._dict(spec), "gfx950")[0]
        )
        bad = self._dict(spec)
        bad["split_k"] = 4
        ok, why = self.eng.conv_wgrad_is_valid_spec(bad, "gfx950")
        self.assertFalse(ok)
        self.assertIn("ws_store", why)

    def test_a_value_that_is_not_a_count_is_refused_by_both_engines(self):
        # ws_store is 0 / 1 / 2 (a bool spells 0 / 1): a string or None is
        # refused when the Python spec is built and by the binding's reader.
        fields = self._dict(_spec())
        for value in ("true", None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    _spec(ws_store=value)
                with self.assertRaises(RuntimeError):
                    self.eng.conv_wgrad_lower_llvm(
                        {**fields, "ws_store": value}, "gfx950"
                    )

    def test_a_count_out_of_range_is_refused_with_the_python_text(self):
        for value in (3, -1):
            with self.subTest(value=value):
                spec = _spec(ws_store=value)
                py = is_valid_wgrad_spec(spec, "gfx950")
                self.assertFalse(py[0])
                self.assertEqual(
                    tuple(
                        self.eng.conv_wgrad_is_valid_spec(self._dict(spec), "gfx950")
                    ),
                    py,
                )

    def test_a_bool_and_the_counts_agree_in_both_engines(self):
        for value in (True, 1, 2):
            with self.subTest(value=value):
                spec = _spec(ws_store=value)
                self.assertEqual(
                    self.eng.conv_wgrad_lower_llvm(self._dict(spec), "gfx950"),
                    _lower(spec),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
