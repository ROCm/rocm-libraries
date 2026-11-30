# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Selection + support tests for the norm2d (rmsnorm/layernorm) dispatcher."""

from __future__ import annotations

import unittest

from rocke.dispatch.families.norm import (
    NORM_REGISTRY,
    NormRequest,
    dispatch_norm,
    dispatch_norm_all,
    dynamic_norm_candidates,
    dynamic_norm_candidates_for,
    norm_candidates,
    norm_sweep_space,
)
from rocke.tests.arch_marks import COVERED_ARCHES


def _rms(rows, cols, arch, dtype="fp16"):
    return NormRequest(rows=rows, cols=cols, kind="rmsnorm", arch=arch, dtype=dtype)


def _ln(rows, cols, arch, dtype="fp16"):
    return NormRequest(rows=rows, cols=cols, kind="layernorm", arch=arch, dtype=dtype)


class TestNormDispatch(unittest.TestCase):
    def test_rejects_unknown_kind(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                dispatch_norm(
                    NormRequest(rows=4, cols=4096, kind="groupnorm", arch=arch)
                )

    def test_rejects_unsupported_dtype(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                dispatch_norm(
                    NormRequest(
                        rows=4, cols=4096, kind="rmsnorm", arch=arch, dtype="fp8"
                    )
                )

    def test_rejects_unknown_arch(self):
        with self.assertRaises(ValueError):
            dispatch_norm(_rms(4, 4096, "gfx000"))

    def test_picks_largest_blocksize_then_widest_vec(self):
        # cols=4096: b1024*v4=4096 divides; b1024*v8=8192 does not.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_rms(4096, 4096, arch))
                self.assertEqual(r.spec.block_size, 1024)
                self.assertEqual(r.spec.vec, 4)
                self.assertEqual(r.candidate.algorithm, "rmsnorm")

    def test_widest_vec_when_divisible(self):
        # cols=8192: b1024*v8=8192 divides -> widest vec wins.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_rms(4096, 8192, arch))
                self.assertEqual((r.spec.block_size, r.spec.vec), (1024, 8))

    def test_layernorm_kind_selects_layernorm_candidate(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_ln(1024, 2048, arch))
                self.assertEqual(r.candidate.algorithm, "layernorm")
                self.assertIn("layernorm", r.candidate.name)

    def test_grid_is_one_cta_per_row(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_rms(777, 4096, arch))
                self.assertEqual(r.grid, (777, 1, 1))
                self.assertEqual(r.block, (r.spec.block_size, 1, 1))

    def test_bf16_supported(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_rms(512, 2048, arch, dtype="bf16"))
                self.assertEqual(r.spec.dtype, "bf16")

    def test_runs_on_rdna_arch(self):
        # Norm is arch-family agnostic; gfx1151 (RDNA, wave32) must select too.
        r = dispatch_norm(_rms(512, 768, "gfx1151"))
        self.assertTrue(r.candidate.spec_id)
        # wave_size baked from the target arch.
        self.assertEqual(r.spec.wave_size, 32)

    def test_kind_gate_filters_candidates(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _rms(4096, 4096, arch)
                for c in norm_candidates():
                    ok, _ = c.admits(req)
                    if ok:
                        self.assertEqual(c.algorithm, "rmsnorm")

    def test_unique_candidate_names(self):
        names = [c.name for c in norm_candidates()]
        self.assertEqual(len(names), len(set(names)))

    def test_lever_candidates_are_opt_in_not_auto_visible(self):
        """fast_reduce / cheap_reduce candidates never surface for 'auto'.

        They are default-OFF levers reachable only by pinning spec_id or
        algorithm explicitly (see the module docstring's _FAST_REDUCE /
        _CHEAP_REDUCE note); 'auto' must never see or pick one.
        """
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _ln(4096, 4096, arch)
                supported = NORM_REGISTRY.supported(req)
                self.assertTrue(supported)
                for c in supported:
                    self.assertFalse(
                        c.spec_id.endswith("_fr")
                        or c.spec_id.endswith("_cr")
                        or c.spec_id.endswith("_fr_cr"),
                        f"{c.spec_id} is a lever candidate but was auto-visible",
                    )
                winner = dispatch_norm(req)
                self.assertNotIn("_fr", winner.candidate.spec_id)
                self.assertNotIn("_cr", winner.candidate.spec_id)

    def test_explicit_spec_id_selects_that_candidate(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = NormRequest(
                    rows=4096,
                    cols=4096,
                    kind="rmsnorm",
                    arch=arch,
                    spec_id="rmsnorm_b256_v4",
                )
                r = dispatch_norm(req)
                self.assertEqual(r.candidate.spec_id, "rmsnorm_b256_v4")

    def test_sweep_space_enumerates_valid_block_vec_combos(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _rms(4096, 4096, arch)
                winner = dispatch_norm(req)
                specs = norm_sweep_space(req)
                results = dispatch_norm_all(req)
                self.assertGreater(len(specs), 1)
                self.assertEqual(len(results), len(specs))
                self.assertEqual(results[0].candidate.name, winner.candidate.name)


class TestDynamicLayerNormCandidates(unittest.TestCase):
    """layernorm2d's dynamic (AOT-generic) candidates live in NORM_REGISTRY as
    opt_in: one binary per (block_size, vec) admits any runtime ``cols``,
    ``auto`` never selects one, and an algorithm + spec_id pin does."""

    def test_registered_opt_in_layernorm_only(self):
        dyn = dynamic_norm_candidates()
        self.assertEqual(len(dyn), 60)  # 5 block sizes x 3 vecs x 4 lever combos
        for c in dyn:
            with self.subTest(candidate=c.name):
                self.assertTrue(c.opt_in)
                self.assertEqual(c.algorithm, "layernorm")
                self.assertIn(c, norm_candidates())

    def test_admits_any_cols_including_below_one_chunk(self):
        for cols in (100, 4096, 5000):
            with self.subTest(cols=cols):
                admitted = dynamic_norm_candidates_for(_ln(8, cols, "gfx950"))
                # 5 block sizes x 3 vecs x 4 (fast_reduce, cheap_reduce) combos
                self.assertEqual(len(admitted), 60)
                for c in admitted:
                    self.assertTrue(c.select_spec(_ln(8, cols, "gfx950")).dynamic)

    def test_refuses_rmsnorm_and_bad_requests(self):
        self.assertEqual(dynamic_norm_candidates_for(_rms(8, 4096, "gfx950")), ())
        self.assertEqual(dynamic_norm_candidates_for(_ln(0, 4096, "gfx950")), ())
        c = dynamic_norm_candidates()[0]
        ok, why = c.admits(_rms(8, 4096, "gfx950"))
        self.assertFalse(ok)
        self.assertIn("kind", why)

    def test_refuses_more_than_int32_elements(self):
        """Every address is i32, so rows*cols past 2**31-1 would wrap: no
        candidate (static or dynamic, either kind) admits it, and the largest
        legal element count is still admitted."""
        cols = 4096
        too_many = (2**31 - 1) // cols + 1  # rows*cols > 2**31-1
        largest = (2**31 - 1) // cols  # rows*cols <= 2**31-1
        for make in (_ln, _rms):
            with self.subTest(kind=make.__name__):
                big = make(too_many, cols, "gfx950")
                self.assertEqual(dynamic_norm_candidates_for(big), ())
                self.assertEqual(norm_sweep_space(big), ())
                with self.assertRaises(ValueError):
                    dispatch_norm(big)
                self.assertTrue(dispatch_norm(make(largest, cols, "gfx950")).spec)
        c = dynamic_norm_candidates()[0]
        ok, why = c.admits(_ln(too_many, cols, "gfx950"))
        self.assertFalse(ok)
        self.assertIn("2**31-1", why)

    def test_auto_never_selects_dynamic(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_norm(_ln(8, 4096, arch))
                self.assertFalse(r.candidate.opt_in)
                self.assertFalse(getattr(r.spec, "dynamic", False))
                # No static candidate serves cols=100, and auto must not fall
                # back to an opt_in dynamic one.
                with self.assertRaises(ValueError):
                    dispatch_norm(_ln(8, 100, arch))

    def test_algorithm_and_spec_id_pin_selects_dynamic(self):
        req = NormRequest(
            rows=8,
            cols=5000,
            kind="layernorm",
            arch="gfx950",
            algorithm="layernorm",
            spec_id="layernorm_dyn_b256_v4",
        )
        r = dispatch_norm(req)
        self.assertEqual(r.candidate.spec_id, "layernorm_dyn_b256_v4")
        self.assertTrue(r.spec.dynamic)
        self.assertEqual(r.grid, (8, 1, 1))

    def test_dynamic_build_ignores_the_placeholder_width(self):
        # One binary per (block_size, vec): the placeholder n_per_block does
        # not reach the kernel, so two requests share one kernel name.
        from rocke.dispatch.families.norm import _build

        c = next(
            x for x in dynamic_norm_candidates() if x.spec_id == "layernorm_dyn_b256_v4"
        )
        a = _build(c.select_spec(_ln(8, 100, "gfx950")), "gfx950")
        b = _build(c.select_spec(_ln(8, 5000, "gfx950")), "gfx950")
        self.assertEqual(a.name, b.name)


if __name__ == "__main__":
    unittest.main()
