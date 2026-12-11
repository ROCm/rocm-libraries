# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Selection + support tests for the batchnorm2d dispatcher."""

from __future__ import annotations

import unittest

from rocke.dispatch.families.batchnorm import (
    BatchNormRequest,
    batchnorm_candidates,
    batchnorm_sweep_space,
    dispatch_batchnorm,
    dispatch_batchnorm_all,
    dynamic_batchnorm_candidates,
    dynamic_batchnorm_candidates_for,
)
from rocke.tests.arch_marks import COVERED_ARCHES


def _req(n, c, h, w, arch, training=True, dtype="fp16", **kw):
    return BatchNormRequest(
        n=n, c=c, h=h, w=w, arch=arch, training=training, dtype=dtype, **kw
    )


class TestBatchNormDispatch(unittest.TestCase):
    def test_rejects_unsupported_dtype(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                dispatch_batchnorm(_req(1, 64, 64, 64, arch, dtype="fp8"))

    def test_rejects_unknown_arch(self):
        with self.assertRaises(ValueError):
            dispatch_batchnorm(_req(1, 64, 64, 64, "gfx000"))

    def test_rejects_nonpositive_dims(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                dispatch_batchnorm(_req(0, 64, 64, 64, arch))

    def test_picks_largest_blocksize_then_widest_vec(self):
        # hw=4096: b1024*v4=4096 divides; b1024*v8=8192 does not.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(1, 32, 64, 64, arch))
                self.assertEqual(r.spec.block_size, 1024)
                self.assertEqual(r.spec.vec, 4)
                self.assertEqual(r.candidate.algorithm, "batchnorm")

    def test_widest_vec_when_divisible(self):
        # hw=8192: b1024*v8=8192 divides -> widest vec wins.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(1, 16, 64, 128, arch))
                self.assertEqual((r.spec.block_size, r.spec.vec), (1024, 8))

    def test_grid_is_one_cta_per_channel(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(1, 777, 64, 64, arch))
                self.assertEqual(r.grid, (777, 1, 1))
                self.assertEqual(r.block, (r.spec.block_size, 1, 1))

    def test_bf16_supported(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(1, 32, 32, 64, arch, dtype="bf16"))
                self.assertEqual(r.spec.dtype, "bf16")

    def test_runs_on_rdna_arch(self):
        # BatchNorm is arch-family agnostic; gfx1151 (RDNA, wave32) must select too.
        r = dispatch_batchnorm(_req(1, 32, 24, 32, "gfx1151"))
        self.assertTrue(r.candidate.spec_id)
        self.assertEqual(r.spec.wave_size, 32)

    def test_training_and_inference_both_dispatchable(self):
        for arch in COVERED_ARCHES:
            for training in (True, False):
                with self.subTest(arch=arch, training=training):
                    r = dispatch_batchnorm(_req(1, 32, 64, 64, arch, training=training))
                    self.assertEqual(r.spec.training, training)

    def test_unique_candidate_names(self):
        names = [c.name for c in batchnorm_candidates()]
        self.assertEqual(len(names), len(set(names)))

    def test_explicit_spec_id_selects_that_candidate(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(1, 32, 64, 64, arch, spec_id="batchnorm_b256_v4")
                r = dispatch_batchnorm(req)
                self.assertEqual(r.candidate.spec_id, "batchnorm_b256_v4")

    def test_channels_per_block_default_is_one_and_not_auto_selected(self):
        # channels_per_block is a default-off lever: auto dispatch must keep
        # picking the channels_per_block=1 candidate even though cpb>1
        # candidates are registered and legal for this shape (c=32 divides
        # every value in _CHANNELS_PER_BLOCK).
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(1, 32, 64, 64, arch))
                self.assertEqual(r.spec.channels_per_block, 1)

    def test_channels_per_block_reachable_via_spec_id_and_shrinks_grid(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(1, 32, 64, 64, arch, spec_id="batchnorm_b256_v4_cpb4")
                r = dispatch_batchnorm(req)
                self.assertEqual(r.spec.channels_per_block, 4)
                self.assertEqual(r.grid, (32 // 4, 1, 1))

    def test_channels_per_block_appears_in_sweep_space(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(1, 32, 64, 64, arch)
                specs = batchnorm_sweep_space(req)
                self.assertTrue(any(s.channels_per_block > 1 for s in specs))

    def test_n_groups_default_is_one_and_not_auto_selected(self):
        # n_groups is a default-off, inference-only lever: auto dispatch
        # must keep picking the n_groups=1 candidate even though ng>1
        # candidates are registered and legal for this shape (n=4 divides
        # every value in _N_GROUPS, training=False makes them eligible).
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(4, 32, 64, 64, arch, training=False))
                self.assertEqual(r.spec.n_groups, 1)

    def test_n_groups_reachable_via_spec_id(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(
                    4,
                    32,
                    64,
                    64,
                    arch,
                    training=False,
                    spec_id="batchnorm_b256_v4_ng4",
                )
                r = dispatch_batchnorm(req)
                self.assertEqual(r.spec.n_groups, 4)

    def test_n_groups_appears_in_sweep_space(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(4, 32, 64, 64, arch, training=False)
                specs = batchnorm_sweep_space(req)
                self.assertTrue(any(s.n_groups > 1 for s in specs))

    def test_n_groups_supported_when_training(self):
        # n_groups > 1 was inference-only; it now also supports training
        # (see instances/common/batchnorm2d.py's n_groups docstring) --
        # pinning its spec_id for a training request must dispatch
        # successfully, not raise.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(
                    4,
                    32,
                    64,
                    64,
                    arch,
                    training=True,
                    spec_id="batchnorm_b256_v4_ng4",
                )
                result = dispatch_batchnorm(req)
                self.assertEqual(result.spec.n_groups, 4)
                self.assertTrue(result.spec.training)

    def test_n_groups_still_default_off_under_auto_with_training(self):
        # n_groups remains a default-off, opt-in lever even though it is now
        # legal for training=True requests: unpinned ``auto`` dispatch must
        # keep picking the n_groups=1 candidate for a shape where n_groups>1
        # candidates are also valid.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(4, 32, 64, 64, arch, training=True)
                result = dispatch_batchnorm(req)
                self.assertEqual(result.spec.n_groups, 1)

    def test_n_groups_supported_on_non_divisible_hw(self):
        # n_groups's hw_threads floor/exact-divisibility requirement was
        # relaxed (masked tail, mirroring NG==1's own tail support) so it
        # now reaches shapes no power-of-two hw_threads can tile exactly
        # (7x7=49, 14x14=196 -- real CNN shapes), not just ones that
        # happen to divide evenly.
        for arch in COVERED_ARCHES:
            for training in (True, False):
                for h, w in ((7, 7), (14, 14)):
                    with self.subTest(arch=arch, training=training, hw=(h, w)):
                        req = _req(
                            4,
                            4,
                            h,
                            w,
                            arch,
                            training=training,
                            spec_id="batchnorm_b256_v2_ng4",
                        )
                        result = dispatch_batchnorm(req)
                        self.assertEqual(result.spec.n_groups, 4)
                        self.assertEqual(result.spec.training, training)

    def test_fast_reduce_default_is_false_and_not_auto_selected(self):
        # fast_reduce is a default-off, training-only lever: auto dispatch
        # must keep picking the fast_reduce=False candidate even though the
        # fast_reduce=True candidates are registered and legal for this
        # shape (training=True makes them eligible).
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(4, 32, 64, 64, arch, training=True))
                self.assertFalse(r.spec.fast_reduce)

    def test_fast_reduce_reachable_via_spec_id(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(
                    4,
                    32,
                    64,
                    64,
                    arch,
                    training=True,
                    spec_id="batchnorm_b256_v4_fr",
                )
                r = dispatch_batchnorm(req)
                self.assertTrue(r.spec.fast_reduce)

    def test_fast_reduce_appears_in_sweep_space(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(4, 32, 64, 64, arch, training=True)
                specs = batchnorm_sweep_space(req)
                self.assertTrue(any(s.fast_reduce for s in specs))

    def test_fast_reduce_rejected_when_inference(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(
                    4,
                    32,
                    64,
                    64,
                    arch,
                    training=False,
                    spec_id="batchnorm_b256_v4_fr",
                )
                with self.assertRaises(ValueError):
                    dispatch_batchnorm(req)

    def test_dispatchable_on_non_power_of_two_hw_real_model_shapes(self):
        # Real CNN feature maps whose H*W has no power-of-two divisor large
        # enough to satisfy the old hard n_per_block % (block_size*vec) == 0
        # requirement: 14x14=196, 24x24=576, 56x56=3136. The batchnorm2d
        # scalar tail (see rocke.instances.common.batchnorm2d) now handles
        # these directly, so dispatch must succeed and yield a non-empty
        # sweep space instead of raising/returning nothing.
        shapes = [(14, 14), (24, 24), (56, 56)]
        for arch in COVERED_ARCHES:
            for training in (True, False):
                for h, w in shapes:
                    with self.subTest(arch=arch, training=training, hw=(h, w)):
                        req = _req(1, 16, h, w, arch, training=training)
                        r = dispatch_batchnorm(req)
                        self.assertEqual(r.spec.h, h)
                        self.assertEqual(r.spec.w, w)
                        specs = batchnorm_sweep_space(req)
                        self.assertGreater(len(specs), 0)

    def test_sweep_space_enumerates_valid_block_vec_combos(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = _req(1, 32, 64, 64, arch)
                winner = dispatch_batchnorm(req)
                specs = batchnorm_sweep_space(req)
                results = dispatch_batchnorm_all(req)
                self.assertGreater(len(specs), 1)
                self.assertEqual(len(results), len(specs))
                # dispatch_all enumerates every eligible candidate in
                # registration order and explicitly does not rank (see its
                # docstring); dispatch_batchnorm's winner comes from a
                # tail-aware ranker (see _default_ranker) that can reorder
                # same-tier candidates relative to that raw enumeration, so
                # the only invariant to check here is membership, not
                # positional equality.
                self.assertIn(
                    winner.candidate.name, {r.candidate.name for r in results}
                )


class TestDynamicBatchNormAdmission(unittest.TestCase):
    """Dispatch-time admission for the opt-in dynamic (AOT-generic)
    candidates: a single compiled binary admits any runtime (N, C) whose
    C is a multiple of the candidate's channels_per_block and whose N is
    a multiple of its n_groups (see is_valid_spec's dynamic-branch
    comments in instances/common/batchnorm2d.py and the DimRelation
    capability set up in dispatch/families/batchnorm.py's
    _make_candidate)."""

    def test_registry_is_never_empty(self):
        self.assertGreater(len(dynamic_batchnorm_candidates()), 0)

    def test_dynamic_candidates_are_opt_in(self):
        for c in dynamic_batchnorm_candidates():
            self.assertTrue(c.opt_in, msg=c.name)

    def test_auto_dispatch_never_picks_a_dynamic_candidate(self):
        # algorithm='auto' (the default) must never select an opt_in
        # candidate; only an explicit spec_id pin can.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                r = dispatch_batchnorm(_req(4, 16, 56, 56, arch))
                self.assertFalse(r.candidate.opt_in)

    def test_accepts_c_multiple_of_channels_per_block(self):
        # c=16 is a multiple of every registered channels_per_block (1,2,4,8).
        req = _req(4, 16, 14, 14, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertTrue(any(c.spec_id.endswith("_cpb8") for c in admitted))

    def test_rejects_c_not_multiple_of_channels_per_block(self):
        # c=6 is not a multiple of channels_per_block in {4, 8}.
        req = _req(4, 6, 14, 14, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertFalse(any(c.spec_id.endswith("_cpb4") for c in admitted))
        self.assertFalse(any(c.spec_id.endswith("_cpb8") for c in admitted))
        self.assertTrue(any("_cpb" not in c.spec_id for c in admitted))

    def test_accepts_n_multiple_of_n_groups(self):
        # n=8 is a multiple of every registered n_groups (1,2,4,8).
        req = _req(8, 16, 14, 14, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertTrue(any(c.spec_id.endswith("_ng8") for c in admitted))

    def test_rejects_n_not_multiple_of_n_groups(self):
        # n=3 is not a multiple of n_groups in {2, 4, 8}.
        req = _req(3, 16, 14, 14, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        for c in admitted:
            self.assertNotIn("_ng2", c.spec_id)
            self.assertNotIn("_ng4", c.spec_id)
            self.assertNotIn("_ng8", c.spec_id)

    def test_small_hw_below_block_size_with_n_groups_one(self):
        # H*W=49 (7x7) is well below any registered block_size; the
        # cpb=1/ng=1 dynamic candidate must still be admitted (is_valid_spec's
        # masked scalar tail covers it) for every n_groups==1 variant.
        req = _req(1, 8, 7, 7, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertTrue(any(c.spec_id == "batchnorm_dyn_b256_v4" for c in admitted))

    def test_hw_tail_needs_masking(self):
        # 56x56=3136 is not a multiple of a 1024*8 chunk, exercising the
        # masked scalar tail at dispatch-admission time.
        req = _req(1, 8, 56, 56, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertTrue(any(c.spec_id == "batchnorm_dyn_b1024_v8" for c in admitted))

    def test_refuses_training_with_one_value_per_channel(self):
        # The unbiased running variance is undefined for N*H*W == 1; a
        # dynamic spec cannot see the runtime shape, so the candidate checks.
        self.assertEqual(
            dynamic_batchnorm_candidates_for(_req(1, 8, 1, 1, "gfx950")), ()
        )
        self.assertTrue(
            dynamic_batchnorm_candidates_for(_req(1, 8, 1, 1, "gfx950", training=False))
        )

    def test_dynamic_kernel_name_has_no_shape_token(self):
        # Placeholder dims change no code, so they must not name the binary:
        # every request a dynamic candidate admits maps to one kernel name.
        from rocke.instances.common import batchnorm2d as _bn

        cand = next(
            c
            for c in dynamic_batchnorm_candidates()
            if c.spec_id == "batchnorm_dyn_b256_v4"
        )
        names = {
            cand.select_spec(_req(n, c, h, w, "gfx950")).kernel_name()
            for n, c, h, w in ((1, 8, 7, 7), (4, 64, 56, 56))
        }
        self.assertEqual(names, {"rocke_batchnorm2d_fwd_f16_b256_v4_train_dyn"})
        static = _bn.BatchNorm2DSpec(n=4, c=64, h=56, w=56)
        self.assertIn("N4C64H56W56", static.kernel_name())

    def test_refuses_runtime_shape_past_i32_addressing(self):
        # A dynamic spec carries placeholder dims, so the candidate itself
        # must bound the request's N*C*H*W (2**32 here) to i32 addressing.
        req = _req(2048, 1024, 32, 32, "gfx950")
        self.assertEqual(dynamic_batchnorm_candidates_for(req), ())
        cand = dynamic_batchnorm_candidates()[0]
        ok, why = cand.admits(req)
        self.assertFalse(ok)
        self.assertIn("n*c*h*w 2147483648 > 2**31-1", why)
        # The largest shape that still fits is admitted.
        self.assertTrue(
            dynamic_batchnorm_candidates_for(_req(1, 1024, 1024, 2047, "gfx950"))
        )

    def test_grid_uses_the_request_channels(self):
        # The dynamic spec's c is a placeholder; the launch grid must come
        # from the request's C.
        req = _req(
            2,
            64,
            14,
            14,
            "gfx950",
            spec_id="batchnorm_dyn_b256_v4_cpb4",
            algorithm="batchnorm",
        )
        r = dispatch_batchnorm(req)
        self.assertEqual(r.grid, (16, 1, 1))

    def test_n_greater_than_one(self):
        req = _req(4, 8, 56, 56, "gfx950")
        admitted = dynamic_batchnorm_candidates_for(req)
        self.assertTrue(len(admitted) > 0)
        for c in admitted:
            spec = c.select_spec(req)
            self.assertTrue(spec.dynamic)


class TestBatchNorm2DSpecRefusals(unittest.TestCase):
    """Parametrized refusal tests on ``_bn.is_valid_spec``/
    ``is_valid_split_spec`` directly -- no dispatch/BatchNormRequest
    involved -- covering the wave_size-vs-arch check (N5), the i32
    addressing-overflow bound (N23), and the cross-CTA split spec's
    matching refusals (N13)."""

    def test_wave_size_mismatching_arch_is_rejected(self):
        from rocke.instances.common import batchnorm2d as _bn

        # gfx1100 is wave32; a wave_size=64 spec must be refused even
        # though 64 is itself a valid power of two.
        spec = _bn.BatchNorm2DSpec(n=1, c=32, h=32, w=32, wave_size=64)
        ok, why = _bn.is_valid_spec(spec, arch="gfx1100")
        self.assertFalse(ok)
        self.assertIn("wave_size", why)

    def test_wave_size_matching_arch_is_accepted(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSpec(n=1, c=32, h=32, w=32, wave_size=32)
        ok, _why = _bn.is_valid_spec(spec, arch="gfx1100")
        self.assertTrue(ok)

    def test_overflow_bound_is_rejected(self):
        from rocke.instances.common import batchnorm2d as _bn

        # 2**31 elements overflows i32 addressing.
        spec = _bn.BatchNorm2DSpec(n=1, c=1, h=1, w=2**31)
        ok, why = _bn.is_valid_spec(spec, arch="gfx950")
        self.assertFalse(ok)
        self.assertIn("2**31", why)

    def test_static_n_is_capped_but_dynamic_is_not(self):
        from rocke.instances.common import batchnorm2d as _bn

        # A static kernel unrolls the N-loop at build time: past STATIC_N_MAX
        # the spec is refused, and dynamic=True (runtime N loop) is exempt.
        n = _bn.STATIC_N_MAX
        ok, _why = _bn.is_valid_spec(_bn.BatchNorm2DSpec(n=n, c=8, h=16, w=16))
        self.assertTrue(ok)
        spec = _bn.BatchNorm2DSpec(n=n + 1, c=8, h=16, w=16)
        ok, why = _bn.is_valid_spec(spec, arch="gfx950")
        self.assertFalse(ok)
        self.assertIn("unrolls the N-loop", why)
        # The shared reason states only the cap; a request or split spec
        # cannot set dynamic, so it must not tell them to.
        self.assertNotIn("dynamic", why)
        dyn = _bn.BatchNorm2DSpec(n=n + 1, c=8, h=16, w=16, dynamic=True)
        ok, _why = _bn.is_valid_spec(dyn, arch="gfx950")
        self.assertTrue(ok)
        split = _bn.BatchNorm2DSplitSpec(n=n + 1, c=16, h=32, w=32, split_hw=4)
        ok, why = _bn.is_valid_split_spec(split, arch="gfx950")
        self.assertFalse(ok)
        self.assertIn("unrolls the N-loop", why)

    def test_dispatcher_static_n_refusal_names_only_the_cap(self):
        # n=129 is past STATIC_N_MAX: every static candidate refuses with the
        # cap alone (a request cannot set dynamic=True), while the opt-in
        # dynamic candidates admit the same request.
        from rocke.instances.common import batchnorm2d as _bn

        req = _req(_bn.STATIC_N_MAX + 1, 8, 16, 16, "gfx950")
        for cand in batchnorm_candidates():
            ok, why = cand.admits(req)
            if ok:
                continue
            if "n 129 > 128" in why:
                self.assertNotIn("dynamic", why)
                break
        else:
            self.fail("no static candidate refused n=129 on the N cap")
        self.assertTrue(dynamic_batchnorm_candidates_for(req))

    def test_overflow_bound_is_exempt_for_dynamic_specs(self):
        from rocke.instances.common import batchnorm2d as _bn

        # Dynamic n/h/w are compile-time capacity placeholders, not the
        # real shape, so the static overflow bound must not apply to them.
        spec = _bn.BatchNorm2DSpec(
            n=1, c=1, h=1, w=2**31, dynamic=True, channels_per_block=1, n_groups=1
        )
        ok, _why = _bn.is_valid_spec(spec, arch="gfx950")
        self.assertTrue(ok)

    def test_split_spec_wave_size_mismatching_arch_is_rejected(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(
            n=1, c=32, h=256, w=256, split_hw=4, wave_size=64
        )
        ok, why = _bn.is_valid_split_spec(spec, arch="gfx1100")
        self.assertFalse(ok)
        self.assertIn("wave_size", why)

    def test_split_spec_overflow_bound_is_rejected(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(n=1, c=1, h=1, w=2**31, split_hw=4)
        ok, why = _bn.is_valid_split_spec(spec, arch="gfx950")
        self.assertFalse(ok)
        self.assertIn("2**31", why)

    def test_split_spec_accepts_a_reasonable_shape(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(n=1, c=16, h=640, w=640, split_hw=8)
        ok, why = _bn.is_valid_split_spec(spec, arch="gfx950")
        self.assertTrue(ok, msg=why)


# Every refusal both validators make, with Python's exact text. The C++ engine
# refuses the same specs with the same texts
# (tests/instances/batchnorm2d_spec_guards.cpp mirrors these tables case for
# case), so the two engines agree on failure modes, not only on emitted bytes.
# (label, arch, spec overrides, reason; "" means accepted)
_BN_BASE = dict(n=2, c=8, h=16, w=16, block_size=64, vec=2)
SPEC_REFUSALS = (
    ("accepted", "gfx950", {}, ""),
    ("nonpositive", "gfx950", dict(n=0), "n, c, h, w must all be positive"),
    (
        "i32 bound",
        "gfx950",
        dict(n=1024, c=1024, h=64, w=64),
        "n*c*h*w 4294967296 > 2**31-1; i32 addressing would wrap",
    ),
    (
        "i32 bound, dynamic exempt",
        "gfx950",
        dict(n=1024, c=1024, h=64, w=64, dynamic=True),
        "",
    ),
    (
        "one value per channel, training",
        "gfx950",
        dict(n=1, h=1, w=1),
        "training needs more than one value per channel (n*h*w == 1): the "
        "unbiased running variance divides by n*h*w - 1",
    ),
    (
        "one value per channel, inference",
        "gfx950",
        dict(n=1, h=1, w=1, training=False),
        "",
    ),
    (
        "f32 x with an f16 out stream",
        "gfx950",
        dict(dtype="f32", out_dtype="f16"),
        "out_dtype 'f16' with dtype 'f32' is not supported: only the f32 upcast of an "
        "f16 / bf16 tensor is",
    ),
    (
        "cpb 0",
        "gfx950",
        dict(channels_per_block=0),
        "channels_per_block must be positive",
    ),
    (
        "cpb not dividing c",
        "gfx950",
        dict(channels_per_block=3),
        "c 8 not divisible by channels_per_block 3",
    ),
    (
        "cpb not dividing c, dynamic",
        "gfx950",
        dict(channels_per_block=3, dynamic=True),
        "",
    ),
    ("ng 0", "gfx950", dict(n_groups=0), "n_groups must be positive"),
    (
        "ng not dividing block",
        "gfx950",
        dict(n_groups=3),
        "block_size 64 not divisible by n_groups 3",
    ),
    (
        "ng not dividing n",
        "gfx950",
        dict(n_groups=4),
        "n 2 not divisible by n_groups 4",
    ),
    (
        "fast_reduce in inference",
        "gfx950",
        dict(training=False, fast_reduce=True),
        "fast_reduce requires training=True (inference has no reduction to speed up)",
    ),
    (
        "wave 0",
        "gfx950",
        dict(wave_size=0),
        "wave_size 0 must be a positive power of two",
    ),
    (
        "wave 48",
        "gfx950",
        dict(wave_size=48),
        "wave_size 48 must be a positive power of two",
    ),
    (
        "wave64 on wave32",
        "gfx1100",
        dict(wave_size=64),
        "wave_size 64 does not match gfx1100's real wave size 32",
    ),
    ("wave32 on wave32", "gfx1100", dict(wave_size=32), ""),
    (
        "fast_reduce partial wave",
        "gfx950",
        dict(block_size=96, fast_reduce=True),
        "fast_reduce requires block_size 96 divisible by wave_size 64",
    ),
    ("block outside set", "gfx950", dict(block_size=32), "block_size 32 not in"),
    ("unknown arch", "gfx000", {}, "unknown gfx target 'gfx000'"),
    # register-cached training forward (reg_chunks) and its ragged form
    ("cached", "gfx950", dict(reg_chunks=2, dynamic=True), ""),
    ("cached ragged", "gfx950", dict(reg_chunks=2, dynamic=True, ragged=True), ""),
    ("cached vec 1", "gfx950", dict(reg_chunks=2, dynamic=True, vec=1), ""),
    ("vec 1 uncached", "gfx950", dict(vec=1), "vec 1 not in"),
    (
        "cached f32 vec 8",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, dtype="f32", vec=8),
        "vec 8 not in",
    ),
    (
        "cached depth",
        "gfx950",
        dict(reg_chunks=5, dynamic=True),
        "reg_chunks must be one of 1/2/3/4/6/8/12/16",
    ),
    (
        "cached static",
        "gfx950",
        dict(reg_chunks=2),
        "register-cached forward is the dynamic training kind",
    ),
    (
        "cached inference",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, training=False),
        "register-cached forward is the dynamic training kind",
    ),
    (
        "cached cpb",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, channels_per_block=2),
        "register-cached forward is one channel per CTA, one group",
    ),
    (
        "cached ng",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, n_groups=2),
        "register-cached forward is one channel per CTA, one group",
    ),
    (
        "cached partial wave",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, block_size=96),
        "block_size must be a wave multiple",
    ),
    (
        "cached wave 0",
        "gfx950",
        dict(reg_chunks=2, dynamic=True, wave_size=0),
        "wave_size 0 must be a positive power of two",
    ),
    (
        "ragged uncached",
        "gfx950",
        dict(ragged=True),
        "ragged applies to the register-cached forward only",
    ),
)
# Substring-matched rows (set iteration order, arch list).
_SUBSTRING_LABELS = (
    "block outside set",
    "unknown arch",
    "vec 1 uncached",
    "cached f32 vec 8",
)
_BWD_BASE = dict(block_size=256, vec=4)
BWD_SPEC_REFUSALS = (
    ("accepted", "gfx950", {}, ""),
    ("cached", "gfx950", dict(reg_chunks=2), ""),
    ("cached ragged", "gfx950", dict(reg_chunks=2, ragged=True), ""),
    ("cached vec 1", "gfx950", dict(reg_chunks=2, vec=1), ""),
    (
        "cached f32 vec 8",
        "gfx950",
        dict(reg_chunks=2, dtype="f32", vec=8),
        "vec 8 not in",
    ),
    (
        "cached depth",
        "gfx950",
        dict(reg_chunks=5),
        "reg_chunks must be one of 1/2/3/4/6/8/12/16",
    ),
    (
        "cached cpb",
        "gfx950",
        dict(reg_chunks=2, channels_per_block=2),
        "register-cached backward is one channel per CTA, one group",
    ),
    (
        "cached ng",
        "gfx950",
        dict(reg_chunks=2, n_groups=2),
        "register-cached backward is one channel per CTA, one group",
    ),
    (
        "cached partial wave",
        "gfx950",
        dict(reg_chunks=2, block_size=96),
        "block_size must be a wave multiple",
    ),
    (
        "wave 0",
        "gfx950",
        dict(wave_size=0),
        "wave_size must be a positive power of two",
    ),
    (
        "ragged uncached",
        "gfx950",
        dict(ragged=True),
        "ragged applies to the register-cached backward only",
    ),
)
# Runtime-shape admission of the register-cached kernels (train_cached_admits /
# bwd_cached_admits share one rule): (label, spec overrides, (n, c, h, w), reason).
# The base caches reg_chunks * block_size = 128 chunks of vec = 2 elements.
_CACHED_ADMIT_BASE = dict(block_size=64, vec=2, reg_chunks=2)
CACHED_ADMITS = (
    ("fits", {}, (2, 8, 8, 8), ""),
    ("fits exactly", {}, (4, 8, 8, 8), ""),
    ("over the cache", {}, (5, 8, 8, 8), "channel does not fit the register cache"),
    ("hw not a vec multiple", {}, (1, 8, 7, 7), "H*W not a multiple of vec"),
    ("ragged", dict(ragged=True), (1, 8, 7, 7), ""),
    (
        "ragged over the cache",
        dict(ragged=True),
        (6, 8, 7, 7),
        "channel does not fit the register cache",
    ),
    ("ragged vec 1", dict(ragged=True, vec=1), (1, 8, 7, 7), "ragged needs vec > 1"),
    ("ragged hw below vec", dict(ragged=True), (4, 8, 1, 1), "H*W below vec"),
    (
        "i32 range",
        dict(block_size=1024, vec=8, reg_chunks=16),
        (1, 30000, 300, 300),
        "element count out of i32 range",
    ),
)
_SPLIT_BASE = dict(n=1, c=16, h=32, w=32, split_hw=4, block_size=64, vec=2)
SPLIT_SPEC_REFUSALS = (
    ("accepted", "gfx950", {}, ""),
    (
        "i32 bound",
        "gfx950",
        dict(c=1024, h=2048, w=2048),
        "n*c*h*w 4294967296 > 2**31-1; i32 addressing would wrap",
    ),
    (
        "one value per channel",
        "gfx950",
        dict(n=1, h=1, w=1),
        "training needs more than one value per channel (n*h*w == 1): the "
        "unbiased running variance divides by n*h*w - 1",
    ),
    (
        "split_hw 1",
        "gfx950",
        dict(split_hw=1),
        "split_hw must be > 1 (use the single-kernel path otherwise)",
    ),
    (
        "cpb not dividing c",
        "gfx950",
        dict(channels_per_block=3),
        "c 16 not divisible by channels_per_block 3",
    ),
    (
        "split_hw over block",
        "gfx950",
        dict(split_hw=128),
        "split_hw 128 > block_size 64: the combine kernel gives each thread at most "
        "one workspace slot",
    ),
    (
        "wave64 on wave32",
        "gfx1100",
        dict(wave_size=64),
        "wave_size 64 does not match gfx1100's real wave size 32",
    ),
    (
        "fast_reduce partial wave",
        "gfx950",
        dict(block_size=96, fast_reduce=True),
        "fast_reduce requires block_size 96 divisible by wave_size 64",
    ),
)


class TestBatchNorm2DRefusalTexts(unittest.TestCase):
    def _check(self, table, validate, make):
        for label, arch, overrides, want in table:
            with self.subTest(label=label):
                ok, why = validate(make(overrides), arch=arch)
                if want:
                    self.assertFalse(ok)
                    if label in _SUBSTRING_LABELS:
                        self.assertIn(want, why)
                    else:
                        self.assertEqual(why, want)
                else:
                    self.assertTrue(ok, msg=why)

    def test_single_kernel_refusals(self):
        from rocke.instances.common import batchnorm2d as _bn

        self._check(
            SPEC_REFUSALS,
            _bn.is_valid_spec,
            lambda o: _bn.BatchNorm2DSpec(**{**_BN_BASE, **o}),
        )

    def test_split_refusals(self):
        from rocke.instances.common import batchnorm2d as _bn

        self._check(
            SPLIT_SPEC_REFUSALS,
            _bn.is_valid_split_spec,
            lambda o: _bn.BatchNorm2DSplitSpec(**{**_SPLIT_BASE, **o}),
        )

    def test_bwd_refusals(self):
        from rocke.instances.common import batchnorm2d as _bn

        self._check(
            BWD_SPEC_REFUSALS,
            _bn.is_valid_bwd_spec,
            lambda o: _bn.BatchNorm2DBwdSpec(**{**_BWD_BASE, **o}),
        )

    def test_cached_admission(self):
        from rocke.instances.common import batchnorm2d as _bn

        for label, overrides, shape, want in CACHED_ADMITS:
            fwd = _bn.BatchNorm2DSpec(
                n=1,
                c=1,
                h=1,
                w=1,
                dynamic=True,
                **{**_CACHED_ADMIT_BASE, **overrides},
            )
            bwd = _bn.BatchNorm2DBwdSpec(**{**_CACHED_ADMIT_BASE, **overrides})
            for kind, admits, spec in (
                ("fwd", _bn.train_cached_admits, fwd),
                ("bwd", _bn.bwd_cached_admits, bwd),
            ):
                with self.subTest(label=label, kind=kind):
                    self.assertEqual(admits(spec, *shape), (not want, want))


class TestBatchNorm2DGrid(unittest.TestCase):
    """The grid helpers refuse a channel count the kernel would not cover
    exactly (the C++ twins return ROCKE_ERR_VALUE for the same cases; see
    tests/instances/batchnorm2d_spec_guards.cpp)."""

    def test_static_grid_requires_the_spec_c(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSpec(**{**_BN_BASE, "c": 8, "channels_per_block": 2})
        self.assertEqual(_bn.batchnorm2d_grid(8, spec), (4, 1, 1))
        with self.assertRaisesRegex(ValueError, "c 16 does not match the spec's c 8"):
            _bn.batchnorm2d_grid(16, spec)
        for bad in (0, -8, 8.0, "8"):
            with self.subTest(c=bad), self.assertRaisesRegex(
                ValueError, "positive int"
            ):
                _bn.batchnorm2d_grid(bad, spec)

    def test_dynamic_grid_takes_any_multiple_of_cpb(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSpec(
            **{**_BN_BASE, "channels_per_block": 4, "dynamic": True}
        )
        self.assertEqual(_bn.batchnorm2d_grid(64, spec), (16, 1, 1))
        with self.assertRaisesRegex(
            ValueError, "c 6 not divisible by channels_per_block 4"
        ):
            _bn.batchnorm2d_grid(6, spec)

    def test_split_grids_require_the_spec_c(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(**_SPLIT_BASE)
        self.assertEqual(_bn.batchnorm2d_reduce_partial_grid(16, spec), (16, 4, 1))
        self.assertEqual(_bn.batchnorm2d_combine_apply_grid(16, spec), (16, 1, 1))
        for fn in (
            _bn.batchnorm2d_reduce_partial_grid,
            _bn.batchnorm2d_combine_apply_grid,
        ):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(
                ValueError, "does not match"
            ):
                fn(32, spec)


class TestBatchNormTrustBoundary(unittest.TestCase):
    """Request and spec values of the wrong type are refused, never coerced:
    int(2.7) == 2 would dispatch another shape, and training="false" is
    truthy and would select the training kernel (which overwrites the
    running statistics)."""

    def test_request_refuses_non_int_dims(self):
        from rocke.dispatch.families.batchnorm import _request_errors

        for value, tname in ((2.7, "float"), ("4", "str"), (True, "bool")):
            with self.subTest(value=value):
                req = _req(value, 8, 16, 16, "gfx950")
                self.assertIn(f"n must be an int, got {tname}", _request_errors(req))
                with self.assertRaises(ValueError):
                    dispatch_batchnorm(req)

    def test_request_refuses_non_bool_training(self):
        from rocke.dispatch.families.batchnorm import _request_errors

        for value in ("false", 0, 1, None):
            with self.subTest(value=value):
                req = _req(2, 8, 16, 16, "gfx950", training=value)
                self.assertIn(
                    f"training must be a bool, got {type(value).__name__}",
                    _request_errors(req),
                )
                with self.assertRaises(ValueError):
                    dispatch_batchnorm(req)

    def test_request_refuses_numpy_integers(self):
        # The request is JSON-hashed into the kernel id, which cannot encode a
        # numpy integer; refuse it here with its type instead of failing there.
        import numpy as np

        from rocke.dispatch.families.batchnorm import _request_errors

        req = _req(np.int64(2), 8, 16, 16, "gfx950")
        self.assertIn("n must be an int, got int64", _request_errors(req))

    def test_spec_refuses_wrong_field_types(self):
        from rocke.instances.common import batchnorm2d as _bn

        cases = (
            (dict(training="false"), "training must be a bool, got str"),
            (dict(ragged=1), "ragged must be a bool, got int"),
            (dict(reg_chunks=2.0), "reg_chunks must be an int, got float"),
            (dict(dynamic=None), "dynamic must be a bool, got NoneType"),
            (dict(n=2.7), "n must be an int, got float"),
            (dict(block_size=True), "block_size must be an int, got bool"),
        )
        for overrides, want in cases:
            with self.subTest(overrides=overrides):
                spec = _bn.BatchNorm2DSpec(**{**_BN_BASE, **overrides})
                self.assertEqual(_bn.is_valid_spec(spec), (False, want))
                with self.assertRaisesRegex(ValueError, want):
                    _bn.build_batchnorm2d(spec)

    def test_split_spec_refuses_wrong_field_types(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(**{**_SPLIT_BASE, "fast_reduce": "yes"})
        self.assertEqual(
            _bn.is_valid_split_spec(spec),
            (False, "fast_reduce must be a bool, got str"),
        )


class TestBatchNormBuildsForDispatchedArch(unittest.TestCase):
    """The builders check the arch-bound rules (wave_size, thread and LDS
    limits) against the arch they are given. A spec the dispatcher picks for
    a wave32 target must therefore build for that target, through the
    candidate's own ``build``, and not only on gfx950. The C++ engine's side
    of the same contract is the wave32 parity configs in
    ``tests/instances/parity/batchnorm2d_emit.{py,c}`` and
    ``batchnorm2d_split_emit.{py,c}``."""

    _WAVE32 = ("gfx1100", "gfx1151", "gfx1201")

    def _build_and_lower(self, r, arch):
        from rocke import lower_kernel_to_llvm

        kernel = r.candidate.build(r.spec, arch)
        self.assertIn("define", lower_kernel_to_llvm(kernel, arch=arch))

    def test_auto_pick_builds_on_wave32_targets(self):
        for arch in self._WAVE32:
            for training in (True, False):
                with self.subTest(arch=arch, training=training):
                    r = dispatch_batchnorm(_req(2, 8, 7, 7, arch, training=training))
                    self.assertEqual(r.spec.wave_size, 32)
                    self._build_and_lower(r, arch)

    def test_pinned_levers_build_on_wave32_targets(self):
        for spec_id in (
            "batchnorm_b64_v2_fr",
            "batchnorm_b256_v2_ng2",
            "batchnorm_dyn_b256_v4",
        ):
            with self.subTest(spec_id=spec_id):
                # Opt-in (dynamic) candidates need the algorithm pin too.
                r = dispatch_batchnorm(
                    _req(
                        2, 8, 14, 14, "gfx1100", spec_id=spec_id, algorithm="batchnorm"
                    )
                )
                self.assertEqual(r.candidate.spec_id, spec_id)
                self._build_and_lower(r, "gfx1100")

    def test_build_refuses_a_wave32_spec_for_a_wave64_target(self):
        from rocke.instances.common import batchnorm2d as _bn

        r = dispatch_batchnorm(_req(2, 8, 7, 7, "gfx1100"))
        with self.assertRaisesRegex(ValueError, "wave_size 32"):
            _bn.build_batchnorm2d(r.spec, arch="gfx950")

    def test_split_builders_build_for_wave32_target(self):
        from rocke.instances.common import batchnorm2d as _bn

        spec = _bn.BatchNorm2DSplitSpec(
            n=1, c=16, h=32, w=32, split_hw=4, wave_size=32, fast_reduce=True
        )
        self.assertIsNotNone(_bn.build_batchnorm2d_reduce_partial(spec, arch="gfx1100"))
        self.assertIsNotNone(_bn.build_batchnorm2d_combine_apply(spec, arch="gfx1100"))
        with self.assertRaisesRegex(ValueError, "wave_size 32"):
            _bn.build_batchnorm2d_reduce_partial(spec, arch="gfx950")


class TestBatchNormChannelLoopBarrier(unittest.TestCase):
    """With ``channels_per_block > 1`` a CTA runs the block reduction once per
    channel over the same three LDS buffers. Neither reduction helper ends
    with a barrier (the wave-prologue fold and the flat tree's slot-0 read both
    follow their last ``sync``), so the builder must emit one ``sync`` between
    channels or a fast wave would overwrite a slot a slow wave is still
    reading. Pin that: ``k`` channels emit exactly ``k`` times the
    one-channel kernel's barriers plus ``k - 1`` between them, for both
    reductions, static and dynamic, ``n_groups`` 1 and 2, and wave64 and
    wave32 targets. A CPU-only structural check of the emitted IR."""

    @staticmethod
    def _barriers(kernel, arch):
        from rocke import lower_kernel_to_llvm

        return lower_kernel_to_llvm(kernel, arch=arch).count(
            "call void @llvm.amdgcn.s.barrier"
        )

    def test_one_barrier_between_channels(self):
        from rocke.instances.common import batchnorm2d as _bn

        for arch, wave in (("gfx950", 64), ("gfx1100", 32)):
            for fast_reduce in (True, False):
                for n_groups in (1, 2):
                    for dynamic in (False, True):
                        base = dict(
                            n=4, c=16, h=16, w=16, block_size=256, vec=2,
                            wave_size=wave, fast_reduce=fast_reduce,
                            n_groups=n_groups, dynamic=dynamic,
                        )  # fmt: skip

                        def count(cpb, base=base, arch=arch):
                            spec = _bn.BatchNorm2DSpec(**base, channels_per_block=cpb)
                            return self._barriers(
                                _bn.build_batchnorm2d(spec, arch=arch), arch
                            )

                        one = count(1)
                        with self.subTest(**base, arch=arch):
                            self.assertGreater(one, 0)
                            for cpb in (2, 4):
                                self.assertEqual(count(cpb), cpb * one + cpb - 1)

    def test_one_barrier_between_channels_split(self):
        from rocke.instances.common import batchnorm2d as _bn

        builders = (
            _bn.build_batchnorm2d_reduce_partial,
            _bn.build_batchnorm2d_combine_apply,
        )
        for fast_reduce in (True, False):
            for build in builders:

                def count(cpb, fast_reduce=fast_reduce, build=build):
                    spec = _bn.BatchNorm2DSplitSpec(
                        n=1, c=16, h=32, w=32, split_hw=4, block_size=256,
                        fast_reduce=fast_reduce, channels_per_block=cpb,
                    )  # fmt: skip
                    return self._barriers(build(spec, arch="gfx950"), "gfx950")

                one = count(1)
                with self.subTest(fast_reduce=fast_reduce, build=build.__name__):
                    self.assertGreater(one, 0)
                    for cpb in (2, 4):
                        self.assertEqual(count(cpb), cpb * one + cpb - 1)


class TestBatchNormGoldenCoversEveryConfig(unittest.TestCase):
    """Every batchnorm2d parity config builds, so each must have a blessed
    hash in every section of the differential golden. The bless harness skips
    a config that exits with no output (that is how a family's deliberate
    refusal configs stay out of the golden), so a config that started failing
    to build would otherwise drop out of the golden without a word; and the
    golden check only sees configs that produce output. This pins the full
    index range for both batchnorm2d emitters."""

    _FAMILIES = ("batchnorm2d", "batchnorm2d_split")

    def test_every_config_is_blessed_in_every_section(self):
        import json
        import subprocess
        import sys

        from rocke.assets import platform_instances_dir, platform_parity_dir

        golden_file = (
            platform_instances_dir() / "differential" / "golden" / "llvm_gfx_all.json"
        )
        golden = json.loads(golden_file.read_text(encoding="utf-8"))
        sections = {f"ll[{flavor}]": s for flavor, s in golden["ll"].items()}
        sections["ir_canonical"] = golden["ir_canonical"]
        self.assertGreater(len(sections), 1)
        for family in self._FAMILIES:
            emitter = platform_parity_dir() / f"{family}_emit.py"
            count = int(
                subprocess.run(
                    [sys.executable, str(emitter), "--count"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )
            want = {str(i) for i in range(count)}
            for name, section in sections.items():
                with self.subTest(family=family, section=name):
                    self.assertEqual(set(section.get(family, {})), want)


if __name__ == "__main__":
    unittest.main()
