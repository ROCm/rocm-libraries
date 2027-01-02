# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Dependency-valid, unique, complete attention tuning space."""

from __future__ import annotations

import dataclasses
import unittest
from dataclasses import replace
from unittest import mock
from itertools import islice

from dispatch.attention import (
    DENSE_ALGORITHM,
    DENSE_GRID_ALGORITHM,
    DENSE_PERSIST_ALGORITHM,
    AttentionRequest,
    attention_candidates,
    attention_execution_candidates,
    attention_tuning_spec,
    dispatch_attention,
    dispatch_attention_all,
    iter_registered_attention_combos,
    tuning_spec_with_knobs,
)
from dispatch.attention.axes import (
    _CODEPATH_KNOBS,
    DENSE_BASE_RELATIVE_KNOBS,
    DENSE_LOOP_FIELDS,
    DENSE_ARCH_PROBLEM_FIELDS,
    DENSE_OUTPUT_FIELDS,
    DENSE_PROBLEM_FIELDS,
    DENSE_UNTUNABLE_KNOBS,
    DENSE_VARIANT_FIELDS,
    KNOWN_WRONG_KNOBS,
    tuning_axes,
)
from dispatch.attention.common import attention_problem
from dispatch.attention.dense_rules import (
    dense_axes_for,
    resolve_dense_num_persistent,
)
from dispatch.attention.gfx950_unified import GFX950_TUNING_VARIANTS
from dispatch.attention.tuning_specs import _SEMANTIC_FIELDS
from dispatch.attention.unified_rules import (
    _gfx950_2d_lds_bytes,
    canonicalize_tuning_spec,
    unified_space,
)
from rocke.core.arch import ArchTarget
from rocke.dispatch.core import PinRefused
from kernels.common.attention_unified import (
    _num_segments,
    _tiled_2d_impl,
    _tiled_3d_impl,
    _tiled_3d_spec_from_problem,
)
from kernels.gfx942.attention_dense import (
    Gfx942AttentionDenseSpec,
    supports_attention_dense as supports_gfx942,
)
from kernels.gfx942.attention_tiled_2d import UnifiedAttention2DTiledSpec as Gfx942Spec
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    supports_attention_dense,
)


def _request(arch="gfx950", **kw):
    base = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=1024,
        seqlen_k=1024,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        dtype="bf16" if arch == "gfx950" else "fp16",
    )
    base.update(kw)
    return AttentionRequest(**base)


def _specs_for(prefix, n=200, **req_kw):
    """The first ``n`` specs of the (possibly million-spec) sweep stream."""
    candidate = next(c for c in attention_candidates() if c.name.startswith(prefix))
    req = replace(
        _request(**req_kw),
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
    )
    return candidate, req, tuple(islice(candidate.sweep_space(req), n))


def _sampled(prefix, n, seed=0, **req_kw):
    candidate = next(c for c in attention_candidates() if c.name.startswith(prefix))
    req = replace(
        _request(**req_kw),
        algorithm=candidate.algorithm,
        spec_id=candidate.spec_id,
    )
    return tuple(candidate.sample_space(req, n, seed))


_GEOMETRY_FIELDS = frozenset(
    {
        "num_warps",
        "block_m_per_warp",
        "tile_size",
        "waves_per_eu",
        "num_segments",
        "tile_size_override",
    }
)

# Inert 3D spec fields, kept so saved specs that set them still load.
_INERT_3D_FIELDS = frozenset({"use_invariant_hoist"})


class TestTuningSpace(unittest.TestCase):
    def test_every_kernel_tuning_field_is_swept(self):
        for arch in ("gfx942", "gfx950"):
            for path, spec_type in (
                ("2d", _tiled_2d_impl(arch)[0]),
                ("3d", _tiled_3d_impl(arch)[0]),
            ):
                with self.subTest(arch=arch, path=path):
                    swept = {
                        name
                        for axis in tuning_axes(arch, path)
                        for choice in axis.choices
                        for name, _value in choice
                    }
                    codepath = {
                        name
                        for (owner, _cp), knobs in _CODEPATH_KNOBS.items()
                        if owner == arch
                        for name in knobs
                    }
                    fields = {f.name for f in dataclasses.fields(spec_type)}
                    missing = (
                        fields
                        - _SEMANTIC_FIELDS
                        - _GEOMETRY_FIELDS
                        - swept
                        - codepath
                        - KNOWN_WRONG_KNOBS[arch]
                        - (_INERT_3D_FIELDS if path == "3d" else frozenset())
                    )
                    self.assertFalse(missing, sorted(missing))

    def test_sampling_draws_distinct_reproducible_specs(self):
        prefix = "attention_gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm"
        first = _sampled(prefix, 32, seed=3, arch="gfx942")
        again = _sampled(prefix, 32, seed=3, arch="gfx942")
        other = _sampled(prefix, 32, seed=4, arch="gfx942")
        ids = [s.tuning_id for s in first]
        self.assertEqual(len(ids), 32)
        self.assertEqual(len(set(ids)), 32)
        self.assertEqual(ids, [s.tuning_id for s in again])
        self.assertNotEqual(ids, [s.tuning_id for s in other])

    def test_sampling_stops_at_a_small_space(self):
        specs = _sampled(
            "attention_gfx950_u3d_splitkv_seg64_t1xb",
            256,
            seqlen_q=1,
            seqlen_k=4096,
        )
        # waves_per_eu (5) x kv_cache_policy ("stream" or "all") x
        # use_kv_lds_swizzle x use_wave_page_id_load x use_scalar_reduce.
        self.assertEqual(len(specs), 80)

    def test_3d_space_drops_use_scalar_reduce_above_64_segments(self):
        specs = _sampled(
            "attention_gfx950_u3d_splitkv_seg128_t1xb",
            256,
            seqlen_q=1,
            seqlen_k=8192,
        )
        # waves_per_eu (5) x kv_cache_policy (2) x use_kv_lds_swizzle (2) x
        # use_wave_page_id_load (2); use_scalar_reduce is gated to seg <= 64.
        self.assertEqual(len(specs), 40)
        self.assertFalse(any(s.reduce_spec.use_scalar_reduce for s in specs))

    def test_3d_space_drops_kv_lds_swizzle_at_head_size_192(self):
        """24 chunks per K/V row: the XOR swizzle would leave the row."""
        for arch in ("gfx950", "gfx942"):
            with self.subTest(arch=arch):
                specs = _sampled(
                    f"attention_{arch}_u3d_splitkv_seg64_t1xb",
                    256,
                    arch=arch,
                    seqlen_q=1,
                    seqlen_k=4096,
                    hdim_q=192,
                    hdim_v=192,
                )
                self.assertTrue(specs)
                self.assertFalse(any(s.kernel_spec.use_kv_lds_swizzle for s in specs))

    # One test per arch, so the two halves of the sweep can run on different
    # CI shards.
    def test_3d_cache_policy_base_follows_the_problem_on_gfx950(self):
        self._check_3d_cache_policy_base_follows_the_problem("gfx950")

    def test_3d_cache_policy_base_follows_the_problem_on_gfx942(self):
        self._check_3d_cache_policy_base_follows_the_problem("gfx942")

    def _check_3d_cache_policy_base_follows_the_problem(self, arch: str):
        """The 3D builder resolves the K/V cache policy per problem
        (``_kv_cache_policy_3d``): restating it names the default kernel, the
        other value stays reachable, and every id records the policy built."""
        # Decode streams K/V past the caches only when it exceeds the
        # last-level cache (64 x 4096 tokens x 8 heads here, not 1 x 4096).
        for seqlen_q, batch, auto in (
            (1, 64, "stream"),
            (1, 1, "all"),
            (1024, 1, "all"),
        ):
            with self.subTest(arch=arch, seqlen_q=seqlen_q, batch=batch):
                prefix = f"attention_{arch}_u3d_splitkv_seg64_t1xb"
                kw = dict(arch=arch, batch=batch, seqlen_q=seqlen_q, seqlen_k=4096)
                specs = _sampled(prefix, 1000, **kw)
                kernels = {(repr(s.kernel_spec), repr(s.reduce_spec)) for s in specs}
                self.assertEqual(len(kernels), len(specs))
                self.assertEqual(
                    {s.kernel_spec.kv_cache_policy for s in specs},
                    {"stream", "all"},
                )
                for s in specs:
                    self.assertEqual(
                        dict(s.knobs)["kv_cache_policy"],
                        s.kernel_spec.kv_cache_policy,
                    )
                candidate, req, _ = _specs_for(prefix, n=1, **kw)
                default = tuning_spec_with_knobs(req, candidate.spec_id, {})
                self.assertEqual(default.kernel_spec.kv_cache_policy, auto)
                others = {k: v for k, v in default.knobs if k != "kv_cache_policy"}
                restated = tuning_spec_with_knobs(
                    req, candidate.spec_id, {**others, "kv_cache_policy": auto}
                )
                self.assertEqual(restated.tuning_id, default.tuning_id)
                for policy in ("stream", "all"):
                    pinned = tuning_spec_with_knobs(
                        req, candidate.spec_id, {"kv_cache_policy": policy}
                    )
                    self.assertEqual(pinned.kernel_spec.kv_cache_policy, policy)

    def test_3d_auto_segment_variant_defaults_to_the_dispatched_spec(self):
        """At the dispatcher's tile, an auto-segment variant's default spec is
        the 3D kernel the dispatcher builds: same segments and K/V layout knobs."""
        cus = {"gfx950": 256, "gfx942": 304}
        for arch, batch, head_size, seqlen_k in (
            ("gfx950", 1, 128, 32768),  # 64-token tiles, swizzle, page ids
            ("gfx950", 16, 128, 8192),
            ("gfx950", 64, 128, 4096),
            ("gfx942", 1, 128, 4096),  # wide loads, swizzle, page ids
            ("gfx942", 32, 128, 8192),
            ("gfx942", 4, 256, 8192),  # async copies, swizzle, page ids
        ):
            with self.subTest(arch=arch, batch=batch, head_size=head_size):
                kw = dict(
                    arch=arch,
                    batch=batch,
                    hdim_q=head_size,
                    hdim_v=head_size,
                    seqlen_q=1,
                    seqlen_k=seqlen_k,
                    num_cus=cus[arch],
                )
                problem = attention_problem(_request(**kw))
                want = _tiled_3d_spec_from_problem(problem, arch)
                tile = want.tile_size // problem.block_size
                prefix = f"attention_{arch}_u3d_splitkv_segauto_t{tile}xb"
                candidate, req, _ = _specs_for(prefix, n=1, **kw)
                got = tuning_spec_with_knobs(req, candidate.spec_id, {})
                self.assertEqual(got.kernel_spec, want)

    def test_3d_auto_segment_variant_records_and_checks_its_count(self):
        prefix = "attention_gfx950_u3d_splitkv_segauto_t1xb"
        kw = dict(batch=16, seqlen_q=1, seqlen_k=8192, num_cus=256)
        candidate, req, _ = _specs_for(prefix, n=1, **kw)
        rule = _num_segments(attention_problem(req), "gfx950")
        default = tuning_spec_with_knobs(req, candidate.spec_id, {})
        self.assertEqual(dict(default.knobs)["num_segments"], rule)
        self.assertEqual(default.kernel_spec.num_segments, rule)
        again = tuning_spec_with_knobs(req, candidate.spec_id, dict(default.knobs))
        self.assertEqual(again.tuning_id, default.tuning_id)
        with self.assertRaisesRegex(ValueError, "split rule"):
            tuning_spec_with_knobs(
                req,
                candidate.spec_id,
                {**dict(default.knobs), "num_segments": rule + 1},
            )
        # The same knobs on a device where the rule splits differently.
        _c, smaller, _ = _specs_for(prefix, n=1, **{**kw, "num_cus": 128})
        self.assertNotEqual(_num_segments(attention_problem(smaller), "gfx950"), rule)
        with self.assertRaisesRegex(ValueError, "split rule"):
            tuning_spec_with_knobs(smaller, candidate.spec_id, dict(default.knobs))

    def test_tuning_ids_are_unique_and_hashed(self):
        _candidate, _req, specs = _specs_for(
            "attention_gfx950_u2d_transposed32_nw2_mw32_t4xb_llvm"
        )
        ids = [s.tuning_id for s in specs]
        self.assertTrue(ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all("@" in tid for tid in ids))

    def test_pinned_tuning_id_roundtrips(self):
        candidate, req, specs = _specs_for(
            "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm"
        )
        pinned = specs[0].tuning_id
        again = candidate.select_spec(replace(req, tuning_id=pinned))
        self.assertEqual(again.tuning_id, pinned)
        results = dispatch_attention_all(
            replace(req, tuning_id=pinned),
            candidate_prefix=candidate.name,
        )
        matching = [r for r in results if r.spec.tuning_id == pinned]
        self.assertEqual(len(matching), 1)

    def test_runtime_cache_size_specializes_i64_but_keeps_the_id(self):
        """Addressing width is a runtime specialization: a different binary
        (identity), the same configuration (tuning_id), so an id recorded after
        binding still replays from the request."""
        from rocke.dispatch.core import spec_identity

        _candidate, _req, specs = _specs_for(
            "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm"
        )
        base = specs[0]
        at_limit = base.with_num_kv_blocks(65534)
        above_limit = base.with_num_kv_blocks(65535)
        self.assertFalse(at_limit.kernel_spec.use_i64_kv_addr)
        self.assertEqual(at_limit.tuning_id, base.tuning_id)
        self.assertTrue(above_limit.kernel_spec.use_i64_kv_addr)
        self.assertEqual(above_limit.tuning_id, base.tuning_id)
        self.assertNotEqual(spec_identity(above_limit), spec_identity(base))
        self.assertEqual(above_limit.num_kv_blocks, 65535)

        _candidate, _req, split_specs = _specs_for(
            "attention_gfx950_u3d_splitkv_seg64_t1xb",
            seqlen_q=1,
            seqlen_k=4096,
        )
        split = split_specs[0]
        split_i64 = split.with_num_kv_blocks(65535)
        self.assertTrue(split_i64.kernel_spec.use_i64_kv_addr)
        self.assertEqual(split_i64.reduce_spec, split.reduce_spec)
        self.assertEqual(split_i64.tuning_id, split.tuning_id)
        self.assertNotEqual(spec_identity(split_i64), spec_identity(split))

        _candidate, _req, gfx942_split_specs = _specs_for(
            "attention_gfx942_u3d_splitkv_seg64_t1xb",
            arch="gfx942",
            seqlen_q=1,
            seqlen_k=4096,
        )
        # The gfx942 3D kernel has no i64 path; its K/V loader sets the cache it
        # reads. The wide loader reads 2^31 bytes (65536 of these 32 KiB
        # blocks), the async copies stop at the 0x7FFF0000 buffer range.
        wide = next(s for s in gfx942_split_specs if s.kernel_spec.use_wide_kv_load)
        not_wide = next(
            s for s in gfx942_split_specs if not s.kernel_spec.use_wide_kv_load
        )
        for n in (65535, 65536):
            self.assertFalse(wide.with_num_kv_blocks(n).kernel_spec.use_i64_kv_addr)
        with self.assertRaisesRegex(NotImplementedError, "does not support"):
            wide.with_num_kv_blocks(65537)
        self.assertFalse(not_wide.with_num_kv_blocks(65534).kernel_spec.use_i64_kv_addr)
        with self.assertRaisesRegex(NotImplementedError, "does not support"):
            not_wide.with_num_kv_blocks(65535)

        # The 4-warp GQA builder has no i64 path either, but shares its spec
        # class with the default builder. Its i32 element offsets read 2^31
        # elements (131072 of these blocks), so it stays i32 past the buffer
        # range and the tuning spec refuses it only past that.
        _candidate, _req, fourwarp_specs = _specs_for(
            "attention_gfx942_u2d_gfx942_4warp",
            arch="gfx942",
            dtype="bf16",
            sliding_window=16,
        )
        fourwarp = fourwarp_specs[0]
        for n in (65534, 65535, 131072):
            self.assertFalse(fourwarp.with_num_kv_blocks(n).kernel_spec.use_i64_kv_addr)
        with self.assertRaisesRegex(NotImplementedError, "no i64 KV path"):
            fourwarp.with_num_kv_blocks(131073)

        _candidate, _req, fp8_specs = _specs_for(
            "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm",
            use_fp8=True,
            fp8_fnuz=False,
        )
        self.assertFalse(
            fp8_specs[0].with_num_kv_blocks(131068).kernel_spec.use_i64_kv_addr
        )
        self.assertTrue(
            fp8_specs[0].with_num_kv_blocks(131069).kernel_spec.use_i64_kv_addr
        )

    def test_tuning_wrapper_preserves_fp8_encoding(self):
        gfx950_candidate, _req, gfx950_specs = _specs_for(
            "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm",
            use_fp8=True,
            fp8_fnuz=False,
        )
        _gfx942_candidate, _req, gfx942_specs = _specs_for(
            "attention_gfx942_u3d_splitkv_seg64_t1xb",
            arch="gfx942",
            seqlen_q=1,
            seqlen_k=4096,
            use_fp8=True,
            fp8_fnuz=True,
        )
        self.assertTrue(gfx950_specs)
        self.assertTrue(gfx942_specs)
        self.assertFalse(gfx950_specs[0].fp8_fnuz)
        self.assertTrue(gfx942_specs[0].fp8_fnuz)
        self.assertNotIn("fnuz", gfx950_specs[0].kernel_name())
        self.assertIn("fnuz", gfx942_specs[0].kernel_name())
        with self.assertRaisesRegex(ValueError, "requires OCP"):
            gfx950_candidate.built(replace(gfx950_specs[0], fp8_fnuz=True), "gfx950")

    def test_narrow_gfx942_never_offers_k_hbm_direct(self):
        _c, _req, specs = _specs_for(
            "attention_gfx942_u2d_narrow_nw2_mw16_t4xb_llvm", arch="gfx942"
        )
        self.assertTrue(specs)
        self.assertFalse(any(s.kernel_spec.use_k_hbm_direct for s in specs))

    def test_k_hbm_direct_is_rejected_on_narrow_gfx942_specs(self):
        with self.assertRaisesRegex(ValueError, "transposed-x8"):
            Gfx942Spec(
                head_size=128,
                block_size=16,
                num_query_heads=32,
                num_kv_heads=8,
                dtype="fp16",
                use_sinks=False,
                sliding_window=0,
                has_softcap=False,
                num_warps=2,
                block_m_per_warp=16,
                tile_size=64,
                use_k_hbm_direct=True,
            )

    def test_no_khbm_plus_sliced_ring(self):
        with self.assertRaisesRegex(ValueError, "k_sliced_ring"):
            Gfx942Spec(
                head_size=128,
                block_size=16,
                num_query_heads=32,
                num_kv_heads=8,
                dtype="fp16",
                use_sinks=False,
                sliding_window=0,
                has_softcap=False,
                num_warps=2,
                block_m_per_warp=32,
                tile_size=64,
                use_mfma_32x32x8=True,
                use_transposed_qk_32x32=True,
                use_conflict_free_v_store=True,
                use_k_sliced_ring=True,
                ring_depth=2,
                k_slice_hd=32,
                use_k_hbm_direct=True,
            )

    def test_transposed_x8_omits_k_hbm_direct(self):
        _candidate, _req, specs = _specs_for(
            "attention_gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm",
            arch="gfx942",
        )
        self.assertTrue(specs)
        self.assertFalse(any(s.kernel_spec.use_k_hbm_direct for s in specs))

    def test_sampling_reaches_independent_knobs(self):
        specs = _sampled("attention_gfx950_u2d_transposed32_nw2_mw32_t4xb_llvm", 256)
        flags = {
            "use_q_reread": False,
            "use_q_direct_reg": False,
            "use_v_double_buffer": False,
            "use_k_single_buffer": False,
            "use_grouped_kv2_softmax": False,
        }
        for spec in specs:
            for name in flags:
                if getattr(spec.kernel_spec, name):
                    flags[name] = True
        self.assertTrue(all(flags.values()), flags)

    def test_execution_candidates_include_every_tuning_geometry(self):
        route = [c for c in attention_candidates() if c.algorithm == "unified_tuning"]
        execution = [
            c
            for c in attention_execution_candidates()
            if c.algorithm == "unified_tuning"
        ]
        from dispatch.attention.gfx942_unified import GFX942_TUNING_VARIANTS
        from dispatch.attention.gfx950_unified import GFX950_TUNING_VARIANTS

        expected = len(GFX942_TUNING_VARIANTS) + len(GFX950_TUNING_VARIANTS)
        self.assertEqual(len(route), expected)
        self.assertEqual(len(execution), expected)
        self.assertTrue(route)
        self.assertTrue(all(c.opt_in for c in route))
        self.assertTrue(all(c.opt_in for c in execution))

    def test_full_sample_includes_dead_end_knobs(self):
        """Dead ends stay out of KNOWN_WRONG_KNOBS and in the sampled sweep."""
        cases = (
            (
                "attention_gfx950_u2d_transposed32_nw2_mw32_t4xb_llvm",
                "gfx950",
                "use_q_reread",
            ),
            (
                "attention_gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm",
                "gfx942",
                "use_conflict_free_v",
            ),
        )
        for prefix, arch, knob in cases:
            with self.subTest(knob=knob):
                self.assertNotIn(knob, KNOWN_WRONG_KNOBS[arch])
                specs = _sampled(prefix, 256, seed=0, arch=arch)
                self.assertTrue(any(getattr(s.kernel_spec, knob) for s in specs))

    def test_production_sweep_excludes_dead_end_knobs(self):
        from dispatch.attention.axes import DEAD_END_KNOBS

        cases = (
            (
                "attention_gfx950_u2d_transposed32_nw2_mw32_t4xb_llvm",
                "gfx950",
                "use_q_reread",
            ),
            (
                "attention_gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm",
                "gfx942",
                "use_conflict_free_v",
            ),
        )
        for prefix, arch, knob in cases:
            with self.subTest(candidate=prefix):
                _c, _req, specs = _specs_for(prefix, n=10000, arch=arch)
                self.assertGreater(len(specs), 1)
                self.assertLess(len(specs), 500)
                for spec in specs:
                    for dead in DEAD_END_KNOBS[arch]:
                        self.assertFalse(getattr(spec.kernel_spec, dead, False), knob)

    def test_an_over_budget_geometry_still_resolves(self):
        """The wide32 8x baseline passes the kernel validators but its LDS pool
        (165888 B) does not fit; auto takes the single-K spec that does."""
        spec = attention_tuning_spec(_request(), "gfx950_u2d_wide32_nw4_mw32_t8xb_llvm")
        self.assertTrue(spec.kernel_spec.use_k_single_buffer)


def _gfx950_variant(spec_id):
    return next(v for v in GFX950_TUNING_VARIANTS if v.spec_id == spec_id)


_KQ_PAD = {"use_k_single_buffer": True, "use_kq_lds_pad": True, "kq_lds_pad_halves": 16}


# (label, request kwargs). Decode (3D) bands use seqlen_q=2 so full attention keeps its
# own body; at seqlen_q=1 it is the causal kernel.
_BAND_REQUESTS = {
    "causal_br": dict(mask_type=2),
    "causal_tl": dict(mask_type=1),
    "full": dict(mask_type=0),
    "lookahead": dict(mask_type=0, right_bound=16),
    "left_only": dict(mask_type=0, sliding_window=256),
    "two_sided": dict(mask_type=0, sliding_window=256, right_bound=64),
    "causal_window": dict(mask_type=2, sliding_window=256),
}


class TestBandTuning(unittest.TestCase):
    """Band requests through the unified tuning space: every spec carries the mask
    it was asked for, and masks never share a kernel identity or cache key."""

    def _first_specs(self, path, **kw):
        from dispatch.attention.unified_rules import iter_tuning_specs

        variant = next(v for v in GFX950_TUNING_VARIANTS if v.path == path)
        shape = (
            dict(seqlen_q=700, seqlen_k=1400)
            if path == "2d"
            else dict(seqlen_q=2, seqlen_k=8192)
        )
        req = _request(**shape, **kw)
        problem = attention_problem(req)
        return problem, list(islice(iter_tuning_specs(req, variant), 3))

    def test_specs_carry_the_requested_band(self):
        for path in ("2d", "3d"):
            for label, kw in _BAND_REQUESTS.items():
                with self.subTest(path=path, band=label):
                    problem, specs = self._first_specs(path, **kw)
                    self.assertTrue(specs)
                    for spec in specs:
                        ks = spec.kernel_spec
                        self.assertEqual(ks.causal_top_left, problem.causal_top_left)
                        self.assertEqual(ks.right_bound, problem.right_bound)
                        self.assertEqual(ks.sliding_window, problem.sliding_window)

    def test_masks_do_not_share_identity_or_cache_key(self):
        for path in ("2d", "3d"):
            with self.subTest(path=path):
                seen = {}
                for label, kw in _BAND_REQUESTS.items():
                    _, specs = self._first_specs(path, **kw)
                    spec = specs[0]
                    for what, value in (
                        ("identity", repr(spec.identity())),
                        ("cache_key", repr(spec.cache_key)),
                        ("kernel_name", spec.kernel_name),
                    ):
                        other = seen.setdefault((what, value), label)
                        self.assertEqual(
                            other, label, f"{what} shared: {other} / {label}"
                        )

    def test_gfx942_tuning_declines_a_top_left_band_without_raising(self):
        from dispatch.attention.gfx942_unified import GFX942_TUNING_VARIANTS
        from dispatch.attention.unified_rules import iter_tuning_specs

        req = _request("gfx942", mask_type=1, seqlen_q=700, seqlen_k=1400)
        for variant in GFX942_TUNING_VARIANTS[:8]:
            with self.subTest(variant=variant.variant_id):
                self.assertEqual(list(islice(iter_tuning_specs(req, variant), 3)), [])


class TestGfx950UnifiedLegality(unittest.TestCase):
    """What the tiled 2D validator does not model: the LDS footprint, and the
    padded-K layout the kernel disables or cannot share with Q."""

    def test_lds_model_is_the_lowered_pool(self):
        import re

        import kernels.common.attention_unified as au
        from dispatch.attention.tuning_specs import build_explicit_attention_2d
        from rocke import lower_kernel_to_llvm

        decode = dict(
            nhead_q=16, nhead_k=2, seqlen_q=1, seqlen_k=8192, kv_block_size=64
        )
        cases = (
            ("gfx950_u2d_narrow_nw1_mw16_t4xb_llvm", decode, {}),
            (
                "gfx950_u2d_narrow_nw1_mw16_t4xb_llvm",
                decode,
                {"use_k_single_buffer": True},
            ),
            ("gfx950_u2d_wide32_nw4_mw32_t8xb_llvm", {}, {}),
            ("gfx950_u2d_transposed32_nw4_mw32_t1xb_llvm", decode, {}),
            (
                "gfx950_u2d_transposed32_nw2_mw32_t4xb_llvm",
                dict(mask_type=1, kv_block_size=64),
                {**_KQ_PAD, "use_q_reread": True},
            ),
        )
        au._RESOLVED_ATTENTION_ARCH = "gfx950"  # conftest restores it
        for spec_id, shape, knobs in cases:
            with self.subTest(spec_id=spec_id, knobs=knobs):
                problem = attention_problem(_request(**shape))
                space = unified_space(_gfx950_variant(spec_id))
                spec = space.build(problem, {**space.fixed(problem), **knobs})
                ir = lower_kernel_to_llvm(
                    build_explicit_attention_2d(spec.kernel_spec, arch="gfx950"),
                    arch="gfx950",
                )
                pool = sum(
                    int(n)
                    for n in re.findall(r"addrspace\(3\)\s+global\s+\[(\d+) x i8\]", ir)
                )
                self.assertEqual(_gfx950_2d_lds_bytes(spec.kernel_spec), pool)

    def test_over_budget_baseline_is_refused_and_auto_fits(self):
        req = _request(
            nhead_q=16, nhead_k=2, seqlen_q=1, seqlen_k=8192, kv_block_size=64
        )
        variant = _gfx950_variant("gfx950_u2d_narrow_nw1_mw16_t4xb_llvm")
        spec, why = canonicalize_tuning_spec(attention_problem(req), variant, {})
        self.assertIsNone(spec)
        self.assertIn("LDS budget", why)
        auto = attention_tuning_spec(req, variant.spec_id)
        self.assertEqual(dict(auto.knobs), {"use_k_single_buffer": True})
        cap = ArchTarget.from_gfx("gfx950").lds_capacity_bytes
        double_k = replace(auto.kernel_spec, use_k_single_buffer=False)
        # llc: "local memory (209152) exceeds limit (163840)" for the baseline.
        self.assertEqual(_gfx950_2d_lds_bytes(double_k), 209152)
        self.assertLessEqual(_gfx950_2d_lds_bytes(auto.kernel_spec), cap)

    def test_padded_k_with_aliased_q_is_refused(self):
        req = _request(mask_type=1, kv_block_size=64)
        spec_id = "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm"
        with self.assertRaisesRegex(
            ValueError,
            "KQ LDS pad failed - use_q_reread=False, use_q_direct_reg=False, "
            "expected one of them True",
        ):
            tuning_spec_with_knobs(req, spec_id, _KQ_PAD)
        reread = tuning_spec_with_knobs(req, spec_id, {**_KQ_PAD, "use_q_reread": True})
        self.assertTrue(reread.kernel_spec.use_kq_lds_pad)

    def test_a_pad_the_kernel_lays_out_as_none_names_the_unpadded_spec(self):
        req = _request(mask_type=1, kv_block_size=64)
        variant = _gfx950_variant("gfx950_u2d_transposed32_nw2_mw32_t2xb_hipcc")
        unpadded, _why = canonicalize_tuning_spec(attention_problem(req), variant, {})
        for halves in (8, 16, 24, 32):
            with self.subTest(halves=halves):
                padded, why = canonicalize_tuning_spec(
                    attention_problem(req),
                    variant,
                    {"use_kq_lds_pad": True, "kq_lds_pad_halves": halves},
                )
                self.assertIsNotNone(padded, why)
                self.assertEqual(padded.tuning_id, unpadded.tuning_id)
                self.assertEqual(padded.knobs, ())

    def test_a_zero_width_pad_names_the_unpadded_spec(self):
        # Single K with Q re-read lays out any pad of nonzero width; a zero
        # width lays out none, so the pin is the unpadded kernel's id, and a
        # stored id for those knobs that is not that id is refused on replay.
        req = _request(mask_type=1, kv_block_size=64)
        spec_id = "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm"
        single_k = {"use_k_single_buffer": True, "use_q_reread": True}
        zero_width_knobs = {**single_k, "use_kq_lds_pad": True, "kq_lds_pad_halves": 0}
        unpadded = tuning_spec_with_knobs(req, spec_id, single_k)
        zero_width = tuning_spec_with_knobs(req, spec_id, zero_width_knobs)
        self.assertEqual(zero_width.tuning_id, unpadded.tuning_id)
        self.assertEqual(dict(zero_width.knobs), single_k)

        stem = unpadded.tuning_id.split("@")[0]
        with self.assertRaises(PinRefused) as refused:
            attention_tuning_spec(
                req, spec_id, tuning_id=f"{stem}@{'0' * 16}", knobs=zero_width_knobs
            )
        self.assertIn(
            f"tuning_knobs canonicalize to tuning_id '{unpadded.tuning_id}'",
            str(refused.exception),
        )

    def test_offered_pads_are_laid_out_and_never_alias_q(self):
        shape = dict(mask_type=1, kv_block_size=64)
        for prefix in (
            "attention_gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm",
            "attention_gfx950_u2d_wide32_nw2_mw32_t2xb_llvm",
        ):
            specs = _sampled(prefix, 64, **shape) + _specs_for(prefix, 300, **shape)[2]
            self.assertTrue(specs, prefix)
            for spec in specs:
                ks = spec.kernel_spec
                if ks.use_kq_lds_pad:
                    with self.subTest(spec=spec.tuning_id):
                        self.assertTrue(ks.use_k_single_buffer)
                        self.assertTrue(ks.use_q_reread or ks.use_q_direct_reg)


def _dense_request(**kw):
    base = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=2048,
        seqlen_k=2048,
        hdim_q=128,
        hdim_v=128,
        arch="gfx950",
        dtype="bf16",
        mask_type=1,
    )
    base.update(kw)
    return AttentionRequest(**base)


_DENSE_ALGORITHMS = (DENSE_ALGORITHM, DENSE_GRID_ALGORITHM, DENSE_PERSIST_ALGORITHM)


def _dense_combos(req, level="production", limit=0, **kw):
    """Registered dense ``(candidate, spec)`` pairs for ``req.arch``, through the
    same entry point the combo-sweep bench uses."""
    combos = (
        (candidate, spec)
        for candidate, spec in iter_registered_attention_combos(
            req,
            candidate_prefix=f"attention_{req.arch}_dense",
            sweep_level=level,
            **kw,
        )
        if candidate.algorithm in _DENSE_ALGORITHMS
    )
    return tuple(islice(combos, limit) if limit else combos)


def _by_candidate(combos):
    grouped = {}
    for candidate, spec in combos:
        grouped.setdefault(candidate.name, (candidate, []))[1].append(spec)
    return grouped


def _changed_fields(spec, base):
    spec, base = spec.kernel_spec, base.kernel_spec
    return {
        f.name
        for f in dataclasses.fields(spec)
        if getattr(spec, f.name) != getattr(base, f.name)
    }


def _dense_swept_fields(arch="gfx950"):
    return {
        name
        for axis in tuning_axes(arch, "dense")
        for choice in axis.choices
        for name, _value in choice
    }


def _assert_dense_fields_classified(case, arch, spec_type):
    fields = {f.name for f in dataclasses.fields(spec_type)}
    swept = _dense_swept_fields(arch)
    fixed = (
        DENSE_PROBLEM_FIELDS
        | DENSE_ARCH_PROBLEM_FIELDS[arch]
        | DENSE_OUTPUT_FIELDS[arch]
        | DENSE_VARIANT_FIELDS[arch]
        | DENSE_LOOP_FIELDS
        | DENSE_UNTUNABLE_KNOBS[arch]
    )
    case.assertFalse(fields - fixed - swept, sorted(fields - fixed - swept))
    case.assertFalse((swept | fixed) - fields, sorted((swept | fixed) - fields))
    case.assertFalse(swept & fixed, sorted(swept & fixed))


def _assert_axes_never_restate_defaults(case, arch, spec_type):
    defaults = {f.name: f.default for f in dataclasses.fields(spec_type)}
    for axis in tuning_axes(arch, "dense"):
        case.assertEqual(axis.choices[0], (), axis.name)
        for choice in axis.choices[1:]:
            for name, value in choice:
                if name in DENSE_BASE_RELATIVE_KNOBS:
                    continue  # relative to the base spec, pruned when equal
                with case.subTest(axis=axis.name, knob=name, value=value):
                    case.assertNotEqual(value, defaults[name])


def _production_changed_fields(requests):
    changed = set()
    for req in requests:
        for _candidate, specs in _by_candidate(_dense_combos(req)).values():
            for spec in specs[1:]:
                changed |= _changed_fields(spec, specs[0])
    return changed


class TestGfx950DenseTuningSpace(unittest.TestCase):
    """The gfx950 dense kernel's knobs on the shared ``KnobAxis`` machinery."""

    def test_every_dense_spec_field_is_classified(self):
        _assert_dense_fields_classified(self, "gfx950", Gfx950AttentionDenseSpec)

    def test_untunable_knobs_accept_only_their_default(self):
        defaults = {
            f.name: f.default for f in dataclasses.fields(Gfx950AttentionDenseSpec)
        }
        shape = dict(
            batch=1,
            seqlen_q=512,
            seqlen_kv=512,
            num_query_heads=8,
            num_kv_heads=1,
            head_size=128,
        )
        for name in DENSE_UNTUNABLE_KNOBS["gfx950"]:
            with self.subTest(knob=name):
                with self.assertRaises(ValueError):
                    Gfx950AttentionDenseSpec(**shape, **{name: defaults[name] + 1})

    def test_axis_choices_never_restate_a_field_default(self):
        _assert_axes_never_restate_defaults(self, "gfx950", Gfx950AttentionDenseSpec)

    def test_production_varies_every_declared_knob(self):
        changed = _production_changed_fields(
            (_dense_request(), _dense_request(hdim_q=64, hdim_v=64))
        )
        missing = _dense_swept_fields() - changed
        self.assertFalse(missing, sorted(missing))

    def test_production_specs_are_legal_distinct_and_start_at_the_shipped_spec(self):
        req = _dense_request()
        grouped = _by_candidate(_dense_combos(req))
        self.assertEqual(len(grouped), 4, sorted(grouped))
        for name, (candidate, specs) in grouped.items():
            with self.subTest(candidate=name):
                probe = replace(
                    req, algorithm=candidate.algorithm, spec_id=candidate.spec_id
                )
                self.assertEqual(specs[0], candidate.select_spec(probe))
                names = [spec.kernel_name() for spec in specs]
                self.assertEqual(len(names), len(set(names)))
                self.assertEqual(len({s.tuning_id for s in specs}), len(specs))
                for spec in specs:
                    self.assertEqual(spec.path, "dense")
                    ok, why = supports_attention_dense(spec.kernel_spec, arch="gfx950")
                    self.assertTrue(ok, (spec.kernel_name(), why))

    def test_production_gives_each_query_tile_its_own_pass(self):
        """``block_m`` is crossed with the other knobs, so the 128-row tile
        gets the same one-knob-at-a-time coverage as the default tile."""
        grouped = _by_candidate(_dense_combos(_dense_request()))
        for name, (_c, specs) in grouped.items():
            with self.subTest(candidate=name):
                by_tile = {}
                for spec in specs:
                    if spec.kernel_spec.block_n == 64:
                        by_tile.setdefault(spec.kernel_spec.block_m, set()).update(
                            set(dict(spec.knobs)) - {"block_m"}
                        )
                self.assertEqual(set(by_tile), {128, 256})
                self.assertTrue(by_tile[256])
                self.assertEqual(by_tile[128], by_tile[256])

    def test_causal_only_knobs_are_not_offered_without_causal(self):
        changed = set()
        req = _dense_request(mask_type=0)
        for _candidate, specs in _by_candidate(_dense_combos(req)).values():
            for spec in specs[1:]:
                changed |= _changed_fields(spec, specs[0])
        self.assertTrue(changed)
        self.assertNotIn("causal_diag_split", changed)
        self.assertNotIn("interleave", changed)

    def test_num_persistent_policies_reach_every_persistent_decode(self):
        grouped = _by_candidate(_dense_combos(_dense_request()))
        _candidate, specs = grouped["attention_gfx950_dense_persist"]
        kernels = [spec.kernel_spec for spec in specs]
        self.assertEqual(
            {k.resolved_persist_decode for k in kernels},
            Gfx950AttentionDenseSpec.supported_persist_decodes() - {"auto"},
        )
        swept_counts = {k.num_persistent for k in kernels}
        for policy in ("gqa_pair", "gqa_pair_2phase", "0.75x", "1.25x", "2x"):
            self.assertIn(
                resolve_dense_num_persistent(kernels[0], policy), swept_counts
            )

    def test_redundant_settings_are_pruned(self):
        """A setting that compiles to the default is dropped by
        canonicalization, so it can never mint a second id."""
        req, spec_id = _dense_request(), "gfx950_dense_grid"
        default = attention_tuning_spec(req, spec_id)
        base = default.kernel_spec

        def canonical(**knobs):
            return dict(tuning_spec_with_knobs(req, spec_id, knobs).knobs)

        restated = (
            dict(pv_loop_order=base.resolved_pv_loop_order()),
            dict(exp_per_pv_step=base.resolved_exp_per_pv_step()),
            dict(iglp_mode=base.resolved_iglp_mode()),
            dict(interleave=True),  # the grid body never reads it
            dict(persist_decode="hkv_major"),
            dict(block_m=base.block_m, block_n=base.block_n),
        )
        for knobs in restated:
            with self.subTest(**knobs):
                self.assertEqual(canonical(**knobs), {})
        inert_partner = (
            (
                dict(lazy_rescale=False, lazy_rescale_threshold=4.0),
                "lazy_rescale_threshold",
            ),
            (
                dict(pv_sched_fence=False, pv_sched_fence_mask=0x008),
                "pv_sched_fence_mask",
            ),
            (
                dict(pv_sched_group_template=False, pv_sched_group_ds_read=4),
                "pv_sched_group_ds_read",
            ),
        )
        for knobs, inert in inert_partner:
            with self.subTest(**knobs):
                self.assertNotIn(inert, canonical(**knobs))
        self.assertEqual(
            canonical(pv_loop_order="k_major"), {"pv_loop_order": "k_major"}
        )
        self.assertEqual(canonical(lazy_rescale=False), {"lazy_rescale": False})

    def test_full_stream_and_samples_are_distinct_and_reproducible(self):
        req = _dense_request()
        streamed = _dense_combos(req, level="full", limit=300)
        names = [spec.kernel_name() for _candidate, spec in streamed]
        self.assertEqual(len(names), len(set(names)))

        def sampled(seed):
            return [
                (c.name, s.kernel_name())
                for c, s in _dense_combos(
                    req, level="full", tuning_sample=16, seed=seed
                )
            ]

        first = sampled(3)
        self.assertEqual(first, sampled(3))
        self.assertNotEqual(first, sampled(4))
        self.assertEqual(len(first), len(set(first)))
        for name, (_c, specs) in _by_candidate(
            _dense_combos(req, level="full", tuning_sample=16, seed=3)
        ).items():
            with self.subTest(candidate=name):
                self.assertEqual(len(specs), 16)

    def test_tuning_ids_replay_through_dispatch(self):
        """A dense config is served by pinning ``spec_id`` + tuning id, like a
        unified tuning geometry; ``auto`` is the candidate's default spec."""
        req = _dense_request()
        spec_id = "gfx950_dense_persist_widedma"
        grouped = _by_candidate(_dense_combos(req))
        _c, specs = grouped["attention_gfx950_dense_persist_widedma"]
        self.assertEqual(attention_tuning_spec(req, spec_id), specs[0])
        for spec in specs[:: max(1, len(specs) // 8)]:
            with self.subTest(tuning_id=spec.tuning_id):
                self.assertEqual(
                    attention_tuning_spec(req, spec_id, spec.tuning_id), spec
                )
        wpe = {s.kernel_spec.waves_per_eu for s in specs}
        self.assertGreater(len(wpe), 1)  # WPE is a knob, not a request field
        tiles = {s.kernel_spec.block_m for s in specs}
        self.assertEqual(tiles, {128, 256})  # so is the tile

    def test_unpinned_requests_never_select_a_dense_candidate(self):
        for algorithm in ("auto", DENSE_GRID_ALGORITHM, DENSE_PERSIST_ALGORITHM):
            with self.subTest(algorithm=algorithm):
                req = _dense_request(algorithm=algorithm)
                if algorithm == "auto":
                    self.assertEqual(
                        dispatch_attention(req).candidate.algorithm, "unified_2d"
                    )
                else:
                    with self.assertRaises(ValueError):
                        dispatch_attention(req)


def _gfx942_request(**kw):
    base = dict(arch="gfx942", dtype="fp16")
    base.update(kw)
    return _dense_request(**base)


def _gfx942_specs(req, level="production", limit=0, **kw):
    """The tuned ``gfx942_dense`` candidate's specs; the qbminor variant fixes
    the grid and is covered in test_gfx942_dense_wiring.py."""
    specs = (
        spec
        for candidate, spec in iter_registered_attention_combos(
            req,
            candidate_prefix="attention_gfx942_dense",
            sweep_level=level,
            **kw,
        )
        if candidate.name == "attention_gfx942_dense"
    )
    return list(islice(specs, limit) if limit else specs)


def gfx942_dense_spec(req):
    return attention_tuning_spec(req, "gfx942_dense").kernel_spec


class TestGfx942DenseTuningSpace(unittest.TestCase):
    """The gfx942 dense kernel's knobs on the same machinery. On the tuned
    candidate persistence is a knob alongside the tile."""

    def test_every_dense_spec_field_is_classified(self):
        _assert_dense_fields_classified(self, "gfx942", Gfx942AttentionDenseSpec)

    def test_axis_choices_never_restate_a_field_default(self):
        _assert_axes_never_restate_defaults(self, "gfx942", Gfx942AttentionDenseSpec)

    def test_untunable_knobs_have_nothing_to_sweep(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm
        from kernels.gfx942.attention_dense import build_attention_dense

        # These pipeline knobs are tunable now, not classified as untunable.
        self.assertEqual(DENSE_UNTUNABLE_KNOBS["gfx942"], frozenset({"lazy_rescale"}))
        base = gfx942_dense_spec(_gfx942_request())

        def ir(spec):
            kernel = build_attention_dense(spec, arch="gfx942")
            return lower_kernel_to_llvm(kernel, arch="gfx942").replace(
                kernel.name, "@k"
            )

        flipped = replace(base, lazy_rescale=not base.lazy_rescale)
        self.assertEqual(ir(flipped), ir(base), "lazy_rescale reached gfx942 IR")

    def test_production_varies_every_declared_knob(self):
        changed = _production_changed_fields(
            (
                _gfx942_request(),
                _gfx942_request(seqlen_q=8192, seqlen_k=8192),
                _gfx942_request(
                    dtype="bf16", hdim_q=64, hdim_v=64, nhead_q=8, nhead_k=1
                ),
                _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128),
                # A wide sliding window keeps the default geometry, so the
                # window-only knobs are swept from their defaults.
                _gfx942_request(sliding_window=512),
            )
        )
        # qk_lookahead needs KDB, VPF, the diagonal split, lds_row_pad 0,
        # block_m 256 and the xcd_local decode together, more than the one
        # prerequisite a production point pairs; the full sweep and an
        # explicit knob pin reach it.
        missing = _dense_swept_fields("gfx942") - changed - {"qk_lookahead"}
        self.assertFalse(missing, sorted(missing))

    def test_bf16_cfvst_kdb_vpf_sweep_and_explicit_selection(self):
        req = _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128)
        default = attention_tuning_spec(req, "gfx942_dense")
        base = default.kernel_spec

        # New tuning choices must not alter the default kernel spec.
        self.assertIsNone(base.use_cfvst)
        self.assertTrue(base.resolved_use_cfvst())
        self.assertEqual(base.lds_num_buffers, 1)
        self.assertFalse(base.v_reg_prefetch)

        # Production-level tuning stays one knob at a time on the default
        # CFVST body.
        specs = _gfx942_specs(req, level="production")
        modes = {
            (
                spec.kernel_spec.resolved_use_cfvst(),
                spec.kernel_spec.lds_num_buffers,
                spec.kernel_spec.v_reg_prefetch,
            )
            for spec in specs
        }
        for expected in (
            (True, 1, False),  # default
            (False, 1, False),  # CFVST off
            (True, 2, False),  # KDB
            (True, 1, True),  # VPF
        ):
            self.assertIn(expected, modes)
        self.assertNotIn((True, 2, True), modes)

        # Explicit tuning pins can opt into every legal independent mode,
        # including the combined mode outside the curated production sweep.
        choices = (
            {"lds_num_buffers": 2},
            {"v_reg_prefetch": True},
            {"lds_num_buffers": 2, "v_reg_prefetch": True},
        )
        for knobs in choices:
            with self.subTest(knobs=knobs):
                selected = tuning_spec_with_knobs(req, "gfx942_dense", knobs)
                spec = selected.kernel_spec
                self.assertTrue(spec.resolved_use_cfvst())
                self.assertEqual(spec.lds_num_buffers, knobs.get("lds_num_buffers", 1))
                self.assertEqual(
                    spec.v_reg_prefetch, knobs.get("v_reg_prefetch", False)
                )
                # Bare IDs are searchable only in the production sweep.
                # Full-only IDs need their explicit knobs for replay.
                if not (spec.lds_num_buffers == 2 and spec.v_reg_prefetch):
                    replayed = attention_tuning_spec(
                        req, "gfx942_dense", selected.tuning_id
                    )
                    self.assertEqual(replayed, selected)

        fp16_req = _gfx942_request(dtype="fp16")
        for knob in ({"lds_num_buffers": 2}, {"v_reg_prefetch": True}):
            with self.subTest(rejected=knob):
                with self.assertRaises(ValueError):
                    tuning_spec_with_knobs(fp16_req, "gfx942_dense", knob)

    def test_ids_recorded_before_v_reg_prefetch_are_refused(self):
        """The tuning-id migration. Adding the defaulted v_reg_prefetch field
        (default False; lds_num_buffers keeps its default 1) adds one entry to the
        gfx942 dense defaults fingerprint, so every gfx942_dense config_key changes.
        An id recorded before the field existed is refused, never silently rebuilt,
        and its knobs re-canonicalize to the current id."""
        from dispatch.attention import dense_rules, gfx942_dense

        req = _gfx942_request(dtype="bf16", seqlen_q=4096, seqlen_k=4096)
        current = gfx942_dense._make_gfx942_attention_dense_candidate()
        shipped = current.select_spec(
            replace(req, algorithm=current.algorithm, spec_id="gfx942_dense")
        )
        self.assertEqual(shipped.kernel_spec.lds_num_buffers, 1)
        self.assertFalse(shipped.kernel_spec.v_reg_prefetch)

        real_defaults = dense_rules._dense_defaults

        def defaults_without_v_reg_prefetch(base, recorded):
            return tuple(
                (name, value)
                for name, value in real_defaults(base, recorded)
                if name != "v_reg_prefetch"
            )

        for knobs in ({}, {"pv_priority": 2}):
            with self.subTest(knobs=knobs):
                # Record the id as the fingerprint stood before the field existed.
                with mock.patch.object(
                    dense_rules, "_dense_defaults", defaults_without_v_reg_prefetch
                ):
                    old = gfx942_dense._make_gfx942_attention_dense_candidate()
                    pin = replace(
                        req,
                        algorithm=old.algorithm,
                        spec_id="gfx942_dense",
                        tuning_knobs=knobs,
                    )
                    stored = old.select_spec(pin)
                fresh = tuning_spec_with_knobs(req, "gfx942_dense", knobs)
                self.assertNotEqual(stored.config_key, fresh.config_key)
                self.assertEqual(stored.kernel_spec, fresh.kernel_spec)
                pin = replace(
                    pin, tuning_id=stored.tuning_id, tuning_knobs=stored.knobs
                )
                ok, why = current.admits(pin)
                self.assertFalse(ok)
                self.assertIn("defaults they are relative to", why)
                self.assertIn(stored.tuning_id, why)
                self.assertIn(fresh.tuning_id, why)

    def test_default_off_qk_lookahead_keeps_pre_field_ids(self):
        """qk_lookahead=False stays out of _dense_defaults and
        attention_dense_cache_key (DEFAULT_OFF_DENSE_OPTIONS), so each gfx942 dense
        tuning_id and spec_hash is the value it had before the field existed;
        qk_lookahead=True enters the cache key."""
        from dispatch.attention import gfx942_dense
        from dispatch.attention.dense_rules import _dense_defaults
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        req = _gfx942_request(dtype="bf16", seqlen_q=4096, seqlen_k=4096)
        current = gfx942_dense._make_gfx942_attention_dense_candidate()
        # Recorded on the tree before qk_lookahead existed.
        pre_field = (
            ("gfx942_dense", "dense_wpe2@97efb6b0becd94ce", "e9547e8c2e02d3dd"),
            (
                "gfx942_dense_qbminor",
                "qbminor_wpe2@0e7770ce2f507d66",
                "d3ee1355cc3f9d45",
            ),
            (
                "gfx942_dense_persist_aot",
                "persist_aot_wpe2@8ce457f8c40aa5ab",
                "266ad3821685fdcc",
            ),
        )
        for spec_id, want_tid, want_hash in pre_field:
            with self.subTest(spec_id=spec_id):
                tuning = attention_tuning_spec(req, spec_id)
                self.assertFalse(tuning.kernel_spec.qk_lookahead)
                dispatched = dispatch_attention(
                    replace(req, algorithm=current.algorithm, spec_id=spec_id)
                )
                self.assertEqual(tuning.tuning_id, want_tid)
                self.assertEqual(dispatched.kernel_id.spec_hash, want_hash)
                defaults = dict(_dense_defaults(tuning.kernel_spec, frozenset()))
                self.assertNotIn("qk_lookahead", defaults)
                key_names = {
                    name
                    for name, _ in attention_dense_cache_key(
                        tuning.kernel_spec, arch="gfx942"
                    )[2]
                }
                self.assertNotIn("qk_lookahead", key_names)
        base = attention_tuning_spec(req, "gfx942_dense").kernel_spec
        on = replace(base, qk_lookahead=True)
        self.assertIn(
            "qk_lookahead",
            {name for name, _ in attention_dense_cache_key(on, arch="gfx942")[2]},
        )

    def test_diag_split_keeps_bf16_cfvst_axes_reachable(self):
        """A diagonal-split base keeps the CFVST axes the kernel accepts."""
        req = _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128)
        base = attention_tuning_spec(req, "gfx942_dense").kernel_spec
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                split = replace(base, persistent=persistent, causal_diag_split=True)
                axes = {axis.name for axis in dense_axes_for(split, "gfx942")}
                self.assertTrue({"use_cfvst", "use_v_swizzle", "v_row_pad"} <= axes)
                selected = tuning_spec_with_knobs(
                    req,
                    "gfx942_dense",
                    {
                        "persistent": persistent,
                        "causal_diag_split": True,
                        "use_cfvst": True,
                    },
                )
                ok, why = supports_gfx942(selected.kernel_spec, arch="gfx942")
                self.assertTrue(ok, why)
                self.assertTrue(selected.kernel_spec.causal_diag_split)
                self.assertTrue(selected.kernel_spec.resolved_use_cfvst())

    def test_nonpersistent_bf16_cfvst_remains_a_legal_explicit_pin(self):
        """The new persistent gate applies to KDB/VPF, not CFVST on its own."""
        req = _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128)
        choice = tuning_spec_with_knobs(
            req, "gfx942_dense", {"persistent": False, "use_cfvst": True}
        )
        kernel = choice.kernel_spec
        self.assertFalse(kernel.persistent)
        self.assertTrue(kernel.resolved_use_cfvst())
        self.assertEqual(kernel.lds_num_buffers, 1)
        self.assertFalse(kernel.v_reg_prefetch)
        ok, why = supports_gfx942(kernel, arch="gfx942")
        self.assertTrue(ok, why)

    def test_pipeline_tuning_pins_reject_out_of_scope_modes(self):
        """Tuning must not advertise configurations that the kernel gate rejects.

        Exercise the real public pinning path, including combinations with the
        prerequisite CFVST explicitly enabled or turned off.
        """
        bf16 = _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128)
        fp16 = _gfx942_request(dtype="fp16", hdim_q=128, hdim_v=128)
        modes = (
            {"lds_num_buffers": 2},
            {"v_reg_prefetch": True},
            {"lds_num_buffers": 2, "v_reg_prefetch": True},
        )
        invalid = (
            [
                # BF16 D128: the prerequisite CFVST and persistent grid are both required.
                (bf16, {"persistent": False, "use_cfvst": True, **mode})
                for mode in modes
            ]
            + [(bf16, {"use_cfvst": False, **mode}) for mode in modes]  # No CFVST.
            + [(fp16, {"use_cfvst": True, **mode}) for mode in modes]
            + [(bf16, {"use_cfvst": True, "block_n": 32, **mode}) for mode in modes]
            + [
                (
                    _gfx942_request(
                        dtype="bf16", hdim_q=128, hdim_v=128, sliding_window=128
                    ),
                    {"use_cfvst": True, **mode},
                )
                for mode in modes
            ]
            + [
                (
                    _gfx942_request(
                        dtype="bf16", hdim_q=128, hdim_v=128, use_sinks=True
                    ),
                    {"use_cfvst": True, **mode},
                )
                for mode in modes
            ]
            + [
                (
                    _gfx942_request(dtype="bf16", hdim_q=128, hdim_v=128, mask_type=0),
                    {"use_cfvst": True, **mode},
                )
                for mode in modes
            ]
        )
        for req, knobs in invalid:
            with self.subTest(dtype=req.dtype, mask=req.mask_type, knobs=knobs):
                with self.assertRaises(ValueError):
                    tuning_spec_with_knobs(req, "gfx942_dense", knobs)

    def test_full_pipeline_pad4_dsplit_explicit_pin_replays(self):
        """The measured full optimization is selectable without hand-building a spec.

        The curated production sweep intentionally excludes the combined mode;
        full combination pins still need a stable selection/replay identity.
        """
        req = _gfx942_request(
            dtype="bf16",
            hdim_q=128,
            hdim_v=128,
            seqlen_q=4096,
            seqlen_k=4096,
            batch=1,
            nhead_q=32,
            nhead_k=8,
        )
        knobs = {
            "lds_num_buffers": 2,
            "v_reg_prefetch": True,
            "lds_row_pad": 4,
            "causal_diag_split": True,
        }
        selected = tuning_spec_with_knobs(req, "gfx942_dense", knobs)
        spec = selected.kernel_spec
        self.assertTrue(spec.persistent)
        self.assertEqual(spec.block_n, 64)
        self.assertTrue(spec.resolved_use_cfvst())
        self.assertEqual(spec.lds_num_buffers, 2)
        self.assertTrue(spec.v_reg_prefetch)
        self.assertEqual(spec.lds_row_pad, 4)
        self.assertTrue(spec.causal_diag_split)
        self.assertEqual(spec.resolved_persist_decode, "bt_hkv_minor")
        ok, why = supports_gfx942(spec, arch="gfx942")
        self.assertTrue(ok, why)
        name = selected.kernel_name()
        for marker in ("kdb1", "vpf1", "krowpad4", "dsplit"):
            self.assertIn(marker, name)
        replay = tuning_spec_with_knobs(req, "gfx942_dense", dict(selected.knobs))
        self.assertEqual(replay.kernel_spec, spec)
        self.assertEqual(replay.tuning_id, selected.tuning_id)
        self.assertEqual(replay.kernel_name(), name)

    def test_qk_lookahead_explicit_pin_replays(self):
        """qk_lookahead is reachable as a knob pin on gfx942_dense: the flag, its
        prerequisites and the xcd_local decode it runs on. The pin replays, the
        shipped default leaves it off. The kernel accepts it on every persistent
        decode, but dispatch refuses a pin on any decode but xcd_local (the measured
        pairing), and a pin missing its prerequisites."""
        req = _gfx942_request(
            dtype="bf16",
            hdim_q=128,
            hdim_v=128,
            seqlen_q=4096,
            seqlen_k=4096,
            batch=1,
            nhead_q=32,
            nhead_k=8,
        )
        knobs = {
            "qk_lookahead": True,
            "block_m": 256,
            "lds_num_buffers": 2,
            "v_reg_prefetch": True,
            "causal_diag_split": True,
            "lds_row_pad": 0,
            "persist_decode": "xcd_local",
        }
        selected = tuning_spec_with_knobs(req, "gfx942_dense", knobs)
        spec = selected.kernel_spec
        self.assertTrue(spec.qk_lookahead)
        self.assertTrue(spec.persistent)
        self.assertEqual(spec.resolved_persist_decode, "xcd_local")
        ok, why = supports_gfx942(spec, arch="gfx942")
        self.assertTrue(ok, why)
        name = selected.kernel_name()
        for marker in ("_qkla", "xcdlb"):
            self.assertIn(marker, name)
        replay = tuning_spec_with_knobs(req, "gfx942_dense", dict(selected.knobs))
        self.assertEqual(replay.kernel_spec, spec)
        self.assertEqual(replay.tuning_id, selected.tuning_id)
        self.assertEqual(replay.kernel_name(), name)
        # The shipped default is unchanged.
        self.assertFalse(
            tuning_spec_with_knobs(req, "gfx942_dense", {}).kernel_spec.qk_lookahead
        )
        # On any other decode (auto included) dispatch refuses the pairing; without
        # its prerequisites the kernel refuses it.
        no_decode = {k: v for k, v in knobs.items() if k != "persist_decode"}
        for bad, why in (
            (no_decode, "offers qk_lookahead only with persist_decode='xcd_local'"),
            (
                {**knobs, "persist_decode": "qb_major"},
                "offers qk_lookahead only with persist_decode='xcd_local'",
            ),
            ({"qk_lookahead": True}, "qk_lookahead is built on the KDB/VPF pipeline"),
        ):
            with self.subTest(knobs=sorted(bad.items())):
                with self.assertRaisesRegex(ValueError, why):
                    tuning_spec_with_knobs(req, "gfx942_dense", bad)

    def test_pipeline_axis_values_remain_declared(self):
        """Both independent pipeline levers and their prerequisite remain tunable."""
        axes = {axis.name: axis for axis in tuning_axes("gfx942", "dense")}
        for key, expected in (
            ("use_cfvst", True),
            ("lds_num_buffers", 2),
            ("v_reg_prefetch", True),
        ):
            self.assertIn(key, axes)
            self.assertTrue(
                any((key, expected) in choice for choice in axes[key].choices),
                (key, expected),
            )

    def test_production_specs_are_legal_distinct_and_start_at_the_shipped_spec(self):
        for req in (_gfx942_request(), _gfx942_request(seqlen_q=8192, seqlen_k=8192)):
            specs = _gfx942_specs(req)
            with self.subTest(seqlen=req.seqlen_q):
                self.assertEqual(specs[0].kernel_spec, gfx942_dense_spec(req))
                names = [spec.kernel_name() for spec in specs]
                self.assertEqual(len(names), len(set(names)))
                kernels = [s.kernel_spec for s in specs]
                for spec in kernels:
                    ok, why = supports_gfx942(spec, arch="gfx942")
                    self.assertTrue(ok, (spec.kernel_name(), why))
                self.assertEqual({k.persistent for k in kernels}, {True, False})
                self.assertGreater(len({k.block_m for k in kernels}), 1)

    def test_tuning_ids_replay_through_dispatch(self):
        """Geometry, persistence and decode are knobs of the one candidate,
        reached through its tuning ids rather than request fields."""
        req = _gfx942_request(seqlen_q=8192, seqlen_k=8192)
        specs = _gfx942_specs(req)
        self.assertEqual(attention_tuning_spec(req, "gfx942_dense"), specs[0])
        for spec in specs[:: max(1, len(specs) // 8)]:
            with self.subTest(tuning_id=spec.tuning_id):
                self.assertEqual(
                    attention_tuning_spec(req, "gfx942_dense", spec.tuning_id), spec
                )
        decodes = {s.kernel_spec.persist_decode for s in specs}
        self.assertIn("hkv_major", decodes)

    def test_redundant_settings_are_pruned(self):
        base = gfx942_dense_spec(_gfx942_request())
        d64 = gfx942_dense_spec(
            _gfx942_request(dtype="bf16", hdim_q=64, hdim_v=64, nhead_q=8, nhead_k=1)
        )

        req = _gfx942_request()
        d64_req = _gfx942_request(
            dtype="bf16", hdim_q=64, hdim_v=64, nhead_q=8, nhead_k=1
        )

        def canonical(knobs, r=req):
            return tuning_spec_with_knobs(r, "gfx942_dense", knobs)

        self.assertTrue(base.persistent)  # D128: the default spec is persistent
        redundant = (
            dict(use_cfvst=True),  # the policy already turns it on here
            dict(use_exp2_fast=base.resolved_use_exp2_fast()),
            dict(persistent=base.persistent),  # base-relative no-op
            dict(nonpersist_decode="hq_minor_swz"),  # persistent body ignores it
        )
        default = attention_tuning_spec(req, "gfx942_dense")
        for knobs in redundant:
            with self.subTest(**knobs):
                self.assertEqual(canonical(knobs), default)
        # The grid body ignores the persistent-only knobs.
        grid = dict(persistent=False)
        for knobs in (
            dict(num_persistent=base.num_persistent * 2),
            dict(persist_decode="hkv_major"),
            dict(interleave=True),
        ):
            with self.subTest(grid=knobs):
                self.assertEqual(canonical({**grid, **knobs}), canonical(grid))
        # No cfvst path at D64: the V knobs are out of scope, so dropped, not refused.
        d64_default = attention_tuning_spec(d64_req, "gfx942_dense")
        self.assertEqual(d64_default.kernel_spec, d64)
        for knobs in (dict(v_row_pad=16), dict(use_v_swizzle=False)):
            with self.subTest(d64=knobs):
                self.assertEqual(canonical(knobs, d64_req), d64_default)
        self.assertNotEqual(canonical(dict(use_cfvst=False)), default)
        self.assertNotEqual(canonical(dict(pv_sched_fence_mask=0)), default)
        self.assertNotEqual(canonical(dict(persistent=not base.persistent)), default)

    def test_full_stream_and_samples_are_distinct_and_reproducible(self):
        req = _gfx942_request()
        streamed = _gfx942_specs(req, level="full", limit=300)
        self.assertEqual(
            len({s.kernel_name() for s in streamed}), len(streamed), "duplicates"
        )

        def sampled(seed):
            return [
                s.kernel_name()
                for s in _gfx942_specs(req, level="full", tuning_sample=16, seed=seed)
            ]

        first = sampled(3)
        self.assertEqual(len(first), 16)
        self.assertEqual(first, sampled(3))
        self.assertNotEqual(first, sampled(4))
        self.assertEqual(len(first), len(set(first)))


class TestAutoDispatchUnchanged(unittest.TestCase):
    def test_auto_still_selects_unified_3d_for_decode(self):
        import kernels.common.attention_unified as au

        old = au._RESOLVED_ATTENTION_ARCH
        try:
            au._RESOLVED_ATTENTION_ARCH = "gfx950"
            result = dispatch_attention(_request(seqlen_q=1, seqlen_k=4096))
        finally:
            au._RESOLVED_ATTENTION_ARCH = old
        self.assertEqual(result.candidate.name, "attention_unified_3d")


_PAGED_VARLEN_OVERRIDES = dict(
    paged=True, block_size=16, num_kv_blocks=64, varlen=True, batch=2
)


class TestGfx950ScalarKnobGates(unittest.TestCase):
    """Pin include/exclude sets for scalar_dma_offset and scalar_mask_key."""

    def test_scalar_dma_offset_and_scalar_mask_key_scope_gates(self):
        base = dict(
            batch=1,
            seqlen_q=512,
            seqlen_kv=512,
            num_query_heads=8,
            num_kv_heads=2,
            head_size=128,
            dtype="bf16",
            causal=False,
        )
        # Each row: (label, spec overrides, want scalar_dma_offset, want scalar_mask_key).
        # scalar_dma_offset: admits standard + varlen; excludes wide_lds_dma, paged, fp8e4m3.
        # scalar_mask_key: excludes plain aligned non-causal; admits causal, SWA, ragged.
        # Its mask skips the KV-tail clamp of top-left causal paged varlen.
        cases = (
            ("aligned_noncausal", {}, True, False),
            ("varlen", {"varlen": True, "batch": 2, "causal": True}, True, True),
            (
                "wide_lds_dma",
                {"persistent": True, "num_persistent": 256, "wide_lds_dma": True},
                False,
                False,
            ),
            (
                "paged",
                {"paged": True, "block_size": 16, "num_kv_blocks": 64, "causal": True},
                False,
                True,
            ),
            (
                "paged_varlen_top_left",
                {**_PAGED_VARLEN_OVERRIDES, "causal": True},
                False,
                False,
            ),
            (
                "paged_varlen_bottom_right",
                {
                    **_PAGED_VARLEN_OVERRIDES,
                    "causal": True,
                    "causal_bottom_right": True,
                },
                False,
                True,
            ),
            ("fp8e4m3", {"kv_storage_dtype": "fp8e4m3"}, False, False),
            ("causal", {"causal": True}, True, True),
            ("sliding_window", {"sliding_window": 256}, True, True),
            ("ragged", {"seqlen_q": 500, "seqlen_kv": 500, "ragged": True}, True, True),
        )
        for label, overrides, want_dma, want_mask in cases:
            with self.subTest(case=label):
                spec = Gfx950AttentionDenseSpec(**{**base, **overrides})
                axes = {axis.name for axis in dense_axes_for(spec, "gfx950")}
                self.assertEqual("scalar_dma_offset" in axes, want_dma)
                self.assertEqual("scalar_mask_key" in axes, want_mask)

    def test_dispatch_attention_pinned_tuning_id_resolves_scalar_knobs(self):
        req = _dense_request()
        for algorithm, spec_id in (
            (DENSE_GRID_ALGORITHM, "gfx950_dense_grid"),
            (DENSE_PERSIST_ALGORITHM, "gfx950_dense_persist"),
        ):
            base_res = dispatch_attention(
                replace(req, algorithm=algorithm, spec_id=spec_id)
            )
            base_ks = base_res.spec.kernel_spec
            self.assertIsInstance(base_ks, Gfx950AttentionDenseSpec)
            self.assertFalse(base_ks.scalar_dma_offset)
            self.assertFalse(base_ks.scalar_mask_key)
            for knobs, use_tuning_knobs in (
                ({"scalar_dma_offset": True}, False),
                ({"scalar_mask_key": True}, False),
                ({"scalar_dma_offset": True, "scalar_mask_key": True}, True),
            ):
                with self.subTest(spec_id=spec_id, **knobs):
                    expected_tuning = tuning_spec_with_knobs(req, spec_id, knobs)
                    expected_ks = replace(base_ks, **knobs)
                    pin_kw = {"tuning_id": expected_tuning.tuning_id}
                    if use_tuning_knobs:
                        pin_kw["tuning_knobs"] = expected_tuning.knobs
                    dispatched = dispatch_attention(
                        replace(req, algorithm=algorithm, spec_id=spec_id, **pin_kw)
                    )
                    self.assertEqual(dispatched.spec, expected_tuning)
                    self.assertEqual(dispatched.spec.kernel_spec, expected_ks)
                    self.assertNotEqual(
                        dispatched.spec.kernel_name(), base_res.spec.kernel_name()
                    )

    def test_default_off_scalar_knobs_preserve_pre_pr_tuning_id_and_spec_hash(self):
        """Default-off scalar_dma_offset and scalar_mask_key must stay omitted
        from _dense_defaults and attention_dense_cache_key while False, keeping
        each pinned gfx950 dense tuning_id and spec_hash the value the spec had
        before the two options existed."""
        from dispatch.attention.common import DEFAULT_OFF_DENSE_OPTIONS
        from dispatch.attention.dense_rules import _dense_defaults
        from kernels.common.attention_dense_spec import attention_dense_cache_key

        self.assertEqual(
            DEFAULT_OFF_DENSE_OPTIONS,
            ("scalar_dma_offset", "scalar_mask_key", "qk_lookahead"),
        )
        # The gfx950 spec fields among them (qk_lookahead is gfx942's).
        gfx950_options = ("scalar_dma_offset", "scalar_mask_key")
        pre_pr_pins = (
            (
                "gfx950_dense_grid",
                DENSE_GRID_ALGORITHM,
                dict(
                    batch=1,
                    nhead_q=32,
                    nhead_k=8,
                    seqlen_q=512,
                    seqlen_k=512,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx950",
                    mask_type=1,
                    dtype="bf16",
                ),
                "grid_wpe2@5a4aef08d6dce69b",
                "5d5ecdd4d3a07e9b",
            ),
            (
                "gfx950_dense_grid",
                DENSE_GRID_ALGORITHM,
                dict(
                    batch=2,
                    nhead_q=16,
                    nhead_k=4,
                    seqlen_q=512,
                    seqlen_k=512,
                    hdim_q=64,
                    hdim_v=64,
                    arch="gfx950",
                    mask_type=1,
                    dtype="fp16",
                ),
                "grid_wpe2@5a4aef08d6dce69b",
                "335853429accf232",
            ),
            (
                "gfx950_dense_persist",
                DENSE_PERSIST_ALGORITHM,
                dict(
                    batch=1,
                    nhead_q=32,
                    nhead_k=8,
                    seqlen_q=512,
                    seqlen_k=512,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx950",
                    mask_type=1,
                    dtype="bf16",
                ),
                "persist_wpe2@fb762cc1cf0d9959",
                "cc4d718a014501a5",
            ),
            (
                "gfx950_dense_persist_widedma",
                DENSE_PERSIST_ALGORITHM,
                dict(
                    batch=1,
                    nhead_q=16,
                    nhead_k=16,
                    seqlen_q=512,
                    seqlen_k=512,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx950",
                    mask_type=1,
                    dtype="fp16",
                ),
                "persist_widedma_wpe2@c3c60c00cfa3c95d",
                "9f925ebf21d93e2c",
            ),
            (
                "gfx950_dense_qbminor",
                DENSE_GRID_ALGORITHM,
                dict(
                    batch=1,
                    nhead_q=32,
                    nhead_k=8,
                    seqlen_q=512,
                    seqlen_k=512,
                    hdim_q=128,
                    hdim_v=128,
                    arch="gfx950",
                    mask_type=1,
                    dtype="bf16",
                ),
                "qbminor_wpe2@3a9bb604cee3ebb2",
                "c772fd3d94964a80",
            ),
        )
        for spec_id, algorithm, req_kw, want_tid, want_hash in pre_pr_pins:
            with self.subTest(spec_id=spec_id, dtype=req_kw["dtype"]):
                req = AttentionRequest(**req_kw)
                tuning = attention_tuning_spec(req, spec_id)
                dispatched = dispatch_attention(
                    replace(req, algorithm=algorithm, spec_id=spec_id)
                )
                self.assertEqual(tuning.tuning_id, want_tid)
                self.assertEqual(dispatched.kernel_id.spec_hash, want_hash)
                default_names = {
                    name for name, _ in _dense_defaults(tuning.kernel_spec, frozenset())
                }
                key_names = {
                    name
                    for name, _ in attention_dense_cache_key(
                        tuning.kernel_spec, arch="gfx950"
                    )[2]
                }
                for opt in DEFAULT_OFF_DENSE_OPTIONS:
                    self.assertNotIn(opt, default_names)
                    self.assertNotIn(opt, key_names)

        # Turning either option True must split cache_key, tuning_id, and spec_hash.
        req = AttentionRequest(
            batch=1,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=512,
            seqlen_k=512,
            hdim_q=128,
            hdim_v=128,
            arch="gfx950",
            mask_type=1,
            dtype="bf16",
        )
        base = dispatch_attention(
            replace(req, algorithm=DENSE_GRID_ALGORITHM, spec_id="gfx950_dense_grid")
        )
        for opt in gfx950_options:
            with self.subTest(enabled=opt):
                on_tuning = tuning_spec_with_knobs(
                    req, "gfx950_dense_grid", {opt: True}
                )
                on_disp = dispatch_attention(
                    replace(
                        req,
                        algorithm=DENSE_GRID_ALGORITHM,
                        spec_id="gfx950_dense_grid",
                        tuning_id=on_tuning.tuning_id,
                    )
                )
                self.assertNotEqual(on_tuning.tuning_id, base.spec.tuning_id)
                self.assertNotEqual(
                    on_disp.kernel_id.spec_hash, base.kernel_id.spec_hash
                )
                self.assertNotEqual(
                    attention_dense_cache_key(on_tuning.kernel_spec, arch="gfx950"),
                    attention_dense_cache_key(base.spec.kernel_spec, arch="gfx950"),
                )


if __name__ == "__main__":
    unittest.main()
