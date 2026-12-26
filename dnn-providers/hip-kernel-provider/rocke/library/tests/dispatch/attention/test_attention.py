# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Path-selection + coverage tests for the attention dispatcher family."""

from __future__ import annotations

import unittest
from dataclasses import replace
from fractions import Fraction

from rocke.tests.bool_flags import bool_flag_refusal

from dispatch.attention import (
    AttentionMaskType,
    AttentionRequest,
    attention_candidates,
    dispatch_attention,
)
from dispatch.attention.common import ATTENTION_FEATURES

# Frozen map of every registered candidate to the feature set its Capability
# declares. Generated once from the registry; a new candidate (or a features
# edit on an existing one) fails ``test_declared_features_are_frozen`` until it
# is listed here, so a widening like fp8 can never silently reach a path that
# does not implement it.
# ``lse`` is an output feature, not part of ATTENTION_FEATURES: only candidates
# whose kernels write LSE (dense, RDNA WMMA, ``attention_unified_2d``,
# ``attention_unified_3d`` and every unified tuning candidate except the gfx942
# 4-warp GQA one) declare it, so every other candidate must keep declining it.
# ``dropout`` and ``dropout_mask`` follow the same pattern: the gfx942/gfx950 dense candidates,
# ``attention_unified_2d`` and the gfx942/gfx950 tiled 2D tuning candidates
# except the 4-warp GQA and non-transposed 32x32 ones.
# The generated tuning candidates are not in this map; their feature set is
# checked in the tuning-candidate test below.
_GFX950_DENSE_FEATURES = {
    "band",
    "causal",
    "dropout",
    "dropout_mask",
    "full_attention",
    "layout_dense",
    "layout_ragged",
    "lse",
    "sinks",
    "sliding_window",
}
# The additive bias is served by the grid body only.
_GFX950_DENSE_GRID_BODY_FEATURES = _GFX950_DENSE_FEATURES | {
    "attn_bias",
    "causal_bottom_right",
    "layout_paged",
}
# fp8 KV is validated only on the default-order grid variant.
_GFX950_DENSE_GRID_FEATURES = _GFX950_DENSE_GRID_BODY_FEATURES | {"fp8"}
_RDNA_WMMA_FEATURES = {
    "causal",
    "causal_bottom_right",
    "sliding_window",
    "window_bounds",
    "noncausal_window",
    "lse",
    "sinks",
    "fp8",
    "softcap",
    "alibi",
    "qq_bias",
    "window_right",
    "attn_bias",
    "layout_dense",
    "layout_bhsd",
    "layout_ragged",
    "layout_paged",
    "runtime_head_dims",
    "dense_q",
    "seqused_q",
}
EXPECTED_FEATURES = {
    "attention_strided_decode": {
        "strided_kv",
        "layout_dense",
        "layout_bhsd",
        "causal",
        "causal_bottom_right",
        "sliding_window",
    },
    # fp8 KV is on this candidate only, as on gfx950, where it is grid-only.
    # The ingestor-grid gfx942 dense candidates below must keep declining it.
    "attention_gfx942_dense": {
        "attn_bias",
        "causal",
        "causal_bottom_right",
        "fp8",
        "layout_dense",
        "layout_ragged",
        "layout_paged",
        "lse",
        "dropout",
        "dropout_mask",
        "sinks",
        "sliding_window",
    },
    "attention_gfx942_dense_qbminor": {
        "attn_bias",
        "causal",
        "causal_bottom_right",
        "layout_dense",
        "layout_ragged",
        "lse",
        "dropout",
        "dropout_mask",
        "sinks",
        "sliding_window",
    },
    "attention_gfx942_dense_persist_aot": {
        "causal",
        "causal_bottom_right",
        "layout_dense",
        "layout_ragged",
        "lse",
        "dropout",
        "dropout_mask",
        "sinks",
        "sliding_window",
    },
    "attention_gfx942_dense_btminor_aot": {
        "causal",
        "causal_bottom_right",
        "layout_dense",
        "layout_ragged",
        "lse",
        "dropout",
        "dropout_mask",
        "sinks",
        "sliding_window",
    },
    "attention_gfx942_dense_hqswz_aot": {
        "causal",
        "causal_bottom_right",
        "layout_dense",
        "layout_ragged",
        "lse",
        "dropout",
        "dropout_mask",
        "sinks",
        "sliding_window",
    },
    "attention_gfx950_dense_grid": set(_GFX950_DENSE_GRID_FEATURES),
    "attention_gfx950_dense_qbminor": set(_GFX950_DENSE_GRID_BODY_FEATURES),
    "attention_gfx950_dense_persist": set(_GFX950_DENSE_FEATURES),
    "attention_gfx950_dense_persist_widedma": set(_GFX950_DENSE_FEATURES),
    "attention_d256_decode": {"causal", "causal_bottom_right"},
    "attention_gfx1250_wmma": {"causal"},
    "attention_rdna_wmma_prefill": _RDNA_WMMA_FEATURES,
    "attention_rdna_wmma_decode": _RDNA_WMMA_FEATURES,
    # The opt-in tuned RDNA WMMA candidates serve exactly what the auto routes do.
    **{
        f"attention_{arch}_wmma_{kind}": _RDNA_WMMA_FEATURES
        for arch in ("gfx11_generic", "gfx1151", "gfx12_generic", "gfx1201")
        for kind in ("prefill", "decode")
    },
    "attention_gfx942_dense_pipe": {
        "causal",
        "causal_bottom_right",
        "sinks",
        "sliding_window",
    },
    "attention_gfx950_d256": {"causal", "causal_bottom_right"},
    "attention_unified_2d": {
        # Served by the tiled kernels; the tiled gate limits it to gfx950.
        "attn_bias",
        "band",
        "causal",
        "causal_bottom_right",
        "full_attention",
        "fp8",
        "sinks",
        "sliding_window",
        "lse",
        "dropout",
        "dropout_mask",
    },
    "attention_unified_3d": {
        "attn_bias",
        "band",
        "causal",
        "causal_bottom_right",
        "full_attention",
        "fp8",
        "sinks",
        "sliding_window",
        # Both unified paths write LSE (tiled 2D and split-KV).
        "lse",
    },
}

# Request kwargs that turn each attention feature on. Keyed by the vocabulary so
# a feature added to ATTENTION_FEATURES forces an entry here (KeyError until
# listed) rather than inheriting silence.
_ENABLE_FEATURE = {
    "causal": {"mask_type": 1},
    "causal_bottom_right": {"mask_type": AttentionMaskType.BOTTOM_RIGHT_CAUSAL},
    # A window on a causal mask; ``band`` is the non-causal one (NO_MASK + a window).
    "sliding_window": {
        "sliding_window": 256,
        "mask_type": AttentionMaskType.TOP_LEFT_CAUSAL,
    },
    "band": {"sliding_window": 256, "right_bound": 64},
    # No bound on either side; the base case is a causal mask.
    "full_attention": {"mask_type": AttentionMaskType.NO_MASK},
    "sinks": {"use_sinks": True},
    "fp8": {"use_fp8": True},
}

# Features the dispatch spec (hence kernel_name / spec hash) actually encodes.
# ``fp8`` is carried on AttentionSpec; ``sliding_window`` reroutes 3d->2d and
# path is in the name. On gfx950 the mask is encoded too: ``causal`` as the top-left
# ``tl`` token (see ``AttentionSpec.causal_top_left``) and ``band`` as ``rbu`` /
# ``rb<R>`` -- which is what this test's ``causal`` / ``band`` cases exercise.
# ``sinks`` is a PRE-EXISTING gap: the spec is built from (path, head_size,
# block_size, dtype, gqa, use_fp8) only, so toggling sinks does not change
# kernel_name today. That fix belongs on the consumers that key a compile cache
# on kernel_name() and is out of scope here; the gap is frozen below so a future
# fix trips the test instead of passing silently. (On gfx942 / gfx1250 the tiled
# kernels are still unconditionally causal, so NO_MASK keeps the bottom-right name
# there; gfx950 selects a distinct body for it.)
_IDENTITY_ENCODED = {
    "band",
    "causal",
    "causal_bottom_right",
    "full_attention",
    "fp8",
    "sliding_window",
}


def _attn(arch="gfx950", **kw):
    base = dict(
        batch=2,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=512,
        seqlen_k=512,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
    )
    base.update(kw)
    return AttentionRequest(**base)


class _IntegerLike:
    """Minimal graph-frontend integer scalar (``operator.index`` protocol)."""

    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class TestAttentionMaskType(unittest.TestCase):
    def test_public_enum_exports_canonical_ordinals(self):
        import dispatch.attention as attention

        self.assertIs(attention.AttentionMaskType, AttentionMaskType)
        self.assertIn("AttentionMaskType", attention.__all__)
        self.assertEqual(
            [(member.name, member.value) for member in AttentionMaskType],
            [
                ("NO_MASK", 0),
                ("TOP_LEFT_CAUSAL", 1),
                ("BOTTOM_RIGHT_CAUSAL", 2),
                ("SLIDING_WINDOW", 3),
            ],
        )

    def test_enum_and_raw_int_share_normalized_and_request_hash_identity(self):
        enum_req = _attn(mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL)
        int_req = _attn(mask_type=2)

        self.assertEqual(enum_req.normalized(), int_req.normalized())
        self.assertEqual(enum_req.features(), frozenset({"causal"}))
        enum_result = dispatch_attention(enum_req)
        int_result = dispatch_attention(int_req)
        self.assertEqual(enum_result.candidate.name, "attention_unified_2d")
        self.assertEqual(enum_result.candidate.name, int_result.candidate.name)
        self.assertEqual(enum_result.spec, int_result.spec)
        self.assertEqual(
            enum_result.kernel_id.request_hash,
            int_result.kernel_id.request_hash,
        )

    def test_integer_like_exact_ordinals_are_accepted(self):
        for ordinal in range(4):
            with self.subTest(ordinal=ordinal):
                req = _attn(mask_type=_IntegerLike(ordinal))
                self.assertEqual(req.normalized()["mask_type"], ordinal)
                if ordinal == AttentionMaskType.SLIDING_WINDOW:
                    # Valid ordinal, but it names a band: with no bound at all there
                    # is nothing to serve.
                    with self.assertRaisesRegex(ValueError, "names a band"):
                        dispatch_attention(req)
                    dispatch_attention(replace(req, sliding_window=256))
                else:
                    dispatch_attention(req)

    def test_non_integer_and_unknown_ordinals_are_rejected_clearly(self):
        invalid = (
            "2",
            2.0,
            1.5,
            Fraction(2, 1),
            Fraction(3, 2),
            -1,
            4,
        )
        for value in invalid:
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, r"mask_type.*exact integer ordinal"
                ):
                    dispatch_attention(_attn(mask_type=value))


# Every boolean flag of AttentionRequest, listed by hand so a flag that the
# request stops checking (or a new one it does not check) fails the test below.
_REQUEST_BOOL_FLAGS = (
    "use_sinks",
    "window_bottom_right",
    "use_fp8",
    "fp8_fnuz",
    "use_softcap",
    "use_alibi",
    "use_qq_bias",
    "use_attn_bias",
    "emit_lse",
    "runtime_head_dims",
    "dense_q",
    "seqused_q",
    "dropout_mask",
)


class TestAttentionRequestFieldValues(unittest.TestCase):
    """The request refuses, at construction, a flag that is not a real bool and a
    bias dtype that is not one of its exact spellings, instead of coercing them
    where they are read: ``bool("false")`` is True, and ``1 == True`` with the same
    hash, so a later check could be skipped by a selection-cache hit."""

    def test_bool_fields_derived_from_annotations_match_the_flag_list(self):
        from rocke.helpers.spec import annotated_bool_fields

        flags, optional_flags = annotated_bool_fields(AttentionRequest)
        self.assertEqual(sorted(flags), sorted(_REQUEST_BOOL_FLAGS))
        self.assertEqual(optional_flags, ())

    def test_each_flag_refuses_a_non_bool_value(self):
        for flag in _REQUEST_BOOL_FLAGS:
            for bad in ("false", None, 1, 0):
                with self.subTest(flag=flag, value=bad):
                    with self.assertRaises(ValueError) as caught:
                        _attn(**{flag: bad})
                    self.assertEqual(
                        str(caught.exception),
                        bool_flag_refusal(flag, bad, what="AttentionRequest"),
                    )

    def test_a_flag_is_refused_after_the_same_request_with_true_was_selected(self):
        selected = dispatch_attention(_attn(use_sinks=True))
        self.assertIn("sinks", selected.request.features())
        for bad in (1, "true"):
            with self.subTest(value=bad), self.assertRaises(ValueError) as caught:
                dispatch_attention(_attn(use_sinks=bad))
            self.assertEqual(
                str(caught.exception),
                bool_flag_refusal("use_sinks", bad, what="AttentionRequest"),
            )

    def test_attn_bias_dtype_takes_its_exact_spellings_only(self):
        for dtype in ("f32", "q"):
            with self.subTest(dtype=dtype):
                self.assertEqual(_attn(attn_bias_dtype=dtype).attn_bias_dtype, dtype)
        for bad in ("fp32", "F32", " f32 ", "Q", "fp16", "", None):
            with self.subTest(dtype=bad):
                with self.assertRaises(ValueError) as caught:
                    _attn(attn_bias_dtype=bad)
                self.assertEqual(
                    str(caught.exception),
                    f"AttentionRequest rejected - attn_bias_dtype={bad!r}, "
                    "expected one of ('f32', 'q')",
                )

    def test_rdna_bias_kind_is_the_requested_dtype(self):
        from dispatch.attention.gfx1151 import _bias_kind

        self.assertIsNone(_bias_kind(_attn("gfx1151", attn_bias_dtype="f32")))
        for dtype in ("f32", "q"):
            with self.subTest(dtype=dtype):
                request = _attn("gfx1151", use_attn_bias=True, attn_bias_dtype=dtype)
                self.assertEqual(_bias_kind(request), dtype)


class TestAttentionPublicSurface(unittest.TestCase):
    def test_every_all_entry_resolves(self):
        import dispatch.attention as attention

        missing = [n for n in attention.__all__ if not hasattr(attention, n)]
        self.assertEqual(missing, [])
        self.assertEqual(len(attention.__all__), len(set(attention.__all__)))

    def test_star_import_succeeds(self):
        namespace: dict = {}
        exec("from dispatch.attention import *", namespace)
        import dispatch.attention as attention

        for name in attention.__all__:
            self.assertIn(name, namespace)

    def test_all_is_exactly_the_public_api(self):
        # The full ``dispatch.attention.__all__``: a name added to (or dropped
        # from) ``__all__`` fails here until it is listed below, so the public
        # surface only grows on purpose and a module-level helper cannot slip in.
        import dispatch.attention as attention

        self.assertEqual(set(attention.__all__), _ATTENTION_PUBLIC_API)

    def test_all_exports_no_private_name_or_submodule(self):
        import types

        import dispatch.attention as attention

        private = [n for n in attention.__all__ if n.startswith("_")]
        modules = [
            n
            for n in attention.__all__
            if isinstance(getattr(attention, n), types.ModuleType)
        ]
        self.assertEqual(private, [])
        self.assertEqual(modules, [])

    def test_exported_algorithm_names_are_registered(self):
        # Each exported ``*_ALGORITHM`` names a registered candidate, and each
        # ``*_ALGORITHMS`` set holds only such names.
        import dispatch.attention as attention

        registered = {c.algorithm for c in attention.ATTENTION_REGISTRY.candidates()}
        singles = [n for n in attention.__all__ if n.endswith("_ALGORITHM")]
        self.assertTrue(singles)
        for name in singles:
            with self.subTest(name=name):
                self.assertIsInstance(getattr(attention, name), str)
                self.assertIn(getattr(attention, name), registered)
        for name in ("DENSE_ALGORITHMS", "UNIFIED_ALGORITHMS"):
            with self.subTest(name=name):
                self.assertLessEqual(set(getattr(attention, name)), registered)


# The complete public surface of ``dispatch.attention`` (its ``__all__``).
_ATTENTION_PUBLIC_API = frozenset(
    {
        "ATTENTION_ABI_VERSION",
        "ATTENTION_DIM_VOCABULARY",
        "ATTENTION_EXECUTION_REGISTRY",
        "ATTENTION_FEATURES",
        "ATTENTION_REGISTRY",
        "ATTENTION_ROUTE_REGISTRY",
        "AttentionMaskType",
        "AttentionRequest",
        "AttentionSpec",
        "AttentionTuningSpec",
        "D256_DECODE_ALGORITHM",
        "D256_GFX950_ALGORITHM",
        "DENSE_ALGORITHM",
        "DENSE_ALGORITHMS",
        "DENSE_GRID_ALGORITHM",
        "DENSE_PERSIST_ALGORITHM",
        "GFX942_DENSE_PIPE_ALGORITHM",
        "UNIFIED_2D_ALGORITHM",
        "UNIFIED_3D_ALGORITHM",
        "UNIFIED_ALGORITHMS",
        "UNIFIED_BLOCK_SIZES",
        "UNIFIED_HEAD_SIZES",
        "attention_band",
        "attention_candidates",
        "attention_dispatch_result",
        "attention_execution_candidates",
        "attention_problem",
        "attention_sweep_space",
        "attention_tuning_spec",
        "dense_scale_range",
        "dispatch_attention",
        "dispatch_attention_all",
        "dispatch_for_arches",
        "iter_dispatch_attention_all",
        "iter_registered_attention_combos",
        "priority_ranker",
        "registered_attention_combos",
        "tuning_spec_with_knobs",
    }
)


class TestAttentionBottomRightRouting(unittest.TestCase):
    def test_moving_bottom_right_is_a_distinct_request_feature(self):
        moving = _attn(
            seqlen_q=512,
            seqlen_k=1024,
            mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        )
        equal_length = _attn(mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL)

        self.assertEqual(
            moving.features(), frozenset({"causal", "causal_bottom_right"})
        )
        self.assertEqual(equal_length.features(), frozenset({"causal"}))

    def test_bottom_right_auto_preserves_unified_prefill_and_decode(self):
        for sq, sk, path in ((256, 512, "2d"), (1, 8192, "3d")):
            with self.subTest(path=path):
                req = _attn(
                    batch=1,
                    nhead_q=8,
                    nhead_k=1,
                    seqlen_q=sq,
                    seqlen_k=sk,
                    mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
                    num_cus=120,
                )
                result = dispatch_attention(req)
                self.assertEqual(result.candidate.name, f"attention_unified_{path}")
                self.assertEqual(result.spec.path, path)

    def test_bottom_right_still_rejects_top_left_only_standalone_kernels(self):
        for arch, algorithm in (
            ("gfx942", "attention_dense"),
            ("gfx1250", "wmma_attention_fwd"),
        ):
            with self.subTest(arch=arch):
                req = _attn(
                    arch=arch,
                    seqlen_k=1024,
                    mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
                    algorithm=algorithm,
                )
                with self.assertRaises(ValueError):
                    dispatch_attention(req)


class TestAttentionDispatch(unittest.TestCase):
    def test_rejects_unsupported_head_size(self):
        with self.assertRaises(ValueError):
            dispatch_attention(_attn(hdim_q=96, hdim_v=96))

    def test_rejects_unsupported_dtype(self):
        with self.assertRaises(ValueError):
            dispatch_attention(_attn(dtype="fp8"))

    def test_rejects_non_divisible_gqa(self):
        with self.assertRaises(ValueError):
            dispatch_attention(_attn(nhead_q=30, nhead_k=8))

    def test_rejects_unknown_arch(self):
        with self.assertRaises(ValueError):
            dispatch_attention(_attn(arch="gfx000"))

    def test_short_kv_routes_2d(self):
        r = dispatch_attention(_attn(seqlen_q=512, seqlen_k=512))
        self.assertEqual(r.spec.path, "2d")
        self.assertEqual(r.candidate.spec_id, "unified_2d")

    def test_sliding_window_routes_2d(self):
        r = dispatch_attention(
            _attn(
                seqlen_q=128,
                seqlen_k=4096,
                sliding_window=256,
                mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
            )
        )
        self.assertEqual(r.spec.path, "2d")

    def test_long_kv_small_grid_routes_3d(self):
        # decode (q=1) long kv, small grid -> 3d split-KV.
        r = dispatch_attention(
            _attn(batch=1, nhead_q=16, nhead_k=16, seqlen_q=1, seqlen_k=8192)
        )
        self.assertEqual(r.spec.path, "3d")
        self.assertEqual(r.candidate.spec_id, "unified_3d")

    def test_fp8_decode_gfx950_ocp_routes_3d(self):
        # bf16 compute + OCP fp8 K/V decode on gfx950 (OCP-native) -> 3d fp8 path.
        r = dispatch_attention(
            _attn(
                arch="gfx950",
                batch=1,
                nhead_q=16,
                nhead_k=16,
                seqlen_q=1,
                seqlen_k=8192,
                use_fp8=True,
                fp8_fnuz=False,
            )
        )
        self.assertEqual(r.spec.path, "3d")
        self.assertEqual(r.candidate.spec_id, "unified_3d")

    def test_fp8_decode_gfx942_fnuz_routes_3d(self):
        # bf16 compute + fnuz fp8 K/V decode on gfx942 (fnuz-native) -> 3d fp8 path.
        r = dispatch_attention(
            _attn(
                arch="gfx942",
                batch=1,
                nhead_q=16,
                nhead_k=16,
                seqlen_q=1,
                seqlen_k=8192,
                use_fp8=True,
                fp8_fnuz=True,
            )
        )
        self.assertEqual(r.spec.path, "3d")
        self.assertEqual(r.candidate.spec_id, "unified_3d")

    def test_fp8_decode_rejects_format_arch_mismatch(self):
        # OCP fp8 on gfx942 and fnuz fp8 on gfx950 both mis-decode -> no candidate.
        # Match on the "fnuz" reason so the format guard -- not some unrelated
        # future narrowing -- is what has to keep this red.
        for arch, fnuz in (("gfx942", False), ("gfx950", True)):
            with self.assertRaisesRegex(ValueError, "fnuz"):
                dispatch_attention(
                    _attn(
                        arch=arch,
                        batch=1,
                        nhead_q=16,
                        nhead_k=16,
                        seqlen_q=1,
                        seqlen_k=8192,
                        use_fp8=True,
                        fp8_fnuz=fnuz,
                    )
                )

    def test_declared_features_are_frozen(self):
        # A new candidate, or a features edit on an existing one, must be listed
        # in EXPECTED_FEATURES -- it cannot inherit a widened set unnoticed.
        actual = {
            c.name: set(c.capability.supports_features)
            for c in attention_candidates()
            if c.algorithm != "unified_tuning"
        }
        self.assertEqual(actual, EXPECTED_FEATURES)
        tuning = [c for c in attention_candidates() if c.algorithm == "unified_tuning"]
        self.assertTrue(tuning)
        dropout_bodies = ("_u2d_narrow_", "_u2d_transposed")
        for candidate in tuning:
            # Every unified geometry writes LSE except the gfx942 4-warp GQA one;
            # dropout is on the 16x16 and transposed 32x32 tiled 2D bodies, and
            # every gfx950 geometry but the non-transposed 32x32 one takes an
            # additive bias.
            expected = set(ATTENTION_FEATURES) | (
                set() if "_u2d_gfx942_4warp_" in candidate.name else {"lse"}
            )
            if any(body in candidate.name for body in dropout_bodies):
                expected |= {"dropout", "dropout_mask"}
            if candidate.name.startswith("attention_gfx950_") and (
                "_wide32_" not in candidate.name
            ):
                expected.add("attn_bias")
            with self.subTest(candidate=candidate.name):
                self.assertEqual(set(candidate.capability.supports_features), expected)

    def test_feature_changes_spec_identity(self):
        # Derive one case per feature from the vocabulary: toggling a feature the
        # spec encodes must change kernel_name; the frozen sinks gap must not
        # (until the consumer-side fix lands, which will flip it).
        self.assertEqual(set(_ENABLE_FEATURE), set(ATTENTION_FEATURES))
        for feature in sorted(ATTENTION_FEATURES):
            with self.subTest(feature=feature):
                common = dict(
                    batch=1,
                    nhead_q=16,
                    nhead_k=16,
                    seqlen_q=1,
                    seqlen_k=8192,
                )
                base_kw = {}
                if feature == "causal_bottom_right":
                    # Dense kernels bake the diagonal; unified kernels obtain
                    # their shifted diagonal from runtime sequence lengths.
                    common.update(
                        seqlen_q=512,
                        seqlen_k=1024,
                        algorithm="attention_dense_grid",
                        spec_id="gfx950_dense_grid",
                    )
                    base_kw["mask_type"] = AttentionMaskType.TOP_LEFT_CAUSAL
                elif feature in ("sliding_window", "full_attention"):
                    # Same causal mask on the base side: only the feature toggles.
                    base_kw["mask_type"] = AttentionMaskType.TOP_LEFT_CAUSAL
                base = _attn(**common, **base_kw)
                variant = _attn(**common, **_ENABLE_FEATURE[feature])
                base_name = dispatch_attention(base).spec.kernel_name()
                variant_name = dispatch_attention(variant).spec.kernel_name()
                if feature in _IDENTITY_ENCODED:
                    self.assertNotEqual(base_name, variant_name)
                else:
                    self.assertEqual(base_name, variant_name)

    def test_large_grid_routes_2d(self):
        # many seqs/heads -> num_2d > target -> 2d even with long kv.
        r = dispatch_attention(
            _attn(batch=8, nhead_q=32, nhead_k=8, seqlen_q=1024, seqlen_k=1024)
        )
        self.assertEqual(r.spec.path, "2d")

    def test_path_candidates_are_mutually_exclusive(self):
        # Exactly one of (2d, 3d) supports any given problem.
        req = _attn(batch=1, nhead_q=16, nhead_k=16, seqlen_q=1, seqlen_k=8192)
        supported = [c for c in attention_candidates() if c.admits(req)[0]]
        self.assertEqual(len(supported), 1)

    def test_spec_records_dims(self):
        r = dispatch_attention(_attn(hdim_q=64, hdim_v=64, kv_block_size=32))
        self.assertEqual(r.spec.head_size, 64)
        self.assertEqual(r.spec.block_size, 32)

    def test_block_size_coverage(self):
        with self.assertRaises(ValueError):
            dispatch_attention(_attn(kv_block_size=128))  # not in {16,32,64}

    def test_unique_candidate_names(self):
        names = [c.name for c in attention_candidates()]
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
