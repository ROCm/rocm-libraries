# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""``supports_tiled_{2d,3d}_spec``: the spec-first predicates ``hkp_pack`` calls judge
a spec by the fields it carries, not by the wrapped predicate's defaults."""

from __future__ import annotations

import unittest

import kernels.gfx942.attention_tiled_2d as gfx942_2d
import kernels.gfx942.attention_tiled_3d as gfx942_3d
import kernels.gfx950.attention_tiled_2d as gfx950_2d
import kernels.gfx950.attention_tiled_2d_fastkv_regp as fastkv
import kernels.gfx950.attention_tiled_3d as gfx950_3d
import kernels.gfx1250.attention_tiled_2d as gfx1250_2d
import kernels.gfx1250.attention_tiled_3d as gfx1250_3d
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.helpers.attention_band import I32_FAR
from rocke.tests.band_bound_refusals import (
    band_bound_past_i32_far_reason,
    left_or_right_bound_below_minus_one_reason,
)

_PROBLEM = dict(
    block_size=16,
    num_query_heads=8,
    num_kv_heads=1,
    dtype="bf16",
    use_sinks=False,
    sliding_window=0,
    has_softcap=False,
)
# The gfx1250 tiled kernels serve one head size, page size and GQA ratio.
_GFX1250_PROBLEM = dict(
    _PROBLEM, head_size=64, block_size=32, num_query_heads=64, num_kv_heads=8
)
_X8 = dict(use_mfma_32x32x8=True, use_transposed_qk_32x32=True)
_ONE_WARP = dict(num_warps=1, block_m_per_warp=32, tile_size=128)
_FOUR_WARP = dict(num_warps=4, block_m_per_warp=32, tile_size=64)


class TiledSpecWrappers(unittest.TestCase):
    def test_gfx942_2d_forwards_the_lds_sizing_flags(self):
        # Each case fits gfx942's 64 KiB LDS only through the flags it carries.
        cases = (
            (dict(**_FOUR_WARP, **_X8), True),
            (dict(**_ONE_WARP, use_k_single_buffer=True, **_X8), True),
            (
                dict(
                    **_ONE_WARP,
                    use_conflict_free_v_store=True,
                    use_k_sliced_ring=True,
                    **_X8,
                ),
                True,
            ),
            (_FOUR_WARP, False),
            (_ONE_WARP, False),
            (
                dict(
                    **_ONE_WARP,
                    use_k_single_buffer=True,
                    use_conflict_free_v_store=True,
                    **_X8,
                ),
                False,
            ),
        )
        for fields, expected in cases:
            with self.subTest(fields):
                spec = gfx942_2d.UnifiedAttention2DTiledSpec(
                    head_size=128, **_PROBLEM, **fields
                )
                self.assertEqual(gfx942_2d.supports_tiled_2d_spec(spec)[0], expected)

    def test_gfx942_4warp_gqa_wrapper_accepts_the_d256_cohort(self):
        # The spec the dispatcher builds for D256 bf16 GQA 16/2 bs16, which
        # routes to build_gfx942_4warp_gqa; only the use_d256_fast LDS model fits it.
        spec = gfx942_2d.UnifiedAttention2DTiledSpec(
            head_size=256,
            **dict(_PROBLEM, num_query_heads=16, num_kv_heads=2),
            num_warps=1,
            block_m_per_warp=32,
            tile_size=32,
            ring_depth=3,
            k_slice_hd=32,
        )
        self.assertTrue(gfx942_2d.supports_gfx942_4warp_gqa_spec(spec)[0])
        self.assertFalse(gfx942_2d.supports_tiled_2d_spec(spec)[0])

    def test_every_wrapper_judges_head_size(self):
        seg = {"num_segments": 16}
        cases = ((gfx950_2d, "2d", {}), (gfx942_3d, "3d", seg), (gfx950_3d, "3d", seg))
        for module, dim, extra in cases:
            spec_cls = getattr(module, f"UnifiedAttention{dim.upper()}TiledSpec")
            wrapper = getattr(module, f"supports_tiled_{dim}_spec")
            with self.subTest(module.__name__):
                ok = spec_cls(head_size=128, **_PROBLEM, **extra)
                self.assertTrue(wrapper(ok)[0])
                bad = spec_cls(head_size=96, **_PROBLEM, **extra)
                accepted, reason = wrapper(bad)
                self.assertFalse(accepted)
                self.assertIn("head_size", reason)

    def test_every_wrapper_refuses_bad_head_counts_first(self):
        """The name carries the GQA ratio, so a zero or non-dividing head pair is
        refused by the wrapper (not a ZeroDivisionError) and by kernel_name()."""
        seg = {"num_segments": 16}
        cases = (
            (gfx942_2d, "2d", {}),
            (gfx950_2d, "2d", {}),
            (gfx942_3d, "3d", seg),
            (gfx950_3d, "3d", seg),
        )
        heads = (
            ((8, 0), "must be > 0"),
            ((0, 1), "must be > 0"),
            ((8, 3), "divisible"),
        )
        for module, dim, extra in cases:
            spec_cls = getattr(module, f"UnifiedAttention{dim.upper()}TiledSpec")
            wrapper = getattr(module, f"supports_tiled_{dim}_spec")
            for (hq, hkv), reason in heads:
                with self.subTest(module=module.__name__, hq=hq, hkv=hkv):
                    problem = {**_PROBLEM, "num_query_heads": hq, "num_kv_heads": hkv}
                    spec = spec_cls(head_size=128, **problem, **extra)
                    accepted, why = wrapper(spec)
                    self.assertFalse(accepted)
                    self.assertIn(reason, why)
                    with self.assertRaisesRegex(ValueError, reason):
                        spec.kernel_name()

    def test_fastkv_register_p_refuses_bad_head_counts(self):
        spec = gfx950_2d.UnifiedAttention2DTiledSpec(
            head_size=64, **{**_PROBLEM, "num_query_heads": 64, "num_kv_heads": 0}
        )
        accepted, why = fastkv.supports_fastkv_register_p_2d_spec(spec)
        self.assertFalse(accepted)
        self.assertIn("must be > 0", why)

    def test_fastkv_register_p_kwargs_predicate_refuses_gfx942(self):
        """supports_tiled_2d admits gfx942, but the fastKV register-P body is
        gfx950-only; the kwargs predicate must agree with the spec wrapper."""
        kwargs = {
            "head_size": 64,
            "block_size": 32,
            "dtype": "bf16",
            "num_queries_per_kv": 8,
            "use_alibi": False,
            "use_qq_bias": False,
            "use_fp8": False,
            "q_dtype": "bf16",
            "num_query_heads": 64,
            "num_kv_heads": 8,
        }
        self.assertEqual(
            fastkv.supports_fastkv_register_p_2d(**kwargs, arch="gfx950"),
            (True, "supported"),
        )
        accepted, why = fastkv.supports_fastkv_register_p_2d(**kwargs, arch="gfx942")
        self.assertFalse(accepted)
        self.assertIn("gfx950 kernel", why)

    def test_band_bounds_capped_below_i32_far(self):
        """A right bound or window >= 2**30 is past every key and overflows the i32
        band arithmetic (q + right_bound, the window literal), so the problem and
        the gfx950 tiled specs refuse either, and the gfx942 and gfx1250 tiled
        specs their window; the unbounded spelling and I32_FAR - 1 stay
        accepted, and a right bound below -1 is refused."""
        makers = {
            "problem": lambda **band: UnifiedAttentionProblem(
                total_q=1,
                num_seqs=1,
                num_query_heads=8,
                num_kv_heads=1,
                head_size=128,
                block_size=16,
                max_seqlen_q=1,
                max_seqlen_k=16,
                dtype="bf16",
                **band,
            ),
            "2d": lambda **band: gfx950_2d.UnifiedAttention2DTiledSpec(
                head_size=128, **{**_PROBLEM, **band}
            ),
            "3d": lambda **band: gfx950_3d.UnifiedAttention3DTiledSpec(
                head_size=128, **{**_PROBLEM, **band}, num_segments=16
            ),
        }
        bounds = (
            ("right_bound", "-1 for unbounded", -1),
            ("sliding_window", "0 for no window", 0),
        )
        # The gfx942 and gfx1250 tiled specs have no right bound; only their
        # window is capped.
        window_only = {
            "gfx942 2d": lambda **band: gfx942_2d.UnifiedAttention2DTiledSpec(
                head_size=128, **{**_PROBLEM, **band}
            ),
            "gfx942 3d": lambda **band: gfx942_3d.UnifiedAttention3DTiledSpec(
                head_size=128, **{**_PROBLEM, **band}, num_segments=16
            ),
            "gfx1250 2d": lambda **band: gfx1250_2d.UnifiedAttention2DTiledSpec(
                **{**_GFX1250_PROBLEM, **band}
            ),
            "gfx1250 3d": lambda **band: gfx1250_3d.UnifiedAttention3DTiledSpec(
                **{**_GFX1250_PROBLEM, **band}, num_segments=16
            ),
        }
        cases = [(name, make, bounds) for name, make in makers.items()]
        cases += [(name, make, bounds[1:]) for name, make in window_only.items()]
        for name, make, fields in cases:
            for field, unbounded, unbounded_value in fields:
                for value in (I32_FAR, 2**31 - 1):
                    with self.subTest(name=name, **{field: value}):
                        with self.assertRaises(ValueError) as cm:
                            make(**{field: value})
                        self.assertEqual(
                            str(cm.exception),
                            band_bound_past_i32_far_reason(
                                field, value, unbounded_hint=unbounded
                            ),
                        )
                for value in (unbounded_value, I32_FAR - 1):
                    with self.subTest(name=name, **{field: value}):
                        self.assertEqual(getattr(make(**{field: value}), field), value)
        # Below -1 a right bound is not a bound: the same range check refuses it.
        for name, make in makers.items():
            with self.subTest(name=name, right_bound=-2):
                with self.assertRaises(ValueError) as cm:
                    make(right_bound=-2)
                self.assertEqual(
                    str(cm.exception),
                    left_or_right_bound_below_minus_one_reason("right_bound", -2),
                )


if __name__ == "__main__":
    unittest.main()
