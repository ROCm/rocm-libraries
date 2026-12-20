# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for gfx950 dense prefill dispatch wiring.

Covers:
  - Selection: a dense candidate is reached only by pinning ``algorithm``
    (grid or persistent body) + ``spec_id``; ``tuning_id`` names one
    configuration of it (``auto``: the candidate's default spec) and replays
    through dispatch
  - Knobs (tile, waves_per_eu, persist_decode, ...) are candidate knobs, not
    request fields, and the kernel validates them
  - Sliding-window pass-through from AttentionRequest to the dense spec
  - Kernel name includes swa<W> token for sliding window
  - Lengths off the tile: the bodies that serve them and the modes that refuse
    them
  - Sinks support and capability metadata
  - SWA-sink composition (both features together)
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from itertools import islice

from dispatch.attention import (
    DENSE_GRID_ALGORITHM,
    DENSE_PERSIST_ALGORITHM,
    AttentionMaskType,
    AttentionRequest,
    AttentionTuningSpec,
    attention_candidates,
    attention_tuning_spec,
    dispatch_attention,
    iter_registered_attention_combos,
    tuning_spec_with_knobs,
)
from dispatch.attention.gfx950_dense import GFX950_DENSE_VARIANTS
from kernels.common.attention_dense_spec import (
    DENSE_TILE_GEOMETRIES,
    attention_dense_cache_key,
)
from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec
from kernels.gfx950.attention_dense import (
    AttentionDenseSpec,
    GFX950_DENSE_LAYOUTS,
    Gfx950AttentionDenseSpec,
    attention_dense_grid,
    build_attention_dense,
    supports_attention_dense,
)
from rocke import lower_kernel_to_llvm
from rocke.dispatch.core import opt_in_probe
from rocke.tests.host_arrays import HostArray

_GRID = "gfx950_dense_grid"
_PERSIST = "gfx950_dense_persist"
_WIDE = "gfx950_dense_persist_widedma"
_QBMINOR = "gfx950_dense_qbminor"
_GRID_NAME = f"attention_{_GRID}"
_PERSIST_NAME = f"attention_{_PERSIST}"
_WIDE_NAME = f"attention_{_WIDE}"
_QBMINOR_NAME = f"attention_{_QBMINOR}"
_DENSE_ALGORITHMS = (DENSE_GRID_ALGORITHM, DENSE_PERSIST_ALGORITHM)


def _gfx950_dense_req(**kw) -> AttentionRequest:
    """Helper to build a gfx950 dense attention request with common defaults."""
    base = dict(
        batch=2,
        nhead_q=8,
        nhead_k=1,  # GQA-8 (common for dense D64 cohort)
        seqlen_q=2048,
        seqlen_k=2048,
        hdim_q=64,
        hdim_v=64,
        arch="gfx950",
        dtype="bf16",
        mask_type=1,  # causal
    )
    base.update(kw)
    return AttentionRequest(**base)


def _spec(req: AttentionRequest, spec_id: str = _GRID, **knobs):
    """The kernel spec of dense candidate ``spec_id`` for ``req``, ``knobs`` applied."""
    if knobs:
        return tuning_spec_with_knobs(req, spec_id, knobs).kernel_spec
    return attention_tuning_spec(req, spec_id).kernel_spec


def _admitting(req: AttentionRequest) -> set[str]:
    """gfx950 dense candidates that admit ``req`` when pinned (what a sweep probes)."""
    return {
        c.name
        for c in attention_candidates()
        if c.algorithm in _DENSE_ALGORITHMS and c.admits(opt_in_probe(req, c))[0]
    }


_LLAMA_8K = dict(
    batch=1,
    nhead_q=32,
    nhead_k=8,
    seqlen_q=8192,
    seqlen_k=8192,
    hdim_q=128,
    hdim_v=128,
    dtype="fp16",
)


class TestDenseSelection(unittest.TestCase):
    def test_pinned_spec_id_selects_the_concrete_gfx950_spec(self):
        for algorithm, spec_id, name in (
            (DENSE_GRID_ALGORITHM, _GRID, _GRID_NAME),
            (DENSE_PERSIST_ALGORITHM, _PERSIST, _PERSIST_NAME),
        ):
            with self.subTest(spec_id=spec_id):
                result = dispatch_attention(
                    _gfx950_dense_req(algorithm=algorithm, spec_id=spec_id)
                )
                self.assertEqual(result.candidate.name, name)
                self.assertIsInstance(result.spec, AttentionTuningSpec)
                self.assertEqual(result.spec.path, "dense")
                self.assertIsInstance(result.spec.kernel_spec, Gfx950AttentionDenseSpec)

    def test_gfx942_spec_id_selects_the_concrete_gfx942_spec(self):
        spec = _spec(_gfx950_dense_req(arch="gfx942"), "gfx942_dense")
        self.assertIsInstance(spec, Gfx942AttentionDenseSpec)

    def test_unpinned_requests_route_to_unified(self):
        self.assertEqual(
            dispatch_attention(_gfx950_dense_req()).candidate.name,
            "attention_unified_2d",
        )
        for kw in (
            dict(algorithm=DENSE_GRID_ALGORITHM),
            dict(algorithm=DENSE_PERSIST_ALGORITHM),
            dict(spec_id=_GRID),
        ):
            with self.subTest(**kw), self.assertRaises(ValueError):
                dispatch_attention(_gfx950_dense_req(**kw))

    def test_every_variant_needs_both_pins(self):
        """Every variant is opt-in: unpinned or half-pinned requests are refused;
        pinning its algorithm and spec_id routes to it."""
        req = _gfx950_dense_req(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        by_name = {c.name: c for c in attention_candidates()}
        for variant in GFX950_DENSE_VARIANTS:
            candidate = by_name[variant.candidate_name]
            with self.subTest(spec_id=variant.spec_id):
                for kw in (
                    {},
                    dict(algorithm=variant.algorithm),
                    dict(spec_id=variant.spec_id),
                ):
                    ok, why = candidate.admits(replace(req, **kw))
                    self.assertFalse(ok, kw)
                    self.assertIn("opt-in", why)
                pinned = replace(
                    req, algorithm=variant.algorithm, spec_id=variant.spec_id
                )
                self.assertEqual(
                    dispatch_attention(pinned).candidate.name, variant.candidate_name
                )

    def test_spec_id_under_the_other_body_is_refused(self):
        """The algorithm names the body: the gfx942 ``attention_dense`` name
        and a spec_id of the other gfx950 body select nothing."""
        for algorithm, spec_id in (
            ("attention_dense", _GRID),
            (DENSE_GRID_ALGORITHM, _PERSIST),
            (DENSE_PERSIST_ALGORITHM, _GRID),
        ):
            with self.subTest(algorithm=algorithm, spec_id=spec_id):
                with self.assertRaises(ValueError):
                    dispatch_attention(
                        _gfx950_dense_req(algorithm=algorithm, spec_id=spec_id)
                    )

    def test_pinned_spec_id_on_the_wrong_arch_is_refused(self):
        with self.assertRaises(ValueError):
            attention_tuning_spec(_gfx950_dense_req(arch="gfx942"), _GRID)

    def test_tuning_ids_replay_through_dispatch(self):
        req = _gfx950_dense_req(**_LLAMA_8K)
        specs = [
            s
            for _c, s in islice(
                iter_registered_attention_combos(req, candidate_prefix=_WIDE_NAME),
                24,
            )
        ]
        self.assertEqual(attention_tuning_spec(req, _WIDE), specs[0])
        for spec in specs[::4]:
            with self.subTest(tuning_id=spec.tuning_id):
                self.assertEqual(
                    attention_tuning_spec(req, _WIDE, spec.tuning_id), spec
                )
        with self.assertRaises(ValueError):
            attention_tuning_spec(req, _WIDE, "grid_wpe2@0000")


class TestDenseWavesPerEuWiring(unittest.TestCase):
    def test_default_policy_and_knob_override(self):
        default = _spec(_gfx950_dense_req())
        overridden = _spec(_gfx950_dense_req(), waves_per_eu=4)
        self.assertEqual(default.waves_per_eu, 2)
        self.assertEqual(overridden.waves_per_eu, 4)
        self.assertNotIn("wpe", default.kernel_name())
        self.assertIn("wpe4", overridden.kernel_name())
        self.assertNotEqual(default.kernel_name(), overridden.kernel_name())
        self.assertEqual(
            build_attention_dense(overridden, arch="gfx950").attrs["waves_per_eu"],
            4,
        )

    def test_invalid_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "waves_per_eu"):
            _spec(_gfx950_dense_req(), waves_per_eu=9)

    def _swept_waves(self, level: str) -> set[int]:
        req = _gfx950_dense_req(hdim_q=128, hdim_v=128)
        # The full level streams millions of knob settings; the WPE loop runs
        # inside each one, so the first knob set already carries every WPE.
        return {
            spec.kernel_spec.waves_per_eu
            for _candidate, spec in islice(
                iter_registered_attention_combos(
                    req,
                    candidate_prefix=_GRID_NAME,
                    sweep_level=level,
                ),
                64,
            )
        }

    def test_production_and_full_sweeps_expand_wpe(self):
        self.assertEqual(self._swept_waves("production"), {2, 4})
        self.assertEqual(self._swept_waves("full"), {1, 2, 3, 4})


class TestDenseGqaPairWiring(unittest.TestCase):
    """Invariant-compatible shapes accept an explicit balanced GQA-local decode;
    auto picks the L2-local one."""

    def test_exact_llama3_8b_prefill_explicit_gqa_pair(self):
        spec = _spec(_gfx950_dense_req(**_LLAMA_8K), _WIDE, persist_decode="gqa_pair")
        self.assertEqual(spec.resolved_persist_decode, "gqa_pair")
        self.assertIn("gqapair", spec.kernel_name())
        self.assertTrue(spec.wide_lds_dma)
        self.assertIn("wdma", spec.kernel_name())
        self.assertEqual(spec.num_persistent, 256)

    def test_explicit_auto_decode_knob_canonicalizes_to_the_default(self):
        """Pinning the decode auto already picks is the default kernel: the
        knob is dropped, so the id is the default's and no duplicate is minted."""
        req = _gfx950_dense_req(**_LLAMA_8K)
        default = attention_tuning_spec(req, _WIDE)
        self.assertEqual(default.kernel_spec.resolved_persist_decode, "bt_hkv_minor")
        pinned = tuning_spec_with_knobs(req, _WIDE, {"persist_decode": "bt_hkv_minor"})
        self.assertEqual(pinned, default)
        # Wide DMA records its problem-dependent default tile.
        self.assertEqual(pinned.knobs, (("block_m", 256),))

    def test_invalid_dense_decode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "persist_decode"):
            _spec(_gfx950_dense_req(), _PERSIST, persist_decode="not-a-decode")

    def test_s4096_shape_accepts_two_phase_pair_and_wide_dma(self):
        req = _gfx950_dense_req(**{**_LLAMA_8K, "seqlen_q": 4096, "seqlen_k": 4096})
        spec = _spec(req, _WIDE, persist_decode="gqa_pair_2phase")
        self.assertEqual(spec.resolved_persist_decode, "gqa_pair_2phase")
        self.assertTrue(spec.wide_lds_dma)
        self.assertIn("gqapair2", spec.kernel_name())
        self.assertIn("wdma", spec.kernel_name())

    def test_bf16_shape_uses_invariant_compatible_fast_path(self):
        spec = _spec(
            _gfx950_dense_req(**{**_LLAMA_8K, "dtype": "bf16"}),
            _WIDE,
            persist_decode="gqa_pair",
        )
        self.assertEqual(spec.resolved_persist_decode, "gqa_pair")
        self.assertTrue(spec.wide_lds_dma)

    def test_s2048_h64_accepts_two_phase_pair(self):
        req = _gfx950_dense_req(
            **{**_LLAMA_8K, "nhead_q": 64, "seqlen_q": 2048, "seqlen_k": 2048}
        )
        spec = _spec(req, _WIDE, persist_decode="gqa_pair_2phase")
        self.assertEqual(spec.resolved_persist_decode, "gqa_pair_2phase")
        self.assertTrue(spec.wide_lds_dma)

    def test_explicit_pair_decodes_are_kept_with_their_own_ids(self):
        """A decode auto does not pick is kept, and gets its own id."""
        req = _gfx950_dense_req(**{**_LLAMA_8K, "seqlen_q": 4096, "seqlen_k": 4096})
        default = attention_tuning_spec(req, _WIDE)
        ids = {default.tuning_id}
        for decode in ("gqa_pair_2phase", "hkv_major"):
            with self.subTest(decode=decode):
                pinned = tuning_spec_with_knobs(req, _WIDE, {"persist_decode": decode})
                self.assertEqual(
                    dict(pinned.knobs), {"block_m": 256, "persist_decode": decode}
                )
                self.assertEqual(pinned.kernel_spec.resolved_persist_decode, decode)
                self.assertNotIn(pinned.tuning_id, ids)
                ids.add(pinned.tuning_id)

    def test_exact_shape_with_sinks_keeps_gqa_pair(self):
        req = _gfx950_dense_req(**_LLAMA_8K, use_sinks=True)
        spec = _spec(req, _PERSIST, persist_decode="gqa_pair")
        self.assertEqual(spec.resolved_persist_decode, "gqa_pair")
        self.assertTrue(spec.use_sinks)
        self.assertFalse(spec.wide_lds_dma)
        # No dispatch gate stricter than the kernel: wide DMA admits sinks too.
        self.assertTrue(_spec(req, _WIDE, persist_decode="gqa_pair").use_sinks)

    def test_sliding_window_falls_back_to_qb_major(self):
        req = _gfx950_dense_req(**_LLAMA_8K, sliding_window=512)
        for spec_id in (_PERSIST, _WIDE):
            with self.subTest(spec_id=spec_id):
                self.assertEqual(
                    _spec(req, spec_id).resolved_persist_decode, "qb_major"
                )

    def test_mha_selects_bt_hkv_minor(self):
        spec = _spec(_gfx950_dense_req(**{**_LLAMA_8K, "nhead_k": 32}), _WIDE)
        self.assertEqual(spec.resolved_persist_decode, "bt_hkv_minor")
        self.assertTrue(spec.wide_lds_dma)
        self.assertNotIn("gqapair", spec.kernel_name())

    def test_large_batch_selects_hkv_major_for_gqa(self):
        gqa = _gfx950_dense_req(**{**_LLAMA_8K, "batch": 16})
        self.assertEqual(_spec(gqa, _PERSIST).resolved_persist_decode, "hkv_major")

    def test_large_batch_selects_hq_minor_swz_for_mha(self):
        mha = dict(_LLAMA_8K, batch=16, nhead_k=32, seqlen_q=2048, seqlen_k=2048)
        spec = _spec(_gfx950_dense_req(**mha), _PERSIST)
        self.assertEqual(spec.resolved_persist_decode, "hq_minor_swz")

    def test_large_batch_mha_without_head_bands_selects_qb_major(self):
        # head bands need a head count divisible by the XCD count
        mha = dict(
            _LLAMA_8K, batch=16, nhead_q=36, nhead_k=36, seqlen_q=2048, seqlen_k=2048
        )
        spec = _spec(_gfx950_dense_req(**mha), _PERSIST)
        self.assertEqual(spec.resolved_persist_decode, "qb_major")

    def test_large_causal_mha_uses_persistent_swizzled_head_first(self):
        mha = dict(_LLAMA_8K, batch=4, nhead_q=64, nhead_k=64)
        spec = _spec(_gfx950_dense_req(**mha), _WIDE)
        self.assertTrue(spec.wide_lds_dma)
        self.assertEqual(spec.resolved_persist_decode, "hq_minor_swz")


class TestDenseBottomRightWiring(unittest.TestCase):
    @staticmethod
    def _moving_req(mask_type, **kw):
        base = dict(
            batch=1,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=8192,
            seqlen_k=12288,
            hdim_q=128,
            hdim_v=128,
            dtype="fp16",
            mask_type=mask_type,
        )
        base.update(kw)
        return _gfx950_dense_req(**base)

    def test_grid_algorithm_runs_aligned_and_tail_moving_masks(self):
        shapes = (
            ("aligned", 8192, 12288),
            ("tail", 8180, 12270),
        )
        for mask_type in (AttentionMaskType.BOTTOM_RIGHT_CAUSAL, 2):
            for name, sq, sk in shapes:
                with self.subTest(mask_type=mask_type, shape=name):
                    spec = _spec(self._moving_req(mask_type, seqlen_q=sq, seqlen_k=sk))
                    self.assertTrue(spec.causal)
                    self.assertTrue(spec.causal_bottom_right)
                    self.assertFalse(spec.persistent)
                    self.assertFalse(spec.wide_lds_dma)
                    self.assertIn("br", spec.kernel_name().split("_"))
                    self.assertNotIn("persist", spec.kernel_name())
                    self.assertNotIn("wdma", spec.kernel_name())

    def test_cross_length_top_left_tail_is_unshifted(self):
        for sq, sk in ((8180, 8230), (8230, 8180)):
            with self.subTest(sq=sq, sk=sk):
                spec = _spec(
                    self._moving_req(
                        AttentionMaskType.TOP_LEFT_CAUSAL,
                        seqlen_q=sq,
                        seqlen_k=sk,
                    )
                )
                self.assertTrue(spec.causal)
                self.assertFalse(spec.causal_bottom_right)
                br = _spec(
                    self._moving_req(
                        AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
                        seqlen_q=min(sq, sk),
                        seqlen_k=max(sq, sk),
                    )
                )
                self.assertNotEqual(spec.kernel_name(), br.kernel_name())
                self.assertNotEqual(
                    attention_dense_cache_key(spec, arch="gfx950"),
                    attention_dense_cache_key(br, arch="gfx950"),
                )

    def test_no_mask_cross_length_unaligned_is_tail_cross_attention(self):
        # Full attention between different lengths (cross-attention) is standard; the
        # runtime tail handles it with the key mask and the guarded store.
        for sq, sk in ((8180, 8230), (8230, 8180)):
            with self.subTest(sq=sq, sk=sk):
                spec = _spec(
                    self._moving_req(
                        AttentionMaskType.NO_MASK,
                        seqlen_q=sq,
                        seqlen_k=sk,
                    )
                )
                self.assertFalse(spec.causal)

    def test_band_requests_map_to_the_dense_band_fields(self):
        cases = {
            "left_only": (dict(sliding_window=256), False, 0),
            "two_sided": (dict(sliding_window=256, right_bound=64), True, 64),
            "lookahead": (dict(right_bound=16), True, 16),
        }
        for name, (kw, causal, right) in cases.items():
            with self.subTest(band=name):
                spec = _spec(
                    self._moving_req(
                        AttentionMaskType.NO_MASK,
                        seqlen_q=2048,
                        seqlen_k=2048,
                        **kw,
                    )
                )
                self.assertEqual((spec.causal, spec.right_bound), (causal, right))
                self.assertFalse(spec.causal_bottom_right)
                self.assertEqual(spec.sliding_window, kw.get("sliding_window", 0))

    def test_right_bound_past_every_key_uses_the_non_causal_body(self):
        """Top-left, row 0 sees key R: R >= sk - 1 keeps every key on every row, so
        it is served non-causally (and INT_MAX never reaches the i32 kernel math)."""
        sk = 2048
        for right in (2**31 - 1, 1 << 30, sk - 1):
            for window in (0, 256):
                with self.subTest(right_bound=right, sliding_window=window):
                    spec = _spec(
                        self._moving_req(
                            AttentionMaskType.NO_MASK,
                            seqlen_q=sk,
                            seqlen_k=sk,
                            sliding_window=window,
                            right_bound=right,
                        )
                    )
                    self.assertEqual((spec.causal, spec.right_bound), (False, 0))
                    self.assertEqual(spec.sliding_window, window)
        spec = _spec(
            self._moving_req(
                AttentionMaskType.NO_MASK, seqlen_q=sk, seqlen_k=sk, right_bound=sk - 2
            )
        )
        self.assertEqual((spec.causal, spec.right_bound), (True, sk - 2))

    def test_band_names_are_distinct_and_default_names_unchanged(self):
        base = dict(
            seqlen_q=2048,
            seqlen_k=2048,
        )
        names = {
            label: _spec(
                self._moving_req(AttentionMaskType.NO_MASK, **base, **kw)
            ).kernel_name()
            for label, kw in {
                "full": {},
                "left_only": dict(sliding_window=256),
                "causal_window": dict(sliding_window=256, right_bound=0),
                "two_sided": dict(sliding_window=256, right_bound=64),
                "lookahead": dict(right_bound=64),
            }.items()
        }
        self.assertEqual(len(set(names.values())), len(names), names)
        causal = _spec(
            self._moving_req(AttentionMaskType.TOP_LEFT_CAUSAL, **base)
        ).kernel_name()
        self.assertNotIn("_rb", causal)

    def test_bottom_right_alignment_cross_length_with_a_band_is_rejected(self):
        # The dense body anchors a window / lookahead on the top-left diagonal; a
        # shifted (bottom-right) band would silently compute the wrong mask.
        for kw in (
            dict(sliding_window=256, diagonal_alignment=1),
            dict(right_bound=16, diagonal_alignment=1),
        ):
            with self.subTest(**kw):
                with self.assertRaisesRegex(ValueError, "bottom-right alignment"):
                    _spec(
                        self._moving_req(
                            AttentionMaskType.NO_MASK,
                            seqlen_q=2048,
                            seqlen_k=4096,
                            **kw,
                        )
                    )

    def test_persistent_candidates_refuse_moving_bottom_right(self):
        for mask_type in (AttentionMaskType.BOTTOM_RIGHT_CAUSAL, 2):
            for spec_id in (_PERSIST, _WIDE):
                with self.subTest(mask_type=mask_type, spec_id=spec_id):
                    with self.assertRaisesRegex(ValueError, "bottom.right"):
                        _spec(self._moving_req(mask_type), spec_id)

    def test_equal_length_bottom_right_preserves_decode_and_wide_dma(self):
        mask_pairs = (
            (AttentionMaskType.TOP_LEFT_CAUSAL, 2),
            (1, AttentionMaskType.BOTTOM_RIGHT_CAUSAL),
        )
        for top_left, bottom_right in mask_pairs:
            with self.subTest(top_left=top_left, bottom_right=bottom_right):
                top_left_spec = _spec(
                    _gfx950_dense_req(mask_type=top_left, **_LLAMA_8K), _WIDE
                )
                bottom_right_spec = _spec(
                    _gfx950_dense_req(mask_type=bottom_right, **_LLAMA_8K), _WIDE
                )
                self.assertEqual(bottom_right_spec, top_left_spec)
                self.assertFalse(bottom_right_spec.causal_bottom_right)
                self.assertTrue(bottom_right_spec.persistent)
                self.assertEqual(
                    bottom_right_spec.resolved_persist_decode, "bt_hkv_minor"
                )
                self.assertTrue(bottom_right_spec.wide_lds_dma)


class TestDenseGeometrySpec(unittest.TestCase):
    """Tile geometry is explicit, validated, and kernel-identity-safe."""

    @staticmethod
    def _spec(**kw) -> AttentionDenseSpec:
        base = dict(
            batch=1,
            seqlen_q=512,
            seqlen_kv=512,
            num_query_heads=32,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="fp16",
        )
        base.update(kw)
        return AttentionDenseSpec(**base)

    def test_dispatch_captures_named_default_geometry(self):
        spec = _spec(
            _gfx950_dense_req(
                batch=1,
                nhead_q=32,
                nhead_k=8,
                hdim_q=128,
                hdim_v=128,
                dtype="fp16",
            )
        )
        defaults = DENSE_TILE_GEOMETRIES["default"]
        layout = GFX950_DENSE_LAYOUTS["default"]
        self.assertEqual(spec.block_m, defaults["block_m"])
        self.assertEqual(spec.block_n, defaults["block_n"])
        self.assertEqual(spec.lds_v_row_pad, layout["lds_v_row_pad"])

    def test_block_m_controls_grid_and_kernel_identity(self):
        default = replace(self._spec(), nonpersist_decode="qb_minor")
        bm128 = replace(default, block_m=128)
        self.assertEqual(attention_dense_grid(default), (2, 32, 1))
        self.assertEqual(attention_dense_grid(bm128), (4, 32, 1))
        self.assertNotEqual(default.kernel_name(), bm128.kernel_name())
        self.assertIn("bm128", bm128.kernel_name())
        ok, why = supports_attention_dense(bm128)
        self.assertTrue(ok, why)

    def test_v_row_pad_controls_kernel_identity(self):
        default = self._spec()
        vpad16 = replace(default, lds_v_row_pad=16)
        self.assertNotEqual(default.kernel_name(), vpad16.kernel_name())
        self.assertIn("vpad16", vpad16.kernel_name())

    def test_unknown_block_m_is_rejected_by_gfx950_support(self):
        spec = self._spec(seqlen_q=384, block_m=192)
        ok, why = supports_attention_dense(spec)
        self.assertFalse(ok)
        self.assertIn("block_m", why)

    def test_wide_dma_requires_default_v_row_pad(self):
        with self.assertRaisesRegex(ValueError, "K/V slab padding"):
            self._spec(
                persistent=True,
                num_persistent=16,
                persist_decode="gqa_pair",
                wide_lds_dma=True,
                lds_v_row_pad=16,
            )


class TestDenseSlidingWindowWiring(unittest.TestCase):
    """Verify sliding_window passes through dispatch to the dense spec."""

    def test_sliding_window_zero_by_default(self):
        """Without sliding_window in request, spec gets 0 (full causal)."""
        spec = _spec(_gfx950_dense_req())
        self.assertEqual(spec.sliding_window, 0)
        self.assertNotIn("swa", spec.kernel_name())

    def test_sliding_window_passes_through_to_spec(self):
        spec = _spec(_gfx950_dense_req(sliding_window=128))
        self.assertEqual(spec.sliding_window, 128)

    def test_sliding_window_appears_in_kernel_name(self):
        spec = _spec(_gfx950_dense_req(sliding_window=256))
        self.assertIn("swa256", spec.kernel_name())

    def test_different_window_sizes(self):
        for window in [64, 128, 256, 512]:
            with self.subTest(window=window):
                spec = _spec(_gfx950_dense_req(sliding_window=window))
                self.assertEqual(spec.sliding_window, window)
                self.assertIn(f"swa{window}", spec.kernel_name())

    def test_sliding_window_with_persistent_mode(self):
        """Sliding window works with persistent mode (both appear in kernel_name)."""
        spec = _spec(_gfx950_dense_req(sliding_window=128, seqlen_q=4096), _PERSIST)
        self.assertEqual(spec.sliding_window, 128)
        self.assertTrue(spec.persistent)
        kname = spec.kernel_name()
        self.assertIn("swa128", kname)
        self.assertIn("persist", kname)

    def test_sliding_window_whole_tiles_accepted(self):
        spec = _spec(
            _gfx950_dense_req(seqlen_q=2048, seqlen_k=2048, sliding_window=256)
        )
        self.assertEqual(spec.sliding_window, 256)

    def test_sliding_window_default_geometry(self):
        """A window takes the 128-row tile and two persistent CTAs per CU on
        every candidate unless the 256-row grid already holds 8 CTAs per CU;
        without a window the shared tile stays."""
        d128 = dict(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        for spec_id in (_GRID, _PERSIST, _WIDE):
            with self.subTest(spec_id=spec_id):
                window = _spec(_gfx950_dense_req(sliding_window=4096, **d128), spec_id)
                self.assertEqual((window.block_m, window.block_n), (128, 64))
                self.assertEqual(window.num_persistent, 512)
                full = _spec(_gfx950_dense_req(**d128), spec_id)
                self.assertEqual((full.block_m, full.num_persistent), (256, 256))
                # 256-row grid: 64 query blocks x 32 heads x 2 >= 8 CTAs per CU.
                big = _spec(
                    _gfx950_dense_req(
                        sliding_window=4096, seqlen_q=16384, seqlen_k=16384, **d128
                    ),
                    spec_id,
                )
                self.assertEqual((big.block_m, big.num_persistent), (256, 256))


class TestDenseCapabilitySlidingWindow(unittest.TestCase):
    """Verify dense candidate capability metadata includes sliding_window."""

    @staticmethod
    def _wide():
        return next(c for c in attention_candidates() if c.name == _WIDE_NAME)

    def test_sliding_window_in_supports_features(self):
        self.assertIn("sliding_window", self._wide().capability.supports_features)

    def test_sinks_also_in_supports_features(self):
        self.assertIn("sinks", self._wide().capability.supports_features)

    def test_causal_in_supports_features(self):
        self.assertIn("causal", self._wide().capability.supports_features)

    def test_every_d128_candidate_admits_sinks(self):
        """Admission is the kernel's: wide DMA runs sinks, so its candidate admits."""
        names = _admitting(
            _gfx950_dense_req(
                use_sinks=True, hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8
            )
        )
        self.assertIn(_WIDE_NAME, names)
        self.assertIn(_PERSIST_NAME, names)

    def test_every_d128_candidate_admits_sliding_window(self):
        names = _admitting(
            _gfx950_dense_req(
                sliding_window=256, hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8
            )
        )
        self.assertIn(_WIDE_NAME, names)
        self.assertIn(_PERSIST_NAME, names)


class TestSWASinkComposition(unittest.TestCase):
    """Verify SWA-sink (sliding_window + sinks) composes correctly."""

    def test_swa_sink_both_flags_pass_through(self):
        spec = _spec(_gfx950_dense_req(sliding_window=256, use_sinks=True))
        self.assertEqual(spec.sliding_window, 256)
        self.assertTrue(spec.use_sinks)

    def test_swa_sink_kernel_name_has_both_tokens(self):
        kname = _spec(
            _gfx950_dense_req(sliding_window=128, use_sinks=True)
        ).kernel_name()
        self.assertIn("swa128", kname)
        self.assertIn("sinks", kname)


class TestSinksValidation(unittest.TestCase):
    """Verify run_attention_dense_torch validates the sinks parameter before compiling
    anything, with host-only stand-ins for the device arrays."""

    _HEADS = 8

    def _run(self, *, use_sinks, sinks):
        from kernels.gfx950.attention_dense import (
            AttentionDenseSpec,
            run_attention_dense_torch,
        )

        spec = AttentionDenseSpec(
            batch=1,
            seqlen_q=512,
            seqlen_kv=512,
            num_query_heads=self._HEADS,
            num_kv_heads=self._HEADS,
            head_size=64,
            dtype="bf16",
            use_sinks=use_sinks,
        )
        shape = (spec.batch, spec.seqlen_q, self._HEADS, spec.head_size)
        q = HostArray(shape, "bf16")
        kv = HostArray(shape, "bf16")
        with self.assertRaises(ValueError) as cm:
            run_attention_dense_torch(
                spec=spec, q=q, k=kv, v=kv, out=q, scale=0.125, sinks=sinks
            )
        return str(cm.exception)

    def _sinks(self, shape=None, dtype="bf16", contiguous=True, on_gpu=True):
        return HostArray(
            shape or (self._HEADS,),
            dtype,
            strides=None if contiguous else (2,),
            device=0 if on_gpu else None,
        )

    def test_sinks_rejected_when_use_sinks_false(self):
        """Providing sinks when spec.use_sinks=False raises ValueError."""
        msg = self._run(use_sinks=False, sinks=self._sinks())
        self.assertIn("sinks provided but spec.use_sinks is False", msg)

    def test_sinks_required_when_use_sinks_true(self):
        """Not providing sinks when spec.use_sinks=True raises ValueError."""
        msg = self._run(use_sinks=True, sinks=None)
        self.assertIn("spec.use_sinks=True requires sinks", msg)

    def test_sinks_wrong_shape_rejected(self):
        """Sinks with incorrect shape raises ValueError."""
        wrong_size = self._HEADS * 2
        msg = self._run(use_sinks=True, sinks=self._sinks(shape=(wrong_size,)))
        self.assertIn("sinks must have shape", msg)
        self.assertIn(f"({self._HEADS},)", msg)
        self.assertIn(f"({wrong_size},)", msg)

    def test_sinks_wrong_dtype_rejected(self):
        """Sinks in another dtype than q raises ValueError."""
        msg = self._run(use_sinks=True, sinks=self._sinks(dtype="fp16"))
        self.assertIn("sinks dtype", msg)
        self.assertIn("must match q dtype", msg)

    def test_sinks_non_contiguous_rejected(self):
        """Non-contiguous sinks raises ValueError."""
        msg = self._run(use_sinks=True, sinks=self._sinks(contiguous=False))
        self.assertIn("sinks must be contiguous", msg)

    def test_sinks_host_array_rejected(self):
        """Sinks in host memory raise ValueError."""
        msg = self._run(use_sinks=True, sinks=self._sinks(on_gpu=False))
        self.assertEqual(msg, "sinks must be a GPU array")


class TestGfx950DenseCandidates(unittest.TestCase):
    """Two algorithms (grid and persistent body); wide DMA is a persistent
    candidate; the tile is a knob of each."""

    def test_four_dense_candidates_are_registered(self):
        by_name = {c.name: c for c in attention_candidates()}
        expected = {
            _GRID_NAME: DENSE_GRID_ALGORITHM,
            _QBMINOR_NAME: DENSE_GRID_ALGORITHM,
            _PERSIST_NAME: DENSE_PERSIST_ALGORITHM,
            _WIDE_NAME: DENSE_PERSIST_ALGORITHM,
        }
        gfx950_dense = {
            n for n, c in by_name.items() if c.algorithm in _DENSE_ALGORITHMS
        }
        self.assertEqual(gfx950_dense, set(expected))
        for name, algorithm in expected.items():
            with self.subTest(name=name):
                self.assertEqual(by_name[name].algorithm, algorithm)

    def test_d128_admits_all_four_dense_candidates(self):
        req = _gfx950_dense_req(
            hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8, seqlen_q=2048, seqlen_k=2048
        )
        self.assertEqual(
            _admitting(req), {_GRID_NAME, _QBMINOR_NAME, _PERSIST_NAME, _WIDE_NAME}
        )

    def test_d64_refuses_wide_dma(self):
        self.assertEqual(
            _admitting(_gfx950_dense_req()), {_GRID_NAME, _QBMINOR_NAME, _PERSIST_NAME}
        )

    def test_tile_is_a_knob(self):
        req = _gfx950_dense_req(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        self.assertEqual(_spec(req, _WIDE).block_m, 256)
        spec = _spec(req, _WIDE, block_m=128)
        self.assertEqual((spec.block_m, spec.block_n), (128, 64))
        self.assertTrue(spec.persistent)
        self.assertTrue(spec.wide_lds_dma)
        for spec_id in (_GRID, _PERSIST):
            with self.subTest(spec_id=spec_id):
                spec = _spec(req, spec_id, block_n=128)
                self.assertEqual((spec.block_m, spec.block_n), (256, 128))
        with self.assertRaises(ValueError):
            _spec(req, _WIDE, block_n=128)

    def test_nonpersist_decode_is_a_knob_of_the_grid_body(self):
        """The non-persistent block order is a knob of the grid candidate, kept
        unless it restates auto; the persistent bodies never read it and the
        qbminor variant fixes it, so there it is dropped."""
        req = _gfx950_dense_req(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        grid = _spec(req, _GRID, nonpersist_decode="hq_minor_swz")
        self.assertEqual(grid.resolved_nonpersist_decode, "hq_minor_swz")
        self.assertIn("nphqminswz", grid.kernel_name())
        auto = attention_tuning_spec(req, _GRID)
        restated = tuning_spec_with_knobs(
            req,
            _GRID,
            {"nonpersist_decode": auto.kernel_spec.resolved_nonpersist_decode},
        )
        self.assertEqual(restated, auto)
        for spec_id, fixed in (
            (_PERSIST, "auto"),
            (_WIDE, "auto"),
            (_QBMINOR, "qb_minor"),
        ):
            with self.subTest(spec_id=spec_id):
                pinned = tuning_spec_with_knobs(
                    req, spec_id, {"nonpersist_decode": "hq_minor_swz"}
                )
                self.assertEqual(pinned, attention_tuning_spec(req, spec_id))
                self.assertEqual(pinned.kernel_spec.nonpersist_decode, fixed)

    def test_qbminor_sweep_keeps_the_ingestor_grid(self):
        req = _gfx950_dense_req(
            hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8, seqlen_q=2048, seqlen_k=2048
        )
        orders = {
            name: {
                spec.kernel_spec.resolved_nonpersist_decode
                for _c, spec in iter_registered_attention_combos(
                    req, candidate_prefix=name
                )
            }
            for name in (_GRID_NAME, _QBMINOR_NAME)
        }
        self.assertEqual(orders[_QBMINOR_NAME], {"qb_minor"})
        self.assertGreater(len(orders[_GRID_NAME]), 1)

    def test_wide_dma_default_tile_halves_when_under_filled(self):
        """The wide-DMA default takes 128 rows while the 256-row work count is at
        most the persistent CTA count; the other bodies keep 256 rows."""
        d128 = {"hdim_q": 128, "hdim_v": 128, "nhead_k": 4, "batch": 1}
        for seqlen, nhead_q, wide_bm in (
            (512, 32, 128),  # 64 work items
            (2048, 32, 128),  # 256 work items
            (2048, 40, 256),  # 320 work items
        ):
            req = _gfx950_dense_req(
                **d128, nhead_q=nhead_q, seqlen_q=seqlen, seqlen_k=seqlen
            )
            with self.subTest(seqlen=seqlen, nhead_q=nhead_q):
                self.assertEqual(_spec(req, _WIDE).block_m, wide_bm)
                for spec_id in (_GRID, _QBMINOR, _PERSIST):
                    self.assertEqual(_spec(req, spec_id).block_m, 256)

    def test_wide_dma_default_tile_ignores_partial_tiles(self):
        """Wide DMA serves a partial tile, so its default tile depends on the work
        count only: an off-tile length keeps the tile of the nearby aligned one,
        and the same knob setting keeps one tuning_id across problems."""
        d128 = dict(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        for sq, aligned, bm in ((500, 512, 128), (4000, 4096, 256)):
            with self.subTest(seqlen=sq):
                off = attention_tuning_spec(
                    _gfx950_dense_req(**d128, seqlen_q=sq, seqlen_k=sq), _WIDE
                ).kernel_spec
                whole = _spec(
                    _gfx950_dense_req(**d128, seqlen_q=aligned, seqlen_k=aligned),
                    _WIDE,
                )
                self.assertEqual((off.block_m, whole.block_m), (bm, bm))
                self.assertTrue(off.wide_lds_dma)
                self.assertTrue(off.seqlen_q % off.block_m)
        short = _gfx950_dense_req(**d128, seqlen_q=384, seqlen_k=384)
        long = tuning_spec_with_knobs(
            _gfx950_dense_req(**d128), _WIDE, {"block_m": 128}
        )
        self.assertEqual(attention_tuning_spec(short, _WIDE).tuning_id, long.tuning_id)

    def test_sweep_covers_both_block_m_tiles(self):
        req = _gfx950_dense_req(hdim_q=128, hdim_v=128, nhead_q=32, nhead_k=8)
        tiles = {
            (spec.kernel_spec.block_m, spec.kernel_spec.block_n)
            for _c, spec in iter_registered_attention_combos(
                req, candidate_prefix=_GRID_NAME, sweep_level="production"
            )
        }
        self.assertLessEqual({(256, 64), (128, 64)}, tiles)

    def test_llama3_8b_s8192_needs_an_explicit_pin(self):
        req = _gfx950_dense_req(**_LLAMA_8K)
        self.assertEqual(dispatch_attention(req).candidate.name, "attention_unified_2d")
        pinned = dispatch_attention(
            replace(req, algorithm=DENSE_PERSIST_ALGORITHM, spec_id=_WIDE)
        )
        self.assertEqual(pinned.candidate.name, _WIDE_NAME)
        spec = pinned.spec.kernel_spec
        self.assertEqual(spec.block_m, 256)
        self.assertTrue(spec.persistent)
        self.assertTrue(spec.wide_lds_dma)
        self.assertEqual(spec.resolved_persist_decode, "bt_hkv_minor")

    def test_registered_combos_include_dense_not_unified_2d(self):
        from dispatch.attention import registered_attention_combos

        req = _gfx950_dense_req(
            hdim_q=128,
            hdim_v=128,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=2048,
            seqlen_k=2048,
        )
        names = {
            c.name for c, _spec in registered_attention_combos(req, tuning_sample=2)
        }
        self.assertIn(_WIDE_NAME, names)
        self.assertIn(_GRID_NAME, names)
        self.assertNotIn("attention_unified_2d", names)

    def test_d256_combos_exclude_dense_and_routing_labels(self):
        from dispatch.attention import registered_attention_combos

        req = _gfx950_dense_req(
            hdim_q=256,
            hdim_v=256,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=2048,
            seqlen_k=2048,
            dtype="bf16",
        )
        combos = registered_attention_combos(req, tuning_sample=2)
        names = {c.name for c, _spec in combos}
        self.assertNotIn("attention_gfx950_d256", names)
        self.assertFalse(
            any(c.algorithm in _DENSE_ALGORITHMS for c, _spec in combos),
            names,
        )


def _tail_spec(sq, sk, **kw):
    """A gfx950 dense spec built directly (no dispatch), D128 GQA-4, causal."""
    fields = dict(
        batch=2,
        seqlen_q=sq,
        seqlen_kv=sk,
        num_query_heads=8,
        num_kv_heads=2,
        head_size=128,
        causal=True,
        dtype="bf16",
    )
    fields.update(kw)
    return Gfx950AttentionDenseSpec(**fields)


# Lengths off the default 256x64 tile: both partial, query only, keys only, and
# fewer keys than one KV tile.
_OFF_TILE = ((1000, 1000), (300, 1024), (1024, 300), (77, 1), (1, 65))
_PERSIST_KW = dict(persistent=True, num_persistent=256)

# Bodies that carry the runtime tail, as spec fields.
_TAIL_BODIES = {
    "grid_none": dict(causal=False),
    "grid_causal": {},
    "grid_lse_sinks": dict(emit_lse=True, use_sinks=True),
    "grid_right_bound": dict(right_bound=64),
    "window_causal": dict(sliding_window=128),
    "window_noncausal": dict(causal=False, sliding_window=128),
    "kv_segments": dict(kv_segments=2),
    "kv_segments_none": dict(causal=False, kv_segments=2),
    "bias": dict(use_additive_bias=True),
    "bias_window": dict(use_additive_bias=True, sliding_window=128),
    "persist_qb_major": dict(**_PERSIST_KW, persist_decode="qb_major"),
    "persist_hkv_major": dict(**_PERSIST_KW, persist_decode="hkv_major"),
    "persist_bt_hkv_minor": dict(**_PERSIST_KW, persist_decode="bt_hkv_minor"),
    "persist_hq_minor_swz": dict(
        # Causal hq_minor_swz pairs query blocks: an odd count is refused.
        **_PERSIST_KW,
        persist_decode="hq_minor_swz",
        num_kv_heads=8,
        causal=False,
    ),
    "persist_window_lse": dict(**_PERSIST_KW, sliding_window=128, emit_lse=True),
    "wide_dma": dict(**_PERSIST_KW, wide_lds_dma=True),
    "wide_dma_none": dict(**_PERSIST_KW, wide_lds_dma=True, causal=False),
}


class TestDenseRuntimeTail(unittest.TestCase):
    """Lengths off the tile on gfx950: which bodies serve them, and the modes
    that refuse them on every entry."""

    def test_off_tile_lengths_are_served_by_every_tail_body(self):
        from kernels.gfx950.attention_dense import _grid_has_tail

        for body, kw in _TAIL_BODIES.items():
            for sq, sk in _OFF_TILE:
                with self.subTest(body=body, sq=sq, sk=sk):
                    spec = _tail_spec(sq, sk, **kw)
                    ok, why = supports_attention_dense(spec)
                    self.assertTrue(ok, why)
                    self.assertTrue(spec.runtime_shape)
                    if not spec.persistent:
                        self.assertTrue(_grid_has_tail(spec))

    def test_runtime_shape_ir_does_not_depend_on_the_lengths(self):
        """One binary serves every length: the lengths are kernel arguments, so
        an aligned and an off-tile spec emit the same IR."""
        for body in ("grid_causal", "grid_none", "kv_segments", "persist_qb_major"):
            with self.subTest(body=body):
                aligned, off_tile = (
                    lower_kernel_to_llvm(
                        build_attention_dense(_tail_spec(sq, sk, **_TAIL_BODIES[body])),
                        arch="gfx950",
                    )
                    for sq, sk in ((512, 512), (300, 77))
                )
                self.assertEqual(aligned, off_tile)

    def test_paged_takes_only_the_query_tail(self):
        """Paged K/V keeps whole KV tiles; its dense Q gets the query side of
        the tail at every length."""
        from kernels.gfx950.attention_dense import _grid_has_q_tail, _grid_has_tail

        paged = dict(batch=1, paged=True, block_size=16, num_kv_blocks=128)
        for sq in (1088, 77, 1024):
            with self.subTest(sq=sq):
                spec = _tail_spec(sq, 1024, **paged)
                self.assertFalse(_grid_has_tail(spec))
                self.assertTrue(_grid_has_q_tail(spec))
        self.assertTrue(_grid_has_q_tail(_tail_spec(1088, 1024)))
        self.assertFalse(
            _grid_has_q_tail(_tail_spec(1024, 1024, kv_storage_dtype="fp8e4m3"))
        )

    def test_fp8_kv_off_tile_is_refused_on_every_entry(self):
        """The fp8 loader reads K/V with plain global loads, so the keys past
        seqlen_kv are not read as 0: every entry refuses the length, naming it
        and the tile."""
        reason = (
            "fp8 KV needs whole tiles: seqlen_q 1000 is not a multiple of block_m "
            "256; seqlen_kv 1000 is not a multiple of block_n 64"
        )
        with self.assertRaises(ValueError) as cm:
            _tail_spec(1000, 1000, kv_storage_dtype="fp8e4m3")
        self.assertIn(reason, str(cm.exception))
        _tail_spec(1024, 1024, kv_storage_dtype="fp8e4m3")

        req = _gfx950_dense_req(
            use_fp8=True,
            hdim_q=128,
            hdim_v=128,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=1000,
            seqlen_k=1000,
        )
        grid = next(c for c in attention_candidates() if c.name == _GRID_NAME)
        ok, why = grid.admits(opt_in_probe(req, grid))
        self.assertFalse(ok)
        self.assertIn(reason, why)
        entries = {
            "tuning spec": lambda r: attention_tuning_spec(r, _GRID).kernel_spec,
            "pinned": lambda r: dispatch_attention(
                replace(r, algorithm=DENSE_GRID_ALGORITHM, spec_id=_GRID)
            ).spec.kernel_spec,
            "layout dense": lambda r: dispatch_attention(
                replace(r, layout="dense")
            ).spec.kernel_spec,
        }
        for entry, run in entries.items():
            with self.subTest(entry=entry):
                with self.assertRaises(ValueError) as cm:
                    run(req)
                self.assertIn(reason, str(cm.exception))
                whole = run(replace(req, seqlen_q=1024, seqlen_k=1024))
                self.assertEqual(whole.kv_storage_dtype, "fp8e4m3")

    def test_gqa_pair_off_tile_is_refused_on_every_entry(self):
        """The gqa_pair orders count their CTAs in whole query blocks."""
        for decode in ("gqa_pair", "gqa_pair_2phase"):
            with self.subTest(entry="direct", decode=decode):
                with self.assertRaises(ValueError) as cm:
                    _tail_spec(
                        1000,
                        1000,
                        persistent=True,
                        num_persistent=16,
                        persist_decode=decode,
                    )
                self.assertIn(
                    f"{decode} needs whole tiles: seqlen_q 1000 is not a multiple "
                    "of block_m 256",
                    str(cm.exception),
                )
            for spec_id in (_PERSIST, _WIDE):
                req = _gfx950_dense_req(
                    hdim_q=128,
                    hdim_v=128,
                    nhead_q=32,
                    nhead_k=8,
                    seqlen_q=1000,
                    seqlen_k=1000,
                )
                with self.subTest(entry="pinned knob", decode=decode, spec_id=spec_id):
                    with self.assertRaises(ValueError) as cm:
                        tuning_spec_with_knobs(req, spec_id, {"persist_decode": decode})
                    self.assertIn(f"{decode} needs whole tiles", str(cm.exception))
        # The same decode at whole tiles builds.
        pair = _tail_spec(
            1024, 1024, persistent=True, num_persistent=16, persist_decode="gqa_pair"
        )
        self.assertEqual(pair.persist_decode, "gqa_pair")


if __name__ == "__main__":
    unittest.main()
