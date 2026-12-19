# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Attention-band wiring on the unified (paged) attention candidates.

CPU-only. The unified kernels hard-wired the bottom-right causal diagonal. The mask is
now the cuDNN / hipDNN band ``(left = sliding_window, right = right_bound,
diagonal_alignment)``: top-left alignment, full attention (NO_MASK, the SDPA default in
cuDNN / FlashAttention / PyTorch) and non-causal windows / lookahead are distinct kernel
bodies on gfx950 and must never share a kernel name / compile-cache key with the
bottom-right causal one. Covers every unified candidate: ``unified_2d``, ``unified_3d``,
``gfx950_d256`` (2D D256 prefill) and ``d256_decode`` (3D D256 decode).
"""

from __future__ import annotations

import itertools
import re
import unittest
from dataclasses import replace
from unittest import mock

import kernels.common.attention_unified as au
from dispatch.attention import (
    AttentionMaskType,
    AttentionRequest,
    attention_problem,
    dispatch_attention,
)
from dispatch.attention.common import (
    Alignment,
    AttentionBand,
    attention_band,
    normalize_band,
)
from rocke.helpers.attention_band import I32_FAR

NO_MASK = AttentionMaskType.NO_MASK
TOP_LEFT = AttentionMaskType.TOP_LEFT_CAUSAL
BOTTOM_RIGHT = AttentionMaskType.BOTTOM_RIGHT_CAUSAL
SLIDING_WINDOW = AttentionMaskType.SLIDING_WINDOW
TL_ALIGN, BR_ALIGN = 0, 1  # hipDNN DiagonalAlignment ordinals
TL, BR = Alignment.TOP_LEFT, Alignment.BOTTOM_RIGHT


def _req(**kw) -> AttentionRequest:
    base = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=2048,
        seqlen_k=4096,
        hdim_q=128,
        hdim_v=128,
        arch="gfx950",
        dtype="bf16",
        num_cus=120,
    )
    base.update(kw)
    return AttentionRequest(**base)


# (expected spec_id, request kwargs). The prefill ones are 2D, the decode ones 3D.
_CASES = {
    "unified_2d": ("unified_2d", dict()),
    "unified_3d": ("unified_3d", dict(seqlen_q=2, seqlen_k=4096)),
    "gfx950_d256": (
        "gfx950_d256",
        dict(
            nhead_q=32,
            nhead_k=8,
            hdim_q=256,
            hdim_v=256,
            seqlen_q=4096,
            seqlen_k=8192,
        ),
    ),
    "d256_decode": (
        "d256_decode",
        dict(nhead_q=16, nhead_k=2, hdim_q=256, hdim_v=256, seqlen_q=1, seqlen_k=8192),
    ),
}


class _GfxArch:
    """Pin the memoized device arch the tiled selectors consult."""

    def __init__(self, arch):
        self._arch = arch

    def __enter__(self):
        self._old = au._RESOLVED_ATTENTION_ARCH
        au._RESOLVED_ATTENTION_ARCH = self._arch

    def __exit__(self, *_):
        au._RESOLVED_ATTENTION_ARCH = self._old


def _problem_kw(**over):
    base = dict(
        total_q=1024,
        num_seqs=1,
        num_query_heads=16,
        num_kv_heads=2,
        head_size=128,
        block_size=16,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        dtype="fp16",
    )
    base.update(over)
    return base


class TestAttentionBand(unittest.TestCase):
    """``normalize_band`` is the single place the mask aliases are resolved."""

    # (request kwargs, uniform_lengths, expected AttentionBand)
    _CASES = {
        "top_left_causal": (
            dict(mask_type=TOP_LEFT),
            False,
            AttentionBand(None, 0, TL),
        ),
        "top_left_causal_equal_lengths_not_folded": (
            dict(mask_type=TOP_LEFT, seqlen_q=1024, seqlen_k=1024),
            False,
            AttentionBand(None, 0, TL),
        ),
        "top_left_causal_equal_lengths_dense_folds": (
            dict(mask_type=TOP_LEFT, seqlen_q=1024, seqlen_k=1024),
            True,
            AttentionBand(None, 0, BR),
        ),
        "bottom_right_causal_window": (
            dict(mask_type=BOTTOM_RIGHT, sliding_window=256),
            False,
            AttentionBand(256, 0, BR),
        ),
        "full_attention": (
            dict(mask_type=NO_MASK),
            False,
            AttentionBand(None, None, BR),
        ),
        "full_attention_ignores_alignment": (
            dict(mask_type=NO_MASK, diagonal_alignment=TL_ALIGN),
            False,
            AttentionBand(None, None, BR),
        ),
        "full_attention_single_token_decode_is_causal": (
            dict(mask_type=NO_MASK, seqlen_q=1),
            False,
            AttentionBand(None, 0, BR),
        ),
        "full_attention_single_token_dense_stays_full": (
            dict(mask_type=NO_MASK, seqlen_q=1),
            True,
            AttentionBand(None, None, BR),
        ),
        "left_only_window_is_non_causal_top_left": (
            dict(mask_type=NO_MASK, sliding_window=256),
            False,
            AttentionBand(256, None, TL),
        ),
        "single_token_window_keeps_its_alignment": (
            dict(mask_type=NO_MASK, sliding_window=256, seqlen_q=1),
            False,
            AttentionBand(256, None, TL),
        ),
        "two_sided_bottom_right": (
            dict(
                mask_type=NO_MASK,
                sliding_window=256,
                right_bound=64,
                diagonal_alignment=BR_ALIGN,
            ),
            False,
            AttentionBand(256, 64, BR),
        ),
        "lookahead_top_left": (
            dict(mask_type=NO_MASK, right_bound=16),
            False,
            AttentionBand(None, 16, TL),
        ),
        "sliding_window_kind_is_the_trio": (
            dict(mask_type=SLIDING_WINDOW, sliding_window=128, right_bound=0),
            False,
            AttentionBand(128, 0, TL),
        ),
        # Arches without the band kernels: legacy causal body for NO_MASK, and the
        # equal-length fold even on the paged family (documented known gap).
        "gfx942_no_mask_is_legacy_causal": (
            dict(mask_type=NO_MASK, arch="gfx942"),
            False,
            AttentionBand(None, 0, BR),
        ),
        "gfx942_no_mask_window_is_legacy_causal_window": (
            dict(mask_type=NO_MASK, arch="gfx942", sliding_window=256),
            False,
            AttentionBand(256, 0, BR),
        ),
        "gfx942_top_left_equal_lengths_folds": (
            dict(mask_type=TOP_LEFT, arch="gfx942", seqlen_q=1024, seqlen_k=1024),
            False,
            AttentionBand(None, 0, BR),
        ),
    }

    def test_normalization_table(self):
        for name, (kw, uniform, want) in self._CASES.items():
            with self.subTest(case=name):
                self.assertEqual(
                    normalize_band(_req(**kw), uniform_lengths=uniform), want
                )

    def test_derived_flags(self):
        full = AttentionBand(None, None, BR)
        causal_window = AttentionBand(256, 0, TL)
        left_only = AttentionBand(256, None, TL)
        lookahead = AttentionBand(None, 16, TL)
        self.assertEqual(
            [
                (b.is_full, b.is_causal, b.is_real_band)
                for b in (full, causal_window, left_only, lookahead)
            ],
            [
                (True, False, False),
                (False, True, False),
                (False, False, True),
                (False, False, True),
            ],
        )
        self.assertEqual(full.kernel_right_bound, -1)
        self.assertEqual(lookahead.kernel_right_bound, 16)

    def test_every_dispatcher_reads_the_same_band(self):
        # The unified problem fields and the feature set are views of one band.
        for name, (kw, uniform, want) in self._CASES.items():
            if uniform:
                continue
            with self.subTest(case=name):
                req = _req(**kw)
                band = attention_band(req)
                self.assertEqual(
                    (band.top_left, band.kernel_right_bound),
                    (want.top_left, want.kernel_right_bound),
                )
                feats = req.features()
                self.assertEqual("band" in feats, want.is_real_band)
                self.assertEqual("full_attention" in feats, want.is_full)
                self.assertEqual("causal" in feats, want.is_causal)


class TestBandInputRules(unittest.TestCase):
    """Inputs that would otherwise be silently ignored or loosely accepted."""

    def _errors(self, **kw):
        from dispatch.attention.common import _request_errors

        return _request_errors(_req(**kw))

    def test_alignment_that_contradicts_a_causal_kind_is_rejected(self):
        for mask, bad, ok in (
            (TOP_LEFT, BR_ALIGN, TL_ALIGN),
            (BOTTOM_RIGHT, TL_ALIGN, BR_ALIGN),
        ):
            with self.subTest(mask=mask):
                self.assertTrue(
                    any(
                        "contradicts" in e
                        for e in self._errors(mask_type=mask, diagonal_alignment=bad)
                    )
                )
                self.assertEqual(
                    self._errors(mask_type=mask, diagonal_alignment=ok), []
                )
                self.assertEqual(self._errors(mask_type=mask), [])

    def test_external_slopes_require_alibi(self):
        self.assertTrue(
            any(
                "use_alibi_external_slopes requires use_alibi" in e
                for e in self._errors(use_alibi_external_slopes=True)
            )
        )
        self.assertEqual(
            self._errors(use_alibi=True, use_alibi_external_slopes=True), []
        )

    def test_unset_alignment_is_the_same_request_as_the_value_it_resolves_to(self):
        for mask, resolved in (
            (NO_MASK, TL_ALIGN),
            (TOP_LEFT, TL_ALIGN),
            (BOTTOM_RIGHT, BR_ALIGN),
        ):
            with self.subTest(mask=mask):
                self.assertEqual(
                    _req(mask_type=mask).normalized(),
                    _req(mask_type=mask, diagonal_alignment=resolved).normalized(),
                )
        self.assertNotEqual(
            _req(
                mask_type=NO_MASK, sliding_window=64, diagonal_alignment=TL_ALIGN
            ).normalized(),
            _req(
                mask_type=NO_MASK, sliding_window=64, diagonal_alignment=BR_ALIGN
            ).normalized(),
        )

    def test_sliding_window_kind_must_name_a_non_causal_or_windowed_band(self):
        needle = "names a band"
        for kw in (dict(), dict(right_bound=0), dict(right_bound=-1)):
            with self.subTest(kw=kw):
                self.assertTrue(
                    any(
                        needle in e
                        for e in self._errors(mask_type=SLIDING_WINDOW, **kw)
                    )
                )
        for kw in (
            dict(sliding_window=128),
            dict(sliding_window=128, right_bound=0),
            dict(right_bound=16),
        ):
            with self.subTest(kw=kw):
                self.assertEqual(self._errors(mask_type=SLIDING_WINDOW, **kw), [])

    def test_unserved_arches_and_explicit_windows_get_the_default_mask(self):
        # The gfx1151 / RDNA candidates build a unified problem only as a geometry
        # carrier (launch grid); it must not trip the band rules.
        for arch in ("gfx1151", "gfx1201", "gfx11-generic", "gfx12-generic"):
            with self.subTest(arch=arch):
                self.assertEqual(
                    attention_band(
                        _req(arch=arch, mask_type=SLIDING_WINDOW, window_left=31)
                    ),
                    AttentionBand(None, 0, BR),
                )
        self.assertEqual(
            attention_band(
                _req(mask_type=SLIDING_WINDOW, window_left=31, window_right=0)
            ),
            AttentionBand(None, 0, BR),
        )

    def test_explicit_window_fields_cannot_be_mixed_with_the_trio(self):
        for arch in ("gfx950", "gfx1151"):
            for extra in (dict(right_bound=4), dict(diagonal_alignment=BR_ALIGN)):
                with self.subTest(arch=arch, extra=extra):
                    errors = self._errors(
                        arch=arch, mask_type=SLIDING_WINDOW, window_left=127, **extra
                    )
                    self.assertTrue(any("must stay unset" in e for e in errors))
            self.assertEqual(
                self._errors(arch=arch, mask_type=SLIDING_WINDOW, window_left=127), []
            )

    def test_kernel_name_carries_the_window_for_every_mask(self):
        for label, (_, kw) in _CASES.items():
            names = {
                "none": dispatch_attention(_req(mask_type=BOTTOM_RIGHT, **kw)),
                "w256": dispatch_attention(
                    _req(mask_type=BOTTOM_RIGHT, sliding_window=256, **kw)
                ),
                "w512": dispatch_attention(
                    _req(mask_type=BOTTOM_RIGHT, sliding_window=512, **kw)
                ),
            }
            with self.subTest(candidate=label):
                kernel = {k: v.spec.kernel_name() for k, v in names.items()}
                self.assertEqual(len(set(kernel.values())), 3, kernel)
                self.assertIn("sw256", kernel["w256"].split("_"))

    def test_partial_tile_window_is_declined_not_served(self):
        # The dense window loops do not mask a partial last KV tile; the spec rejects
        # a partial-tile length plus a window so they never see one. The graph is not
        # ragged, so the reason names the lengths, the tiles and the window.
        from dispatch.attention import attention_candidates
        from rocke.dispatch.core import opt_in_probe

        # The window takes the 128-row tile, and the spec is never built, so the
        # expected text is spelled out per length instead of read from the refusal.
        for kw in (
            dict(sliding_window=128),
            dict(sliding_window=128, right_bound=0),
            dict(sliding_window=128, right_bound=64),
        ):
            for sq, sk, reason in (
                (
                    1000,
                    1050,
                    "seqlen_q 1000 is not a multiple of block_m 128; "
                    "seqlen_kv 1050 is not a multiple of block_n 64",
                ),
                (1024, 1050, "seqlen_kv 1050 is not a multiple of block_n 64"),
                (1000, 1024, "seqlen_q 1000 is not a multiple of block_m 128"),
            ):
                req = _req(
                    mask_type=NO_MASK, seqlen_q=sq, seqlen_k=sk, dtype="bf16", **kw
                )
                for c in attention_candidates():
                    if c.algorithm.startswith("attention_dense") and "gfx950" in c.name:
                        with self.subTest(kw=kw, lengths=(sq, sk), candidate=c.name):
                            ok, why = c.admits(opt_in_probe(req, c))
                            self.assertFalse(ok)
                            self.assertIn(
                                f"sliding_window needs whole tiles: {reason} "
                                "(the partial-tile",
                                why,
                            )
                            self.assertNotIn("ragged", why)


class TestBandNormalization(unittest.TestCase):
    """request -> (causal_top_left, right_bound) the unified kernels compute."""

    def _band(self, **kw):
        band = attention_band(_req(**kw))
        return band.top_left, band.kernel_right_bound

    def test_causal_kinds(self):
        self.assertEqual(self._band(mask_type=BOTTOM_RIGHT), (False, 0))
        self.assertEqual(self._band(mask_type=TOP_LEFT), (True, 0))
        # seqlen_q / seqlen_k are the batch MAXIMA for the paged unified kernels, so
        # equal maxima do not make every sequence q_len == kv_len: top-left must stay
        # top-left (it is only the same as bottom-right per uniform-length sequence).
        eq = dict(seqlen_q=1024, seqlen_k=1024)
        self.assertEqual(self._band(mask_type=TOP_LEFT, **eq), (True, 0))
        self.assertEqual(self._band(mask_type=BOTTOM_RIGHT, **eq), (False, 0))

    def test_equal_length_top_left_keeps_the_legacy_body_off_gfx950(self):
        # No top-left kernel on gfx942 / gfx1250: the legacy equal-length shortcut
        # remains there (right only for uniform lengths; documented limitation).
        eq = dict(seqlen_q=1024, seqlen_k=1024)
        for arch in ("gfx942", "gfx1250"):
            self.assertEqual(
                self._band(mask_type=TOP_LEFT, arch=arch, **eq), (False, 0), arch
            )

    def test_no_mask_is_full_attention(self):
        self.assertEqual(self._band(mask_type=NO_MASK), (False, -1))
        # Alignment is moot without any bound.
        self.assertEqual(
            self._band(mask_type=NO_MASK, diagonal_alignment=BR_ALIGN), (False, -1)
        )

    def test_no_mask_with_a_window_is_a_left_only_band(self):
        # cuDNN: a left bound with the right bound unset is a non-causal window.
        self.assertEqual(self._band(mask_type=NO_MASK, sliding_window=256), (True, -1))
        self.assertEqual(
            self._band(
                mask_type=NO_MASK, sliding_window=256, diagonal_alignment=BR_ALIGN
            ),
            (False, -1),
        )

    def test_two_sided_window_and_lookahead(self):
        for mask in (NO_MASK, SLIDING_WINDOW):
            with self.subTest(mask=mask):
                self.assertEqual(
                    self._band(mask_type=mask, sliding_window=256, right_bound=64),
                    (True, 64),
                )
                self.assertEqual(
                    self._band(mask_type=mask, right_bound=16, diagonal_alignment=1),
                    (False, 16),
                )

    def test_right_bound_zero_is_a_causal_window(self):
        self.assertEqual(
            self._band(mask_type=SLIDING_WINDOW, sliding_window=256, right_bound=0),
            (True, 0),
        )

    def test_equal_length_alignment_is_still_honoured_on_gfx950(self):
        # Same reason as for the causal kinds: equal batch maxima say nothing about the
        # per-sequence lengths, so the alignment must reach the kernel.
        eq = dict(seqlen_q=1024, seqlen_k=1024)
        self.assertEqual(
            self._band(mask_type=NO_MASK, sliding_window=128, right_bound=8, **eq),
            (True, 8),
        )
        self.assertEqual(
            self._band(
                mask_type=NO_MASK,
                sliding_window=128,
                right_bound=8,
                diagonal_alignment=BR_ALIGN,
                **eq,
            ),
            (False, 8),
        )

    def test_dense_still_folds_equal_length_alignment(self):
        # Dense takes uniform lengths, so the alignments really do coincide there.
        from dispatch.attention.gfx950_dense import _dense_band

        eq = dict(seqlen_q=1024, seqlen_k=1024)
        for kw in (
            dict(mask_type=TOP_LEFT),
            dict(mask_type=BOTTOM_RIGHT),
            dict(mask_type=NO_MASK, sliding_window=128, right_bound=8),
        ):
            with self.subTest(**kw):
                _causal, _right, moving = _dense_band(_req(**kw, **eq))
                self.assertFalse(moving)

    def test_problem_carries_the_band(self):
        p = attention_problem(
            _req(mask_type=NO_MASK, sliding_window=256, right_bound=64)
        )
        self.assertTrue(p.causal_top_left)
        self.assertEqual((p.right_bound, p.sliding_window), (64, 256))
        d = attention_problem(_req(mask_type=BOTTOM_RIGHT))
        self.assertTrue(d.default_mask)

    def test_right_bound_past_i32_far_folds_to_unbounded(self):
        """``right_bound >= I32_FAR`` (2**30) is past every key; the kernels reject
        it (``q + right_bound`` would overflow i32), so dispatch serves it as -1."""
        for name in ("unified_2d", "unified_3d"):
            _, base = _CASES[name]
            for kw in (
                dict(mask_type=NO_MASK),
                dict(mask_type=SLIDING_WINDOW, sliding_window=256),
            ):
                for right in (I32_FAR, 2**31 - 1):
                    with self.subTest(case=name, right_bound=right, **kw):
                        req = _req(**base, **kw, right_bound=right)
                        band = attention_band(req)
                        self.assertIsNone(band.right_bound)
                        self.assertEqual(band.kernel_right_bound, -1)
                        self.assertEqual(attention_problem(req).right_bound, -1)
                with self.subTest(case=name, right_bound=I32_FAR - 1, **kw):
                    kept = attention_band(_req(**base, **kw, right_bound=I32_FAR - 1))
                    self.assertEqual(kept.kernel_right_bound, I32_FAR - 1)

    def test_invalid_bands_are_rejected_with_a_reason(self):
        bad = [
            ("names a band", dict(mask_type=SLIDING_WINDOW)),
            ("right_bound must be", dict(mask_type=NO_MASK, right_bound=-2)),
            (
                "diagonal_alignment must be",
                dict(mask_type=NO_MASK, diagonal_alignment=2),
            ),
            ("applies only to NO_MASK", dict(mask_type=BOTTOM_RIGHT, right_bound=8)),
        ]
        # A window at or past I32_FAR (2**30) is past every key, and the kernels'
        # i32 window terms would overflow: refused on gfx942 and gfx950, whatever
        # the mask kind.
        for arch in ("gfx942", "gfx950"):
            for mask_type in (NO_MASK, SLIDING_WINDOW, TOP_LEFT, BOTTOM_RIGHT):
                for window in (I32_FAR, 2**31 - 1):
                    bad.append(
                        (
                            re.escape(
                                "sliding_window must be < 1073741824 (2**30): a "
                                "larger bound is past every key and would overflow "
                                "the i32 band arithmetic; use 0 for no window, got "
                                f"{window}"
                            ),
                            dict(
                                arch=arch,
                                dtype="fp16",
                                mask_type=mask_type,
                                sliding_window=window,
                            ),
                        )
                    )
        for needle, kw in bad:
            with self.subTest(needle=needle, **kw):
                with self.assertRaisesRegex(ValueError, needle):
                    dispatch_attention(_req(**kw))

    def test_largest_window_below_i32_far_is_kept(self):
        """The window cap starts at I32_FAR: one key less is a window like any
        other, on gfx942 and gfx950."""
        for arch in ("gfx942", "gfx950"):
            with self.subTest(arch=arch):
                req = _req(
                    arch=arch,
                    dtype="fp16",
                    mask_type=SLIDING_WINDOW,
                    sliding_window=I32_FAR - 1,
                    right_bound=0,
                )
                self.assertEqual(attention_band(req).left_bound, I32_FAR - 1)
                self.assertEqual(attention_problem(req).sliding_window, I32_FAR - 1)

    def test_causal_kinds_accept_an_explicit_zero_right_bound(self):
        for mask in (TOP_LEFT, BOTTOM_RIGHT):
            self.assertEqual(self._band(mask_type=mask, right_bound=0)[1], 0)

    def test_features(self):
        f = lambda **kw: _req(**kw).features()  # noqa: E731
        self.assertEqual(f(mask_type=NO_MASK), {"full_attention"})
        self.assertEqual(
            f(mask_type=NO_MASK, seqlen_q=1), {"causal", "causal_bottom_right"}
        )
        self.assertEqual(
            f(mask_type=NO_MASK, sliding_window=256), {"band", "sliding_window"}
        )
        self.assertEqual(f(mask_type=NO_MASK, right_bound=16), {"band"})
        self.assertEqual(
            f(mask_type=NO_MASK, sliding_window=256, right_bound=0),
            {"causal", "sliding_window"},
        )
        self.assertEqual(
            f(
                mask_type=NO_MASK,
                sliding_window=256,
                right_bound=0,
                diagonal_alignment=BR_ALIGN,
            ),
            {"causal", "causal_bottom_right", "sliding_window"},
        )
        self.assertEqual(f(mask_type=TOP_LEFT), {"causal"})

    def test_strided_decode_serves_only_the_causal_body(self):
        # The strided-KV decode candidate has no band support: it keeps single-token
        # full attention (identical to causal) and rejects every real band.
        from dispatch.attention import strided_decode

        candidate = strided_decode.make_candidate()
        strided = dict(kv_layout="strided", kv_block_size=64, seqlen_q=1, seqlen_k=65)
        self.assertTrue(candidate.admits(_req(mask_type=NO_MASK, **strided))[0])
        for kw in (dict(right_bound=4), dict(sliding_window=8)):
            with self.subTest(kw=kw):
                ok, why = candidate.admits(
                    _req(mask_type=NO_MASK, **dict(strided, **kw))
                )
                self.assertFalse(ok)
                self.assertIn("band", why)


class TestBandDistinctIdentity(unittest.TestCase):
    def test_every_unified_candidate_separates_top_left_from_bottom_right(self):
        for label, (spec_id, kw) in _CASES.items():
            with self.subTest(candidate=label):
                tl = dispatch_attention(_req(mask_type=TOP_LEFT, **kw))
                br = dispatch_attention(_req(mask_type=BOTTOM_RIGHT, **kw))
                self.assertEqual(tl.candidate.spec_id, spec_id)
                self.assertEqual(br.candidate.spec_id, spec_id)
                self.assertTrue(tl.spec.causal_top_left)
                self.assertFalse(br.spec.causal_top_left)
                self.assertNotEqual(tl.spec.kernel_name(), br.spec.kernel_name())
                self.assertIn("tl", tl.spec.kernel_name().split("_"))
                self.assertNotIn("tl", br.spec.kernel_name().split("_"))

    def test_alibi_is_its_own_kernel_with_the_off_identity_unchanged(self):
        # ALiBi-off specs must keep the identity (hash payload) stored caches hold.
        on = dispatch_attention(_req(mask_type=TOP_LEFT, use_alibi=True)).spec
        off = dispatch_attention(_req(mask_type=TOP_LEFT)).spec
        self.assertTrue(on.use_alibi)
        self.assertFalse(off.use_alibi)
        self.assertNotEqual(on.identity(), off.identity())
        self.assertIn("alibi", on.kernel_name().split("_"))
        self.assertNotIn("alibi", off.kernel_name().split("_"))
        self.assertNotIn("use_alibi", off.identity())
        self.assertIn("use_alibi", on.identity())

    def test_top_left_at_equal_length_is_still_the_top_left_kernel(self):
        # The request's seqlen_q / seqlen_k are batch maxima for the unified family, so
        # a "square" TOP_LEFT request can still carry q != kv sequences (the PR's own
        # ``mixed`` cohort: (512,512), (700,200), (200,700), (64,64)). It must run the
        # top-left body, not be folded into the bottom-right one.
        for label, (_, kw) in _CASES.items():
            kw = dict(kw, seqlen_k=kw.get("seqlen_q", 2048))
            with self.subTest(candidate=label):
                try:
                    tl = dispatch_attention(_req(mask_type=TOP_LEFT, **kw))
                    br = dispatch_attention(_req(mask_type=BOTTOM_RIGHT, **kw))
                except ValueError:
                    continue  # shape leaves this cohort once sq == sk
                self.assertTrue(tl.spec.causal_top_left)
                self.assertFalse(br.spec.causal_top_left)
                self.assertNotEqual(tl.spec.kernel_name(), br.spec.kernel_name())

    def test_the_mixed_cohort_request_selects_top_left(self):
        # The reviewer's repro: batch maxima 700 / 700 over a mixed-length cohort.
        req = _req(
            batch=4,
            nhead_q=16,
            nhead_k=2,
            seqlen_q=700,
            seqlen_k=700,
            dtype="fp16",
            mask_type=TOP_LEFT,
        )
        band = attention_band(req)
        self.assertEqual((band.top_left, band.kernel_right_bound), (True, 0))
        self.assertTrue(dispatch_attention(req).spec.causal_top_left)

    def test_no_mask_is_its_own_kernel_on_every_unified_candidate(self):
        # Full attention must be neither aliased onto the causal kernels nor onto
        # top-left, even at equal length (where top-left and bottom-right coincide
        # but full attention does not).
        for label, (_, kw) in _CASES.items():
            for equal in (False, True):
                kw2 = dict(kw)
                if equal:
                    kw2["seqlen_k"] = kw2.get("seqlen_q", 2048)
                with self.subTest(candidate=label, equal_length=equal):
                    try:
                        nm = dispatch_attention(_req(mask_type=NO_MASK, **kw2))
                        br = dispatch_attention(_req(mask_type=BOTTOM_RIGHT, **kw2))
                        tl = dispatch_attention(_req(mask_type=TOP_LEFT, **kw2))
                    except ValueError:
                        continue  # shape leaves this cohort at equal length
                    self.assertEqual(br.spec.right_bound, 0)
                    if kw2.get("seqlen_q") == 1:
                        # One query row sees every key, exactly as bottom-right causal
                        # does, so single-token decode keeps its causal kernel.
                        self.assertEqual(nm.spec.kernel_name(), br.spec.kernel_name())
                        continue
                    self.assertEqual(nm.spec.right_bound, -1)
                    self.assertIn("rbu", nm.spec.kernel_name().split("_"))
                    self.assertNotEqual(nm.spec.kernel_name(), br.spec.kernel_name())
                    self.assertNotEqual(nm.spec.kernel_name(), tl.spec.kernel_name())

    def test_each_band_is_its_own_kernel(self):
        bands = {
            "causal_window": dict(mask_type=TOP_LEFT, sliding_window=256),
            "left_only_tl": dict(mask_type=NO_MASK, sliding_window=256),
            "left_only_br": dict(
                mask_type=NO_MASK, sliding_window=256, diagonal_alignment=BR_ALIGN
            ),
            "two_sided_64": dict(mask_type=NO_MASK, sliding_window=256, right_bound=64),
            "two_sided_32": dict(mask_type=NO_MASK, sliding_window=256, right_bound=32),
            "lookahead_tl": dict(mask_type=NO_MASK, right_bound=16),
            "lookahead_br": dict(
                mask_type=NO_MASK, right_bound=16, diagonal_alignment=BR_ALIGN
            ),
            "full": dict(mask_type=NO_MASK),
            "causal_br": dict(mask_type=BOTTOM_RIGHT),
        }
        with _GfxArch("gfx950"):
            problems = {k: attention_problem(_req(**v)) for k, v in bands.items()}
            for name, key in (
                ("_tiled_cache_key", lambda p: au._tiled_cache_key(p, "gfx950")),
                ("_cache_key", lambda p: au._cache_key(p, "gfx950")),
                ("_cheap_2d_sig", au._cheap_2d_sig),
            ):
                self.assertEqual(
                    len({key(p) for p in problems.values()}), len(bands), name
                )
        names = {
            k: dispatch_attention(_req(**v)).spec.kernel_name()
            for k, v in bands.items()
        }
        self.assertEqual(len(set(names.values())), len(bands), names)
        # Same band spelled two ways (kind vs trio) is the same kernel.
        self.assertEqual(
            names["causal_window"],
            dispatch_attention(
                _req(mask_type=SLIDING_WINDOW, sliding_window=256, right_bound=0)
            ).spec.kernel_name(),
        )

    def test_3d_cache_key_separates_masks(self):
        with _GfxArch("gfx950"):
            keys = {
                au._tiled_3d_cache_key(
                    attention_problem(_req(seqlen_q=2, **kw)), "gfx950"
                )
                for kw in (
                    dict(mask_type=BOTTOM_RIGHT),
                    dict(mask_type=TOP_LEFT),
                    dict(mask_type=NO_MASK),
                    dict(mask_type=NO_MASK, right_bound=8),
                )
            }
        self.assertEqual(len(keys), 4)

    def test_dense_serves_the_bands_it_implements_and_rejects_the_rest(self):
        # Dense implements the (left, right) band on the top-left diagonal and full
        # attention (including ragged cross-length). Anything it cannot compute exactly
        # is rejected rather than served as a different mask. Dense candidates are
        # opt-in, so probe them pinned (what a sweep does).
        from dispatch.attention import attention_candidates
        from rocke.dispatch.core import opt_in_probe

        def dense(req):
            return {
                c.name: c.admits(opt_in_probe(req, c))
                for c in attention_candidates()
                if c.algorithm.startswith("attention_dense")
            }

        for kw in (
            dict(mask_type=NO_MASK, sliding_window=256),
            dict(mask_type=NO_MASK, right_bound=16),
            dict(mask_type=NO_MASK, sliding_window=256, right_bound=64),
        ):
            with self.subTest(**kw):
                admitted = [n for n, (ok, _) in dense(_req(**kw)).items() if ok]
                self.assertIn("attention_gfx950_dense_grid", admitted)
        with self.subTest("bottom-right alignment + window"):
            results = dense(
                _req(
                    mask_type=NO_MASK,
                    sliding_window=256,
                    diagonal_alignment=BR_ALIGN,
                )
            )
            self.assertFalse(results["attention_gfx950_dense_grid"][0])
            self.assertIn(
                "bottom-right alignment", results["attention_gfx950_dense_grid"][1]
            )
        # Auto still routes the bands to the unified kernels (dense is opt-in).
        self.assertEqual(
            dispatch_attention(
                _req(mask_type=NO_MASK, sliding_window=256)
            ).candidate.spec_id,
            "unified_2d",
        )

    def test_default_cache_keys_are_unchanged_by_the_new_fields(self):
        # The suffix only appears for a non-default band, so existing keys are
        # identical to before the fields existed.
        with _GfxArch("gfx950"):
            p = attention_problem(_req(mask_type=BOTTOM_RIGHT))
            self.assertTrue(p.default_mask)
            for marker in ("top-left", "right_bound"):
                self.assertNotIn(marker, au._tiled_cache_key(p, "gfx950"))
                self.assertNotIn(marker, au._cache_key(p, "gfx950"))


class TestBandLowering(unittest.TestCase):
    def _lower(self, kernel):
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

        text = _lower_kernel_to_llvm_python(kernel, arch="gfx950")
        return text.replace(kernel.name, "KERNEL")

    def test_every_band_is_a_distinct_body_on_2d_3d_and_scalar(self):
        from builders.common import attention_spec_builder as bld
        from kernels.common.attention_unified import (
            UnifiedAttention2DSpec,
            UnifiedAttention3DSpec,
            build_unified_attention_2d,
            build_unified_attention_3d,
        )
        from kernels.gfx950.attention_tiled_2d import build_unified_attention_2d_tiled
        from kernels.gfx950.attention_tiled_3d import build_unified_attention_3d_tiled

        bands = [
            dict(mask_type=BOTTOM_RIGHT),
            dict(mask_type=TOP_LEFT),
            dict(mask_type=NO_MASK),
            dict(mask_type=NO_MASK, right_bound=8),
            dict(mask_type=NO_MASK, right_bound=16),
            dict(mask_type=TOP_LEFT, sliding_window=128),
            dict(mask_type=NO_MASK, sliding_window=128),
            dict(mask_type=NO_MASK, sliding_window=128, right_bound=16),
        ]
        with _GfxArch("gfx950"):
            p2 = [attention_problem(_req(**b)) for b in bands]
            p3 = [attention_problem(_req(seqlen_q=2, **b)) for b in bands]
            s2 = [bld._spec_gfx950_generic(p, "gfx950") for p in p2]
            s3 = [bld._spec_generic_3d(p, "gfx950") for p in p3]
        builders = [
            (s2, lambda sp: build_unified_attention_2d_tiled(sp, arch="gfx950")),
            (s3, lambda sp: build_unified_attention_3d_tiled(sp, arch="gfx950")),
            (
                [UnifiedAttention2DSpec(p) for p in p2],
                lambda sp: build_unified_attention_2d(sp, arch="gfx950"),
            ),
            (
                [UnifiedAttention3DSpec(p, num_segments=8) for p in p3],
                lambda sp: build_unified_attention_3d(sp, arch="gfx950"),
            ),
        ]
        for specs, build in builders:
            names = [sp.kernel_name() for sp in specs]
            bodies = [self._lower(build(sp)) for sp in specs]
            self.assertEqual(len(set(names)), len(bands), names)
            self.assertEqual(len(set(bodies)), len(bands), names)

    def test_spec_rejects_right_bound_with_alibi_or_qq_bias(self):
        from builders.common import attention_spec_builder as bld

        with _GfxArch("gfx950"):
            spec = bld._spec_gfx950_generic(
                attention_problem(_req(mask_type=NO_MASK)), "gfx950"
            )
        self.assertEqual(spec.right_bound, -1)
        for over in (dict(use_alibi=True), dict(use_qq_bias=True)):
            with self.subTest(**over), self.assertRaises(ValueError):
                replace(spec, **over)
        with self.assertRaises(ValueError):
            replace(spec, right_bound=-2)
        # A causal spec is not rejected on the right-bound rule, and a window is fine
        # with a right bound.
        for over in (dict(right_bound=0, use_alibi=True), dict(sliding_window=128)):
            try:
                replace(spec, **over)
            except ValueError as exc:  # other (transposed-VALU) rules may still apply
                self.assertNotIn("right_bound", str(exc))


class TestMaskGates(unittest.TestCase):
    def test_alibi_is_refused_on_arches_without_an_alibi_kernel(self):
        from dispatch.attention.common import _unified_path_coverage, attention_problem

        # gfx1250's shape runs plain on split-KV, so only ALiBi refuses it.
        gfx1250 = dict(
            arch="gfx1250", nhead_k=4, hdim_q=64, hdim_v=64, kv_block_size=32
        )
        for kw, path in (
            (gfx1250, "2d"),
            (gfx1250, "3d"),
            (dict(arch="gfx1151"), "2d"),
            (dict(arch="gfx1151"), "3d"),
        ):
            req = _req(mask_type=BOTTOM_RIGHT, use_alibi=True, **kw)
            with self.subTest(arch=kw["arch"], path=path):
                ok, why = _unified_path_coverage(
                    req, attention_problem(req), path, kw["arch"]
                )
                self.assertFalse(ok)
                if kw is gfx1250:
                    self.assertIn("ALiBi", why)
        plain = _req(mask_type=BOTTOM_RIGHT, seqlen_q=1, **gfx1250)
        ok, why = _unified_path_coverage(
            plain, attention_problem(plain), "3d", "gfx1250"
        )
        self.assertTrue(ok, why)

    def test_gates_reject_right_bound_with_alibi_or_qq_bias(self):
        for over in (dict(use_alibi=True), dict(use_qq_bias=True)):
            problem = au.UnifiedAttentionProblem(**_problem_kw(right_bound=-1, **over))
            ok, why = au._reject_mask_semantics(problem)
            self.assertFalse(ok)
            self.assertIn("causal masks", why)

    def test_alibi_lse_needs_the_top_left_diagonal(self):
        problem = au.UnifiedAttentionProblem(
            **_problem_kw(right_bound=0, use_alibi=True, emit_lse=True)
        )
        ok, why = au._reject_mask_semantics(problem)
        self.assertFalse(ok)
        self.assertIn("top-left", why)
        top_left = au.UnifiedAttentionProblem(
            **_problem_kw(
                right_bound=0, causal_top_left=True, use_alibi=True, emit_lse=True
            )
        )
        self.assertIsNone(au._reject_mask_semantics(top_left))

    def test_gfx942_top_left_alibi_lse_names_the_missing_kernel(self):
        # Folded to bottom-right it would be refused as undefined; it is top-left.
        kw = dict(arch="gfx942", seqlen_q=1024, seqlen_k=1024, use_alibi=True)
        problem = attention_problem(_req(mask_type=TOP_LEFT, emit_lse=True, **kw))
        ok, why = au._reject_mask_on_arch(problem, "gfx942")
        self.assertFalse(ok)
        self.assertIn("top-left", why)
        self.assertFalse(
            attention_problem(_req(mask_type=TOP_LEFT, **kw)).causal_top_left
        )

    def test_alibi_with_sinks_needs_the_top_left_diagonal(self):
        for over, defined in (
            (dict(right_bound=0), False),
            (dict(right_bound=0, causal_top_left=True), True),
            (dict(right_bound=0, sliding_window=64), False),
            (dict(right_bound=0, causal_top_left=True, sliding_window=64), True),
        ):
            with self.subTest(**over):
                problem = au.UnifiedAttentionProblem(
                    **_problem_kw(use_alibi=True, use_sinks=True, **over)
                )
                rejected = au._reject_mask_semantics(problem)
                if defined:
                    self.assertIsNone(rejected)
                else:
                    ok, why = rejected
                    self.assertFalse(ok)
                    self.assertIn("sinks", why)

    def test_square_alibi_lse_or_sinks_stays_top_left(self):
        # Folded to bottom-right it would be refused as undefined.
        kw = dict(seqlen_q=1024, seqlen_k=1024, use_alibi=True)
        for arch, extra in itertools.product(
            ("gfx942", "gfx950"), ("emit_lse", "use_sinks")
        ):
            with self.subTest(arch=arch, extra=extra):
                req = _req(arch=arch, mask_type=TOP_LEFT, **kw, **{extra: True})
                self.assertTrue(attention_problem(req).causal_top_left)

    def test_a_window_with_any_right_bound_is_valid(self):
        for right in (-1, 0, 8):
            problem = au.UnifiedAttentionProblem(
                **_problem_kw(sliding_window=64, right_bound=right)
            )
            self.assertIsNone(au._reject_mask_semantics(problem))

    def test_invalid_problem_right_bound_is_rejected(self):
        with self.assertRaises(ValueError):
            au.UnifiedAttentionProblem(**_problem_kw(right_bound=-2))

    def test_tiled_gates_accept_bands_on_gfx950(self):
        with _GfxArch("gfx950"):
            for kw in (
                dict(mask_type=NO_MASK),
                dict(mask_type=NO_MASK, sliding_window=256, right_bound=32),
                dict(mask_type=TOP_LEFT, sliding_window=256),
            ):
                self.assertTrue(
                    au.supports_native_unified_attention_tiled(
                        attention_problem(_req(**kw)), "gfx950"
                    )[0]
                )
                self.assertTrue(
                    au.supports_native_unified_attention_3d_tiled(
                        attention_problem(_req(seqlen_q=2, **kw)), arch="gfx950"
                    )[0]
                )


class TestBandOffGfx950(unittest.TestCase):
    """The gfx942 / gfx1250 tiled kernels are causal-only. NO_MASK is the request
    default, so (KNOWN GAP, pinned here) it keeps being served by the existing causal
    body there; every other band is rejected explicitly."""

    def test_no_mask_requests_keep_the_legacy_body(self):
        for arch in ("gfx942", "gfx1250"):
            with self.subTest(arch=arch):
                self.assertTrue(
                    attention_problem(_req(mask_type=NO_MASK, arch=arch)).default_mask
                )
                # Legacy convention: a window on the default mask is a causal window.
                p = attention_problem(
                    _req(mask_type=NO_MASK, sliding_window=256, arch=arch)
                )
                self.assertTrue(p.default_mask)
                self.assertEqual(p.sliding_window, 256)

    def test_non_causal_bands_are_rejected_with_a_reason(self):
        for arch in ("gfx942", "gfx1250"):
            for kw in (
                dict(mask_type=NO_MASK, right_bound=16),
                dict(mask_type=NO_MASK, sliding_window=256, right_bound=64),
                dict(mask_type=SLIDING_WINDOW, sliding_window=256),
                # The I32_FAR fold runs after this arch gate: folded first, these
                # would take the legacy causal body here.
                dict(mask_type=NO_MASK, right_bound=2**31 - 1),
                dict(mask_type=NO_MASK, sliding_window=256, right_bound=I32_FAR),
            ):
                with self.subTest(arch=arch, **kw):
                    with self.assertRaisesRegex(ValueError, "gfx950 only"):
                        dispatch_attention(_req(arch=arch, dtype="fp16", **kw))

    def test_a_causal_window_via_the_trio_is_accepted_off_gfx950(self):
        req = _req(
            arch="gfx942",
            dtype="fp16",
            mask_type=SLIDING_WINDOW,
            sliding_window=256,
            right_bound=0,
        )
        self.assertEqual(dispatch_attention(req).spec.right_bound, 0)

    def test_direct_non_default_problems_are_rejected_by_tiled_gates(self):
        for arch in ("gfx942", "gfx1250"):
            for over in (
                dict(causal_top_left=True),
                dict(right_bound=-1),
                dict(right_bound=8, sliding_window=64),
            ):
                with self.subTest(arch=arch, **over), _GfxArch(arch):
                    problem = au.UnifiedAttentionProblem(**_problem_kw(**over))
                    for gate in (
                        au.supports_native_unified_attention_tiled,
                        au.supports_native_unified_attention_3d_tiled,
                    ):
                        ok, why = gate(problem, arch)
                        self.assertFalse(ok)
                        self.assertIn("does not implement", why)

    def test_gfx942_dense_pipe_rejects_non_default_masks(self):
        from dispatch.attention import attention_candidates

        cand = next(
            c for c in attention_candidates() if c.name == "attention_gfx942_dense_pipe"
        )
        req = _req(
            arch="gfx942", dtype="fp16", mask_type=TOP_LEFT, algorithm="dense_pipe"
        )
        self.assertFalse(cand.admits(req)[0])
        with mock.patch.object(au, "_resolve_attention_arch", return_value="gfx942"):
            self.assertIn("bottom-right", cand._supports(req)[1])


class TestUnifiedAlibiRouting(unittest.TestCase):
    """ALiBi reaches the tiled unified paths on gfx942 / gfx950 only."""

    def test_both_slope_modes_route_to_the_tiled_paths(self):
        for arch in ("gfx942", "gfx950"):
            for external in (False, True):
                for spec_id, kw in (_CASES["unified_2d"], _CASES["unified_3d"]):
                    req = _req(
                        arch=arch,
                        mask_type=BOTTOM_RIGHT,
                        use_alibi=True,
                        use_alibi_external_slopes=external,
                        **kw,
                    )
                    with self.subTest(arch=arch, external=external, path=spec_id):
                        self.assertEqual(
                            dispatch_attention(req).candidate.spec_id, spec_id
                        )

    def test_lse_off_the_top_left_diagonal_is_refused(self):
        req = _req(mask_type=BOTTOM_RIGHT, use_alibi=True, emit_lse=True)
        with self.assertRaises(ValueError):
            dispatch_attention(req)
        top_left = _req(mask_type=TOP_LEFT, use_alibi=True, emit_lse=True)
        self.assertTrue(dispatch_attention(top_left).spec.causal_top_left)


class TestTuningBindingAlibiSlopes(unittest.TestCase):
    """The unified tuning binding takes ``alibi_slopes`` exactly when the request
    asks for caller slopes: a null pointer selects the built-in slopes, so a
    forgotten tensor would silently change the bias."""

    def test_slopes_bound_iff_the_request_says_external(self):
        from types import SimpleNamespace

        from dispatch.attention import bindings

        problem = au.UnifiedAttentionProblem(
            **_problem_kw(use_alibi=True, causal_top_left=True)
        )
        tensors = {"problem": problem, "q": None, "k": None, "v": None, "out": None}
        for external, slopes, match in (
            (True, None, "requires tensors\\['alibi_slopes'\\]"),
            (False, object(), "use_alibi_external_slopes is off"),
        ):
            request = SimpleNamespace(use_alibi_external_slopes=external)
            with (
                self.subTest(external=external),
                mock.patch.object(bindings, "validate_tuning_attention_contract"),
                mock.patch.object(
                    bindings, "validate_tuning_attention_tensors", return_value=64
                ),
            ):
                binding = bindings.bind_tuning_attention_torch(
                    request,
                    SimpleNamespace(
                        path="2d",
                        launch_grid=lambda _problem: (1, 1, 1),
                        launch_block=lambda: (256, 1, 1),
                    ),
                    tensors,
                )
                with self.assertRaisesRegex(ValueError, match):
                    binding.launch(alibi_slopes=slopes)


class TestTuningContractAlibi(unittest.TestCase):
    """A kernel spec whose ALiBi flag disagrees with the problem would run and
    drop or add the term, so the tuning contract refuses it."""

    def test_binding_rejects_a_kernel_spec_that_disagrees_on_alibi(self):
        from dispatch.attention.bindings import validate_tuning_attention_contract
        from dispatch.attention.common import _tuning_problem

        for arch in ("gfx942", "gfx950"):
            for spec_id, kw in (
                (f"{arch}_u2d_narrow_nw1_mw16_t1xb_llvm", _CASES["unified_2d"][1]),
                (f"{arch}_u3d_splitkv_seg16_t1xb", _CASES["unified_3d"][1]),
            ):
                for alibi in (True, False):
                    req = _req(
                        arch=arch,
                        mask_type=BOTTOM_RIGHT,
                        use_alibi=alibi,
                        algorithm="unified_tuning",
                        spec_id=spec_id,
                        **kw,
                    )
                    spec = dispatch_attention(req).spec
                    spec = replace(
                        spec, kernel_spec=replace(spec.kernel_spec, use_alibi=not alibi)
                    )
                    with self.subTest(spec_id=spec_id, alibi=alibi):
                        with self.assertRaisesRegex(
                            ValueError, "kernel_spec.use_alibi"
                        ):
                            validate_tuning_attention_contract(
                                req, _tuning_problem(req), spec
                            )


if __name__ == "__main__":
    unittest.main()
