# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the gfx942 ``attention_dense`` dispatcher wiring.

Required by ``library/dispatch/AGENTS.md`` step 5 of "How to add a new
specialized candidate". Covers:
  - the candidate is registered and discoverable, with the right spec_id/algorithm
  - OPT-IN ONLY: nothing short of pinning ``algorithm`` + ``spec_id`` selects it,
    despite priority 3 outranking every other attention candidate
  - selection returns an ``AttentionTuningSpec`` (``path="dense"``) whose
    ``tuning_id`` replays; ``auto`` is the default spec
  - routing on gfx942, and rejection of every out-of-scope request
  - the default spec turns the persistent grid on at D128; ``persistent`` and
    ``waves_per_eu`` are knobs of the candidate
  - both gfx942 dense grids read ``batch`` / ``seqlen_q`` / ``seqlen_kv`` and both
    head counts as runtime kernel params, so those fields drop out of
    ``kernel_name()`` and the cache key and the dispatched signature includes them.
    The persistent grid adds a fast-division magic/shift pair per work-decode
    divisor, and keys its decode order by the resolved (not raw 'auto') value.
"""

from __future__ import annotations

import dataclasses
import unittest
from itertools import islice

import kernels.common.attention_unified as au
from dispatch.attention import (
    AttentionMaskType,
    AttentionRequest,
    AttentionTuningSpec,
    attention_candidates,
    attention_tuning_spec,
    dispatch_attention,
    iter_registered_attention_combos,
    tuning_spec_with_knobs,
)
from dispatch.attention.gfx942_dense import tuned_base_spec
from kernels.common._attention_dense_strides import (
    DENSE_STRIDE_NAMES,
    packed_launch_strides,
)
from kernels.common.attention_dense_spec import (
    AttentionDenseSpec,
    attention_dense_cache_key,
)
from kernels.gfx942.attention_dense import (
    Gfx942AttentionDenseSpec,
    attention_dense_runtime_args,
    attention_dense_signature,
    build_attention_dense,
    supports_attention_dense,
)
from rocke.helpers.magic_division import calculate_magic_numbers
from rocke.tests.host_arrays import HostArray

_NAME = "attention_gfx942_dense"
_SPEC_ID = "gfx942_dense"
# Every gfx942 dense candidate, (name, spec_id): all opt-in, all priority 3.
_VARIANTS = (
    (_NAME, _SPEC_ID),
    ("attention_gfx942_dense_qbminor", "gfx942_dense_qbminor"),
    ("attention_gfx942_dense_persist_aot", "gfx942_dense_persist_aot"),
    ("attention_gfx942_dense_btminor_aot", "gfx942_dense_btminor_aot"),
    ("attention_gfx942_dense_hqswz_aot", "gfx942_dense_hqswz_aot"),
)


def _req(**kw) -> AttentionRequest:
    base = dict(
        batch=1,
        nhead_q=128,
        nhead_k=8,
        seqlen_q=2048,
        seqlen_k=2048,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        mask_type=1,
        algorithm="attention_dense",
        spec_id=_SPEC_ID,
    )
    base.update(kw)
    return AttentionRequest(**base)


def _persistent_spec(
    req: AttentionRequest, decode: str | None = None
) -> Gfx942AttentionDenseSpec:
    """The dispatched persistent spec for ``req``, its decode order pinned to
    ``decode`` when given. Pinned on the spec, not as a knob: the knob refuses an
    order that only restates what ``auto`` resolves to, which is exactly the
    identity the cache-key tests compare."""
    spec = _spec(req, persistent=True)
    return spec if decode is None else dataclasses.replace(spec, persist_decode=decode)


def _spec(req: AttentionRequest, **knobs) -> Gfx942AttentionDenseSpec:
    """The candidate's kernel spec for ``req``, with ``knobs`` applied."""
    if knobs:
        return tuning_spec_with_knobs(req, _SPEC_ID, knobs).kernel_spec
    return attention_tuning_spec(req, _SPEC_ID).kernel_spec


def _candidate(name: str = _NAME):
    return next(c for c in attention_candidates() if c.name == name)


class _Gfx942Arch:
    """Pin _RESOLVED_ATTENTION_ARCH so routing does not depend on the host GPU."""

    def __enter__(self):
        self._old = au._RESOLVED_ATTENTION_ARCH
        au._RESOLVED_ATTENTION_ARCH = "gfx942"
        return self

    def __exit__(self, *_):
        au._RESOLVED_ATTENTION_ARCH = self._old


class TestGfx942DenseRegistration(unittest.TestCase):
    def test_candidate_is_registered(self):
        """A new gfx942 dense candidate must join _VARIANTS, or the opt-in tests
        below never see it."""
        registered = {
            c.name
            for c in attention_candidates()
            if c.algorithm == "attention_dense" and c.name.startswith(_NAME)
        }
        self.assertEqual(registered, {name for name, _ in _VARIANTS})

    def test_spec_id_and_algorithm(self):
        for name, spec_id in _VARIANTS:
            with self.subTest(spec_id=spec_id):
                c = _candidate(name)
                self.assertEqual(c.spec_id, spec_id)
                self.assertEqual(c.algorithm, "attention_dense")
                self.assertTrue(c.opt_in)

    def test_priority_outranks_every_other_candidate(self):
        """Documents WHY the opt-in gate matters: nothing else holds these arms back."""
        for name, spec_id in _VARIANTS:
            with self.subTest(spec_id=spec_id):
                c = _candidate(name)
                others = [o for o in attention_candidates() if o.name != name]
                self.assertTrue(all(c.priority <= o.priority for o in others))


class TestGfx942DenseOptIn(unittest.TestCase):
    def test_unpinned_requests_never_select_it(self):
        with _Gfx942Arch():
            for name, spec_id in _VARIANTS:
                for kw in (
                    dict(algorithm="auto", spec_id="auto"),
                    dict(algorithm="auto", spec_id=spec_id),
                    dict(algorithm="attention_dense", spec_id="auto"),
                ):
                    with self.subTest(candidate=name, **kw):
                        ok, why = _candidate(name).admits(_req(**kw))
                        self.assertFalse(ok)
                        self.assertIn("opt-in", why)
            routed = dispatch_attention(_req(algorithm="auto", spec_id="auto"))
            self.assertNotIn(routed.candidate.name, {name for name, _ in _VARIANTS})

    def test_routes_on_explicit_pin(self):
        with _Gfx942Arch():
            for name, spec_id in _VARIANTS:
                with self.subTest(spec_id=spec_id):
                    r = dispatch_attention(_req(spec_id=spec_id))
                    self.assertEqual(r.candidate.name, name)
                    self.assertIsInstance(r.spec, AttentionTuningSpec)
                    self.assertEqual(r.spec.path, "dense")
                    self.assertIsInstance(r.spec.kernel_spec, Gfx942AttentionDenseSpec)
                    self.assertIn("gfx942", r.spec.kernel_name())
                    self.assertNotEqual(r.grid, (0, 0, 0))

    def test_tuning_id_replays_and_unknown_ids_are_refused(self):
        with _Gfx942Arch():
            for name, spec_id in _VARIANTS:
                req = _req(spec_id=spec_id, seqlen_q=8192, seqlen_k=8192)
                # The prefix also matches the longer candidate names; keep this one's.
                specs = [
                    s
                    for _c, s in islice(
                        (
                            combo
                            for combo in iter_registered_attention_combos(
                                req, candidate_prefix=name
                            )
                            if combo[0].name == name
                        ),
                        12,
                    )
                ]
                with self.subTest(spec_id=spec_id):
                    self.assertTrue(specs)
                for spec in specs:
                    with self.subTest(spec_id=spec_id, tuning_id=spec.tuning_id):
                        got = dispatch_attention(
                            dataclasses.replace(req, tuning_id=spec.tuning_id)
                        )
                        self.assertEqual(got.spec, spec)
                with self.subTest(spec_id=spec_id, tuning_id="other_wpe2@00"):
                    ok, why = _candidate(name).admits(
                        _req(spec_id=spec_id, tuning_id="other_wpe2@00")
                    )
                    self.assertFalse(ok)
                    self.assertIn("tuning_id", why)


class TestGfx942DenseSupportGates(unittest.TestCase):
    """Arch, dtype and feature rejections are the declared ``Capability``'s job;
    only what capability cannot express as data stays in the predicate. Each test
    below asserts which of the two turned the request down, so a gate silently
    migrating between them is a failure rather than a rename."""

    def test_rejects_non_gfx942_arch(self):
        ok, why = _candidate().admits(_req(arch="gfx950"))
        self.assertFalse(ok)
        self.assertIn("capability", why)
        self.assertIn("gfx942", why)

    def test_rejects_unsupported_dtype(self):
        with _Gfx942Arch():
            ok, why = _candidate().admits(_req(dtype="fp8"))
            self.assertFalse(ok)
            self.assertIn("capability", why)
            self.assertIn("fp8", why)

    def test_admits_sliding_window(self):
        with _Gfx942Arch():
            ok, _ = _candidate().admits(_req(sliding_window=64))
            self.assertTrue(ok)

    def test_admits_sinks(self):
        with _Gfx942Arch():
            ok, why = _candidate().admits(_req(use_sinks=True))
            self.assertTrue(ok, why)

    def test_admits_sliding_window_with_sinks(self):
        with _Gfx942Arch():
            ok, why = _candidate().admits(_req(sliding_window=128, use_sinks=True))
            self.assertTrue(ok, why)

    def test_rejects_a_partial_tile_and_names_the_length(self):
        """The default spec sets ragged=True for any self-attention length that is
        not a tile multiple. The kernel must decline, not select-then-fail.
        Capability cannot see this one: it is a property of the BUILT spec, so
        it stays in the predicate. The graph is not ragged, so the reason names
        the length and the tile instead of saying "ragged"."""
        # The default tile depends on the shape (128 rows when the 256-row grid
        # would leave CUs idle), so the expected tile is read from the default spec
        # the factory builds (dispatch refuses it, so it cannot come from dispatch).
        # 1088 is a block_n multiple, so only the query length is named there. It is
        # partial at either row count (1152 = 9 x 128 is whole at 128 rows and would
        # stop pinning the tile if the pick moved). 500 takes the 128-row tile.
        tiles = set()
        with _Gfx942Arch():
            for seqlen in (1088, 1000, 500):
                with self.subTest(seqlen=seqlen):
                    req = _req(seqlen_q=seqlen, seqlen_k=seqlen)
                    spec = tuned_base_spec(req)
                    tiles.add((spec.block_m, spec.block_n))
                    self.assertNotEqual(seqlen % spec.block_m, 0)
                    ok, why = _candidate().admits(req)
                    self.assertFalse(ok)
                    self.assertNotIn("capability", why)
                    self.assertNotIn("ragged", why)
                    self.assertIn(
                        f"seqlen_q {seqlen} is not a multiple of block_m "
                        f"{spec.block_m}",
                        why,
                    )
                    kv_part = (
                        f"seqlen_kv {seqlen} is not a multiple of block_n "
                        f"{spec.block_n}"
                    )
                    if seqlen % spec.block_n:
                        self.assertIn(kv_part, why)
                    else:
                        self.assertNotIn("seqlen_kv", why)
        # The lengths must reach more than one tile, or a helper that always names
        # one registered pair would pass.
        self.assertGreater(len(tiles), 1, tiles)


class TestGfx942BottomRightSafety(unittest.TestCase):
    def test_moving_bottom_right_is_admitted_with_a_shifted_diagonal(self):
        for mask_type in (AttentionMaskType.BOTTOM_RIGHT_CAUSAL, 2):
            with self.subTest(mask_type=mask_type), _Gfx942Arch():
                req = _req(seqlen_q=2048, seqlen_k=4096, mask_type=mask_type)
                ok, why = _candidate().admits(req)
                self.assertTrue(ok, why)
                spec = _spec(req)
                self.assertTrue(spec.causal)
                self.assertTrue(spec.causal_bottom_right)

    def test_cross_length_no_mask_still_declines(self):
        """The band normalizer reads a cross-length NO_MASK request on this arch as
        the bottom-right causal band; the dense body does not serve it."""
        with _Gfx942Arch():
            req = _req(seqlen_q=2048, seqlen_k=4096, mask_type=0)
            ok, _ = _candidate().admits(req)
            self.assertFalse(ok)
            with self.assertRaisesRegex(ValueError, "NO_MASK"):
                _spec(req)

    def test_concrete_support_rejects_bottom_right_window(self):
        common = dict(
            batch=1,
            seqlen_q=2048,
            seqlen_kv=4096,
            num_query_heads=128,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            causal_bottom_right=True,
            dtype="bf16",
        )
        ok, why = supports_attention_dense(AttentionDenseSpec(**common), arch="gfx942")
        self.assertTrue(ok, why)
        ok, why = supports_attention_dense(
            AttentionDenseSpec(**common, sliding_window=128), arch="gfx942"
        )
        self.assertFalse(ok)
        self.assertIn("causal_bottom_right", why)

    def test_equal_length_bottom_right_preserves_persistent_policy(self):
        common = dict(batch=16, seqlen_q=2048, seqlen_k=2048)
        mask_pairs = (
            (AttentionMaskType.TOP_LEFT_CAUSAL, 2),
            (1, AttentionMaskType.BOTTOM_RIGHT_CAUSAL),
        )
        with _Gfx942Arch():
            for top_left, bottom_right in mask_pairs:
                with self.subTest(top_left=top_left, bottom_right=bottom_right):
                    top_left_spec = _spec(_req(mask_type=top_left, **common))
                    bottom_right_req = _req(mask_type=bottom_right, **common)
                    bottom_right_spec = _spec(bottom_right_req)
                    self.assertEqual(bottom_right_spec, top_left_spec)
                    self.assertFalse(bottom_right_spec.causal_bottom_right)
                    self.assertTrue(bottom_right_spec.persistent)
                    ok, why = _candidate().admits(bottom_right_req)
                    self.assertTrue(ok, why)


class TestGfx942DensePersistent(unittest.TestCase):
    def test_default_spec_turns_persistent_on_for_d128(self):
        """The default spec turns the persistent grid-stride variant on at D128,
        whatever the Sq and batch, and leaves it off at D64."""
        with _Gfx942Arch():
            self.assertTrue(_spec(_req()).persistent)
            self.assertTrue(_spec(_req(seqlen_q=8192, seqlen_k=8192)).persistent)
            self.assertFalse(_spec(_req(hdim_q=64, hdim_v=64)).persistent)

    def test_persistent_is_a_knob_of_the_candidate(self):
        """Persistence is reached through the knob space (and its tuning ids),
        never silently downgraded to a default-grid kernel."""
        with _Gfx942Arch():
            req = _req(nhead_q=8, nhead_k=8)
            self.assertTrue(_spec(req, persistent=True).persistent)
            self.assertFalse(_spec(_req(), persistent=False).persistent)

    def test_large_causal_mha_uses_persistent_swizzled_head_first(self):
        with _Gfx942Arch():
            spec = _spec(
                _req(batch=16, nhead_q=64, nhead_k=64, seqlen_q=4096, seqlen_k=4096)
            )
            self.assertTrue(spec.persistent)
            self.assertEqual(spec.resolved_persist_decode, "hq_minor_swz")

    def test_nonpersist_decode_is_a_knob_of_the_grid(self):
        """The non-persistent block order is a knob: kept on the grid unless it
        restates auto, dropped on the persistent body, which never reads it."""
        with _Gfx942Arch():
            req = _req()
            grid = _spec(req, persistent=False, nonpersist_decode="hq_minor_swz")
            self.assertFalse(grid.persistent)
            self.assertEqual(grid.resolved_nonpersist_decode, "hq_minor_swz")
            self.assertIn("nphqminswz", grid.kernel_name())
            auto = tuning_spec_with_knobs(req, _SPEC_ID, {"persistent": False})
            restated = tuning_spec_with_knobs(
                req,
                _SPEC_ID,
                {
                    "persistent": False,
                    "nonpersist_decode": auto.kernel_spec.resolved_nonpersist_decode,
                },
            )
            self.assertEqual(restated, auto)
            persistent = tuning_spec_with_knobs(
                req, _SPEC_ID, {"persistent": True, "nonpersist_decode": "hq_minor_swz"}
            )
            self.assertNotIn("nonpersist_decode", dict(persistent.knobs))
            self.assertEqual(persistent.kernel_spec.nonpersist_decode, "auto")


class TestGfx942DenseQbMinor(unittest.TestCase):
    """``gfx942_dense_qbminor`` fixes the grid the hipDNN kernel ingestor launches:
    one CTA per (query block, query head, batch) at the qb_minor order, unsplit."""

    def test_default_spec_is_the_unsplit_qb_minor_grid(self):
        with _Gfx942Arch():
            # Causal MHA at D128 is where the tuned default goes persistent and
            # auto resolves another block order.
            for kw in (
                dict(nhead_q=8, nhead_k=8, seqlen_q=512, seqlen_k=512),
                dict(hdim_q=64, hdim_v=64),
                dict(mask_type=0),
                dict(sliding_window=128),
            ):
                with self.subTest(**kw):
                    req = _req(spec_id="gfx942_dense_qbminor", **kw)
                    spec = attention_tuning_spec(
                        req, "gfx942_dense_qbminor"
                    ).kernel_spec
                    self.assertFalse(spec.persistent)
                    self.assertEqual(spec.nonpersist_decode, "qb_minor")
                    self.assertEqual(spec.kv_segments, 1)
                    self.assertFalse(spec.window_wave_skip)
                    self.assertEqual(spec.block_m, 256)

    def test_knob_space_never_leaves_the_grid(self):
        """Every spec the variant offers launches its default's kind of grid:
        persistence, the block order and the KV split are scoped out, not merely
        ignored downstream (block_m stays a knob and sizes the grid)."""
        with _Gfx942Arch():
            for kw in (
                dict(nhead_q=8, nhead_k=8, seqlen_q=512, seqlen_k=512),
                dict(hdim_q=64, hdim_v=64),
                dict(sliding_window=512),
            ):
                req = _req(spec_id="gfx942_dense_qbminor", **kw)
                for level in ("production", "full"):
                    with self.subTest(level=level, **kw):
                        specs = [
                            spec.kernel_spec
                            for candidate, spec in islice(
                                iter_registered_attention_combos(
                                    req,
                                    candidate_prefix="attention_gfx942_dense_qbminor",
                                    sweep_level=level,
                                ),
                                400,
                            )
                        ]
                        self.assertTrue(specs)
                        self.assertEqual(
                            {
                                (s.persistent, s.nonpersist_decode, s.kv_segments)
                                for s in specs
                            },
                            {(False, "qb_minor", 1)},
                        )


class TestGfx942DenseIngestorGrids(unittest.TestCase):
    """The ``*_aot`` candidates: the other grids the hipDNN kernel ingestor launches,
    each fixed by its default spec, so its native dispatch can read the grid, decode
    and CTA count from the descriptor of every spec they offer."""

    _PERSIST = "gfx942_dense_persist_aot"
    _ORDERS = {
        "gfx942_dense_btminor_aot": "bt_hkv_minor",
        "gfx942_dense_hqswz_aot": "hq_minor_swz",
    }
    # xcd_local: the ingestor launches it with its nqb/heads/gqa fast-division pairs.
    _RUNTIME_DECODES = {
        "qb_major",
        "hkv_major",
        "bt_hkv_minor",
        "hq_minor_swz",
        "xcd_local",
    }

    def _specs(self, spec_id, level, **kw):
        req = _req(
            spec_id=spec_id, nhead_q=8, nhead_k=8, seqlen_q=512, seqlen_k=512, **kw
        )
        name = next(c.name for c in attention_candidates() if c.spec_id == spec_id)
        return [
            spec.kernel_spec
            for candidate, spec in islice(
                iter_registered_attention_combos(
                    req, candidate_prefix=name, sweep_level=level
                ),
                400,
            )
        ]

    def test_persistent_space_holds_explicit_decodes_at_304_ctas(self):
        """Every spec is on the persistent grid at NP 304 with a decode the native
        dispatch can pass fast-division kernargs for: never ``auto`` (it resolves
        from the build shape) and never the shape-derived ``work`` CTA count."""
        with _Gfx942Arch():
            for kw in (
                dict(),
                dict(mask_type=0),
                dict(sliding_window=128),
                dict(sliding_window=1024),
                dict(dtype="fp16"),
                dict(emit_lse=True),
            ):
                for level in ("production", "full"):
                    with self.subTest(level=level, **kw):
                        specs = self._specs(self._PERSIST, level, **kw)
                        self.assertTrue(specs)
                        self.assertEqual(
                            {
                                (s.persistent, s.num_persistent, s.nonpersist_decode)
                                for s in specs
                            },
                            {(True, 304, "qb_minor")},
                        )
                        self.assertLessEqual(
                            {s.persist_decode for s in specs}, self._RUNTIME_DECODES
                        )
                        self.assertEqual({s.kv_segments for s in specs}, {1})

    def test_persistent_default_pins_what_auto_resolves_to(self):
        """Pinning names the same binary and symbol as ``auto`` at the build shape."""
        with _Gfx942Arch():
            for kw, decode in (
                (dict(), "bt_hkv_minor"),
                (dict(mask_type=0), "qb_major"),
                (dict(sliding_window=128), "qb_major"),
                (dict(sliding_window=512), "bt_hkv_minor"),
            ):
                with self.subTest(**kw):
                    req = _req(
                        spec_id=self._PERSIST,
                        nhead_q=8,
                        nhead_k=8,
                        seqlen_q=512,
                        seqlen_k=512,
                        **kw,
                    )
                    spec = attention_tuning_spec(req, self._PERSIST).kernel_spec
                    self.assertEqual(spec.persist_decode, decode)
                    auto = dataclasses.replace(spec, persist_decode="auto")
                    self.assertEqual(auto.resolved_persist_decode, decode)
                    self.assertEqual(auto.kernel_name(), spec.kernel_name())
                    self.assertEqual(
                        attention_dense_cache_key(auto, arch="gfx942"),
                        attention_dense_cache_key(spec, arch="gfx942"),
                    )

    def test_chunked_bottom_right_keeps_every_grid(self):
        """A short bottom-right chunk is where the tuned default splits KV, which
        turns its grid non-persistent; no ingestor grid may follow it."""
        chunk = {
            "nhead_q": 8,
            "nhead_k": 8,
            "seqlen_q": 512,
            "seqlen_k": 2048,
            "mask_type": AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
        }
        with _Gfx942Arch():
            # The default spec itself too: the tuned config re-picks the grid.
            for tuned in (tuned_base_spec(_req(**chunk)), _spec(_req(**chunk))):
                self.assertGreater(tuned.kv_segments, 1)
                self.assertFalse(tuned.persistent)
            grids = {
                self._PERSIST: (True, "qb_minor"),
                "gfx942_dense_qbminor": (False, "qb_minor"),
                **{spec_id: (False, order) for spec_id, order in self._ORDERS.items()},
            }
            for spec_id, (persistent, order) in grids.items():
                with self.subTest(spec_id=spec_id):
                    spec = attention_tuning_spec(
                        _req(spec_id=spec_id, **chunk), spec_id
                    ).kernel_spec
                    self.assertTrue(spec.causal_bottom_right)
                    self.assertEqual(
                        (spec.persistent, spec.nonpersist_decode, spec.kv_segments),
                        (persistent, order, 1),
                    )
                    if persistent:
                        self.assertEqual(spec.num_persistent, 304)
                        self.assertIn(spec.persist_decode, self._RUNTIME_DECODES)

    def test_persistent_grid_is_d128_only(self):
        """At D64 the grid measured ahead, so the candidate admits no D64 request."""
        candidate = next(
            c for c in attention_candidates() if c.spec_id == self._PERSIST
        )
        with _Gfx942Arch():
            ok, why = candidate.admits(
                _req(spec_id=self._PERSIST, hdim_q=64, hdim_v=64)
            )
        self.assertFalse(ok)
        self.assertIn("D128 only", why)

    def test_block_order_candidates_offer_their_default_only(self):
        with _Gfx942Arch():
            for spec_id, order in self._ORDERS.items():
                for kw in (dict(), dict(hdim_q=64, hdim_v=64), dict(mask_type=0)):
                    for level in ("production", "full"):
                        with self.subTest(spec_id=spec_id, level=level, **kw):
                            specs = self._specs(spec_id, level, **kw)
                            self.assertTrue(specs)
                            self.assertEqual(
                                {
                                    (
                                        s.persistent,
                                        s.nonpersist_decode,
                                        s.kv_segments,
                                        s.block_m,
                                        s.block_n,
                                        s.lds_row_pad,
                                        s.pv_priority,
                                    )
                                    for s in specs
                                },
                                {(False, order, 1, 256, 64, 8, 0)},
                            )

    def test_no_ingestor_grid_shares_the_qbminor_prefix(self):
        """test_knob_space_never_leaves_the_grid selects qbminor by name prefix."""
        names = [
            c.name
            for c in attention_candidates()
            if c.spec_id in {self._PERSIST, *self._ORDERS}
        ]
        self.assertEqual(len(names), 3)
        for name in names:
            self.assertFalse(name.startswith("attention_gfx942_dense_qbminor"), name)

    def test_tuned_candidate_still_sweeps_the_cta_count(self):
        """Only a base that pins its decode scopes num_persistent out."""
        with _Gfx942Arch():
            specs = [
                spec.kernel_spec
                for candidate, spec in islice(
                    iter_registered_attention_combos(
                        _req(), candidate_prefix=_NAME, sweep_level="production"
                    ),
                    2000,
                )
                if candidate.name == _NAME
            ]
        self.assertGreater(len({s.num_persistent for s in specs if s.persistent}), 1)


class TestGfx942DenseWavesPerEu(unittest.TestCase):
    def test_shipped_policy_and_knob_override(self):
        self.assertEqual(_spec(_req()).waves_per_eu, 2)
        self.assertEqual(_spec(_req(hdim_q=64, hdim_v=64)).waves_per_eu, 4)
        overridden = _spec(_req(), waves_per_eu=3)
        self.assertEqual(overridden.waves_per_eu, 3)
        self.assertIn("wpe3", overridden.kernel_name())
        self.assertEqual(
            build_attention_dense(overridden, arch="gfx942").attrs["waves_per_eu"],
            3,
        )

    def test_invalid_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "waves_per_eu"):
            _spec(_req(), waves_per_eu=9)

    def _swept_waves(self, level: str) -> set[int]:
        # The full level streams the whole knob product; the WPE loop runs
        # inside each knob set, so the first one already carries every WPE.
        return {
            spec.kernel_spec.waves_per_eu
            for _candidate, spec in islice(
                iter_registered_attention_combos(
                    _req(), candidate_prefix=_NAME, sweep_level=level
                ),
                64,
            )
        }

    def test_production_and_full_sweeps_expand_wpe(self):
        self.assertEqual(self._swept_waves("production"), {2, 4})
        self.assertEqual(self._swept_waves("full"), {1, 2, 3, 4})


class TestGfx942DenseSpecIdentity(unittest.TestCase):
    def test_kernel_name_follows_the_runtime_shape_contract(self):
        """Both gfx942 dense grids take batch, both seqlens and both head counts as
        kernel params, so one name AND one cache key cover every batch and head
        config, and the dispatched signature carries the shape. The persistent
        grid appends its work decode's fast-division pairs. The baked control is
        gfx950 persistent dense, which still bakes heads and seqlens into the
        symbol: it proves the token regexes below can see a baked shape."""
        shape_args = [
            "batch",
            "seqlen_q",
            "seqlen_kv",
            "num_query_heads",
            "num_kv_heads",
        ]
        ptrs_and_scale = ["q_ptr", "k_ptr", "v_ptr", "o_ptr", "scale"]
        strides = list(DENSE_STRIDE_NAMES)
        shapes = [
            {"batch": b, "nhead_q": hq, "nhead_k": hk}
            for b in (1, 2, 4)
            for hq, hk in ((128, 8), (40, 8), (32, 32))
        ]
        with _Gfx942Arch():
            for persistent, tail in (
                (False, []),
                # Every shape here resolves 'auto' to bt_hkv_minor (asserted below).
                (
                    True,
                    [
                        "batch_magic",
                        "batch_shift",
                        "num_query_heads_magic",
                        "num_query_heads_shift",
                    ],
                ),
            ):
                with self.subTest(persistent=persistent):
                    specs = [_spec(_req(**kw), persistent=persistent) for kw in shapes]
                    self.assertTrue(all(s.persistent == persistent for s in specs))
                    self.assertTrue(all(s.runtime_shape for s in specs))
                    # One binary per query tile: the default tile is a function of
                    # the work count (_default_block_m), the rest of the shape is not.
                    n_tiles = len({s.block_m for s in specs})
                    self.assertEqual(n_tiles, 2)
                    self.assertEqual(len({s.kernel_name() for s in specs}), n_tiles)
                    self.assertEqual(
                        len(
                            {attention_dense_cache_key(s, arch="gfx942") for s in specs}
                        ),
                        n_tiles,
                    )
                    name = specs[0].kernel_name()
                    self.assertNotRegex(name, r"_b\d+")
                    self.assertNotRegex(name, r"_(hq|kv)\d+")
                    self.assertNotRegex(name, r"_s[qk]\d+")
                    if persistent:
                        self.assertEqual(
                            {s.resolved_persist_decode for s in specs},
                            {"bt_hkv_minor"},
                        )
                        self.assertIn("persist304", name)
                    names = [p["name"] for p in attention_dense_signature(specs[0])]
                    self.assertEqual(
                        names, ptrs_and_scale + shape_args + tail + strides
                    )
                    # The shape kernargs, then the 12 strides, which are not shape
                    # kernargs of the spec.
                    self.assertEqual(
                        names[len(ptrs_and_scale) : -len(strides)],
                        list(specs[0].runtime_kernarg_fields),
                    )

        # Baked control on gfx950: the ragged persistent body there declares no shape
        # params, so heads and seqlens stay in the symbol and split identity. (The
        # dispatched gfx950 persistent spec is on the runtime path like gfx942's.)
        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec,
        )
        from kernels.gfx950.attention_dense import (
            attention_dense_signature as gfx950_signature,
        )

        dispatched = attention_tuning_spec(
            _req(arch="gfx950", algorithm="auto", spec_id="auto"),
            "gfx950_dense_persist",
        ).kernel_spec
        self.assertTrue(dispatched.persistent and dispatched.runtime_shape)
        baked = [
            Gfx950AttentionDenseSpec(
                batch=kw["batch"],
                seqlen_q=2048,
                seqlen_kv=2048,
                num_query_heads=kw["nhead_q"],
                num_kv_heads=kw["nhead_k"],
                head_size=128,
                causal=True,
                dtype="bf16",
                persistent=True,
                ragged=True,
                num_persistent=256,
                persist_decode="qb_major",
            )
            for kw in shapes
        ]
        self.assertTrue(all(s.persistent and not s.runtime_shape for s in baked))
        by_heads: dict[tuple[int, int], set[str]] = {}
        for kw, s in zip(shapes, baked):
            name = s.kernel_name()
            self.assertRegex(name, r"_hq\d+_kv\d+_")
            self.assertRegex(name, r"_sq\d+_sk\d+_")
            by_heads.setdefault((kw["nhead_q"], kw["nhead_k"]), set()).add(name)
        # Head configs never share a symbol (gfx950's own decode policy may split
        # further by batch, which is not what this control is about).
        name_sets = list(by_heads.values())
        self.assertEqual(len(name_sets), 3)
        for i, a in enumerate(name_sets):
            for other in name_sets[i + 1 :]:
                self.assertFalse(a & other)
        # No shape params, but every dense body ends with the 12 strides.
        self.assertEqual(
            [p["name"] for p in gfx950_signature(baked[0])], ptrs_and_scale + strides
        )

    def test_support_implies_the_dispatched_spec_builds(self):
        """The dispatch-level half of the supports/build contract: the spec the
        dispatcher actually selects is exactly what the builder emits."""
        with _Gfx942Arch():
            req = _req()
            self.assertTrue(_candidate().admits(req)[0])
            selected = dispatch_attention(req).spec
            kd = selected.build("gfx942")
            self.assertEqual(kd.name, selected.kernel_name())


def _fastdiv(n: int, magic_i32: int, shift: int) -> int:
    """Host model of the persistent decode's divide: (umulhi(n, magic) + n) >> shift,
    with the magic read back from its two's-complement i32 kernarg."""
    return (((n * (magic_i32 & 0xFFFFFFFF)) >> 32) + n) >> shift


class TestGfx942DensePersistentRuntimeShape(unittest.TestCase):
    """The persistent grid's runtime-shape ABI: the fast-division kernargs its work
    decode reads, the cache identity of its decode order, and the dividend bound."""

    # Per resolved decode order, the divisors in kernarg order.
    _DIVISORS = {
        "bt_hkv_minor": ("batch", "num_query_heads"),
        "hkv_major": ("batch", "gqa", "nqb"),
        "hq_minor_swz": ("nqb", "num_query_heads", "gqa"),
        "qb_major": ("batch", "num_query_heads", "gqa"),
    }

    def test_signature_and_runtime_args_carry_the_fastdiv_pairs(self):
        """Every decode divisor gets a magic/shift kernarg pair, in the order the
        built body declares them, holding CK's magic numbers for this launch's
        divisor -- and those numbers really divide every work-item index. Odd
        batch, gqa=5 and nqb=24 keep each divisor off the power-of-two path, where
        magic is 1 and a wrong multiplier would go unnoticed."""
        base = dict(
            batch=3,
            nhead_q=40,
            nhead_k=8,
            seqlen_q=6144,
            seqlen_k=6144,
        )
        with _Gfx942Arch():
            for decode, divisors in self._DIVISORS.items():
                with self.subTest(decode=decode):
                    req = _req(**base)
                    self.assertTrue(_candidate().admits(req)[0])
                    spec = _persistent_spec(req, decode)
                    self.assertTrue(spec.persistent and spec.runtime_shape)
                    self.assertEqual(spec.resolved_persist_decode, decode)
                    self.assertEqual(spec.fastdiv_divisors, divisors)
                    fastdiv_fields = [
                        f"{d}_{part}" for d in divisors for part in ("magic", "shift")
                    ]
                    self.assertEqual(
                        list(spec.runtime_kernarg_fields),
                        list(spec.runtime_param_fields) + fastdiv_fields,
                    )

                    # The 12 strides close the ABI; they are not shape kernargs.
                    strides = list(DENSE_STRIDE_NAMES)
                    sig = [p["name"] for p in attention_dense_signature(spec)]
                    self.assertEqual(
                        sig[5:], list(spec.runtime_kernarg_fields) + strides
                    )
                    kd = build_attention_dense(spec, arch="gfx942")
                    self.assertEqual([p.name for p in kd.params], sig)

                    args = attention_dense_runtime_args(spec)
                    self.assertEqual(
                        list(args), list(spec.runtime_kernarg_fields) + strides
                    )
                    self.assertEqual(
                        {f: args[f] for f in strides}, packed_launch_strides(spec)
                    )
                    for f in spec.runtime_param_fields:
                        self.assertEqual(args[f], getattr(spec, f))
                    nqb = spec.seqlen_q // spec.block_m
                    value = {
                        "batch": 3,
                        "num_query_heads": 40,
                        "gqa": 5,
                        "nqb": nqb,
                    }
                    self.assertEqual(nqb, 24)
                    work = nqb * 40 * 3
                    for d in divisors:
                        magic, shift = args[f"{d}_magic"], args[f"{d}_shift"]
                        self.assertTrue(-(2**31) <= magic < 2**31, d)
                        self.assertEqual(
                            (magic & 0xFFFFFFFF, shift),
                            calculate_magic_numbers(value[d]),
                            d,
                        )
                        self.assertNotEqual(magic, 1, d)  # not the pow2 path
                        for n in range(work):
                            self.assertEqual(
                                _fastdiv(n, magic, shift), n // value[d], (d, n)
                            )

    def test_default_grid_has_no_fastdiv_kernargs(self):
        with _Gfx942Arch():
            spec = _spec(_req(), persistent=False)
            self.assertFalse(spec.persistent)
            self.assertEqual(spec.fastdiv_divisors, ())
            self.assertEqual(spec.runtime_kernarg_fields, spec.runtime_param_fields)
            self.assertEqual(
                list(attention_dense_runtime_args(spec)),
                list(spec.runtime_param_fields) + list(DENSE_STRIDE_NAMES),
            )

    def test_auto_decode_is_keyed_by_its_resolved_order(self):
        """With the shape out of the key, raw 'auto' would let two shapes that
        resolve to different decode bodies share one cache slot. The key and the
        name carry the resolved order instead: shapes that resolve alike share
        both, shapes that resolve differently split both, and an explicit order
        lands in the same slot as the 'auto' that resolves to it."""
        common = dict(seqlen_q=8192, seqlen_k=8192)
        groups = {
            # GQA, batch below the XCD count
            "bt_hkv_minor": [
                dict(batch=1, nhead_q=128, nhead_k=8),
                dict(batch=1, nhead_q=40, nhead_k=8),
                dict(batch=4, nhead_q=32, nhead_k=8),
            ],
            # gqa > 1, batch >= the XCD count and gqa*nqb*B >= 2*NP (608)
            "hkv_major": [
                dict(batch=8, nhead_q=128, nhead_k=8),
                dict(batch=8, nhead_q=40, nhead_k=8),
                dict(batch=8, nhead_q=32, nhead_k=8),
            ],
            # MHA with more than 8 grid-stride rounds of work
            "hq_minor_swz": [
                dict(batch=4, nhead_q=32, nhead_k=32),
                dict(batch=2, nhead_q=64, nhead_k=64),
                dict(batch=8, nhead_q=32, nhead_k=32),
            ],
        }
        keys, names = {}, {}
        with _Gfx942Arch():
            for decode, shapes in groups.items():
                with self.subTest(decode=decode):
                    specs = [_persistent_spec(_req(**common, **kw)) for kw in shapes]
                    self.assertTrue(all(s.persist_decode == "auto" for s in specs))
                    self.assertEqual(
                        {s.resolved_persist_decode for s in specs}, {decode}
                    )
                    group_keys = {
                        attention_dense_cache_key(s, arch="gfx942") for s in specs
                    }
                    group_names = {s.kernel_name() for s in specs}
                    self.assertEqual(len(group_keys), 1)
                    self.assertEqual(len(group_names), 1)
                    keys[decode], names[decode] = group_keys.pop(), group_names.pop()

                    explicit = _persistent_spec(_req(**common, **shapes[0]), decode)
                    self.assertEqual(explicit.persist_decode, decode)
                    self.assertEqual(
                        attention_dense_cache_key(explicit, arch="gfx942"),
                        keys[decode],
                    )
                    self.assertEqual(explicit.kernel_name(), names[decode])
            self.assertEqual(len(set(keys.values())), len(groups))
            self.assertEqual(len(set(names.values())), len(groups))
            for decode, tag in (
                ("bt_hkv_minor", "bthkvmin"),
                ("hkv_major", "hkvmaj"),
                ("hq_minor_swz", "hqminswz"),
            ):
                self.assertEqual(
                    [n for n in names.values() if tag in n], [names[decode]]
                )

    def test_work_item_count_at_the_fastdiv_limit_raises(self):
        """The decode's fast division is exact only below 2**30; past it the
        quotient is silently wrong, so the launcher must refuse W = nqb*Hq*B >=
        2**30 rather than pack kernargs. The default grid has no such decode."""
        common = dict(
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=1,
            num_kv_heads=1,
            head_size=128,
            causal=True,
            dtype="bf16",
            num_persistent=304,
        )
        below = Gfx942AttentionDenseSpec(batch=2**30 - 1, persistent=True, **common)
        self.assertEqual(below.seqlen_q // below.block_m, 1)  # W == batch
        self.assertEqual(attention_dense_runtime_args(below)["batch"], 2**30 - 1)
        at = Gfx942AttentionDenseSpec(batch=2**30, persistent=True, **common)
        with self.assertRaisesRegex(ValueError, r"2\*\*30"):
            attention_dense_runtime_args(at)
        default_grid = Gfx942AttentionDenseSpec(batch=2**30, persistent=False, **common)
        self.assertEqual(attention_dense_runtime_args(default_grid)["batch"], 2**30)

    def test_under_filled_default_tile_covers_d64_and_sinks(self):
        """The 128-row tile applies to every head size and to sinks (non-causal
        sinks on the D128 persistent grid excepted): below the CU count it halves
        block_m, at or above it the shared tile stays. A sliding window keeps its
        own geometry."""
        cases = (
            # (kwargs, expected block_m): 256-row work = Sq/256 * Hq * B vs 304.
            (dict(hdim_q=64, hdim_v=64, nhead_q=64, seqlen_q=512, seqlen_k=512), 128),
            (dict(hdim_q=64, hdim_v=64, nhead_q=64, seqlen_q=2048, seqlen_k=2048), 256),
            (dict(nhead_q=128, seqlen_q=512, seqlen_k=512, use_sinks=True), 128),
            (
                dict(
                    hdim_q=64,
                    hdim_v=64,
                    nhead_q=64,
                    seqlen_q=512,
                    seqlen_k=512,
                    use_sinks=True,
                ),
                128,
            ),
            (dict(nhead_q=128, seqlen_q=2048, seqlen_k=2048, use_sinks=True), 256),
            (
                dict(nhead_q=128, seqlen_q=512, seqlen_k=512, batch=4, use_sinks=True),
                256,
            ),
            (
                dict(nhead_q=128, seqlen_q=512, seqlen_k=512, batch=4, use_sinks=True),
                256,
            ),
            # Non-causal sinks: D128 (persistent grid) keeps the shared tile, D64
            # (one CTA per block) takes the 128-row one.
            (
                dict(
                    nhead_q=128, seqlen_q=512, seqlen_k=512, mask_type=0, use_sinks=True
                ),
                256,
            ),
            (
                dict(
                    hdim_q=64,
                    hdim_v=64,
                    nhead_q=64,
                    seqlen_q=512,
                    seqlen_k=512,
                    mask_type=0,
                    use_sinks=True,
                ),
                128,
            ),
        )
        with _Gfx942Arch():
            for kw, block_m in cases:
                with self.subTest(**kw):
                    self.assertEqual(_spec(_req(**kw)).block_m, block_m)
            # A window as wide as both lengths masks no key: the request takes the
            # under-filled tile of the same request without it.
            inert_window = _spec(
                _req(nhead_q=32, seqlen_q=2048, seqlen_k=2048, sliding_window=4096)
            )
            self.assertEqual(inert_window.block_m, 128)
            self.assertEqual(inert_window.sliding_window, 4096)
            # A window that masks keys keeps the shared tile.
            for window in (1024, 1984):
                with self.subTest(sliding_window=window):
                    masking_window = _spec(
                        _req(
                            nhead_q=32,
                            seqlen_q=2048,
                            seqlen_k=2048,
                            sliding_window=window,
                        )
                    )
                    self.assertEqual(masking_window.block_m, 256)


class TestGfx942D64SinksDefault(unittest.TestCase):
    """D64 sinks requests take the 128-row tile at every work count, and bf16 ones
    with fewer than two 128-row items per CU run at 2 waves per EU."""

    @staticmethod
    def _d64(**kw):
        base = dict(hdim_q=64, hdim_v=64, nhead_q=64, use_sinks=True, num_cus=304)
        base.update(kw)
        return _spec(_req(**base))

    def test_tile_is_128_rows_past_the_under_fill_count(self):
        with _Gfx942Arch():
            for dtype in ("bf16", "fp16"):
                for mask_type in (0, 1):
                    for batch, seqlen in ((1, 2048), (4, 4096)):
                        with self.subTest(
                            dtype=dtype, mask_type=mask_type, batch=batch, s=seqlen
                        ):
                            spec = self._d64(
                                dtype=dtype,
                                mask_type=mask_type,
                                batch=batch,
                                seqlen_q=seqlen,
                                seqlen_k=seqlen,
                            )
                            self.assertEqual(spec.block_m, 128)
                            self.assertFalse(spec.persistent)

    def test_near_misses_keep_the_shared_tile(self):
        big = dict(batch=4, seqlen_q=4096, seqlen_k=4096)
        with _Gfx942Arch():
            cases = {
                "no sinks": self._d64(use_sinks=False, **big),
                "D128": _spec(_req(use_sinks=True, num_cus=304, **big)),
                "masking window": self._d64(sliding_window=1024, **big),
            }
            for name, spec in cases.items():
                with self.subTest(name):
                    self.assertEqual(spec.block_m, 256)
            chunked = self._d64(mask_type=2, batch=4, seqlen_q=1024, seqlen_k=4096)
            self.assertTrue(chunked.causal_bottom_right)
            self.assertEqual(chunked.block_m, 256)

    def test_unmeasured_requests_keep_the_previous_picks(self):
        """Outside the measured cohort (equal lengths of 512 to 4096, no LSE): the
        shared tile above the under-fill count, and the kernel's
        ``waves_per_eu`` below it."""
        from kernels.gfx942.attention_dense import _tuned_waves_per_eu

        policy = _tuned_waves_per_eu(64, "bf16")
        big = dict(batch=4, seqlen_q=4096, seqlen_k=4096)
        small = dict(seqlen_q=512, seqlen_k=512)
        with _Gfx942Arch():
            above = {
                "LSE": self._d64(emit_lse=True, **big),
                "cross-length": self._d64(batch=4, seqlen_q=4096, seqlen_k=8192),
                "past 4096": self._d64(batch=4, seqlen_q=16384, seqlen_k=16384),
            }
            for name, spec in above.items():
                with self.subTest(name):
                    self.assertEqual(spec.block_m, 256)
                    self.assertEqual(spec.waves_per_eu, policy)
            below = {
                "LSE": self._d64(emit_lse=True, **small),
                "cross-length": self._d64(seqlen_q=1024, seqlen_k=8192),
                "under 512": self._d64(seqlen_q=256, seqlen_k=256),
            }
            for name, spec in below.items():
                with self.subTest(name):
                    self.assertEqual(spec.waves_per_eu, policy)

    def test_a_bias_request_follows_its_bias_off_twin(self):
        # Outside the bias geometry a bias request takes its twin's configuration.
        big = dict(batch=4, seqlen_q=4096, seqlen_k=4096)
        small = dict(seqlen_q=512, seqlen_k=512)
        with _Gfx942Arch():
            for name, kw in (("above", big), ("below", small)):
                with self.subTest(name):
                    spec = self._d64(use_attn_bias=True, **kw)
                    twin = self._d64(**kw)
                    self.assertTrue(spec.use_additive_bias)
                    self.assertEqual(spec.block_m, twin.block_m)
                    self.assertEqual(spec.block_m, 128)
                    self.assertEqual(spec.waves_per_eu, twin.waves_per_eu)
            self.assertEqual(self._d64(use_attn_bias=True, **small).waves_per_eu, 2)

    def test_cohort_needs_head_size_64_for_v_and_no_fp8(self):
        # The dense candidate refuses these, so check the predicate itself.
        from dispatch.attention.gfx942_dense import _d64_sinks_cohort

        fields = dict(hdim_q=64, hdim_v=64, nhead_q=64, use_sinks=True)
        fields.update(seqlen_q=512, seqlen_k=512)
        self.assertTrue(_d64_sinks_cohort(_req(**fields)))
        self.assertFalse(_d64_sinks_cohort(_req(**{**fields, "hdim_v": 128})))
        self.assertFalse(_d64_sinks_cohort(_req(**{**fields, "use_fp8": True})))

    def test_bf16_waves_per_eu_follows_the_work_count(self):
        from kernels.gfx942.attention_dense import _tuned_waves_per_eu

        with _Gfx942Arch():
            # 4 query blocks x 64 heads = 256 items, under 2 x 304.
            small = self._d64(dtype="bf16", seqlen_q=512, seqlen_k=512)
            self.assertEqual(small.waves_per_eu, 2)
            # 32 x 64 x 4 = 8192 items: the kernel's per-config policy.
            large = self._d64(dtype="bf16", batch=4, seqlen_q=4096, seqlen_k=4096)
            self.assertEqual(large.waves_per_eu, _tuned_waves_per_eu(64, "bf16"))
            policy = {
                "fp16": self._d64(dtype="fp16", seqlen_q=512, seqlen_k=512),
                "no sinks": self._d64(
                    dtype="bf16", use_sinks=False, seqlen_q=512, seqlen_k=512
                ),
            }
            for name, spec in policy.items():
                with self.subTest(name):
                    self.assertEqual(
                        spec.waves_per_eu, _tuned_waves_per_eu(64, spec.dtype)
                    )


class TestGfx942SlidingWindow(unittest.TestCase):
    """Sliding-window pass-through and capability tests, mirroring gfx950's suite.
    Rows with no key are zeroed by the kernel on gfx942 as on gfx950."""

    @staticmethod
    def _windowed_spec(seqlen_kv, **kw) -> Gfx942AttentionDenseSpec:
        """512 query rows at 256/64 tiles under a causal 128-key window."""
        return Gfx942AttentionDenseSpec(
            batch=1,
            seqlen_q=512,
            seqlen_kv=seqlen_kv,
            num_query_heads=128,
            num_kv_heads=8,
            head_size=128,
            causal=True,
            dtype="bf16",
            sliding_window=128,
            block_m=256,
            block_n=64,
            **kw,
        )

    def test_supports_accepts_a_window_that_leaves_rows_no_key(self):
        """Row q keeps keys (q - W, q]; once seqlen_q - seqlen_kv >= W the last rows keep
        none. The kernel writes 0 for them, so the window is admitted at every
        seqlen_kv, with or without sinks or the LSE path. 512/256 at 256/64 has its
        last block start at tile 2 of 4, yet rows from 383 see no key."""
        for seqlen_kv in (256, 384, 448, 512):
            for extra in ({}, {"use_sinks": True}, {"emit_lse": True}):
                with self.subTest(seqlen_kv=seqlen_kv, **extra):
                    spec = self._windowed_spec(seqlen_kv, **extra)
                    ok, why = supports_attention_dense(spec, arch="gfx942")
                    self.assertTrue(ok, why)

    def test_emit_lse_does_not_change_the_tile_of_a_keyless_window(self):
        """512 rows over 256 keys under a 128-key window leaves rows 383.. keyless. With
        LSE on or off dispatch must pick the same tile: the narrow-window tile is chosen
        by what the kernel supports, and keyless rows no longer depend on LSE."""
        shape = dict(seqlen_q=512, seqlen_k=256, sliding_window=128)
        with _Gfx942Arch():
            plain = _spec(_req(**shape))
            with_lse = _spec(_req(**shape, emit_lse=True))
        self.assertEqual(
            (plain.block_m, plain.block_n), (with_lse.block_m, with_lse.block_n)
        )

    def test_sliding_window_zero_by_default(self):
        with _Gfx942Arch():
            self.assertEqual(_spec(_req()).sliding_window, 0)

    def test_sliding_window_passes_through_to_spec(self):
        with _Gfx942Arch():
            self.assertEqual(_spec(_req(sliding_window=128)).sliding_window, 128)

    def test_sliding_window_appears_in_kernel_name(self):
        with _Gfx942Arch():
            self.assertIn("swa256", _spec(_req(sliding_window=256)).kernel_name())

    def test_different_window_sizes(self):
        with _Gfx942Arch():
            for window in (64, 128, 256):
                spec = _spec(_req(sliding_window=window))
                self.assertEqual(spec.sliding_window, window)

    def test_sliding_window_in_supports_features(self):
        self.assertIn("sliding_window", _candidate().capability.supports_features)

    def test_sliding_window_requires_causal(self):
        """sliding_window without causal is rejected by the spec validator."""
        with _Gfx942Arch():
            ok, why = _candidate().admits(_req(sliding_window=128, mask_type=0))
            self.assertFalse(ok)
            self.assertNotIn("capability", why)


class TestGfx942Sinks(unittest.TestCase):
    """Sinks pass-through, capability and selected-path tests, alone and with SWA."""

    def test_sinks_off_by_default(self):
        with _Gfx942Arch():
            self.assertFalse(_spec(_req()).use_sinks)

    def test_sinks_pass_through_to_spec(self):
        with _Gfx942Arch():
            self.assertTrue(_spec(_req(use_sinks=True)).use_sinks)

    def test_sinks_in_supports_features(self):
        self.assertIn("sinks", _candidate().capability.supports_features)

    def test_swa_sink_both_flags_pass_through(self):
        with _Gfx942Arch():
            spec = _spec(_req(sliding_window=256, use_sinks=True))
            self.assertEqual(spec.sliding_window, 256)
            self.assertTrue(spec.use_sinks)

    def test_dispatch_selects_dense_not_pipe_or_unified(self):
        """dense_pipe and unified_2d also support sinks on gfx942, so admitting is not
        enough: the dispatched candidate and kernel must be this dense arm, for both
        the default and the persistent grid, with and without SWA."""
        cases = (
            dict(use_sinks=True, persistent=False),
            dict(use_sinks=True, persistent=True),
            dict(use_sinks=True, sliding_window=128, persistent=False),
            dict(use_sinks=True, sliding_window=128, persistent=True),
        )
        with _Gfx942Arch():
            for kw in cases:
                with self.subTest(**kw):
                    persistent = kw.pop("persistent")
                    req = _req(**kw, tuning_knobs=(("persistent", persistent),))
                    r = dispatch_attention(req)
                    self.assertEqual(r.candidate.name, _NAME)
                    kname = r.spec.kernel_name()
                    self.assertIn("sinks", kname)
                    if kw.get("sliding_window"):
                        self.assertIn("swa128", kname)
                    self.assertEqual(
                        kname,
                        build_attention_dense(
                            _spec(_req(**kw), persistent=persistent), arch="gfx942"
                        ).name,
                    )

    def test_empty_last_window_admitted_and_dispatched(self):
        """Sq > Skv puts the last query block's window past seqlen_kv, a zero-trip
        KV loop on the default grid. The kernel writes 0 for those rows, so this arm
        claims the shape on both grids, with or without sinks."""
        shape = dict(seqlen_q=1024, seqlen_k=256, sliding_window=128)
        with _Gfx942Arch():
            for persistent in (False, True):
                knobs = (("persistent", persistent),)
                for sinks in ({}, {"use_sinks": True}):
                    with self.subTest(persistent=persistent, **sinks):
                        req = _req(**shape, **sinks, tuning_knobs=knobs)
                        ok, why = _candidate().admits(req)
                        self.assertTrue(ok, why)
                        self.assertEqual(dispatch_attention(req).candidate.name, _NAME)

    def test_window_leaving_rows_keyless_is_admitted(self):
        """512/256 at 256/64 with a 128-key window: the last block's window starts at
        key tile 2 of 4, yet rows from 383 see no key. Both dense candidates admit it
        with or without sinks or the LSE path, because the kernel zeroes those rows."""
        shape = dict(seqlen_q=512, seqlen_k=256, sliding_window=128)
        knobs = (("block_m", 256),)
        by_name = {c.name: c for c in attention_candidates()}
        with _Gfx942Arch():
            for name, spec_id in (
                (_NAME, _SPEC_ID),
                ("attention_gfx942_dense_qbminor", "gfx942_dense_qbminor"),
            ):
                candidate = by_name[name]
                for extra in ({}, dict(use_sinks=True), dict(emit_lse=True)):
                    with self.subTest(candidate=name, **extra):
                        ok, why = candidate.admits(
                            _req(**shape, spec_id=spec_id, tuning_knobs=knobs, **extra)
                        )
                        self.assertTrue(ok, why)

    def test_auto_sinks_request_does_not_select_dense(self):
        """Opt-in still holds for sink requests."""
        with _Gfx942Arch():
            r = dispatch_attention(
                _req(use_sinks=True, algorithm="auto", spec_id="auto")
            )
            self.assertNotEqual(r.candidate.name, _NAME)


class TestGfx942SinksValidation(unittest.TestCase):
    """run_attention_dense_torch validates ``sinks`` before compiling anything, so
    these run on CPU with host-only stand-ins for the device arrays."""

    def _run(self, *, use_sinks, sinks):
        from kernels.gfx942.attention_dense import (
            AttentionDenseSpec,
            run_attention_dense_torch,
        )

        spec = AttentionDenseSpec(
            batch=1,
            seqlen_q=512,
            seqlen_kv=512,
            num_query_heads=8,
            num_kv_heads=8,
            head_size=64,
            dtype="bf16",
            use_sinks=use_sinks,
        )
        qshape = (1, 512, 8, 64)
        q = HostArray(qshape, "bf16")
        kv = HostArray(qshape, "bf16")
        with self.assertRaises(ValueError) as cm:
            run_attention_dense_torch(
                spec=spec, q=q, k=kv, v=kv, out=q, scale=0.125, sinks=sinks
            )
        return str(cm.exception)

    @staticmethod
    def _sinks(shape=(8,), dtype="bf16", contiguous=True, on_gpu=True):
        return HostArray(
            shape,
            dtype,
            strides=None if contiguous else (2,),
            device=0 if on_gpu else None,
        )

    def test_sinks_rejected_when_use_sinks_false(self):
        msg = self._run(use_sinks=False, sinks=self._sinks())
        self.assertIn("sinks provided but spec.use_sinks is False", msg)

    def test_sinks_required_when_use_sinks_true(self):
        msg = self._run(use_sinks=True, sinks=None)
        self.assertIn("spec.use_sinks=True requires sinks", msg)

    def test_sinks_wrong_shape_rejected(self):
        msg = self._run(use_sinks=True, sinks=self._sinks(shape=(16,)))
        self.assertIn("sinks must have shape (8,), got (16,)", msg)

    def test_sinks_wrong_dtype_rejected(self):
        msg = self._run(use_sinks=True, sinks=self._sinks(dtype="fp16"))
        self.assertIn("must match q dtype", msg)

    def test_sinks_non_contiguous_rejected(self):
        msg = self._run(use_sinks=True, sinks=self._sinks(contiguous=False))
        self.assertIn("sinks must be contiguous", msg)

    def test_sinks_host_array_rejected(self):
        msg = self._run(use_sinks=True, sinks=self._sinks(on_gpu=False))
        self.assertEqual(msg, "sinks must be a GPU array")

    def test_valid_sinks_pass_validation_and_reach_compile(self):
        from unittest import mock

        import kernels.gfx942.attention_dense as ad

        spec = ad.AttentionDenseSpec(
            batch=1,
            seqlen_q=256,
            seqlen_kv=256,
            num_query_heads=16,
            num_kv_heads=4,
            head_size=128,
            causal=True,
            dtype="bf16",
            use_sinks=True,
        )
        q = HostArray((1, 256, 16, 128), "bf16")
        kv = HostArray((1, 256, 4, 128), "bf16")
        sentinel = RuntimeError("reached-compile")

        ad._DENSE_LAUNCHER_CACHE.clear()
        with mock.patch("rocke.helpers.compile.compile_kernel", side_effect=sentinel):
            with self.assertRaises(RuntimeError) as cm:
                ad.run_attention_dense_torch(
                    spec=spec,
                    q=q,
                    k=kv,
                    v=kv,
                    out=q,
                    scale=0.125,
                    sinks=self._sinks(shape=(16,)),
                )
        self.assertIs(cm.exception, sentinel)


class TestGfx942SinksBinding(unittest.TestCase):
    """Sinks reach the real gfx942 runner through ``dispatch_attention(...).bind_torch``.

    The tests above call ``run_attention_dense_torch`` directly, so they cannot see a
    gap in the binding's declared optional-input contract. These go through the
    dispatch result and the real runner, and stop at compile."""

    _NHEAD_Q = 16

    def _sinks(self, shape=None):
        return HostArray(shape or (self._NHEAD_Q,), "bf16")

    def _launch(self, *, use_sinks=True, tensor_sinks=None, launch_sinks=None):
        from unittest import mock

        import kernels.gfx942.attention_dense as ad

        with _Gfx942Arch():
            r = dispatch_attention(
                _req(nhead_q=self._NHEAD_Q, nhead_k=4, use_sinks=use_sinks)
            )
        self.assertEqual(r.candidate.name, _NAME)
        q = HostArray((1, 2048, self._NHEAD_Q, 128), "bf16")
        kv = HostArray((1, 2048, 4, 128), "bf16")
        tensors = {"q": q, "k": kv, "v": kv, "out": q}
        if tensor_sinks is not None:
            tensors["sinks"] = tensor_sinks
        kw = {} if launch_sinks is None else {"sinks": launch_sinks}
        sentinel = RuntimeError("reached-compile")
        ad._DENSE_LAUNCHER_CACHE.clear()
        with mock.patch("rocke.helpers.compile.compile_kernel", side_effect=sentinel):
            r.bind_torch(tensors).launch(**kw)

    def test_sinks_from_tensors_reach_compile(self):
        with self.assertRaisesRegex(RuntimeError, "reached-compile"):
            self._launch(tensor_sinks=self._sinks())

    def test_sinks_from_launch_kwargs_reach_compile(self):
        with self.assertRaisesRegex(RuntimeError, "reached-compile"):
            self._launch(launch_sinks=self._sinks())

    def test_runner_validation_sees_bound_sinks(self):
        with self.assertRaisesRegex(ValueError, "sinks must have shape"):
            self._launch(tensor_sinks=self._sinks(shape=(8,)))

    def test_missing_sinks_rejected_by_runner(self):
        with self.assertRaisesRegex(ValueError, "requires sinks"):
            self._launch()


if __name__ == "__main__":
    unittest.main()
