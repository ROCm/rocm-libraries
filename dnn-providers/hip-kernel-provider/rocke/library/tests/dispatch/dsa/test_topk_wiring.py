# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dispatch wiring for DSA top-k selection (CPU-only, no GPU).

Asserts the candidate is registered and selectable on both target arches, that
it produces the spec / grid / block / signature, and that it refuses what it
should: an unsupported arch, a non-DSA op, a wrong request type, and the
dense-fallback shape where seqlen_k is at or below k.

The dense-fallback refusal gets the most attention here because it is the one
gate a benchmark or a downstream test could silently route around and end up
measuring or verifying the wrong path.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_TESTS = Path(__file__).resolve().parents[2]
_LIBRARY = _TESTS.parent
_PLATFORM_PYTHON = _LIBRARY.parent / "platform" / "python"
for _path in (str(_LIBRARY), str(_PLATFORM_PYTHON)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from dispatch.dsa import (  # noqa: E402
    DSA_INDEXER_REGISTRY,
    DSA_TOPK_REGISTRY,
    IndexerRequest,
    TopkRequest,
    dispatch_dsa_topk,
    dispatch_dsa_topk_all,
    registered_topk_combos,
    topk_candidates,
    topk_sweep_space,
)


def _req(**over) -> TopkRequest:
    base = dict(seqlen_q=8, seqlen_k=1024, k=256, arch="gfx942")
    base.update(over)
    return TopkRequest(**base)


class TestTopkRegistration(unittest.TestCase):
    def test_candidate_is_registered(self):
        names = [c.name for c in topk_candidates()]
        self.assertEqual(names, ["dsa_topk_radix"])

    def test_candidate_identity(self):
        (cand,) = topk_candidates()
        self.assertEqual(cand.family, "dsa_topk")
        self.assertEqual(cand.algorithm, "radix_select_v1")
        self.assertEqual(cand.spec_id, "radix_select_v1")

    def test_registry_is_separate_from_the_indexer(self):
        """Two operators, two registries: a selection request must never be
        answered by a scoring candidate, nor the reverse."""
        self.assertIsNot(DSA_TOPK_REGISTRY, DSA_INDEXER_REGISTRY)
        topk_names = {c.name for c in DSA_TOPK_REGISTRY.candidates()}
        indexer_names = {c.name for c in DSA_INDEXER_REGISTRY.candidates()}
        self.assertFalse(topk_names & indexer_names)


class TestTopkSelection(unittest.TestCase):
    def test_selects_on_both_arches(self):
        for arch in ("gfx942", "gfx950"):
            with self.subTest(arch=arch):
                result = dispatch_dsa_topk(_req(arch=arch))
                self.assertEqual(result.candidate.name, "dsa_topk_radix")

    def test_spec_carries_the_request_shape(self):
        result = dispatch_dsa_topk(_req(seqlen_q=16, seqlen_k=4096, k=2048))
        self.assertEqual(result.spec.seqlen_q, 16)
        self.assertEqual(result.spec.seqlen_k, 4096)
        self.assertEqual(result.spec.k, 2048)

    def test_grid_is_one_workgroup_per_query_row(self):
        result = dispatch_dsa_topk(_req(seqlen_q=37))
        self.assertEqual(result.grid, (37, 1, 1))

    def test_block_follows_the_requested_block_size(self):
        result = dispatch_dsa_topk(_req(block_size=1024))
        self.assertEqual(result.block, (1024, 1, 1))

    def test_signature_is_the_kernel_abi(self):
        result = dispatch_dsa_topk(_req())
        self.assertEqual(
            [p["name"] for p in result.signature],
            [
                "scores",
                "topk_idx",
                "topk_count",
                "q_pos_base",
                "seqlen_q",
                "seqlen_k",
                "k",
            ],
        )

    def test_sweep_space_offers_the_candidate(self):
        self.assertEqual(len(topk_sweep_space(_req())), 1)


class TestTopkSweepEntryPoints(unittest.TestCase):
    """The three family sweep entry points required of a new operator family.

    A family that exposes only production dispatch is invisible to the
    multi-engine bench, so registering a candidate would not be enough to have
    it swept.
    """

    def test_registered_combos_lists_the_candidate(self):
        combos = registered_topk_combos(_req())
        self.assertEqual(len(combos), 1)
        candidate, _spec = combos[0]
        self.assertEqual(candidate.name, "dsa_topk_radix")

    def test_dispatch_all_returns_every_eligible_kernel(self):
        results = dispatch_dsa_topk_all(_req())
        self.assertEqual([r.candidate.name for r in results], ["dsa_topk_radix"])

    def test_dispatch_all_carries_a_kernel_id(self):
        (result,) = dispatch_dsa_topk_all(_req())
        self.assertTrue(result.kernel_id.spec_hash)
        self.assertTrue(result.kernel_id.request_hash)

    def test_all_three_short_circuit_on_a_refused_request(self):
        """A malformed or dense-fallback request yields nothing, never raises."""
        for bad in (_req(seqlen_k=256, k=256), _req(k=0), _req(arch="gfx1151")):
            with self.subTest(req=bad):
                self.assertEqual(registered_topk_combos(bad), ())
                self.assertEqual(topk_sweep_space(bad), ())
                self.assertEqual(dispatch_dsa_topk_all(bad), ())


class TestTopkRefusals(unittest.TestCase):
    def test_compile_key_is_independent_of_the_problem_shape(self):
        """One binary per tile must mean one compile_key per tile.

        ``seqlen_q``, ``seqlen_k`` and ``k`` are runtime kernel arguments, so
        the compiled binary does not depend on them. Without ``identity()`` the
        dispatch layer hashes every dataclass field and the shape lands in
        compile_key, which is documented as problem-independent. A decode step
        that grew the cache by one would then have changed the key every step,
        defeating the HSACO cache for the exact workload the runtime-argument
        design exists to serve, and nothing would have failed.

        The second half matters as much: a tile change MUST still move the key,
        or an identity() that returned a constant would pass the first half.
        """
        shape_only = (
            dispatch_dsa_topk(_req()),
            dispatch_dsa_topk(_req(seqlen_q=4096, seqlen_k=65536, k=2048)),
            dispatch_dsa_topk(_req(seqlen_q=1, seqlen_k=2, k=1)),
        )
        keys = {r.kernel_id.compile_key for r in shape_only}
        self.assertEqual(len(keys), 1, f"shape must not reach compile_key, got {keys}")
        for tile in (dict(block_size=1024), dict(bits_per_pass=4)):
            with self.subTest(**tile):
                other = dispatch_dsa_topk(_req(**tile)).kernel_id.compile_key
                self.assertNotEqual(
                    other,
                    next(iter(keys)),
                    f"{tile} needs a different binary and must move the key",
                )

    def test_the_declared_relation_filters_before_support_runs(self):
        """The DimRelation must do the filtering it is presented as doing.

        ``is_valid_spec`` used to refuse seqlen_k <= k as well, so deleting the
        relation left every wiring and spec test passing and the relation
        pinned by nothing. The validator no longer carries that opinion, which
        makes this relation the only dispatch-side gate on the shape. The capability prefilter runs before ``support()``
        and is what lets a request be rejected without building a spec, so it
        is checked here on its own.
        """
        (cand,) = topk_candidates()
        ok, why = cand.capability.check(_req(seqlen_k=256, k=256))
        self.assertFalse(ok, "the capability relation must reject seqlen_k == k")
        self.assertIn("seqlen_k", why)
        ok, _ = cand.capability.check(_req(seqlen_k=257, k=256))
        self.assertTrue(ok)

    def test_non_integer_request_fields_are_rejected_not_coerced(self):
        """bool and float must be refused at the trust boundary.

        ``int()`` used to coerce them, so ``bits_per_pass=True`` became 1 and
        silently selected a 32-pass binary, and a float dim was truncated into
        a different launch than the caller asked for.
        """
        (cand,) = topk_candidates()
        for field, bad in (
            ("bits_per_pass", True),
            ("block_size", True),
            ("k", 2.5),
            ("seqlen_k", 4096.0),
        ):
            with self.subTest(field=field, bad=bad):
                ok, why = cand.admits(_req(**{field: bad}))
                self.assertFalse(ok, f"{field}={bad!r} must be refused")
                self.assertIn(field, why)
                self.assertIn("must be an int", why)

    def test_a_non_integer_request_is_refused_before_anything_else(self):
        """The dispatch gate specifically, which a mutation sweep found nothing
        failing without: the wiring tests all pass well-formed requests, and
        the kernel-side gate would catch these a layer later with a different
        message."""
        (cand,) = topk_candidates()
        for field, bad in (("seqlen_k", 4096.0), ("k", True)):
            with self.subTest(field=field):
                ok, why = cand.admits(_req(**{field: bad}))
                self.assertFalse(ok)
                self.assertIn(f"{field} must be an int", why)

    def test_dense_fallback_shape_is_refused(self):
        """seqlen_k <= k selects everything, so it routes to dense, not here."""
        (cand,) = topk_candidates()
        for seqlen_k, k in ((256, 256), (128, 256)):
            with self.subTest(seqlen_k=seqlen_k, k=k):
                ok, why = cand.admits(_req(seqlen_k=seqlen_k, k=k))
                self.assertFalse(ok)
                self.assertIn("seqlen_k", why)

    def test_one_above_the_boundary_is_admitted(self):
        (cand,) = topk_candidates()
        ok, why = cand.admits(_req(seqlen_k=257, k=256))
        self.assertTrue(ok, why)

    def test_dispatch_raises_on_the_dense_fallback_shape(self):
        # Matched on type and message: a bare assertRaises(Exception) passes on
        # an ImportError or a typo in the call under test, so it would have
        # gone green even if the refusal had been deleted.
        #
        # The message is the capability relation's, not the validator's: the
        # prefilter runs first, so "dense fallback" never reaches the caller
        # even though validate_runtime_dims would say it. Matching the text
        # that actually surfaces is the point of asserting on it at all.
        with self.assertRaisesRegex(ValueError, r"seqlen_k=256 > k=256"):
            dispatch_dsa_topk(_req(seqlen_k=256, k=256))

    def test_the_manifest_refuses_a_block_size_the_binary_was_not_built_for(self):
        """The guard that makes the manifest's ``block_size`` field do something.

        It restates ``threads_per_block``, and the two are compiled into the
        binary, so a mismatch is a wrong launch rather than a reshape. Without
        this case the guard could be deleted and every test would still pass,
        which is what the field was doing before the guard existed.
        """
        from builders.common.dsa.topk_manifest import (
            run_dsa_topk_manifest_problem,
        )

        manifest = {
            "default_shape": [8, 1024, 256],
            "threads_per_block": 256,
            "block_size": 1024,
            "bits_per_pass": 8,
            "q_pos_base": 4096,
            "args_signature": [],
        }
        with self.assertRaisesRegex(ValueError, "block_size"):
            run_dsa_topk_manifest_problem(manifest, None, verify=False)

    def test_sweep_space_is_empty_for_a_refused_request(self):
        self.assertEqual(topk_sweep_space(_req(k=0)), ())

    def test_unsupported_arch_is_refused(self):
        (cand,) = topk_candidates()
        ok, _ = cand.admits(_req(arch="gfx1151"))
        self.assertFalse(ok)

    def test_non_dsa_op_is_refused(self):
        (cand,) = topk_candidates()
        ok, why = cand.admits(_req(op="attention"))
        self.assertFalse(ok)

    def test_wrong_request_type_is_refused(self):
        """An indexer request must never be admitted by the top-k candidate.

        The capability prefilter happens to catch this one on dtype (the
        indexer is bf16, top-k reads f32 scores) before the support predicate
        gets to check the type, so this asserts the refusal rather than which
        gate produced it.
        """
        (cand,) = topk_candidates()
        other = IndexerRequest(
            seqlen_q=8, seqlen_k=64, n_index_heads=4, index_head_dim=16, arch="gfx942"
        )
        ok, why = cand.admits(other)
        self.assertFalse(ok, why)

    def test_wrong_request_type_is_refused_by_the_predicate(self):
        """Past the capability prefilter, the type check is the backstop."""
        from dispatch.dsa.topk import _request_errors

        other = IndexerRequest(
            seqlen_q=8, seqlen_k=64, n_index_heads=4, index_head_dim=16, arch="gfx942"
        )
        errors = _request_errors(other)
        self.assertTrue(any("TopkRequest" in e for e in errors), errors)

    def test_bad_tile_is_refused(self):
        (cand,) = topk_candidates()
        # 256 bins cannot be scanned by a 64-wide block: the bin scan is
        # single-block and there is no multi-pass scan to fall back on.
        ok, why = cand.admits(_req(block_size=64, bits_per_pass=8))
        self.assertFalse(ok)
        self.assertIn("single-block", why)


if __name__ == "__main__":
    unittest.main()
