# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GDN decode dispatch wiring: the ``problem -> spec`` direction.

CPU-only by construction -- it builds specs and reads the registry, never
compiling or launching. That is deliberate: a family whose only tests need a
GPU contributes nothing on a CPU CI machine, so the selection logic is covered
here and the numeric behaviour is covered separately by the on-device test.
"""

from __future__ import annotations

import unittest
from dataclasses import asdict

from dispatch.gdn import (
    GDN_REGISTRY,
    GdnDecodeRequest,
    dispatch_gdn_decode,
    gdn_candidates,
    gdn_sweep_space,
)
from dispatch.gdn.gfx950 import ARCH, CONFIGURED_TILES, DEFAULT_TILE
from kernels.gfx950.gdn_decode import (
    gdn_decode_grid,
    gdn_decode_signature,
    is_valid_spec,
)

_TILE = lambda s: (s.num_warps, s.warp_threads_k, s.blocks_per_v_dim)  # noqa: E731


def _req(batch: int, **kw) -> GdnDecodeRequest:
    kw.setdefault("arch", ARCH)
    return GdnDecodeRequest(batch=batch, **kw)


class TestRegistration(unittest.TestCase):
    def test_every_configured_tile_is_registered(self):
        names = {c.spec_id for c in gdn_candidates()}
        expected = {f"nw{nw}_wtk{wtk}_bpv{bpv}" for nw, wtk, bpv in CONFIGURED_TILES}
        self.assertEqual(names, expected)

    def test_registry_family_is_consistent(self):
        for cand in gdn_candidates():
            self.assertEqual(cand.family, GDN_REGISTRY.family)


class TestStaticSelection(unittest.TestCase):
    """Production auto must use one static default rather than batch winners."""

    def test_all_batch_anchors_select_the_default_tile(self):
        for batch in (1, 16, 64, 256):
            with self.subTest(batch=batch):
                self.assertEqual(
                    _TILE(dispatch_gdn_decode(_req(batch)).spec), DEFAULT_TILE
                )

    def test_selected_spec_is_always_buildable(self):
        for batch in (1, 4, 5, 16, 33, 64, 129, 256, 8192):
            with self.subTest(batch=batch):
                ok, why = is_valid_spec(
                    dispatch_gdn_decode(_req(batch)).spec, arch=ARCH
                )
                self.assertTrue(ok, why)

    def test_supported_geometry_falls_back_when_default_is_invalid(self):
        result = dispatch_gdn_decode(_req(1, head_k_dim=64))
        ok, why = is_valid_spec(result.spec, arch=ARCH)
        self.assertTrue(ok, why)
        self.assertEqual(result.spec.head_k_dim, 64)
        self.assertNotEqual(_TILE(result.spec), DEFAULT_TILE)


class TestRequestRejection(unittest.TestCase):
    def test_other_arch_is_rejected(self):
        with self.assertRaises(ValueError) as ctx:
            dispatch_gdn_decode(_req(8, arch="gfx942"))
        self.assertIn("gfx942", str(ctx.exception))

    def test_head_ratio_must_divide(self):
        with self.assertRaises(ValueError) as ctx:
            dispatch_gdn_decode(_req(8, num_v_heads=33))
        self.assertIn("multiple", str(ctx.exception))

    def test_non_positive_batch_is_rejected(self):
        with self.assertRaises(ValueError):
            dispatch_gdn_decode(_req(0))

    def test_unsupported_dtype_is_rejected(self):
        with self.assertRaises(ValueError):
            dispatch_gdn_decode(_req(8, dtype="fp8"))


class TestSpecIdPin(unittest.TestCase):
    def test_pin_selects_the_exact_registered_tile(self):
        result = dispatch_gdn_decode(
            _req(256, algorithm="warp_tiled", spec_id="nw4_wtk16_bpv8")
        )
        self.assertEqual(result.candidate.spec_id, "nw4_wtk16_bpv8")
        self.assertEqual(_TILE(result.spec), (4, 16, 8))

    def test_every_legal_pin_is_reachable_at_any_batch(self):
        for candidate in gdn_candidates():
            req = _req(
                64, algorithm=candidate.algorithm, spec_id=candidate.spec_id
            )
            if not candidate.admits(req)[0]:
                continue
            with self.subTest(spec_id=candidate.spec_id):
                got = dispatch_gdn_decode(req)
                self.assertEqual(got.candidate.spec_id, candidate.spec_id)

    def test_algorithm_pin_is_honoured_and_an_unknown_one_is_rejected(self):
        # The `algorithm` pin is a separate selector from `spec_id` above, and
        # until this test nothing exercised it: a tuner re-measuring the table,
        # or anyone bisecting a routing regression, forces the algorithm rather
        # than the tile. The family ships one algorithm today, so the case that
        # would silently rot is the REJECTION -- a pin nobody serves must fail
        # loudly instead of falling through to the tuned default.
        got = dispatch_gdn_decode(_req(64, algorithm="warp_tiled"))
        self.assertEqual(got.candidate.algorithm, "warp_tiled")
        with self.assertRaises(ValueError) as ctx:
            dispatch_gdn_decode(_req(64, algorithm="no_such_algorithm"))
        self.assertIn("algorithm", str(ctx.exception))


class TestRegistryContract(unittest.TestCase):
    def test_the_family_refuses_an_unbuildable_candidate(self):
        """`require_build=True` is what stops a candidate being selectable but
        not compilable -- it fails at registration instead of at launch. The
        sibling family asserts this (tests/dispatch/kda); without the assertion
        the flag could be dropped and nothing would go red."""
        self.assertTrue(GDN_REGISTRY.require_build)
        for candidate in gdn_candidates():
            with self.subTest(candidate=candidate.name):
                self.assertIsNotNone(candidate.build)


class TestDtypeCoverage(unittest.TestCase):
    def test_kernel_and_capability_name_the_same_dtypes(self):
        """The dtype set is declared once by the kernel and re-exported by
        dispatch. This pins the CONTENT as well as the sharing: narrowing the
        tuple would otherwise silently shrink coverage -- every test still
        passes, there are just fewer of them -- which is the quiet direction
        the re-export was meant to prevent."""
        from kernels.gfx950.gdn_decode import GDN_DTYPES

        self.assertEqual(set(GDN_DTYPES), {"bf16", "f16"})
        for candidate in gdn_candidates():
            with self.subTest(candidate=candidate.name):
                self.assertEqual(set(candidate.capability.dtypes), set(GDN_DTYPES))
        for dtype in GDN_DTYPES:
            with self.subTest(dtype=dtype):
                got = dispatch_gdn_decode(_req(16, dtype=dtype))
                self.assertEqual(got.spec.dtype, dtype)


class TestLaunchGeometry(unittest.TestCase):
    def test_grid_and_block_track_the_selected_spec(self):
        for batch in (1, 16, 64, 256):
            with self.subTest(batch=batch):
                got = dispatch_gdn_decode(_req(batch))
                self.assertEqual(got.grid, gdn_decode_grid(batch, got.spec))
                self.assertEqual(got.block, (got.spec.block_size, 1, 1))

    def test_dtype_aliases_normalize(self):
        a = dispatch_gdn_decode(_req(16, dtype="bfloat16"))
        b = dispatch_gdn_decode(_req(16, dtype="bf16"))
        self.assertEqual(a.spec.kernel_name(), b.spec.kernel_name())


class TestKernelIdentity(unittest.TestCase):
    def test_same_request_gives_a_stable_cache_key(self):
        a = dispatch_gdn_decode(_req(16)).kernel_id
        b = dispatch_gdn_decode(_req(16)).kernel_id
        self.assertEqual(a.spec_hash, b.spec_hash)
        self.assertEqual(a.compile_key, b.compile_key)

    def test_different_tiles_do_not_share_a_cache_key(self):
        seen = set()
        for spec_id in ("nw1_wtk8_bpv1", "nw2_wtk8_bpv2", "nw4_wtk16_bpv8"):
            result = dispatch_gdn_decode(
                _req(16, algorithm="warp_tiled", spec_id=spec_id)
            )
            self.assertNotIn(result.kernel_id.compile_key, seen)
            seen.add(result.kernel_id.compile_key)

    def test_spec_hash_covers_the_tile(self):
        from rocke.dispatch.core import stable_json_hash

        a = dispatch_gdn_decode(
            _req(16, algorithm="warp_tiled", spec_id="nw1_wtk8_bpv1")
        ).spec
        b = dispatch_gdn_decode(
            _req(16, algorithm="warp_tiled", spec_id="nw2_wtk8_bpv2")
        ).spec
        self.assertNotEqual(
            stable_json_hash(asdict(a), n=16), stable_json_hash(asdict(b), n=16)
        )


class TestSweepSpace(unittest.TestCase):
    def test_sweep_space_is_non_empty_and_valid(self):
        specs = gdn_sweep_space(_req(16))
        self.assertTrue(specs)
        for spec in specs:
            ok, why = is_valid_spec(spec, arch=ARCH)
            self.assertTrue(ok, why)

    def test_sweep_space_of_a_bad_request_is_empty(self):
        self.assertEqual(gdn_sweep_space(_req(8, num_v_heads=33)), ())


class TestDispatchResultContract(unittest.TestCase):
    """The result must be sufficient to drive a launch on its own.

    A caller should not need to reach back into the kernel module for the
    signature or the grid; if the result disagrees with the spec it carries,
    kernel arguments would be packed against one layout and the kernel compiled
    against another.
    """

    def test_build_returns_the_kernel_the_spec_names(self):
        for batch in (1, 16, 64, 256):
            with self.subTest(batch=batch):
                result = dispatch_gdn_decode(_req(batch))
                kernel = result.build()
                self.assertEqual(kernel.name, result.spec.kernel_name())

    def test_signature_matches_the_spec(self):
        for batch in (1, 16, 64, 256):
            with self.subTest(batch=batch):
                result = dispatch_gdn_decode(_req(batch))
                self.assertEqual(
                    tuple(result.signature),
                    tuple(gdn_decode_signature(result.spec)),
                )

    def test_compile_key_names_arch_and_abi(self):
        kid = dispatch_gdn_decode(_req(16)).kernel_id
        self.assertIn(ARCH, kid.compile_key)
        self.assertIn("rocke-gdn-decode", kid.compile_key)


if __name__ == "__main__":
    unittest.main()
