# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Build every registered kernel, and check it against the examples' own IR.

Two questions, which are easy to conflate:

1. *Does every registered candidate actually build?* `test_build.py` answers
   that for one request per family. Here it is asked exhaustively -- every
   candidate, on every arch it declares -- because a candidate is only as
   registered as its least-exercised arch, and a spec that no request reaches
   is a spec nobody has compiled.

2. *Does going through the dispatcher produce the same kernel as building it by
   hand?* The examples are the hand-built path: they construct a spec directly
   and call the builder. If dispatch is to replace those call sites, the IR has
   to be identical, not merely similar -- so the comparison is
   `canonical_equal` on the serialized IR, which is exact modulo SSA-id gaps.

Both are CPU-only. Building is IR construction; no comgr, no device.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

from rocke.core.arch import ArchTarget
from rocke.core.ir_serialize import canonical_equal
from rocke.dispatch.families.moe import MOE_REGISTRY, MoeRequest, dispatch_moe
from rocke.dispatch.families.norm import NORM_REGISTRY, NormRequest, dispatch_norm
from rocke.dispatch.gemm.bf16_rcr import GEMM_BF16_REGISTRY
from rocke.dispatch.gemm.common import G5_VGPR_ARCHES, GemmRequest
from rocke.dispatch.gemm.fp16_rcr import GEMM_FP16_REGISTRY, dispatch_gemm_fp16
from rocke.tests.arch_marks import COVERED_ARCHES, arch_specific

# ---------------------------------------------------------------------------
# Problem shapes lifted from the examples, so "does it build?" is asked about
# sizes someone actually runs rather than sizes chosen to make the test pass.
# ---------------------------------------------------------------------------

# examples/common/universal_gemm_verify.py
GEMM_MNK = (512, 512, 512)
# examples/gfx1250/fused_mega_moe/fused_mega_moe_bench.py
MOE_SHAPE = dict(
    num_tokens=128, hidden=2048, intermediate=768, num_experts=256, top_k=8
)
# examples/common/ck_tile_parity.py
NORM_SHAPE = dict(rows=4096, cols=4096)

# A second shape where one does not reach every candidate. Both are shapes
# those candidates exist *for*, not padding to satisfy a reachability check:
# the bf16 decode candidate caps M at 32, and b1024_v8 spans 8192 columns.
GEMM_DECODE_MNK = (16, 4096, 4096)
# examples/gfx950/gemm_perf_square_warpspec: a large square the 256x256 DTL
# ping-pong candidate exists for (its cost-model admission rejects small ones).
GEMM_SQUARE_MNK = (8192, 8192, 8192)
# the shapes the two gfx950 ring candidates exist for -- a
# square whose 256x256 tiles fill a quarter wave (the small-tile ring) and a
# ragged-N canonical contraction row of the hipTensor cases (the padded ring)
GEMM_SMALL_SQUARE_MNK = (2048, 2048, 2048)
GEMM_RAGGED_MNK = (15360, 13440, 1536)
# a few-tile long-K shape the learned selector serves with a
# gemm_skinny configuration outside the registered plans (another split-K /
# warp_k), i.e. the opt-in ``*_cdna_selected_skinny`` candidates
GEMM_FEWTILE_LONGK_MNK = (448, 128, 14912)
# a mid-tile long-K shape the gfx950 split-K ring exists for
GEMM_SPLIT_RING_MNK = (2304, 256, 28416)
# the K-proxy candidate takes K % 64 != 0 at K >= 512 (common.R3_KPROXY)
GEMM_KTAIL_MNK = (1024, 1024, 8200)
NORM_WIDE_SHAPE = dict(rows=4096, cols=8192)


def _gemm_reqs(arch, spec_id, dtype):
    for m, n, k in (
        GEMM_MNK,
        GEMM_DECODE_MNK,
        GEMM_SQUARE_MNK,
        GEMM_SMALL_SQUARE_MNK,
        GEMM_RAGGED_MNK,
        GEMM_FEWTILE_LONGK_MNK,
        GEMM_SPLIT_RING_MNK,
        GEMM_KTAIL_MNK,
    ):
        yield GemmRequest(M=m, N=n, K=k, arch=arch, dtype=dtype, spec_id=spec_id)


def _moe_reqs(arch, spec_id, dtype):
    yield MoeRequest(arch=arch, dtype=dtype, spec_id=spec_id, **MOE_SHAPE)


def _norm_reqs(arch, spec_id, dtype):
    kind = "rmsnorm" if "rmsnorm" in spec_id else "layernorm"
    for shape in (NORM_SHAPE, NORM_WIDE_SHAPE):
        yield NormRequest(kind=kind, arch=arch, dtype=dtype, spec_id=spec_id, **shape)


_FAMILIES = (
    (GEMM_FP16_REGISTRY, _gemm_reqs, ("fp16",)),
    (GEMM_BF16_REGISTRY, _gemm_reqs, ("bf16",)),
    (MOE_REGISTRY, _moe_reqs, ("fp16", "fp8")),
    (NORM_REGISTRY, _norm_reqs, ("fp16",)),
)

# A floor, not a fixture: it should rise when candidates or arches are added,
# and a fall means coverage was silently lost. Set with enough slack that
# removing one candidate does not trip it -- the reachability check below is
# what catches that precisely.
_MIN_BUILDS = 300


class TestEveryRegisteredKernelBuilds(unittest.TestCase):
    def _combinations(self):
        """Every (candidate, arch, dtype, shape) the registries can be asked for."""
        for registry, make_reqs, dtypes in _FAMILIES:
            for candidate in registry.candidates():
                for arch in sorted(candidate.capability.arches):
                    for dtype in dtypes:
                        for request in make_reqs(arch, candidate.spec_id, dtype):
                            yield candidate, arch, dtype, request

    def test_every_candidate_builds_on_every_arch_it_declares(self):
        # with the learned GEMM selector on for every arch that ships a model,
        # so its opt-in ``*_cdna_selected`` candidates are reached (and built)
        # too (the root conftest pins the rule layer elsewhere)
        with mock.patch.dict(os.environ, {"ROCKE_GEMM_SELECTOR": "1"}):
            self._every_candidate_builds()

    def _every_candidate_builds(self):
        built = 0
        reached = set()
        for candidate, arch, dtype, request in self._combinations():
            admitted, _ = candidate.admits(request)
            if not admitted:
                # A declared arch can still turn a given shape or dtype down;
                # that is the residual predicate doing its job, not a gap.
                continue
            with self.subTest(candidate=candidate.name, arch=arch, dtype=dtype):
                kernel = candidate.built(candidate.select_spec(request), arch)
                self.assertTrue(getattr(kernel, "name", ""))
                built += 1
                reached.add(candidate.name)
        self.assertGreaterEqual(built, _MIN_BUILDS)
        # Every registered candidate must be reachable by *something*. A
        # candidate no request can reach is dead weight the registry still
        # advertises in its coverage manifest.
        for registry, _, _ in _FAMILIES:
            for candidate in registry.candidates():
                with self.subTest(unreachable=candidate.name):
                    self.assertIn(candidate.name, reached)

    def test_building_the_same_selection_twice_gives_identical_ir(self):
        # Determinism is what makes the compile cache keyed on `compile_key`
        # sound, and what makes the parity comparisons below meaningful.
        for candidate, arch, dtype, request in self._combinations():
            if not candidate.admits(request)[0]:
                continue
            with self.subTest(candidate=candidate.name, arch=arch, dtype=dtype):
                spec = candidate.select_spec(request)
                self.assertTrue(
                    canonical_equal(
                        candidate.built(spec, arch), candidate.built(spec, arch)
                    )
                )


class TestExampleParity(unittest.TestCase):
    """Dispatch vs. the examples' hand-built specs, on the examples' shapes.

    Where the registry carries the configuration an example builds, the IR must
    be identical -- that is what lets the example become a dispatch call site
    instead of a parallel construction of the same kernel.
    """

    def test_norm_matches_the_example_exactly(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                self._check_norm_matches_the_example(arch)

    @arch_specific(
        ("gfx950",),
        reason="the example spec uses the 16x16x32 bf16 atom, which gfx942 lacks",
    )
    def test_moe_matches_the_example_exactly(self):
        self._check_moe_matches_the_example("gfx950")

    def test_gemm_deliberately_does_not_match_the_example(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                self._check_gemm_does_not_match_the_example(arch)

    def _check_norm_matches_the_example(self, arch):
        # examples/common/ck_tile_parity.py builds (block_size=256, vec=8) for
        # both kinds. The norm registry enumerates that config space, so the
        # example's spec is reachable by spec_id.
        from rocke.instances.common.layernorm2d import (
            LayerNorm2DSpec,
            build_layernorm2d,
        )
        from rocke.instances.common.rmsnorm2d import RMSNorm2DSpec, build_rmsnorm2d

        cols = NORM_SHAPE["cols"]
        cases = (
            ("layernorm", LayerNorm2DSpec, build_layernorm2d),
            ("rmsnorm", RMSNorm2DSpec, build_rmsnorm2d),
        )
        for kind, spec_cls, builder in cases:
            with self.subTest(kind=kind):
                by_hand = builder(spec_cls(n_per_block=cols, block_size=256, vec=8))
                dispatched = dispatch_norm(
                    NormRequest(
                        kind=kind,
                        arch=arch,
                        spec_id=f"{kind}_b256_v8",
                        **NORM_SHAPE,
                    )
                ).build()
                self.assertEqual(by_hand.name, dispatched.name)
                self.assertTrue(canonical_equal(by_hand, dispatched))

    def _check_moe_matches_the_example(self, arch):
        # examples/gfx1250/fused_mega_moe/fused_mega_moe_bench.py defaults:
        # tile_m=16, tile_n_inter=256, tile_n_down=256.
        from rocke.instances.common.moe_fused_mega import (
            FusedMegaKernelSpec,
            build_moe_fused_mega_gemm,
        )

        dispatched = dispatch_moe(MoeRequest(arch=arch, dtype="bf16", **MOE_SHAPE))
        by_hand = build_moe_fused_mega_gemm(
            FusedMegaKernelSpec(
                name=dispatched.spec.name,
                dtype="bf16",
                tile_m=16,
                tile_n_inter=256,
                tile_n_down=256,
            ),
            arch=arch,
        )
        self.assertTrue(canonical_equal(by_hand, dispatched.build()))

    def _check_gemm_does_not_match_the_example(self, arch):
        """The one family where dispatch and the example disagree, pinned.

        `universal_gemm_verify.py` is a portability harness: it asks the MMA
        catalog for the largest-K 16x16 atom and wraps a 2x2 warp grid around
        it with the plain `mem` pipeline. That is a config chosen to build
        anywhere, not one chosen to be fast, and the registry does not carry
        it. Dispatch answers with the tuned candidate instead.

        Asserted rather than left implicit, because "the example and the
        dispatcher build different kernels" is exactly the kind of thing a
        reader would otherwise assume was an oversight.
        """
        from rocke.instances.common.gemm_universal import (
            DataSpec,
            TileSpec,
            TraitSpec,
            UniversalGemmSpec,
            build_universal_gemm,
        )

        target = ArchTarget.from_gfx(arch)
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="fp16", b_dtype="fp16", c_dtype="fp32", m=16, n=16
        )
        by_hand = build_universal_gemm(
            UniversalGemmSpec(
                name=f"ugemm_{arch}",
                tile=TileSpec(
                    tile_m=4 * atom.m,
                    tile_n=4 * atom.n,
                    tile_k=max(32, atom.k),
                    warp_m=2,
                    warp_n=2,
                    warp_k=1,
                    warp_tile_m=atom.m,
                    warp_tile_n=atom.n,
                    warp_tile_k=atom.k,
                ),
                trait=TraitSpec(
                    pipeline="mem",
                    scheduler="intrawave",
                    epilogue="default",
                    pad_m=True,
                    pad_n=True,
                    pad_k=True,
                ),
                data=DataSpec(
                    dtype_a="fp16",
                    dtype_b="fp16",
                    dtype_c="fp16",
                    dtype_acc="fp32",
                    layout="RCR",
                ),
                wave_size=target.wave_size,
            ),
            arch=arch,
        )
        m, n, k = GEMM_MNK
        dispatched = dispatch_gemm_fp16(
            GemmRequest(M=m, N=n, K=k, arch=arch, dtype="fp16")
        )
        self.assertFalse(canonical_equal(by_hand, dispatched.build()))
        # Name the divergence, so a change in either direction is visible.
        # (the small DTL ring with pads, ring_small_any, takes this
        # sub-half-wave shape instead of the cshuffle default; ring_any,
        # retiled for the wave count, is ordered ahead of it)
        # gfx942 routes it to the register-staged prefetch body (cdna_vgpr,
        # common.G5_VGPR_ARCHES) instead.
        spec = dispatched.spec
        if arch in G5_VGPR_ARCHES:
            self.assertEqual(dispatched.candidate.spec_id, "cdna_vgpr")
            self.assertGreater(spec.trait.vgpr_prefetch, 0)
            return
        self.assertEqual(dispatched.candidate.spec_id, "cdna_dtl_ring_any_first")
        self.assertEqual(spec.trait.pipeline, "compv4")
        self.assertTrue(spec.trait.direct_to_lds)
        self.assertLessEqual(
            spec.tile.tile_m * spec.tile.tile_n, 4 * atom.m * 2 * 4 * atom.n * 2
        )


if __name__ == "__main__":
    unittest.main()
