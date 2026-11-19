# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""No-GPU tests for the FP16 RCR GEMM dispatcher case."""

from __future__ import annotations

import unittest

from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.dispatch import (
    GemmRequest,
    dispatch_gemm_fp16,
    dispatch_gemm_fp16_all,
    gemm_fp16_candidates,
    gemm_fp16_sweep_space,
    registered_gemm_fp16_combos,
)
from rocke.dispatch.gemm import build_kernel
from rocke.dispatch.gemm.support import (
    gemm_config_supported,
    request_shape_supported,
    support_query_from_universal_spec,
)
from rocke.instances.common.gemm_universal import is_valid_spec
from rocke.tests.arch_marks import COVERED_ARCHES

# The 32x32 fp16 MFMA intrinsic that the cdna_cshuffle candidate lowers to.
_MFMA_32X32_FP16 = {
    "gfx942": "@llvm.amdgcn.mfma.f32.32x32x8f16",
    "gfx950": "@llvm.amdgcn.mfma.f32.32x32x16.f16",
}


class TestGemmFp16Dispatch(unittest.TestCase):
    def test_dispatch_cdna_request(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = GemmRequest(M=4096, N=4096, K=4096, arch=arch)
                result = dispatch_gemm_fp16(req)
                self.assertEqual(result.kernel_id.op, "gemm")
                self.assertEqual(result.kernel_id.family, "gemm_fp16_rcr")
                self.assertEqual(result.kernel_id.arch, arch)
                self.assertEqual(result.kernel_id.algorithm, "universal_gemm")
                self.assertEqual(result.kernel_id.spec_id, "cdna_cshuffle_default")
                self.assertEqual(
                    result.candidate.name, "universal_gemm_fp16_cdna_cshuffle"
                )
                self.assertEqual(result.grid, (32, 32, 1))
                self.assertEqual(result.block, (256, 1, 1))
                self.assertEqual(
                    [item["name"] for item in result.signature],
                    ["A", "B", "C", "M", "N", "K"],
                )
                ok, why = is_valid_spec(result.spec, arch=req.arch)
                self.assertTrue(ok, why)

    def test_dispatch_wave32_arch(self):
        req = GemmRequest(M=128, N=64, K=64, arch="gfx1151")
        result = dispatch_gemm_fp16(req)
        self.assertEqual(result.kernel_id.spec_id, "rdna_wmma_default")
        self.assertEqual(result.spec.wave_size, 32)
        self.assertEqual(result.spec.trait.pipeline, "mem")
        self.assertEqual(result.spec.trait.epilogue, "default")
        ok, why = is_valid_spec(result.spec, arch=req.arch)
        self.assertTrue(ok, why)

    def test_kernel_id_is_deterministic(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = GemmRequest(M=1024, N=2048, K=512, arch=arch)
                a = dispatch_gemm_fp16(req).kernel_id
                b = dispatch_gemm_fp16(req).kernel_id
                self.assertEqual(a, b)
                self.assertEqual(a.cache_key, b.cache_key)

    def test_rejects_unsupported_dtype_and_layout(self):
        # dtype and layout are declared coverage, so the capability prefilter
        # rejects them before the residual predicate is consulted.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(
                    ValueError, r"dtype 'bf16' not in \('fp16',\)"
                ):
                    dispatch_gemm_fp16(
                        GemmRequest(M=1, N=1, K=1, arch=arch, dtype="bf16")
                    )
                with self.assertRaisesRegex(
                    ValueError, r"layout 'RRR' not in \('RCR',\)"
                ):
                    dispatch_gemm_fp16(
                        GemmRequest(M=1, N=1, K=1, arch=arch, layout="RRR")
                    )
                with self.assertRaisesRegex(ValueError, "algorithm"):
                    dispatch_gemm_fp16(
                        GemmRequest(M=1, N=1, K=1, arch=arch, algorithm="direct_gemm")
                    )

    def test_rejects_shapes_without_required_tile_granularity(self):
        # Registered phase-1 variants have pad_m/n/k disabled, so the problem
        # shape must be an exact multiple of the selected CTA tile. This mirrors
        # tile_engine's split between config validity and problem-shape support.
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(ValueError, "M=130 is not divisible"):
                    dispatch_gemm_fp16(
                        GemmRequest(
                            M=130,
                            N=128,
                            K=32,
                            arch=arch,
                            spec_id="cdna_cshuffle_default",
                        )
                    )
                self.assertEqual(
                    gemm_fp16_sweep_space(GemmRequest(M=130, N=128, K=32, arch=arch)),
                    (),
                )

    def test_config_support_uses_arch_mma_and_tile_knobs(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                result = dispatch_gemm_fp16(GemmRequest(M=128, N=128, K=32, arch=arch))
                query = support_query_from_universal_spec(result.spec, arch=arch)
                ok, why = gemm_config_supported(query)
                self.assertTrue(ok, why)

                # Same CTA shape with an unsupported warp tile must be rejected by
                # the arch-backed MMA catalog, independent of problem shape.
                bad_query = type(query)(
                    **{
                        **query.__dict__,
                        "warp_tile": (64, 64, 16),
                    }
                )
                ok, why = gemm_config_supported(bad_query)
                self.assertFalse(ok)
                self.assertIn("unsupported", why)

    def test_request_shape_granularity_is_separate_from_config_support(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                result = dispatch_gemm_fp16(GemmRequest(M=128, N=128, K=32, arch=arch))
                ok, why = request_shape_supported(
                    GemmRequest(M=130, N=128, K=32, arch=arch), result.spec
                )
                self.assertFalse(ok)
                self.assertIn("M=130", why)

    def test_registered_variants_can_be_selected_by_spec_id(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                cdna = dispatch_gemm_fp16(
                    GemmRequest(
                        M=1024,
                        N=2048,
                        K=512,
                        arch=arch,
                        algorithm="universal_gemm",
                        spec_id="cdna_mem_64x128",
                    )
                )
                self.assertEqual(cdna.candidate.name, "universal_gemm_fp16_cdna_mem")
                self.assertEqual(cdna.spec.trait.pipeline, "mem")
                self.assertEqual(cdna.spec.trait.epilogue, "default")
                self.assertEqual(cdna.grid, (16, 16, 1))

        rdna = dispatch_gemm_fp16(
            GemmRequest(
                M=128,
                N=128,
                K=64,
                arch="gfx1151",
                spec_id="rdna_wmma_32x32",
            )
        )
        self.assertEqual(rdna.candidate.name, "universal_gemm_fp16_rdna_wmma_small")
        self.assertEqual(rdna.grid, (4, 4, 1))

    def test_ranker_can_override_auto_priority(self):
        def prefer_mem(_request, candidates):
            return sorted(candidates, key=lambda c: c.spec_id != "cdna_mem_64x128")

        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                result = dispatch_gemm_fp16(
                    GemmRequest(M=1024, N=2048, K=512, arch=arch),
                    ranker=prefer_mem,
                )
                self.assertEqual(result.kernel_id.spec_id, "cdna_mem_64x128")
                self.assertEqual(result.candidate.name, "universal_gemm_fp16_cdna_mem")

    def test_offered_specs_are_valid_on_the_requested_arch(self):
        for arch in (*COVERED_ARCHES, "gfx1151", "gfx1201"):
            req = GemmRequest(M=512, N=512, K=512, arch=arch)
            specs = gemm_fp16_sweep_space(req)
            for spec in specs:
                ok, why = is_valid_spec(spec, arch=arch)
                self.assertTrue(ok, f"{arch}: {why}")

    def test_dispatch_all_enumerates_every_eligible_variant(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = GemmRequest(M=512, N=512, K=512, arch=arch)
                winner = dispatch_gemm_fp16(req)
                results = dispatch_gemm_fp16_all(req)
                self.assertGreater(len(results), 1)
                self.assertEqual(results[0].candidate.name, winner.candidate.name)
                self.assertEqual(len(results), len(gemm_fp16_sweep_space(req)))
                self.assertEqual(len(results), len(registered_gemm_fp16_combos(req)))

    def test_selected_kernel_lowers_to_llvm(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = GemmRequest(M=128, N=128, K=64, arch=arch)
                result = dispatch_gemm_fp16(req)
                kernel = build_kernel(result)
                llvm = lower_kernel_to_llvm(kernel, arch=req.arch)
                self.assertIn("define amdgpu_kernel void", llvm)
                self.assertIn(_MFMA_32X32_FP16[arch], llvm)


class TestGfx1201Compv4Dispatch(unittest.TestCase):
    def _pick(self, shape, **selectors):
        return dispatch_gemm_fp16(GemmRequest(*shape, arch="gfx1201", **selectors))

    def test_direct_a_classes_choose_their_tiles(self):
        # (shape, class, tile, grouped-M raster, K stagger phases)
        cases = (
            ((160, 160, 1024), "gfx1201_direct_a_micro", (16, 16, 128), 4, 4),
            ((300, 400, 640), "gfx1201_direct_a_tiny", (32, 32, 128), 4, 8),
            ((300, 300, 6144), "gfx1201_direct_a_split2", (32, 32, 128), 4, 8),
            ((64, 100, 6144), "gfx1201_direct_a_split4", (16, 16, 128), 4, 8),
            ((512, 512, 512), "gfx1201_direct_a_small", (64, 64, 64), 4, 8),
            ((3072, 128, 4096), "gfx1201_direct_a_small_tall", (64, 64, 64), 8, 8),
            ((8192, 128, 2048), "gfx1201_direct_a_tall", (128, 64, 64), 8, 8),
            ((2048, 6144, 2560), "gfx1201_direct_a_wide96", (128, 96, 64), 4, 8),
            ((768, 1536, 2048), "gfx1201_direct_a_wide96", (128, 96, 64), 4, 8),
            ((4096, 4096, 4096), "gfx1201_direct_a_default", (128, 64, 64), 4, 8),
            ((128, 8192, 2048), "gfx1201_direct_a_default", (128, 64, 64), 4, 8),
            ((1000, 64, 2048), "gfx1201_direct_a_deep16", (64, 16, 256), 8, 8),
            ((384, 384, 2048), "gfx1201_direct_a_deep32", (64, 32, 128), 16, 8),
            ((6144, 96, 2048), "gfx1201_direct_a_narrow48", (128, 48, 64), 8, 8),
            ((192, 6144, 1536), "gfx1201_direct_a_low192", (192, 48, 64), 8, 8),
            ((4096, 4096, 512), "gfx1201_direct_a_wide128", (128, 128, 32), 4, 8),
        )
        for shape, spec_id, tile, group, stagger in cases:
            with self.subTest(shape=shape):
                result = self._pick(shape)
                spec = result.spec
                self.assertEqual(result.candidate.spec_id, spec_id)
                self.assertEqual(
                    (spec.tile.tile_m, spec.tile.tile_n, spec.tile.tile_k), tile
                )
                self.assertEqual(
                    (spec.trait.group_m, spec.trait.k_stagger), (group, stagger)
                )
                self.assertEqual(is_valid_spec(spec, "gfx1201"), (True, "ok"))

    def test_small_and_default_tiles_follow_the_workgroup_count(self):
        # ceil(M / 128) * ceil(N / 64) on either side of each measured band edge.
        for shape, workgroups, tile_m in (
            ((768, 512, 2048), 48, 64),
            ((896, 448, 2048), 49, 128),
            ((1024, 512, 2048), 64, 128),
            ((640, 832, 2048), 65, 64),
            ((1024, 640, 2048), 80, 64),
            ((1152, 576, 2048), 81, 128),
        ):
            with self.subTest(workgroups=workgroups):
                spec = self._pick(shape).spec
                self.assertEqual(spec.trait.pipeline, "direct_a")
                self.assertEqual((spec.tile.tile_m, spec.tile.tile_n), (tile_m, 64))

    def test_long_k_takes_the_wide_tile_whatever_n_is(self):
        for shape, tile_n in (
            ((2048, 2048, 10224), 64),
            ((2048, 2048, 10240), 96),
            ((1280, 1280, 16400), 96),
            # Too small an output for the wide tile.
            ((1024, 1024, 16400), 64),
        ):
            with self.subTest(shape=shape):
                spec = self._pick(shape).spec
                self.assertEqual(spec.trait.pipeline, "direct_a")
                self.assertEqual((spec.tile.tile_m, spec.tile.tile_n), (128, tile_n))

    def _classes(self, cases):
        for shape, selectors, spec_id in cases:
            with self.subTest(shape=shape, **selectors):
                self.assertEqual(
                    self._pick(shape, **selectors).candidate.spec_id,
                    f"gfx1201_direct_a_{spec_id}",
                )

    def test_long_k_over_a_small_output_takes_a_narrow_long_step_tile(self):
        self._classes(
            (
                ((256, 256, 2032), {}, "micro"),
                ((256, 257, 2048), {}, "deep32"),
                ((512, 513, 2048), {}, "small"),
                # From K 4096 split-K takes the outputs up to 2^17.
                ((362, 363, 24000), {}, "deep32"),
                ((512, 512, 24000), {}, "deep32"),
                # The second row of 64-row tiles at most a third full.
                ((85, 2048, 4096), {}, "tiny"),
                ((86, 2048, 4096), {}, "deep32"),
                # Deep 16 keeps the outputs with more rows than the split
                # classes take.
                ((1000, 64, 2048), {}, "deep16"),
                ((1024, 64, 4080), {}, "deep16"),
                # Below the measured sizes.
                ((48, 1024, 2048), {}, "micro"),
            )
        )

    def test_split_classes_take_k_from_2048_where_they_were_measured_ahead(self):
        self._classes(
            (
                # The 16-row tile's outputs, whatever the sides.
                ((96, 96, 2048), {}, "split4"),
                ((110, 111, 2048), {}, "split4"),
                ((96, 96, 2032), {}, "micro"),
                # The Deep 16 sizes: both sides from 64, 2^14 to 2^16 outputs.
                ((128, 128, 2048), {}, "split4_wide"),
                ((181, 181, 4080), {}, "split4_wide"),
                ((182, 181, 2048), {}, "split2"),
                ((256, 256, 4080), {}, "split2"),
                ((80, 512, 2048), {}, "split2"),
                # Outside them the unsplit tiles stay.
                ((111, 111, 2048), {}, "micro"),
                ((48, 512, 2048), {}, "micro"),
            )
        )

    def test_many_rows_under_two_column_tiles(self):
        self._classes(
            (
                # Up to 1500 rows: two groups of the two-wave tile from 48
                # columns, four of the 48-wide one-wave tile below.
                ((897, 48, 8000), {}, "split2"),
                ((1500, 64, 8000), {}, "split2"),
                ((1500, 47, 8000), {}, "split4_48"),
                ((897, 33, 8000), {}, "split4_48"),
                ((897, 32, 8000), {}, "micro"),
                # Beyond: the four-wave 64x32 tile from 33 columns.
                ((1501, 33, 8000), {}, "deep32"),
                ((2048, 64, 8000), {}, "deep32"),
                ((1501, 32, 8000), {}, "micro"),
                # Not below K 4096 or above 2^17 outputs.
                ((1501, 40, 4080), {}, "micro"),
                ((2100, 63, 8000), {}, "small_tall"),
            )
        )

    def test_long_k_over_a_tiny_output_splits_k_between_wave_groups(self):
        self._classes(
            (
                # Four groups of the 16-row tile, then of the 32-row tile;
                # two groups of it; two of the two-wave tile up to 2^17.
                ((16, 64, 8000), {}, "split4"),
                ((110, 111, 4096), {}, "split4"),
                ((111, 111, 4096), {}, "split4_wide"),
                ((181, 181, 4096), {}, "split4_wide"),
                ((182, 181, 4096), {}, "split2_wide"),
                ((256, 256, 4096), {}, "split2_wide"),
                ((256, 257, 4096), {}, "split2"),
                ((362, 362, 24000), {}, "split2"),
                ((128, 128, 4096), {"lda": 4128, "ldb": 4096}, "split4_wide"),
                # Up to 896 rows; the same shape on its side still splits.
                ((896, 30, 8000), {}, "split4_wide"),
                ((897, 30, 8000), {}, "micro"),
                ((30, 897, 8000), {}, "split4_wide"),
                ((64, 2048, 8000), {}, "split2"),
                # The smallest outputs split from a much shorter K.
                ((64, 64, 768), {}, "split4"),
                ((64, 64, 752), {}, "micro"),
                ((90, 91, 768), {}, "split4"),
                ((91, 91, 768), {}, "micro"),
                # Below the measured K, sizes and outputs.
                ((111, 111, 2032), {}, "micro"),
                ((15, 4096, 8000), {}, "micro"),
                ((16, 60, 8000), {}, "micro"),
            )
        )
        for shape, tile, split_k in (
            ((64, 100, 6000), (16, 16, 128, 1), 4),
            ((128, 150, 6000), (32, 32, 64, 1), 4),
            ((200, 300, 6000), (32, 32, 64, 1), 2),
            ((300, 300, 6000), (32, 32, 128, 2), 2),
            ((1200, 40, 6000), (48, 48, 32, 1), 4),
        ):
            with self.subTest(shape=shape):
                result = self._pick(shape)
                spec, t = result.spec, result.spec.tile
                self.assertEqual((t.tile_m, t.tile_n, t.tile_k, t.warp_m), tile)
                self.assertEqual(spec.trait.split_k, split_k)
                # The groups share a block: one launch, no K grid dimension.
                self.assertEqual(spec.block_size, 32 * tile[3] * split_k)
                self.assertEqual(
                    tuple(result.grid),
                    (-(-shape[1] // tile[1]), -(-shape[0] // tile[0]), 1),
                )
                self.assertEqual(is_valid_spec(spec, "gfx1201"), (True, "ok"))

    def test_partial_tiles_take_a_tile_of_their_own_above_2_18_outputs(self):
        self._classes(
            (
                # A tall output whose N pads a third more on 64-wide tiles.
                ((8192, 65, 1024), {}, "narrow48"),
                ((8192, 96, 1024), {}, "narrow48"),
                ((8192, 144, 1024), {}, "narrow48"),
                ((8192, 64, 1024), {}, "tall"),
                ((8192, 128, 1024), {}, "tall"),
                ((8192, 160, 1024), {}, "tall"),
                ((2048, 96, 1024), {}, "small_tall"),
                # M that leaves the second row of 128-row tiles mostly empty.
                ((129, 6144, 1536), {}, "low192"),
                ((192, 2048, 1024), {}, "low192"),
                ((128, 6144, 1536), {}, "default"),
                ((193, 6144, 1536), {}, "wide96"),
                # The 64x64 tile has no such row: its workgroup band stays.
                ((192, 1536, 1024), {}, "small"),
                ((192, 1360, 1024), {}, "small"),
            )
        )

    def test_short_k_over_a_very_large_output_takes_the_128_wide_tile(self):
        self._classes(
            (
                ((4096, 4096, 128), {}, "wide128"),
                ((4096, 4096, 1024), {}, "wide128"),
                ((4096, 4096, 1040), {}, "default"),
                ((2048, 2040, 512), {}, "default"),
                ((4096, 4128, 512), {}, "wide96"),
                ((8192, 512, 512), {}, "tall"),
                ((4096, 4096, 512), {"lda": 8192, "ldb": 512}, "wide96"),
            )
        )

    def test_direct_a_takes_partial_m_n_and_k_tiles(self):
        for shape, grid in (
            ((1000, 1000, 1024), (16, 8, 1)),
            ((3000, 1500, 2048), (24, 24, 1)),
            ((2048, 2048, 1040), (32, 16, 1)),
        ):
            with self.subTest(shape=shape):
                result = self._pick(shape)
                self.assertEqual(result.spec.trait.pipeline, "direct_a")
                self.assertEqual(tuple(result.grid), grid)

    def test_packed_16_kib_rows_split_k_up_to_an_output_set_by_the_multiple(self):
        self._classes(
            (
                # K 8192: four groups, of the 16-row tile and then of the
                # 32-row one up to 2^18 outputs, whatever M is.
                ((96, 128, 8192), {}, "split4"),
                ((111, 111, 8192), {}, "split4_wide"),
                ((512, 512, 8192), {}, "split4_wide"),
                ((2048, 128, 8192), {}, "split4_wide"),
                # Above, the unsplit tiles: no split kernel is ahead of them
                # with the long stagger.
                ((897, 512, 8192), {}, "small"),
                ((896, 400, 8192), {}, "small"),
                ((896, 513, 8192), {}, "small"),
                ((896, 600, 8192), {}, "wide96"),
                ((896, 1171, 8192), {}, "wide96"),
                ((1024, 3073, 8192), {}, "wide96"),
                # The other odd multiples: the two-wave tile from 2^16
                # outputs to 2^18.
                ((256, 256, 24576), {}, "split4_wide"),
                ((256, 257, 24576), {}, "split2"),
                ((512, 512, 40960), {}, "split2"),
                ((512, 513, 40960), {}, "small"),
                # Multiples of 32 KiB: the two-wave tile from 3·2^13 outputs,
                # and no split kernel above 2^16.
                ((96, 128, 16384), {}, "split4"),
                ((96, 256, 32768), {}, "split4_wide"),
                ((96, 257, 32768), {}, "split2"),
                ((256, 256, 16384), {}, "split2"),
                ((256, 257, 16384), {}, "tiny"),
                # There the 64x32 tile takes 2^17 to 3·2^16 outputs with
                # both sides from 160.
                ((362, 363, 16384), {}, "deep32"),
                ((1024, 129, 16384), {}, "small"),
                ((384, 513, 16384), {}, "small"),
                # More than 896 rows take the two-wave tile there.
                ((897, 30, 16384), {}, "split2"),
                ((897, 30, 24576), {}, "split2"),
                ((897, 30, 8192), {}, "split4_wide"),
                # A side from 7 to 15 takes the 16-row split tile.
                ((15, 4096, 8192), {}, "split4"),
                ((7, 4096, 16384), {}, "split4"),
                ((6, 4096, 8192), {}, "micro"),
                # Not below 2^10 outputs.
                ((16, 60, 8192), {}, "micro"),
                # A stride of such a multiple that is not the packed K counts
                # the same from K 2048: by the stride, and by the larger
                # multiple when the two differ.
                ((128, 128, 4096), {"lda": 8192, "ldb": 4096}, "split4_wide"),
                ((256, 256, 2048), {"lda": 8192, "ldb": 2048}, "split4_wide"),
                ((256, 256, 2032), {"lda": 8192, "ldb": 2032}, "micro"),
                ((128, 128, 8192), {"lda": 8192, "ldb": 16384}, "split4_wide"),
                ((256, 256, 8192), {"lda": 8192, "ldb": 16384}, "split2"),
                # Such a request keeps the unsplit tiles above 2^17 outputs.
                ((362, 362, 6000), {"lda": 8192, "ldb": 8192}, "split4_wide"),
                ((362, 363, 6000), {"lda": 8192, "ldb": 8192}, "small"),
            )
        )

    def test_direct_a_refuses_what_it_measured_slower_or_cannot_address(self):
        # Short K loops, 16 KiB row strides the K-64 LDS tiles divide above
        # the split-K outputs, and a C span of 2 GiB or more.
        for shape in (
            (1024, 1024, 96),
            (512, 512, 32),
            (256, 256, 48),
            (2048, 2048, 8192),
            (512, 512, 16384),
            (46336, 46336, 256),
        ):
            with self.subTest(shape=shape):
                self.assertEqual(self._pick(shape).spec.trait.pipeline, "compv4")

    def test_output_bands_and_reduction_bands_choose_legal_tiles(self):
        cases = (
            ((128, 6144, 96), (128, 128, 32), False, 4, 8),
            ((1024, 1024, 64), (128, 128, 64), True, 4, 8),
            ((1152, 1024, 96), (128, 128, 32), False, 4, 8),
            ((4096, 4096, 8192), (128, 128, 64), True, 8, 0),
        )
        for shape, tile, one_wg, group, stagger in cases:
            with self.subTest(shape=shape):
                spec = self._pick(shape).spec
                self.assertEqual(
                    (spec.tile.tile_m, spec.tile.tile_n, spec.tile.tile_k), tile
                )
                self.assertEqual(spec.trait.lds_db_allow_1wg, one_wg)
                self.assertEqual(
                    (spec.trait.group_m, spec.trait.k_stagger), (group, stagger)
                )
                self.assertEqual(is_valid_spec(spec, "gfx1201"), (True, "ok"))

    def test_alignment_and_short_k_fall_through_without_padding(self):
        cases = (
            ((96, 1024, 32), (32, 32, 16)),
            ((160, 160, 32), (32, 32, 16)),
            ((2048, 2048, 112), (128, 128, 16)),
            ((256, 256, 32), (128, 128, 32)),
            ((128, 128, 16), (64, 32, 16)),
        )
        for shape, tile in cases:
            with self.subTest(shape=shape):
                spec = self._pick(shape).spec
                self.assertEqual(
                    (spec.tile.tile_m, spec.tile.tile_n, spec.tile.tile_k), tile
                )
                self.assertFalse(
                    spec.trait.pad_m or spec.trait.pad_n or spec.trait.pad_k
                )
                self.assertEqual(is_valid_spec(spec, "gfx1201"), (True, "ok"))

    def test_row_strides_select_a_direct_a_kernel_that_takes_them(self):
        packed = self._pick((512, 512, 256))
        strided = self._pick((512, 512, 256), lda=288, ldb=256)
        self.assertEqual(strided.candidate.spec_id, packed.candidate.spec_id)
        self.assertTrue(strided.spec.trait.row_strides)
        self.assertFalse(packed.spec.trait.row_strides)
        names = [arg["name"] for arg in strided.signature]
        self.assertEqual(names[-2:], ["lda", "ldb"])
        self.assertEqual(names[:-2], [arg["name"] for arg in packed.signature])
        # Strides spelled as K are the packed request.
        spelled = self._pick((512, 512, 256), lda=256, ldb=256)
        self.assertEqual(spelled.kernel_id, packed.kernel_id)

    def test_a_padded_stride_takes_a_16_kib_k_off_the_lds_tiles(self):
        self.assertEqual(self._pick((2048, 2048, 8192)).spec.trait.pipeline, "compv4")
        padded = self._pick((2048, 2048, 8192), lda=8224, ldb=8224)
        self.assertEqual(padded.candidate.spec_id, "gfx1201_direct_a_default")
        # One aliasing stride is enough for the aliasing tile.
        half = self._pick((2048, 2048, 8192), lda=8192, ldb=8224)
        self.assertEqual(half.candidate.spec_id, "gfx1201_direct_a_wide96")

    def test_16_kib_strides_stay_direct_where_no_k64_lds_tile_divides(self):
        for shape, spec_id in (
            ((480, 480, 16384), "gfx1201_direct_a_small"),
            ((800, 800, 8192), "gfx1201_direct_a_wide96"),
            ((1000, 1000, 16384), "gfx1201_direct_a_wide96"),
            # And where one divides, between 2^18 and 2^21 outputs.
            ((576, 576, 8192), "gfx1201_direct_a_small"),
            ((832, 832, 8192), "gfx1201_direct_a_wide96"),
            ((1024, 1024, 16384), "gfx1201_direct_a_wide96"),
            ((2048, 1024, 16384), "gfx1201_direct_a_wide96"),
            ((512, 512, 16384), "gfx1201_compv4_long_stride_small"),
            ((2048, 1088, 16384), "gfx1201_compv4_long_stride_small_grouped"),
        ):
            with self.subTest(shape=shape):
                self.assertEqual(self._pick(shape).candidate.spec_id, spec_id)

    def test_unsplit_tiles_on_packed_16_kib_rows_spread_k_over_the_aliasing_period(
        self,
    ):
        # (phases, step in K tiles): 2048 elements apart up to 16 column
        # tiles, 256 apart above; the eight adjacent phases everywhere else.
        for shape, selectors, spec_id, stagger in (
            ((1100, 700, 8192), {}, "wide96", (4, 32)),
            ((1100, 1536, 8192), {}, "wide96", (4, 32)),
            ((1100, 1537, 8192), {}, "wide96", (32, 4)),
            ((700, 700, 16384), {}, "small", (4, 32)),
            ((197, 1426, 24576), {}, "small", (32, 4)),
            ((256, 257, 16384), {}, "tiny", (4, 16)),
            # With a stride that is not the packed K, from K 2048.
            ((1100, 700, 6000), {"lda": 8192, "ldb": 8192}, "wide96", (4, 32)),
            ((1100, 700, 2032), {"lda": 8192, "ldb": 8192}, "wide96", (8, 1)),
            # Not with only one of the two strides on such a multiple.
            ((1100, 700, 8192), {"lda": 8192, "ldb": 8224}, "wide96", (8, 1)),
            # Not on the 64x32 tile or on other strides.
            ((362, 363, 16384), {}, "deep32", (8, 1)),
            ((1100, 700, 8000), {}, "default", (8, 1)),
        ):
            with self.subTest(shape=shape, **selectors):
                result = self._pick(shape, **selectors)
                self.assertEqual(
                    result.candidate.spec_id, f"gfx1201_direct_a_{spec_id}"
                )
                trait = result.spec.trait
                self.assertEqual((trait.k_stagger, trait.k_stagger_step), stagger)
                self.assertEqual(is_valid_spec(result.spec, "gfx1201"), (True, "ok"))

    def test_row_strides_are_refused_where_no_kernel_takes_them(self):
        with self.assertRaises(ValueError):
            self._pick((512, 512, 24), lda=64, ldb=64)
        with self.assertRaises(ValueError):
            self._pick((512, 512, 256), lda=240, ldb=256)
        for arch in ("gfx1151", "gfx950"):
            with self.subTest(arch=arch), self.assertRaises(ValueError):
                dispatch_gemm_fp16(GemmRequest(512, 512, 256, arch=arch, lda=288))

    def test_long_row_stride_band_does_not_include_neighboring_k(self):
        # A 16 KiB row stride takes the K-64 LDS tile; its neighbours stay direct.
        for k, pipeline in (
            (8128, "direct_a"),
            (8192, "compv4"),
            (8256, "direct_a"),
            (16384, "compv4"),
        ):
            with self.subTest(k=k):
                spec = self._pick((2048, 2048, k)).spec
                self.assertEqual(spec.trait.pipeline, pipeline)
                self.assertEqual(spec.tile.tile_k, 64)
                self.assertEqual(is_valid_spec(spec, "gfx1201"), (True, "ok"))

    def test_long_row_stride_never_takes_a_k32_tile(self):
        for shape, spec_id in (
            ((4096, 4096, 8192), "gfx1201_compv4_long_stride"),
            ((3008, 832, 16384), "gfx1201_compv4_long_stride_small_grouped"),
            ((512, 512, 16384), "gfx1201_compv4_long_stride_small"),
            ((384, 384, 16384), "gfx1201_compv4_long_stride_small"),
        ):
            with self.subTest(shape=shape):
                result = self._pick(shape)
                self.assertEqual(result.candidate.spec_id, spec_id)
                self.assertEqual(result.spec.trait.pipeline, "compv4")
                self.assertEqual(result.spec.tile.tile_k, 64)

    def test_one_step_reductions_keep_legacy_selection(self):
        for shape, pin in (
            ((1024, 1024, 16), "rdna_wmma_default"),
            ((96, 96, 16), "rdna_wmma_32x32"),
        ):
            with self.subTest(shape=shape):
                result = self._pick(shape)
                self.assertEqual(result.candidate.spec_id, pin)
                self.assertEqual(result.spec.trait.pipeline, "mem")

    def test_explicit_legacy_pins_are_not_retuned(self):
        for pin, tile in (
            ("rdna_wmma_default", (64, 32, 16)),
            ("rdna_wmma_32x32", (32, 32, 16)),
        ):
            with self.subTest(pin=pin):
                spec = self._pick((128, 128, 64), spec_id=pin).spec
                self.assertEqual(
                    (spec.tile.tile_m, spec.tile.tile_n, spec.tile.tile_k), tile
                )
                self.assertEqual(spec.trait.pipeline, "mem")
                self.assertFalse(spec.trait.lds_db_allow_1wg)

    def test_pinning_the_selected_candidate_reproduces_its_kernel(self):
        """A replay or sweep that pins the candidate auto dispatch chose must
        build the same kernel, prepared-read addressing included."""
        for shape in ((512, 512, 512), (1024, 1024, 192), (2048, 6144, 2560)):
            with self.subTest(shape=shape):
                auto = self._pick(shape)
                pinned = self._pick(
                    shape,
                    algorithm=auto.candidate.algorithm,
                    spec_id=auto.candidate.spec_id,
                )
                self.assertEqual(pinned.kernel_id.spec_hash, auto.kernel_id.spec_hash)

    def test_candidates_measured_slower_with_prepared_reads_keep_legacy(self):
        for shape, spec_id in (
            ((2048, 2048, 112), "gfx1201_compv4_k16"),
            ((1024, 1024, 32), "gfx1201_compv4_short_k32"),
        ):
            with self.subTest(shape=shape):
                picked = self._pick(shape)
                self.assertEqual(picked.candidate.spec_id, spec_id)
                self.assertEqual(picked.spec.trait.global_addressing, "legacy")

    def test_pin_cannot_bypass_shape_or_dtype_constraints(self):
        with self.assertRaises(ValueError):
            self._pick((512, 512, 512), spec_id="gfx1201_compv4_medium")
        with self.assertRaises(ValueError):
            self._pick((512, 512, 512), spec_id="gfx1201_direct_a_default")
        with self.assertRaises(ValueError):
            self._pick((1024, 1024, 1024), dtype="bf16")
        with self.assertRaises(ValueError):
            self._pick((130, 128, 24))

    def test_last_resort_pin_takes_any_m_and_n(self):
        pinned = self._pick((2048, 2048, 2048), spec_id="gfx1201_direct_a_any")
        self.assertEqual((pinned.spec.tile.tile_m, pinned.spec.tile.tile_n), (64, 64))

    def test_m_and_n_no_tile_divides_still_dispatch(self):
        for shape, spec_id, grid in (
            ((1000, 1000, 96), "gfx1201_direct_a_any", (16, 16, 1)),
            ((1000, 1000, 64), "gfx1201_direct_a_any", (16, 16, 1)),
            ((130, 128, 32), "gfx1201_direct_a_any", (2, 3, 1)),
            ((77, 33, 16), "gfx1201_direct_a_any", (1, 2, 1)),
        ):
            with self.subTest(shape=shape):
                result = self._pick(shape)
                self.assertEqual(result.candidate.spec_id, spec_id)
                self.assertEqual(tuple(result.grid), grid)
                self.assertEqual(is_valid_spec(result.spec, "gfx1201"), (True, "ok"))

    def test_last_resort_does_not_displace_a_tile_that_divides(self):
        self.assertEqual(self._pick((96, 96, 16)).candidate.spec_id, "rdna_wmma_32x32")
        self.assertEqual(
            self._pick((256, 256, 32)).candidate.spec_id, "gfx1201_compv4_short_k32"
        )

    def test_other_targets_and_bf16_keep_their_selections(self):
        from rocke.dispatch import dispatch_gemm_bf16

        for arch, expected in (
            ("gfx1151", "rdna_wmma_default"),
            ("gfx942", "cdna_cshuffle_default"),
            ("gfx950", "cdna_cshuffle_default"),
        ):
            with self.subTest(arch=arch):
                result = dispatch_gemm_fp16(GemmRequest(512, 512, 512, arch=arch))
                self.assertEqual(result.candidate.spec_id, expected)
        # BF16 on gfx1201 has no compv4 palette: direct-A classes, else mem.
        for shape, expected in (
            ((512, 512, 512), "gfx1201_direct_a_small"),
            ((128, 128, 64), "gfx1201_direct_a_micro"),
            ((128, 128, 32), "rdna_wmma_default"),
            ((2048, 2048, 8192), "rdna_wmma_default"),
        ):
            with self.subTest(bf16=shape):
                result = dispatch_gemm_bf16(
                    GemmRequest(*shape, arch="gfx1201", dtype="bf16")
                )
                self.assertEqual(result.candidate.spec_id, expected)
                self.assertEqual(result.spec.data.dtype_a, "bf16")
        for candidate in gemm_fp16_candidates():
            if not candidate.spec_id.startswith("gfx1201_compv4"):
                continue
            for arch in ("gfx1200", "gfx1151", "gfx1250", "gfx942", "gfx950"):
                with self.subTest(candidate=candidate.spec_id, arch=arch):
                    self.assertFalse(
                        candidate.admits(GemmRequest(1024, 1024, 1024, arch=arch))[0]
                    )


if __name__ == "__main__":
    unittest.main()
