# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-side unit tests for the opt-in convolution register-reduction knobs.

Covers the three default-off codegen knob groups and the gfx950 depthwise-
spatial ``dot2`` AOT grid entries:

* ``DirectDepthwiseSpatialSpec.dot2`` (``_dot2``) and ``direct_aot_jobs``
* ``DirectDepthwiseDgradStreamSpec.prune_zero_slots`` / ``waves_per_eu``
  (``_pzs``, ``_we<N>``)
* ``DgradConvSpec.lds_frag_window`` / ``stage_ab_sequential``
  (``_lfw<N>``, ``_seqab``)

CPU-only: validates default-off tags, strict type/conflict checks,
exhaustive ``prune_zero_slots`` liveness, lowered LLVM IR codegen changes
across supported arches, and AOT job plumbing.
"""

from __future__ import annotations

import json
import re
import unittest
from dataclasses import replace

from rocke.core.arch import ArchTarget
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.helpers.spec import bool_flag_reason

from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    DirectDepthwiseDgradStreamSpec,
    DirectDepthwiseSpatialSpec,
    _dw_dgrad_stream_carried_slots,
    build_direct_depthwise_dgrad_streaming,
    build_direct_depthwise_spatial,
    is_valid_depthwise_dgrad_stream_spec,
    is_valid_depthwise_spatial_spec,
)
from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
    is_valid_dgrad_spec,
)
from kernels.conv import direct_aot_jobs as daj

_BAD_BOOLS = ("false", "True", 1, 0, None)
_BAD_WAVES_PER_EU = (0, -1, 9, 16, True, False, 1.5, "3")
_BAD_NONNEG_INTS = (-1, True, False, 1.5, 0.0, "1", None)


def _lower_py(kernel, arch: str = "gfx950") -> str:
    return lower_kernel_to_llvm(kernel, arch=arch)


def _spatial_spec(**kw) -> DirectDepthwiseSpatialSpec:
    p_kw = dict(
        N=2,
        H=16,
        W=16,
        groups=3,
        cpg=1,
        kpg=1,
        KH=11,
        KW=11,
        PAD=5,
        stride=1,
        dtype="bf16",
    )
    for k in list(kw):
        if k in p_kw:
            p_kw[k] = kw.pop(k)
    return DirectDepthwiseSpatialSpec(
        problem=DirectConvProblem(**p_kw),
        block_waves=kw.pop("block_waves", 1),
        **kw,
    )


def _stream_spec(**kw) -> DirectDepthwiseDgradStreamSpec:
    p_kw = dict(
        N=2,
        H=16,
        W=16,
        groups=192,
        cpg=1,
        kpg=1,
        KH=5,
        KW=5,
        PAD=2,
        stride=2,
        dtype="bf16",
    )
    for k in list(kw):
        if k in p_kw:
            p_kw[k] = kw.pop(k)
    return DirectDepthwiseDgradStreamSpec(
        problem=DirectConvProblem(**p_kw),
        block_w=kw.pop("block_w", 16),
        block_waves=kw.pop("block_waves", 1),
        **kw,
    )


def _dgrad_spec(**kw) -> DgradConvSpec:
    p_kw = dict(
        N=2,
        Hi=16,
        Wi=16,
        C=32,
        K=64,
        Y=3,
        X=3,
        sH=2,
        sW=2,
        pH=1,
        pW=1,
        dH=1,
        dW=1,
        groups=1,
    )
    for k in list(kw):
        if k in p_kw:
            p_kw[k] = kw.pop(k)
    base = dict(
        problem=ConvProblem(**p_kw),
        data=ConvDataSpec("bf16", "bf16", "bf16"),
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=1,
        warp_n=4,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
        pipeline="compv3",
        epilogue="cshuffle",
        lds_k_outer=True,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        uniform_k_decode=True,
    )
    base.update(kw)
    return DgradConvSpec(**base)


class TestDirectDepthwiseSpatialDot2(unittest.TestCase):
    def test_defaults_and_name(self):
        off = _spatial_spec()
        self.assertFalse(off.dot2)
        self.assertNotIn("dot2", off.kernel_name())
        on = replace(off, dot2=True)
        self.assertTrue(on.kernel_name().endswith("_dot2"))

    def test_strict_bool_and_domain_refusals(self):
        for bad in _BAD_BOOLS:
            spec = _spatial_spec(dot2=bad)
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(
                    ValueError, re.escape(bool_flag_reason("dot2", bad))
                ):
                    spec.validate()
                ok, why = is_valid_depthwise_spatial_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertEqual(why, bool_flag_reason("dot2", bad))

        f32_spec = _spatial_spec(dtype="fp32", dot2=True)
        with self.assertRaisesRegex(ValueError, "16-bit storage"):
            f32_spec.validate()
        ok, why = is_valid_depthwise_spatial_spec(f32_spec, "gfx950")
        self.assertFalse(ok)
        self.assertIn("16-bit storage", why)

        ok, why = is_valid_depthwise_spatial_spec(_spatial_spec(dot2=True), "gfx942")
        self.assertFalse(ok)
        self.assertIn("gfx950", why)

    def test_codegen_emits_fdot2_and_zero_extends_odd_tail(self):
        off_ll = _lower_py(
            build_direct_depthwise_spatial(_spatial_spec(), arch="gfx950")
        )
        on_ll = _lower_py(
            build_direct_depthwise_spatial(_spatial_spec(dot2=True), arch="gfx950")
        )
        self.assertNotEqual(off_ll, on_ll)
        self.assertNotIn("fdot2", off_ll)
        self.assertIn("llvm.amdgcn.fdot2.f32.bf16", on_ll)
        self.assertIn("llvm.amdgcn.sched.barrier(i32 0)", on_ll)
        self.assertIn("zext i16", on_ll)

        # fp16 5x5 with block_waves=2 uses fp16 fdot2 intrinsic.
        fp16_ll = _lower_py(
            build_direct_depthwise_spatial(
                _spatial_spec(
                    dtype="fp16", groups=8, KH=5, KW=5, PAD=2, block_waves=2, dot2=True
                ),
                arch="gfx950",
            )
        )
        self.assertIn("llvm.amdgcn.fdot2(", fp16_ll)
        self.assertIn("zext i16", fp16_ll)

        # KW=1 (1x1 PAD=0) tail-only and stride=2 both emit fdot2 with distinct IR.
        kw1_ll = _lower_py(
            build_direct_depthwise_spatial(
                _spatial_spec(KH=1, KW=1, PAD=0, stride=1, dot2=True), arch="gfx950"
            )
        )
        s2_ll = _lower_py(
            build_direct_depthwise_spatial(
                _spatial_spec(KH=3, KW=3, PAD=1, stride=2, dot2=True), arch="gfx950"
            )
        )
        self.assertIn("llvm.amdgcn.fdot2", kw1_ll)
        self.assertIn("zext i16", kw1_ll)
        self.assertIn("llvm.amdgcn.fdot2", s2_ll)
        self.assertNotEqual(kw1_ll, s2_ll)

    def test_gfx950_aot_grid_emits_dot2_for_16bit_only(self):
        _, caps_list = daj.DIRECT_CAPABILITIES["direct_depthwise_spatial"]
        wave_950 = ArchTarget.from_gfx("gfx950").wave_size
        for dtype in ("fp16", "bf16"):
            jobs = [
                job
                for caps in caps_list
                for _, job in daj._caps_jobs(
                    "gfx950", wave_950, "direct_depthwise_spatial", "fwd", caps, dtype
                )[1]
            ]
            dot2_jobs = [j for j in jobs if json.loads(j.identity.knobs).get("dot2")]
            plain_jobs = [j for j in jobs if "dot2" not in json.loads(j.identity.knobs)]
            self.assertEqual(len(dot2_jobs), len(caps_list) * len(daj.DW_BLOCK_WAVES))
            self.assertEqual(len(plain_jobs), len(dot2_jobs))
            # Round-trip one 11x11 dot2 identity through direct_job_for_identity and IR build.
            sample = next(j for j in dot2_jobs if j.identity.filter_h == 11)
            rebuilt = daj.direct_job_for_identity(sample.identity)
            self.assertEqual(rebuilt.identity, sample.identity)
            kernel, _meta = daj.direct_kernel_for_job(rebuilt, "gfx950", dtype)
            ll = _lower_py(kernel)
            self.assertIn("llvm.amdgcn.fdot2", ll)

        # Non-gfx950 arches and fp32 never emit dot2=True in the spatial grid.
        for arch, dtype in (
            ("gfx942", "bf16"),
            ("gfx1250", "fp16"),
            ("gfx950", "fp32"),
        ):
            knobs = list(
                daj._knob_grid("direct_depthwise_spatial", arch, dtype, caps_list[0])
            )
            self.assertTrue(knobs)
            self.assertTrue(all("dot2" not in k for k in knobs))


class TestDirectDepthwiseDgradStreamRegKnobs(unittest.TestCase):
    def test_defaults_and_names(self):
        off = _stream_spec()
        self.assertFalse(off.prune_zero_slots)
        self.assertIsNone(off.waves_per_eu)
        self.assertNotIn("pzs", off.kernel_name())
        self.assertNotIn("_we", off.kernel_name())
        on = replace(off, prune_zero_slots=True, waves_per_eu=3)
        self.assertTrue(on.kernel_name().endswith("_pzs_we3"))

    def test_strict_validation_and_cpl_refusal(self):
        for bad in _BAD_BOOLS:
            spec = _stream_spec(prune_zero_slots=bad)
            with self.subTest(bad_bool=bad):
                with self.assertRaisesRegex(
                    ValueError, re.escape(bool_flag_reason("prune_zero_slots", bad))
                ):
                    spec.validate()
                ok, why = is_valid_depthwise_dgrad_stream_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertEqual(why, bool_flag_reason("prune_zero_slots", bad))

        for bad in _BAD_WAVES_PER_EU:
            spec = _stream_spec(waves_per_eu=bad)
            with self.subTest(bad_wpe=bad):
                with self.assertRaisesRegex(ValueError, "waves_per_eu"):
                    spec.validate()
                ok, why = is_valid_depthwise_dgrad_stream_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertIn("waves_per_eu", why)
                self.assertIn("1..8", why)

        for good_wpe in (1, 8):
            spec = _stream_spec(waves_per_eu=good_wpe)
            spec.validate()
            ok, _ = is_valid_depthwise_dgrad_stream_spec(spec, "gfx950")
            self.assertTrue(ok)
        packed_pzs = _stream_spec(cpl=2, prune_zero_slots=True)
        with self.assertRaisesRegex(ValueError, "cpl=1"):
            packed_pzs.validate()
        ok, why = is_valid_depthwise_dgrad_stream_spec(packed_pzs, "gfx950")
        self.assertFalse(ok)
        self.assertIn("cpl=1", why)

    def test_codegen_prunes_carried_slots_and_sets_waves_per_eu(self):
        off_ll = _lower_py(
            build_direct_depthwise_dgrad_streaming(_stream_spec(), arch="gfx950")
        )
        on_ll = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(prune_zero_slots=True, waves_per_eu=3), arch="gfx950"
            )
        )
        off_phis = len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", off_ll))
        on_phis = len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", on_ll))
        # KH=5, stride=2, block_w=16: 10 slots -> 3 carried slots (160 -> 48 phis).
        self.assertEqual(off_phis, 160)
        self.assertEqual(on_phis, 48)
        self.assertNotIn('"amdgpu-waves-per-eu"', off_ll)
        self.assertIn('"amdgpu-waves-per-eu"="3,3"', on_ll)

        # Degenerate KH=1, PAD=0 has 0 carried accumulator slots and lowers cleanly.
        zero_carried_ll = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(KH=1, KW=1, PAD=0, stride=1, prune_zero_slots=True),
                arch="gfx950",
            )
        )
        self.assertEqual(
            len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", zero_carried_ll)), 0
        )

        # waves_per_eu applies on the cpl > 1 packed path as well.
        packed_ll = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(
                    KH=3, KW=3, PAD=1, stride=1, block_w=8, cpl=2, waves_per_eu=4
                ),
                arch="gfx950",
            )
        )
        self.assertIn('"amdgpu-waves-per-eu"="4,4"', packed_ll)

        # Arch-general & fp32 coverage: gfx942, gfx1250 wave32, and fp32.
        ll_942 = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(prune_zero_slots=True, waves_per_eu=3), arch="gfx942"
            ),
            arch="gfx942",
        )
        self.assertEqual(
            len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", ll_942)), 48
        )
        self.assertIn('"amdgpu-waves-per-eu"="3,3"', ll_942)

        ll_1250 = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(
                    groups=64,
                    KH=3,
                    KW=3,
                    PAD=1,
                    stride=2,
                    block_w=8,
                    wave_size=32,
                    prune_zero_slots=True,
                    waves_per_eu=3,
                ),
                arch="gfx1250",
            ),
            arch="gfx1250",
        )
        # KH=3, stride=2, block_w=8: 6 slots -> 1 carried slot (8 phis).
        self.assertEqual(
            len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", ll_1250)), 8
        )
        self.assertIn('"amdgpu-waves-per-eu"="3,3"', ll_1250)

        ll_f32 = _lower_py(
            build_direct_depthwise_dgrad_streaming(
                _stream_spec(
                    groups=64,
                    KH=3,
                    KW=3,
                    PAD=1,
                    stride=1,
                    block_w=8,
                    dtype="fp32",
                    prune_zero_slots=True,
                ),
                arch="gfx950",
            ),
            arch="gfx950",
        )
        # KH=3, stride=1, block_w=8: 3 slots -> 2 carried slots (16 phis).
        self.assertEqual(
            len(re.findall(r"%dgs_acc_s\d+_w\d+\S* = phi float", ll_f32)), 16
        )

    def test_prune_zero_slots_carried_slots_cover_all_nonzero_back_edge_slots(self):
        # Exhaustive host simulation over (KH, stride, PAD): run 4 KH-groups of
        # the actual dX tap-accumulate / flush loop order and assert that
        # _dw_dgrad_stream_carried_slots covers every slot non-zero at every
        # group back edge and produces identical flushed sums when non-carried
        # slots are zeroed on entry.
        for kh in range(1, 12):
            for stride in (1, 2, 3, 4):
                n_slots = stride * kh
                for pad in range(0, kh + 1):
                    carried = _dw_dgrad_stream_carried_slots(kh, stride, pad)
                    carried_set = set(carried)
                    full_slots = [0] * n_slots
                    pruned_slots = [0] * n_slots
                    for grp in range(4):
                        for s in range(n_slots):
                            if s not in carried_set:
                                pruned_slots[s] = 0
                        for jj in range(kh):
                            y = grp * kh + jj
                            for r in range(kh):
                                hi = y * stride + r - pad
                                slot = hi % n_slots
                                contrib = (y + 1) * 100 + r + 1
                                full_slots[slot] += contrib
                                pruned_slots[slot] += contrib
                            for d in range(stride):
                                hi_flush = y * stride - pad + d
                                slot = hi_flush % n_slots
                                self.assertEqual(
                                    pruned_slots[slot],
                                    full_slots[slot],
                                    f"mismatch at KH={kh} stride={stride} PAD={pad} "
                                    f"grp={grp} jj={jj} d={d}",
                                )
                                full_slots[slot] = 0
                                pruned_slots[slot] = 0
                        nonzero_at_back_edge = {
                            s for s, val in enumerate(full_slots) if val != 0
                        }
                        self.assertTrue(
                            nonzero_at_back_edge.issubset(carried_set),
                            f"missed live slot at KH={kh} stride={stride} PAD={pad}: "
                            f"nonzero={nonzero_at_back_edge} carried={carried_set}",
                        )
                        self.assertEqual(nonzero_at_back_edge, carried_set)

        # Verify actual lowered IR across stride in {1, 2, 3} and varied KH/PAD:
        # builder's own back-edge zero invariant passes and phi count matches.
        for kh, stride, pad in (
            (1, 1, 0),
            (3, 1, 0),
            (3, 1, 1),
            (3, 2, 1),
            (3, 3, 1),
            (5, 2, 2),
            (5, 3, 2),
            (7, 2, 3),
        ):
            carried = _dw_dgrad_stream_carried_slots(kh, stride, pad)
            spec = _stream_spec(
                groups=64,
                KH=kh,
                KW=kh,
                PAD=pad,
                stride=stride,
                block_w=4,
                prune_zero_slots=True,
            )
            ll = _lower_py(build_direct_depthwise_dgrad_streaming(spec, arch="gfx950"))
            phis = re.findall(r"%dgs_acc_s(\d+)_w0\S* = phi float", ll)
            self.assertEqual(sorted(int(s) for s in phis), carried)


class TestDgradConvRegKnobs(unittest.TestCase):
    def test_defaults_and_names(self):
        off = _dgrad_spec()
        self.assertEqual(off.lds_frag_window, 0)
        self.assertFalse(off.stage_ab_sequential)
        self.assertNotIn("lfw", off.kernel_name())
        self.assertNotIn("seqab", off.kernel_name())

        on = replace(off, lds_frag_window=1, stage_ab_sequential=True)
        self.assertTrue(on.kernel_name().endswith("_lfw1_seqab"))

    def test_kernel_name_rejects_invalid_lds_frag_window_type_and_sign(self):
        for bad in _BAD_NONNEG_INTS:
            spec = _dgrad_spec(lds_frag_window=bad)
            with self.subTest(bad_lfw=bad):
                with self.assertRaisesRegex(ValueError, "lds_frag_window"):
                    spec.kernel_name()
        # Valid non-negative int (even when >= k_atoms) remains nameable before validation.
        self.assertTrue(_dgrad_spec(lds_frag_window=4).kernel_name().endswith("_lfw4"))

    def test_strict_type_and_conflict_refusals(self):
        for bad in _BAD_BOOLS:
            spec = _dgrad_spec(stage_ab_sequential=bad)
            with self.subTest(bad_seqab=bad):
                with self.assertRaisesRegex(
                    ValueError, re.escape(bool_flag_reason("stage_ab_sequential", bad))
                ):
                    spec.validate()
                ok, why = is_valid_dgrad_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertEqual(why, bool_flag_reason("stage_ab_sequential", bad))

        for bad in _BAD_NONNEG_INTS:
            spec = _dgrad_spec(lds_frag_window=bad)
            with self.subTest(bad_lfw=bad):
                with self.assertRaisesRegex(ValueError, "lds_frag_window"):
                    spec.validate()
                ok, why = is_valid_dgrad_spec(spec, "gfx950")
                self.assertFalse(ok)
                self.assertIn("lds_frag_window", why)

        # lds_frag_window >= k_atoms_per_tile_k (4) is a silent no-op and refused.
        too_wide = _dgrad_spec(lds_frag_window=4)
        with self.assertRaisesRegex(ValueError, "k_atoms_per_tile_k"):
            too_wide.validate()
        ok, why = is_valid_dgrad_spec(too_wide, "gfx950")
        self.assertFalse(ok)
        self.assertIn("k_atoms_per_tile_k", why)

        # lds_frag_window on wave32 (WMMA) refused.
        wmma_spec = _dgrad_spec(
            tile_m=64,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="mem",
            epilogue="default",
            lds_k_outer=False,
            vector_size_a=None,
            vector_size_b=None,
            vector_size_c=None,
            uniform_k_decode=False,
            lds_frag_window=1,
        )
        with self.assertRaisesRegex(ValueError, "wave64 MFMA"):
            wmma_spec.validate()
        ok, why = is_valid_dgrad_spec(wmma_spec, "gfx1250")
        self.assertFalse(ok)
        self.assertIn("wave64 MFMA", why)

        # stage_ab_sequential refused with tap_outer_k and dy_halo.
        tapk_spec = _dgrad_spec(
            sH=1,
            sW=1,
            uniform_k_decode=False,
            tap_outer_k=True,
            stage_ab_sequential=True,
        )
        with self.assertRaisesRegex(ValueError, "tap_outer_k"):
            tapk_spec.validate()
        ok, why = is_valid_dgrad_spec(tapk_spec, "gfx950")
        self.assertFalse(ok)
        self.assertIn("tap_outer_k", why)

        halo_spec = _dgrad_spec(
            sH=1,
            sW=1,
            uniform_k_decode=False,
            tap_outer_k=True,
            dy_halo=1,
            halo_max_wo=16,
            stage_ab_sequential=True,
        )
        with self.assertRaisesRegex(ValueError, "dy_halo"):
            halo_spec.validate()
        ok, why = is_valid_dgrad_spec(halo_spec, "gfx950")
        self.assertFalse(ok)
        self.assertIn("dy_halo", why)

        # pipeline='wavelet' refused for both lds_frag_window and stage_ab_sequential.
        for knob_kw in (dict(lds_frag_window=1), dict(stage_ab_sequential=True)):
            wv_spec = _dgrad_spec(
                tile_m=64,
                tile_n=64,
                tile_k=64,
                warp_m=2,
                warp_n=2,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
                wave_size=32,
                pipeline="wavelet",
                epilogue="default",
                lds_k_outer=False,
                vector_size_a=None,
                vector_size_b=None,
                vector_size_c=None,
                uniform_k_decode=False,
                **knob_kw,
            )
            with self.subTest(wavelet_knob=knob_kw):
                with self.assertRaisesRegex(ValueError, "wavelet"):
                    wv_spec.validate()
                ok, why = is_valid_dgrad_spec(wv_spec, "gfx1250")
                self.assertFalse(ok)
                self.assertIn("wavelet", why)

        # wave32 WMMA refused for stage_ab_sequential (matching lds_frag_window).
        wmma_seqab = replace(wmma_spec, lds_frag_window=0, stage_ab_sequential=True)
        with self.assertRaisesRegex(ValueError, "wave64 MFMA"):
            wmma_seqab.validate()
        ok, why = is_valid_dgrad_spec(wmma_seqab, "gfx1250")
        self.assertFalse(ok)
        self.assertIn("wave64 MFMA", why)

        # async_dma refused by both validate() (_stage_ab_sequential_conflict)
        # and is_valid_dgrad_spec() (earlier unconditional dgrad async_dma gate).
        async_seqab = _dgrad_spec(
            lds_k_outer=False,
            async_dma=True,
            stage_ab_sequential=True,
        )
        with self.assertRaisesRegex(
            ValueError, "stage_ab_sequential is not supported with async_dma"
        ):
            async_seqab.validate()
        ok, why = is_valid_dgrad_spec(async_seqab, "gfx950")
        self.assertFalse(ok)
        self.assertIn("dgrad does not implement async_dma", why)

    def test_codegen_emits_expected_sched_barriers(self):
        def _count_sb0(ll: str) -> int:
            return ll.count("call void @llvm.amdgcn.sched.barrier(i32 0)")

        # Plain K loop (uniform_k_decode=False): 1 loop body.
        plain_base = _dgrad_spec(uniform_k_decode=False, pipeline="mem")
        ll_base = _lower_py(build_implicit_gemm_conv_dgrad(plain_base, arch="gfx950"))
        ll_lfw1 = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(plain_base, lds_frag_window=1), arch="gfx950"
            )
        )
        ll_lfw2 = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(plain_base, lds_frag_window=2), arch="gfx950"
            )
        )
        ll_seqab = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(plain_base, stage_ab_sequential=True), arch="gfx950"
            )
        )
        # k_atoms=4 -> lfw=1 adds 3 barriers (kk=0,1,2), lfw=2 adds 1 (kk=1), seqab adds 1.
        self.assertEqual(_count_sb0(ll_lfw1) - _count_sb0(ll_base), 3)
        self.assertEqual(_count_sb0(ll_lfw2) - _count_sb0(ll_base), 1)
        self.assertEqual(_count_sb0(ll_seqab) - _count_sb0(ll_base), 1)

        # uniform_k_decode=True has two K loops (ukd + fallback):
        # lfw=1 adds 3*2=6 barriers, seqab adds 1*2=2 barriers -> +8 total.
        ukd_base = _dgrad_spec(uniform_k_decode=True, pipeline="compv3")
        ll_ukd_base = _lower_py(build_implicit_gemm_conv_dgrad(ukd_base, arch="gfx950"))
        ll_ukd_both = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(ukd_base, lds_frag_window=1, stage_ab_sequential=True),
                arch="gfx950",
            )
        )
        self.assertEqual(_count_sb0(ll_ukd_both) - _count_sb0(ll_ukd_base), 8)

        # Arch-general coverage on gfx942 (M-outer LDS, 32x32x8 atom, k_atoms=4).
        g942_base = _dgrad_spec(
            tile_m=64,
            tile_n=64,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=8,
            lds_k_outer=False,
            pipeline="mem",
            epilogue="default",
            vector_size_a=None,
            vector_size_b=None,
            vector_size_c=None,
            uniform_k_decode=True,
        )
        ll_942_base = _lower_py(
            build_implicit_gemm_conv_dgrad(g942_base, arch="gfx942"), arch="gfx942"
        )
        ll_942_both = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(g942_base, lds_frag_window=1, stage_ab_sequential=True),
                arch="gfx942",
            ),
            arch="gfx942",
        )
        self.assertEqual(_count_sb0(ll_942_both) - _count_sb0(ll_942_base), 8)

        # tap_outer_k + lds_frag_window=1 adds 3 barriers inside the tap-outer K loop.
        tapk_base = _dgrad_spec(
            sH=1,
            sW=1,
            uniform_k_decode=False,
            tap_outer_k=True,
            pipeline="mem",
        )
        ll_tapk_base = _lower_py(
            build_implicit_gemm_conv_dgrad(tapk_base, arch="gfx950")
        )
        ll_tapk_lfw1 = _lower_py(
            build_implicit_gemm_conv_dgrad(
                replace(tapk_base, lds_frag_window=1), arch="gfx950"
            )
        )
        self.assertEqual(_count_sb0(ll_tapk_lfw1) - _count_sb0(ll_tapk_base), 3)


if __name__ == "__main__":
    unittest.main()
