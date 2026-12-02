#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of comp_tdm_scheduled in tile_engine and the dispatcher.

The tuning, the validation rules, the dispatcher codegen and the compile flags, and that the
tile_engine CMake builder rejects the pipeline (it runs through the dispatcher). No GPU or hipcc
is required.
"""

import itertools
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_DISP = Path(__file__).resolve().parent.parent
_CK = _DISP.parent
_GEMM = _CK / "tile_engine" / "ops" / "gemm"
_MX = _GEMM / "mx_gemm"
_HOST_TEST = _CK / "test" / "ck_tile" / "gemm_mx" / "tdm_scheduled"
_POLICY_HPP = (
    _CK
    / "include"
    / "ck_tile"
    / "ops"
    / "gemm"
    / "pipeline"
    / "mx_gemm_pipeline_ag_bg_cr_comp_tdm_scheduled_policy.hpp"
)
for _p in (_DISP / "python", _DISP / "codegen", _GEMM, _MX, _HOST_TEST):
    sys.path.insert(0, str(_p))

import gemm_validation_utils as vu  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402
import numpy as np  # noqa: E402
import parity_cases  # noqa: E402
import unified_mx_gemm_codegen as codegen  # noqa: E402

sched = vu.load_mx_tdm_scheduled()
BUILDER = _MX / "mx_gemm_instance_builder.py"
TILE = {
    "tile_m": 256,
    "tile_n": 256,
    "tile_k": 512,
    "warp_m": 2,
    "warp_n": 2,
    "warp_k": 1,
    "warp_tile_m": 32,
    "warp_tile_n": 16,
    "warp_tile_k": 128,
}


class TestTuning(unittest.TestCase):
    def test_unknown_key(self):
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"gl2": 4})
        # The tile-count parity is the pipeline's TailNumber, not an instance trait.
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"odd_tiles": 1})
        # TdmEpilogue stores E with no vector width.
        with self.assertRaises(ValueError):
            sched.normalize_tuning({"store_width": 1})

    def test_shape_traits(self):
        # edge and wide set every trait of theirs; a trait's own key wins over its shorthand.
        t = sched.normalize_tuning({"edge": False, "wide": True})
        self.assertEqual(
            [t[k] for k in ("edge_m", "edge_n", "wide_a", "wide_b", "wide_d")],
            [False, False, True, True, True],
        )
        t = sched.normalize_tuning({"edge": False, "edge_n": True, "wide_a": 1})
        self.assertEqual(
            [t[k] for k in ("edge_m", "edge_n", "wide_a", "wide_b", "wide_d")],
            [False, True, True, False, False],
        )
        self.assertNotIn("edge", t)
        self.assertNotIn("wide", t)
        # A shorthand given with every one of its traits would set nothing: refused.
        with self.assertRaisesRegex(ValueError, "give one or the other"):
            sched.normalize_tuning({**sched.normalize_tuning({}), "edge": False})
        with self.assertRaisesRegex(ValueError, "give one or the other"):
            sched.normalize_tuning(
                {"wide": True, "wide_a": False, "wide_b": False, "wide_d": True}
            )
        spec = sched.spec_from_tile(TILE, {}, out_dtype="fp16")
        for tuning, suffix, traits in (
            ({}, "_c4x4", "true, true, false, false, false"),
            ({"edge": False}, "_c4x4_noedge", "false, false, false, false, false"),
            ({"edge_m": False}, "_c4x4_noedgem", "false, true, false, false, false"),
            ({"edge_n": False}, "_c4x4_noedgen", "true, false, false, false, false"),
            ({"wide": True}, "_c4x4_wide", "true, true, true, true, true"),
            ({"wide_a": True}, "_c4x4_widea", "true, true, true, false, false"),
            (
                {"edge_n": False, "wide_a": True, "wide_d": True},
                "_c4x4_noedgen_widead",
                "true, false, true, false, true",
            ),
        ):
            with self.subTest(tuning=tuning):
                self.assertEqual(sched.instance_name_suffix(spec, tuning), suffix)
                self.assertEqual(
                    sched.cpp_kernel_traits(spec, tuning),
                    f"ck_tile::MxTdmScheduledGemmTraits<{traits}, 0>",
                )

    def test_lds_buffers_must_be_an_integer(self):
        # 3.0 is 3; a fraction, a string or a bool is refused, not truncated to a count.
        self.assertEqual(sched.normalize_tuning({"lds_buffers": 3.0})["lds_buffers"], 3)
        for value in (2.7, "3", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                sched.normalize_tuning({"lds_buffers": value})

    def test_instance_rules(self):
        def reason(t):
            return sched.validate_instance(
                sched.spec_from_tile(TILE, t, out_dtype="fp16"), t
            )

        self.assertEqual(reason({}), "ok")
        self.assertEqual(reason({"prefetch_lds_read": False}), "split_b_read")
        self.assertEqual(reason({"tail_steps": 4}), "tail_steps")
        self.assertEqual(reason({"cluster_dim": [8, 4]}), "cluster_size")
        self.assertEqual(reason({"gl2_prefetch_distance": 1}), "gl2_distance")
        # 8-bit types on the 32x16 FP4 atom, with a tile_k the 8-bit types allow.
        fp8_tile = {**TILE, "tile_m": 128, "tile_n": 128, "tile_k": 256}
        self.assertEqual(
            sched.validate_instance(
                sched.spec_from_tile(fp8_tile, {}, a_dtype="fp8", out_dtype="fp16"), {}
            ),
            "mma",
        )

    def test_k_limit(self):
        # K plus (4 + 1) tiles of 256 must fit in i32; M = N = 32 keeps the
        # scales under 2^31.
        tile = {**TILE, "tile_m": 32, "tile_n": 32, "tile_k": 256, "warp_tile_m": 16}
        t = {"cluster_dim": [1, 1], "split_b_lds_read": False}

        def reason(K):
            return sched.spec_from_tile(
                tile, t, a_dtype="fp8", out_dtype="fp16", M=32, N=32, K=K
            ).validate()

        self.assertNotEqual(reason(2147482336), "k_long")
        self.assertEqual(reason(2147482368), "k_long")
        # Without GL2 prefetch, 3 LDS buffers look (3 + 1) tiles ahead and 2 buffers (2 + 1):
        # K = 2^31 - 1024 is too long with 3 and runs with 2. Regions not interleaved: 3 buffers
        # of the interleaved layout exceed the LDS.
        t3 = {**t, "gl2_prefetch_distance": 0, "interleave_lds_regions": False}

        def reason_lb(K, buffers):
            return sched.spec_from_tile(
                tile,
                {**t3, "lds_buffers": buffers},
                a_dtype="fp8",
                out_dtype="fp16",
                M=32,
                N=32,
                K=K,
            ).validate()

        self.assertEqual(reason_lb(2147482592, 3), "ok")
        self.assertEqual(reason_lb(2147482624, 3), "k_long")
        self.assertEqual(reason_lb(2147482624, 2), "ok")

    def test_long_k_tail(self):
        # A K tail has fewer K steps than a tile (K mod tile_k at most tile_k - 128); a partial
        # tile of every K step runs in the loop as a whole tile, on an instance without a tail.
        fp8 = {**TILE, "tile_m": 128, "tile_n": 128, "tile_k": 256, "warp_tile_m": 16}
        fp6 = {**TILE, "tile_m": 64, "tile_n": 128, "warp_tile_m": 16}

        def spec(K, tile, **kw):
            return sched.spec_from_tile(
                tile, {}, out_dtype="fp16", M=1024, N=1024, K=K, **kw
            )

        for K, tile, kw, tail_steps, full_tiles in (
            (2048, fp8, {"a_dtype": "fp8"}, 0, 8),
            (2048 + 96, fp8, {"a_dtype": "fp8"}, 1, 8),
            (2048 + 128, fp8, {"a_dtype": "fp8"}, 1, 8),
            (2048 + 160, fp8, {"a_dtype": "fp8"}, 0, 9),
            (2048 + 224, fp8, {"a_dtype": "fp8"}, 0, 9),
            (1024 + 32, {**fp8, "tile_k": 128}, {"a_dtype": "fp8"}, 0, 9),
            (2048 + 384, TILE, {}, 3, 4),
            (2048 + 416, TILE, {}, 0, 5),
            # FP6: K a multiple of 16, and below tile_k (the host test's Fp6ShortK).
            (16, fp6, {"a_dtype": "fp6"}, 1, 0),
            (112, fp6, {"a_dtype": "fp6"}, 1, 0),
            (144, fp6, {"a_dtype": "fp6"}, 2, 0),
            (384, fp6, {"a_dtype": "fp6"}, 3, 0),
            (400, fp6, {"a_dtype": "fp6"}, 0, 1),
            (48, {**fp6, "tile_k": 128}, {"a_dtype": "fp6"}, 0, 1),
            (2048 + 16, fp6, {"a_dtype": "fp6"}, 1, 4),
        ):
            s = spec(K, tile, **kw)
            self.assertEqual(s.validate(), "ok", K)
            self.assertEqual((s.tail_steps, s.full_tiles), (tail_steps, full_tiles), K)

    def test_cpp_spelling(self):
        t = {
            "cluster_dim": [2, 2],
            "interleave_lds_regions": False,
        }
        spec = sched.spec_from_tile(TILE, t, out_dtype="fp16")
        self.assertEqual(sched.cpp_cluster_sequence(t), "ck_tile::sequence<2, 2, 1>")
        self.assertEqual(
            sched.cpp_cluster_sequence({"cluster_dim": [1, 4]}),
            "ck_tile::sequence<4, 1, 1>",
        )
        self.assertEqual(
            sched.cpp_policy_type(t),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, false>",
        )
        self.assertEqual(
            sched.cpp_kernel_traits(spec, {"edge": False, "tail_steps": 2}),
            "ck_tile::MxTdmScheduledGemmTraits<false, false, false, false, false, 2>",
        )
        self.assertEqual(
            sched.instance_name_suffix(spec, {**t, "edge": False, "tail_steps": 2}),
            "_c2x2_lsi0_noedge_tail2",
        )
        # LdsBuffers is spelled only when it is not 2, so 2-buffer sources stay as they were.
        t3 = {**t, "lds_buffers": 3}
        spec3 = sched.spec_from_tile(TILE, t3, out_dtype="fp16")
        self.assertEqual(
            sched.cpp_policy_type(t3),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, false, 3>",
        )
        self.assertEqual(
            sched.instance_name_suffix(spec3, {**t3, "edge": False}),
            "_c2x2_lsi0_lb3_noedge",
        )
        # GroupLdsReads is spelled only when on, and then LdsBuffers before it, even when 2.
        trg = {**t, "split_b_lds_read": False, "group_lds_reads": True}
        specrg = sched.spec_from_tile(
            {**TILE, "warp_tile_m": 16}, trg, out_dtype="fp16"
        )
        self.assertEqual(
            sched.cpp_policy_type(trg),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, false, false, 2, true>",
        )
        self.assertEqual(
            sched.instance_name_suffix(specrg, {**trg, "edge": False}),
            "_c2x2_hplrnone_lsi0_rg_noedge",
        )
        # With 3 buffers (the FP6 SM instance of test_mx_gemm_tdm_scheduled_host.cpp): the buffer
        # count reaches the fifth argument, and _rg follows _lb3 and precedes _mma16, as
        # GetTuningName spells it.
        trg3 = {**parity_cases.FP6_SM, "lds_buffers": 3, "group_lds_reads": True}
        self.assertEqual(
            sched.cpp_policy_type(trg3),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<2, true, false, false, 3, true>",
        )
        self.assertEqual(
            sched.spec_from_tile(
                parity_cases.T64X128X512, trg3, a_dtype="fp6", out_dtype="bf16"
            ).tuning_name(),
            "_c4x4_bf16_pf2_hplrnone_lsi0_lb3_rg_mma16",
        )
        # RegisterScales is spelled only when on, and then LdsBuffers and GroupLdsReads before it,
        # even at their defaults; _sreg goes after _rg's place and before _mma16, as GetTuningName
        # spells it.
        tsr = {**parity_cases.FP6_MAB, "register_scales": True}
        self.assertEqual(
            sched.cpp_policy_type(tsr),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false, true, 2, false, true>",
        )
        self.assertEqual(
            sched.spec_from_tile(
                parity_cases.T256X16X512, tsr, a_dtype="fp6", out_dtype="bf16"
            ).tuning_name(),
            "_c1x2_bf16_wg4x1_pf0_lp0_hplrnone_sreg_mma16",
        )
        # With 3 buffers, regions not interleaved (the host test's Sreg3): LdsBuffers 3 reaches
        # the fifth argument and _sreg follows _lb3, as GetTuningName spells it.
        tsr3 = {**tsr, "interleave_lds_regions": False, "lds_buffers": 3}
        self.assertEqual(
            sched.cpp_policy_type(tsr3),
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<0, false, false, false, 3, false, true>",
        )
        self.assertEqual(
            sched.spec_from_tile(
                parity_cases.T256X16X512, tsr3, a_dtype="fp6", out_dtype="bf16"
            ).tuning_name(with_shape_parts=False),
            "_c1x2_pf0_lp0_hplrnone_lsi0_lb3_sreg",
        )

    def test_register_scales_layout(self):
        # No scale reads and no scale regions: both scale bases where the B scales would start,
        # with components of 0 bytes; the FP6 MAB tile takes 4608 B less LDS (the C++ host test's
        # RegisterScales layout).
        mab = parity_cases.FP6_MAB
        lds = sched.spec_from_tile(
            parity_cases.T256X16X512, mab, "fp6", out_dtype="bf16"
        )
        regs = sched.spec_from_tile(
            parity_cases.T256X16X512,
            {**mab, "register_scales": True},
            "fp6",
            out_dtype="bf16",
        )
        self.assertEqual((lds.reads_per_step, regs.reads_per_step), (17, 15))
        layout = regs.lds_layout()
        self.assertEqual(layout.a_scale.stride, 0)
        self.assertEqual(layout.b_scale.stride, 0)
        self.assertEqual(layout.a_scale.base, lds.lds_layout().b_scale.base)
        self.assertEqual(layout.b_scale.base, layout.a_scale.base)
        self.assertEqual(lds.lds_layout().lds_bytes - layout.lds_bytes, 4608)
        # No scale pads either: FP6 128x128x128 4x1 (2 x 8 repeats) pads its B scales in LDS
        # (16 B per 256 B), 1x4 (8 x 2) its A scales, and neither has any with register_scales.
        in_lds = {**parity_cases.FP6_SREG, "register_scales": False}
        for padded, warps in (("b_scale", (4, 1)), ("a_scale", (1, 4))):
            t8 = {
                **TILE,
                "tile_m": 128,
                "tile_n": 128,
                "tile_k": 128,
                "warp_m": warps[0],
                "warp_n": warps[1],
                "warp_tile_m": 16,
            }
            with self.subTest(padded=padded):
                self.assertEqual(
                    sched.spec_from_tile(
                        t8, in_lds, "fp6", out_dtype="bf16"
                    ).derived_pads()[padded],
                    sched.Pad(16, 256),
                )
                regs8 = sched.spec_from_tile(
                    t8, parity_cases.FP6_SREG, "fp6", out_dtype="bf16"
                )
                self.assertEqual(
                    sched.validate_instance(regs8, parity_cases.FP6_SREG), "ok"
                )
                for side in ("a_scale", "b_scale"):
                    with self.subTest(side=side):
                        self.assertEqual(regs8.derived_pads()[side], sched.Pad())
                        op = getattr(regs8.lds_layout(), side)
                        self.assertEqual(
                            (op.stride, op.pad_bytes, op.block_bytes), (0, 0, 0)
                        )
        # register_scales takes the scales out of LDS only with prefetch_lds_read off, as in the
        # policy's GetRegisterScales: all four combinations of the two keys.
        for register_scales, prefetch in itertools.product((False, True), repeat=2):
            with self.subTest(register_scales=register_scales, prefetch=prefetch):
                tuning = {
                    **parity_cases.FP6_SREG,
                    "register_scales": register_scales,
                    "prefetch_lds_read": prefetch,
                }
                spec = sched.spec_from_tile(
                    parity_cases.T64X64X128, tuning, "fp6", out_dtype="bf16"
                )
                self.assertEqual(
                    spec.uses_register_scales, register_scales and not prefetch
                )


class TestParity(unittest.TestCase):
    """The Python half of parity_cases.py; test_mx_gemm_tdm_scheduled_host.cpp checks the C++ half."""

    def test_rows(self):
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(parity_cases.python_reason(row), row["reason"])

    def test_render_inc(self):
        # CMake generates the C++ half at build time: one check per row.
        inc = parity_cases.render_inc()
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(inc.count(f'("{row["name"]}", '), 1)
                self.assertIn(f'"{row["reason"]}");', inc)

    def test_every_reason_covered(self):
        rows = {row["reason"] for row in parity_cases.PARITY_CASES}
        unreachable = set(parity_cases.HOST_UNREACHABLE)
        self.assertFalse(rows & unreachable)
        self.assertEqual(rows | unreachable, set(sched.REASONS))
        self.assertFalse(parity_cases.PYTHON_ONLY & set(sched.REASONS))

    def test_schedule_tunings_span_the_tile_knobs(self):
        # The scan below reaches a reason only through schedule_tunings(): it starts with the
        # defaults and takes every combination of each knob a tile's validity turns on (every
        # policy knob but the GL2 distance), the cluster and the GL2 distance at their defaults.
        tunings = sched.schedule_tunings()
        self.assertEqual(tunings[0], sched.normalize_tuning({}))
        domains = {
            "split_b_lds_read": (False, True),
            "prefetch_lds_read": (False, True),
            "interleave_lds_regions": (False, True),
            "lds_buffers": sched.LDS_BUFFERS,
            "group_lds_reads": (False, True),
            "register_scales": (False, True),
        }
        self.assertEqual(
            set(domains),
            set(sched.TUNING_DEFAULTS) - {"cluster_dim", "gl2_prefetch_distance"},
        )
        self.assertEqual(
            {tuple(t[k] for k in domains) for t in tunings},
            set(itertools.product(*domains.values())),
        )
        for key in ("cluster_dim", "gl2_prefetch_distance"):
            with self.subTest(key=key):
                self.assertEqual(
                    {t[key] for t in tunings}, {sched.TUNING_DEFAULTS[key]}
                )

    def test_unreachable_reasons_are_unreachable(self):
        # Every instance the tile grid offers (each MX type, tile_m and tile_n 16..256, tile_k
        # 128..1024, the wave groups, both atoms, schedule_tunings()): no reason of
        # HOST_UNREACHABLE comes back, and every reason that does has a parity row. Every type
        # has instances past the pad and accumulator rules, so the scan reaches them.
        rows = {row["reason"] for row in parity_cases.PARITY_CASES}
        sizes = (16, 32, 64, 128, 256)
        first = {}
        ok_dtypes = set()
        for a_dtype, tile_m, tile_n, tile_k, group, atom in itertools.product(
            sched.MX_DTYPES,
            sizes,
            sizes,
            (128, 256, 512, 1024),
            ((2, 2), (4, 1), (1, 4)),
            (16, 32),
        ):
            tile = {
                **TILE,
                "tile_m": tile_m,
                "tile_n": tile_n,
                "tile_k": tile_k,
                "warp_m": group[0],
                "warp_n": group[1],
                "warp_tile_m": atom,
            }
            for tuning in sched.schedule_tunings():
                spec = sched.spec_from_tile(tile, tuning, a_dtype=a_dtype)
                reason = sched.validate_instance(spec, tuning)
                first.setdefault(reason, (a_dtype, tile, tuning))
                if reason == "ok":
                    ok_dtypes.add(a_dtype)
        reached = {r: first[r] for r in parity_cases.HOST_UNREACHABLE if r in first}
        self.assertFalse(reached, "HOST_UNREACHABLE reasons, with their first instance")
        no_row = {r: i for r, i in first.items() if r != "ok" and r not in rows}
        self.assertFalse(no_row, "reasons without a parity row")
        self.assertEqual(ok_dtypes, set(sched.MX_DTYPES))

    def test_problem_rows_sit_on_valid_instances(self):
        # check_problem instantiates the pipeline, whose static_assert needs the policy's
        # GetReason to be Ok, so every problem row's tile and tuning must be a valid instance,
        # whatever the problem's reason. validate() checks the shape rules first, so test_rows
        # does not see an invalid instance behind a shape reason.
        for row in parity_cases.PARITY_CASES:
            if row["mnk"] == (0, 0, 0):
                continue
            with self.subTest(row=row["name"]):
                spec = parity_cases.row_spec(row)
                self.assertEqual(sched.validate_instance(spec, row["tuning"]), "ok")

    def test_ok_problem_rows_fit_their_instance(self):
        # GetUnsupportedReason also checks that the instance's traits cover the problem (edge,
        # wide, tail_steps); MxTdmScheduledSpec.validate does not, so the rows must. An ok row is
        # wide exactly when its problem passes 2^31, as MxTdmScheduledSelectTraits picks, so a
        # wide row runs the wide path.
        for row in parity_cases.PARITY_CASES:
            if row["mnk"] == (0, 0, 0) or row["reason"] != "ok":
                continue
            with self.subTest(row=row["name"]):
                spec = parity_cases.row_spec(row)
                t = sched.normalize_tuning(row["tuning"])
                self.assertTrue(t["edge_m"] or not spec.edge_m)
                self.assertTrue(t["edge_n"] or not spec.edge_n)
                for trait in sched.SHAPE_SHORTHANDS["wide"]:
                    self.assertTrue(t[trait] or not getattr(spec, trait), trait)
                wide = [t[trait] for trait in sched.SHAPE_SHORTHANDS["wide"]]
                self.assertEqual(any(wide), spec.wide_a or spec.wide_b or spec.wide_d)
                self.assertEqual(t["tail_steps"], spec.tail_steps)

    def test_enum_matches_reasons(self):
        text = _POLICY_HPP.read_text()
        enum = re.search(
            r"enum class MxTdmScheduledReason : int\s*\{(.*?)\};", text, re.S
        )
        names = re.findall(r"\b(\w+)\b", enum.group(1))
        start = text.index("mx_tdm_scheduled_reason_code(MxTdmScheduledReason r)")
        end = text.index("mx_tdm_scheduled_reason_message(MxTdmScheduledReason r)")
        cases = re.findall(
            r'case MxTdmScheduledReason::(\w+): return "(\w+)";', text[start:end]
        )
        self.assertEqual([name for name, _ in cases], names)
        self.assertEqual(tuple(code for _, code in cases), sched.REASONS)


class TestLdsLayout(unittest.TestCase):
    """The Python half of the host test's LdsLayoutOfTheTunedInstances, LaneChunksTileTheKStep,
    RowBytesOfKValues, Fp6BankSpreadPads, RegisterScales' layouts and the GetReadsPerStep values
    of PolicyDerivesTheScheduleFromProblemAndParameters (test_mx_gemm_tdm_scheduled_host.cpp),
    and the policy's pad rule."""

    def test_tuned_instances(self):
        # The C++ test's instances and problems, each valid for its problem. Its layout fields:
        # B and A bases and component strides, B and A scale bases, buffer stride, LDS size,
        # then A's and B's iterate-mode rows and stride (0 for a load the TDM pads itself). Then
        # the K step's bytes, chunk bytes, chunks per lane, LDS reads per fragment and per K step,
        # and whether A needs WideA (no row needs WideB).
        no_split = {"split_b_lds_read": False}
        no_split_no_interleave = {**no_split, "interleave_lds_regions": False}
        c1x4 = {**no_split_no_interleave, "cluster_dim": (1, 4)}
        t256x16 = {**TILE, "tile_n": 16, "warp_m": 4, "warp_n": 1, "warp_tile_m": 16}
        t128x128 = {
            **TILE,
            "tile_m": 128,
            "tile_n": 128,
            "tile_k": 256,
            "warp_tile_m": 16,
        }
        mab = (65536, 16, 65536)
        fp8_256x16 = (0, 2176, 6656, 33280, 4352, 4608, 131072, 204288, 0, 0, 0, 0)
        for name, tile, tuning, a_dtype, mnk, layout, step, wide_a in (
            (
                "fp4 256x256x512",
                TILE,
                {},
                "fp4",
                (4096, 4096, 65536),
                (0, 99584, 33024, 33280, 132608, 137216, 141312, 282624, 0, 0, 8, 2064),
                (64, 16, 2, 2, 35),
                False,
            ),
            (
                "fp4 256x16x512",
                t256x16,
                c1x4,
                "fp4",
                mab,
                (0, 2176, 9216, 33280, 4608, 5120, 131072, 206848, 0, 0, 0, 0),
                (64, 16, 2, 2, 12),
                False,
            ),
            (
                "fp8 256x16x256",
                {**t256x16, "tile_k": 256},
                c1x4,
                "fp8",
                mab,
                fp8_256x16,
                (128, 16, 4, 4, 22),
                True,
            ),
            (
                "bf8 256x16x256",
                {**t256x16, "tile_k": 256},
                c1x4,
                "bf8",
                mab,
                fp8_256x16,
                (128, 16, 4, 4, 22),
                True,
            ),
            (
                "fp8 128x128x256",
                t128x128,
                no_split,
                "fp8",
                (2048, 2048, 65536),
                (0, 65536, 16640, 65536, 98816, 99840, 131072, 231936, 0, 0, 0, 0),
                (128, 16, 4, 4, 34),
                False,
            ),
            (
                "fp6 64x128x512",
                parity_cases.T64X128X512,
                parity_cases.FP6_SM,
                "fp6",
                (256, 2048, 2048),
                (0, 24832, 52736, 12544, 49664, 51712, 131072, 208896, 2, 784, 4, 1552),
                (96, 24, 2, 3, 20),
                False,
            ),
            (
                "fp6 64x128x512, 3 buffers",
                parity_cases.T64X128X512,
                {**parity_cases.FP6_SM, "lds_buffers": 3},
                "fp6",
                (256, 2048, 2048),
                (0, 24832, 52736, 12544, 49664, 51712, 77824, 233472, 2, 784, 4, 1552),
                (96, 24, 2, 3, 20),
                False,
            ),
            (
                # Stride 65536 (2 x 65536 + the buffer fit) and LDS 2 x 65536 + 59392 B: the
                # last buffer's end, not 3 strides.
                "fp6 128x16x512, 3 buffers",
                parity_cases.T128X16X512,
                {
                    **parity_cases.FP6_MAB,
                    "interleave_lds_regions": False,
                    "lds_buffers": 3,
                },
                "fp6",
                (512, 16, 3584),
                (0, 3136, 9216, 25088, 6656, 7168, 65536, 190464, 2, 784, 2, 784),
                (96, 24, 2, 3, 11),
                False,
            ),
            (
                "fp6 256x16x512",
                parity_cases.T256X16X512,
                parity_cases.FP6_MAB,
                "fp6",
                (49152, 16, 32768),
                (
                    49664,
                    3136,
                    0,
                    65536,
                    115200,
                    115712,
                    131072,
                    250880,
                    4,
                    1552,
                    2,
                    784,
                ),
                (96, 24, 2, 3, 17),
                False,
            ),
            (
                # The host test's RegisterScales layouts: no scale regions, both scale bases where
                # the B scales would start; not interleaved, 3 buffers fit (A at B's end).
                "fp6 256x16x512, register scales",
                parity_cases.T256X16X512,
                {**parity_cases.FP6_MAB, "register_scales": True},
                "fp6",
                (49152, 16, 32768),
                (
                    49664,
                    3136,
                    0,
                    65536,
                    115200,
                    115200,
                    131072,
                    246272,
                    4,
                    1552,
                    2,
                    784,
                ),
                (96, 24, 2, 3, 15),
                False,
            ),
            (
                "fp6 256x16x512, register scales, 3 buffers",
                parity_cases.T256X16X512,
                {
                    **parity_cases.FP6_MAB,
                    "interleave_lds_regions": False,
                    "lds_buffers": 3,
                    "register_scales": True,
                },
                "fp6",
                (49152, 16, 32768),
                (0, 3136, 6656, 49664, 6656, 6656, 105984, 317952, 4, 1552, 2, 784),
                (96, 24, 2, 3, 15),
                False,
            ),
        ):
            with self.subTest(name=name):
                M, N, K = mnk
                spec = sched.spec_from_tile(
                    tile,
                    tuning,
                    a_dtype=a_dtype,
                    out_dtype="bf16" if a_dtype == "fp6" else "fp8e4m3",
                    M=M,
                    N=N,
                    K=K,
                )
                self.assertEqual(spec.validate(check_shape=True), "ok")
                lay = spec.lds_layout()
                got = (
                    lay.b.base,
                    lay.b.stride,
                    lay.a.base,
                    lay.a.stride,
                    lay.b_scale.base,
                    lay.a_scale.base,
                    lay.buffer_stride,
                    lay.lds_bytes,
                    lay.a.iterate_rows,
                    lay.a.iterate_stride,
                    lay.b.iterate_rows,
                    lay.b.iterate_stride,
                )
                self.assertEqual(got, layout)
                self.assertEqual(
                    (
                        spec.step_bytes,
                        spec.chunk_bytes,
                        spec.chunks_per_lane,
                        spec.reads_per_fragment,
                        spec.reads_per_step,
                    ),
                    step,
                )
                self.assertEqual((spec.wide_a, spec.wide_b), (wide_a, False))

    def test_wide_operands(self):
        # At M = N = 1024, A and B pass 2^31 bytes above K = 2^22 for FP4 (K / 2 bytes per row),
        # above K = 2796192 for FP6 (3 K / 4 bytes; the last multiple of 16 at most 2^23 / 3) and
        # above K = 2^21 for the 8-bit types, as in MxTdmScheduledSelectTraits.
        fp8 = {**TILE, "tile_m": 128, "tile_n": 128, "tile_k": 256, "warp_tile_m": 16}
        fp6 = {**TILE, "tile_m": 64, "tile_n": 128, "warp_tile_m": 16}
        for tile, a_dtype, k_max, k_step in (
            (TILE, "fp4", 1 << 22, sched.BLOCK_K),
            (fp6, "fp6", 2796192, sched.FP6_PACK_K),
            (fp8, "fp8", 1 << 21, sched.BLOCK_K),
            (fp8, "bf8", 1 << 21, sched.BLOCK_K),
        ):
            for K, wide in ((k_max, False), (k_max + k_step, True)):
                with self.subTest(a_dtype=a_dtype, K=K):
                    spec = sched.spec_from_tile(
                        tile, {}, a_dtype=a_dtype, M=1024, N=1024, K=K
                    )
                    self.assertEqual((spec.wide_a, spec.wide_b), (wide, wide))

    def test_pad_rule(self):
        # A pad period is a power of two of 8..1024 B, which the TDM pads itself. Any other
        # padded block runs in iterate mode: data only (row bytes 0 for the scales), one or more
        # whole rows per block, whole blocks per component; a zero block is rejected. Every
        # block is whole 16 B chunks.
        for block, period in (
            (0, False),
            (4, False),
            (8, True),
            (12, False),
            (768, False),
            (1024, True),
            (2048, False),
        ):
            with self.subTest(block=block):
                self.assertEqual(sched._is_pad_period(block), period)
        pad, reason = sched.Pad, sched.MxTdmScheduledSpec._pad_reason
        for block, row_bytes, rows, want in (
            (0, 256, 128, "lds_pad"),
            (4, 256, 128, "lds_pad"),
            (768, 256, 6, "ok"),
            (768, 256, 7, "lds_pad"),
            (768, 384, 32, "ok"),
            (768, 768, 4, "ok"),
            (768, 512, 64, "lds_pad"),
            (1024, 256, 128, "ok"),
            (256, 0, 64, "ok"),
            (2048, 0, 64, "lds_pad"),
            (8, 0, 64, "lds_pad"),
        ):
            with self.subTest(block=block, row_bytes=row_bytes, rows=rows):
                self.assertEqual(reason(pad(16, block), row_bytes, rows, 16), want)

    def test_power_of_two_rows_pad_per_bank_cycle(self):
        # FP4 and 8-bit rows are powers of two, so GetDataPadBlock's lcm(lane step, bank cycle)
        # is the lane step rounded up to a bank cycle: max(256, repeat x row bytes), for A and B
        # of every tile of the grid with each type's tile_k values and atoms.
        sizes = (16, 32, 64, 128, 256)
        wrong = []
        for a_dtype, tile_ks, atoms in (
            ("fp4", (128, 256, 512, 1024), (16, 32)),
            ("fp8", (128, 256), (16,)),
            ("bf8", (128, 256), (16,)),
        ):
            for tile_m, tile_n, tile_k, group, atom in itertools.product(
                sizes, sizes, tile_ks, ((2, 2), (4, 1), (1, 4)), atoms
            ):
                tile = {
                    **TILE,
                    "tile_m": tile_m,
                    "tile_n": tile_n,
                    "tile_k": tile_k,
                    "warp_m": group[0],
                    "warp_n": group[1],
                    "warp_tile_m": atom,
                }
                spec = sched.spec_from_tile(tile, {}, a_dtype=a_dtype)
                pads = spec.derived_pads()
                for side, repeat in (
                    ("a", spec.wave_repeat_m),
                    ("b", spec.wave_repeat_n),
                ):
                    want = max(256, repeat * spec.k_bytes(tile_k))
                    if repeat and pads[side].block_bytes != want:
                        wrong.append(
                            (a_dtype, tile_m, tile_n, tile_k, group, atom, side)
                        )
        self.assertEqual(wrong, [])

    def test_fp6_bank_spread(self):
        # FP6 data pads 16 B after lcm(lane step, 256 B), where a lane's first bank (64 banks of
        # 4 B) comes round again, a lane step being wave repeat x row bytes (adjacent lanes of a
        # lane group read rows a wave repeat apart): at 384 B rows (tile_k 512) every 2, 1, 1, 1
        # and 1 lane steps for repeats 1, 2, 4, 8 and 16; at 192 B rows (tile_k 256) every 4 lane
        # steps for repeat 1 and every one for repeat 16; at 96 B rows (tile_k 128) every 8 lane
        # steps for repeat 1 and every one for repeat 16. None is a pad period: iterate mode.
        # Direct reads, which take the wave repeat of 16 (tile_m 256) that FP6 read-ahead does
        # not; the pads do not depend on the read mode.
        for tile_m, tile_k, block in (
            (16, 512, 768),
            (32, 512, 768),
            (64, 512, 1536),
            (128, 512, 3072),
            (256, 512, 6144),
            (16, 256, 768),
            (256, 256, 3072),
            (16, 128, 768),
            (256, 128, 1536),
        ):
            with self.subTest(tile_m=tile_m, tile_k=tile_k):
                tile = {
                    **TILE,
                    "tile_m": tile_m,
                    "tile_n": 64,
                    "tile_k": tile_k,
                    "warp_m": 1,
                    "warp_n": 4,
                    "warp_tile_m": 16,
                }
                spec = sched.spec_from_tile(
                    tile,
                    {"split_b_lds_read": False, "prefetch_lds_read": False},
                    a_dtype="fp6",
                )
                self.assertEqual(spec.validate(check_shape=False), "ok")
                pad = spec.derived_pads()["a"]
                self.assertEqual((pad.pad_bytes, pad.block_bytes), (16, block))
                self.assertFalse(sched._is_pad_period(pad.block_bytes))

    def test_reads_per_step_clamp(self):
        # A K step's reads clamp to the s_wait_dscnt immediate, 63, as in GetReadsPerStep:
        # 256x256x128 on 4x1 waves (4 x 16 repeats) issues 1 + 4 scale reads and 3 (FP6) or 4
        # (FP8) reads for each of 4 A and 16 B fragments: 65 and 85. FP6 with direct reads: FP6
        # read-ahead takes wave repeats of at most 8.
        tile = {**TILE, "tile_k": 128, "warp_m": 4, "warp_n": 1, "warp_tile_m": 16}
        direct = {"prefetch_lds_read": False, "split_b_lds_read": False}
        for a_dtype, tuning in (("fp6", direct), ("fp8", {})):
            with self.subTest(a_dtype=a_dtype):
                spec = sched.spec_from_tile(tile, tuning, a_dtype=a_dtype)
                self.assertEqual(spec.validate(check_shape=False), "ok")
                self.assertEqual(spec.reads_per_step, 63)


class TestValidationUtils(unittest.TestCase):
    def test_registered_for_gfx1250_only(self):
        self.assertIn("comp_tdm_scheduled", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx1250"])
        self.assertNotIn("comp_tdm_scheduled", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])
        self.assertIn(
            "gfx1250",
            vu.mx_tdm_scheduled_reject_reason(
                *TILE.values(), "fp4", "fp4", "fp16", "gfx950"
            ),
        )

    def test_traits(self):
        ok = vu.is_trait_combination_valid
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "direct",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertTrue(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "cshuffle",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                True,
                "mx_gemm",
                "rcr",
                False,
                False,
                False,
            )
        )
        self.assertFalse(
            ok(
                "comp_tdm_scheduled",
                "tdm",
                "intrawave",
                False,
                "mx_gemm",
                "rcr",
                True,
                False,
                False,
            )
        )
        self.assertFalse(ok("comp_tdm", "direct", "intrawave", False, "mx_gemm", "rcr"))

    def test_tiles(self):
        def valid(**tile):
            dims = [{**TILE, **tile}[k] for k in TILE]
            return vu.is_tile_config_valid(
                *dims,
                "fp4",
                "fp4",
                "fp16",
                "comp_tdm_scheduled",
                "rcr",
                "gfx1250",
                "mx_gemm",
            )

        self.assertTrue(valid())
        # Valid without SplitBLdsRead only: kept for the tuning_config product to decide.
        self.assertTrue(valid(tile_n=64, warp_m=1, warp_n=4))
        self.assertTrue(
            valid(tile_m=128, tile_n=16, warp_m=4, warp_n=1, warp_tile_m=16)
        )
        dims = [{**TILE, "tile_n": 64, "warp_m": 1, "warp_n": 4}[k] for k in TILE]
        self.assertIn(
            "split_b_read",
            vu.mx_tdm_scheduled_reject_reason(
                *dims, "fp4", "fp4", "fp16", "gfx1250", {}
            ),
        )
        self.assertEqual(
            vu.mx_tdm_scheduled_reject_reason(
                *dims, "fp4", "fp4", "fp16", "gfx1250", {"split_b_lds_read": False}
            ),
            "",
        )
        self.assertFalse(valid(tile_k=1024))  # LDS
        self.assertFalse(valid(warp_tile_n=32))
        self.assertFalse(valid(warp_k=2))


class TestTileEngine(unittest.TestCase):
    def test_builder_rejects_comp_tdm_scheduled(self):
        config = _MX / "configs" / "comp_tdm_scheduled_maf_gfx1250.json"
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--working_path",
                    tmp,
                    "--datatype",
                    "fp4",
                    "--layout",
                    "rcr",
                    "--config_json",
                    str(config),
                    "--gpu_target",
                    "gfx1250",
                    "--list_kernels",
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("mx_gemm_full_benchmark.py", result.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))


def _cfg(**extra):
    return {
        "datatype": "fp4",
        "layout": "rcr",
        "gpu_target": "gfx1250",
        "pipeline": "comp_tdm_scheduled",
        "tile_config": dict(TILE),
        **extra,
    }


def _kernel_config(**extra):
    return mx.MxGemmKernelConfig(
        datatype="fp4",
        gpu_target="gfx1250",
        pipeline="comp_tdm_scheduled",
        **TILE,
        **extra,
    )


class TestDispatcher(unittest.TestCase):
    def test_names(self):
        base = "mx_gemm_fp4_rcr_comp_tdm_scheduled_tdm_intrawave_False_False_False_False_256x256x512_2x2x1_32x16x128"
        self.assertEqual(codegen.kernel_name(_cfg()), base + "_c4x4")
        self.assertEqual(
            codegen.kernel_name(
                _cfg(cluster_dim=[2, 2], gl2_prefetch_distance=2, tail_steps=1)
            ),
            base + "_c2x2_pf2_tail1",
        )

    def test_rejects(self):
        with self.assertRaisesRegex(ValueError, "split_b_read"):
            codegen.kernel_name(_cfg(prefetch_lds_read=False))
        with self.assertRaisesRegex(ValueError, "only for comp_tdm_scheduled"):
            codegen.kernel_name(_cfg(pipeline="comp_tdm", cluster_dim=[2, 2]))
        for epilogue in ("cshuffle", "direct"):
            with self.assertRaisesRegex(ValueError, "epilogue"):
                codegen.kernel_name(_cfg(epilogue=epilogue))
        with self.assertRaisesRegex(ValueError, "gfx950"):
            codegen.kernel_name(_cfg(gpu_target="gfx950"))

    def test_header(self):
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), _cfg(cluster_dim=[2, 2]))
            header = path.read_text()
        self.assertTrue(path.name.endswith("_c2x2.hpp"))
        self.assertIn("using Cluster = ck_tile::sequence<2, 2, 1>;", header)
        self.assertIn(
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, true>",
            header,
        )
        self.assertIn("KMajorScales = true", header)
        self.assertIn("_comp_tdm_scheduled_tdm_", path.name)
        self.assertIn("ck_tile::MxTdmStoreEpilogue<P>", header)

    def test_three_lds_buffers(self):
        # The top-level lds_buffers key reaches the name (_lb3) and the policy's fifth argument;
        # the default 256x256x512 tile does not fit 3 buffers.
        cfg = _cfg(lds_buffers=3, tile_config={**TILE, "tile_m": 128})
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), cfg)
            header = path.read_text()
        self.assertTrue(path.name.endswith("_c4x4_lb3.hpp"), path.name)
        self.assertIn(
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, true, true, 3>",
            header,
        )
        with self.assertRaisesRegex(ValueError, "lds_capacity"):
            codegen.kernel_name(_cfg(lds_buffers=3))

    def test_grouped_lds_reads(self):
        # The top-level group_lds_reads key reaches the name (_rg) and the policy's sixth
        # argument, LdsBuffers spelled before it; the 32x16 atom refuses it.
        cfg = _cfg(
            group_lds_reads=True,
            split_b_lds_read=False,
            tile_config={**TILE, "tile_m": 128, "tile_n": 128, "warp_tile_m": 16},
        )
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), cfg)
            header = path.read_text()
        self.assertTrue(path.name.endswith("_c4x4_hplrnone_rg.hpp"), path.name)
        self.assertIn(
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, true, false, true, 2, true>",
            header,
        )
        with self.assertRaisesRegex(ValueError, "grouped_reads"):
            codegen.kernel_name(_cfg(group_lds_reads=True, split_b_lds_read=False))

    def test_register_scales(self):
        # The top-level register_scales key reaches the name (_sreg) and the policy's seventh
        # argument, LdsBuffers and GroupLdsReads spelled before it; prefetch_lds_read, the 32x16
        # atom and wave repeats past 8 refuse it.
        direct = {"prefetch_lds_read": False, "split_b_lds_read": False}
        cfg = _cfg(
            register_scales=True,
            **direct,
            tile_config={**TILE, "tile_m": 128, "tile_n": 128, "warp_tile_m": 16},
        )
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), cfg)
            header = path.read_text()
        self.assertTrue(path.name.endswith("_c4x4_lp0_hplrnone_sreg.hpp"), path.name)
        self.assertIn(
            "ck_tile::MxGemmPipelineAgBgCrCompTDMScheduledPolicy<4, false, false, true, 2, false, "
            "true>",
            header,
        )
        with self.assertRaisesRegex(ValueError, "register_scales"):
            codegen.kernel_name(
                _cfg(
                    register_scales=True,
                    split_b_lds_read=False,
                    tile_config={**TILE, "warp_tile_m": 16},
                )
            )
        with self.assertRaisesRegex(ValueError, "register_scales"):
            codegen.kernel_name(_cfg(register_scales=True, **direct))
        # 256x64x512 1x4 (16 x 1 repeats) builds with the scales in LDS, not in registers.
        t16x1 = {**TILE, "tile_n": 64, "warp_m": 1, "warp_n": 4, "warp_tile_m": 16}
        self.assertTrue(codegen.kernel_name(_cfg(**direct, tile_config=t16x1)))
        with self.assertRaisesRegex(ValueError, "register_scales"):
            codegen.kernel_name(_cfg(register_scales=True, **direct, tile_config=t16x1))

    def test_kernel_config(self):
        cfg = _kernel_config(
            tuning={"cluster_dim": (2, 2), "gl2_prefetch_distance": 2}
        ).to_codegen_config()
        self.assertEqual(cfg["epilogue"], "tdm")
        self.assertEqual(cfg["cluster_dim"], [2, 2, 1])
        self.assertTrue(codegen.kernel_name(cfg).endswith("_c2x2_pf2"))

    def test_fallback_name_carries_the_tuning(self):
        for tuning, suffix in (
            (None, "_c4x4"),
            ({"cluster_dim": (2, 2), "gl2_prefetch_distance": 2}, "_c2x2_pf2"),
        ):
            with self.subTest(tuning=tuning):
                cfg = _kernel_config(tuning=tuning)
                name = codegen.kernel_name(cfg.to_codegen_config())
                self.assertTrue(name.endswith(suffix), name)
                self.assertTrue(cfg._fallback_name().endswith(suffix))
        # Without the spec module: a hash of the tuning, still distinct per tuning.
        with mock.patch.object(mx, "_mx_codegen", side_effect=ImportError):
            hashed = {
                _kernel_config(tuning={"cluster_dim": c})._fallback_name()
                for c in ((1, 1), (2, 2))
            }
        self.assertEqual(len(hashed), 2)

    def test_name_falls_back_per_tuning(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="boom")
        with mock.patch.object(mx.subprocess, "run", return_value=failed):
            names = [
                _kernel_config(tuning={"cluster_dim": c}).name for c in ((1, 1), (2, 2))
            ]
        self.assertNotEqual(names[0], names[1])
        self.assertTrue(names[0].endswith("_c1x1"), names[0])
        self.assertTrue(names[1].endswith("_c2x2"), names[1])

    def test_kernel_config_tuning_keys(self):
        typo = _kernel_config(tuning={"cluster": (2, 2)})
        self.assertFalse(typo.is_valid())
        with self.assertRaisesRegex(ValueError, "unknown"):
            typo.to_codegen_config()
        for tuning, suffix in (({"cluster_dim": (2, 2)}, "_c2x2"), (None, "_c4x4")):
            with self.subTest(tuning=tuning):
                cfg = _kernel_config(tuning=tuning)
                self.assertTrue(cfg.is_valid())
                name = codegen.kernel_name(cfg.to_codegen_config())
                self.assertTrue(name.endswith(suffix), name)

    def test_c_datatype(self):
        base = "mx_gemm_fp4_rcr_comp_tdm_scheduled_tdm_intrawave_False_False_False_False_256x256x512_2x2x1_32x16x128"
        # fp16 is the default: no suffix. comp_tdm_scheduled writes every C type.
        self.assertEqual(codegen.kernel_name(_cfg(c_datatype="fp16")), base + "_c4x4")
        for c, cpp in (("bf16", "ck_tile::bf16_t"), ("fp8", "ck_tile::fp8_t")):
            with self.subTest(c=c):
                cfg = _cfg(c_datatype=c, cluster_dim=[2, 2])
                self.assertEqual(codegen.kernel_name(cfg), f"{base}_c{c}_c2x2")
                with tempfile.TemporaryDirectory() as out:
                    header = codegen.generate_kernel(Path(out), cfg).read_text()
                self.assertIn(f"using CDataType = {cpp};", header)
                kcfg = _kernel_config(c_datatype=c, tuning={"cluster_dim": (2, 2)})
                self.assertTrue(
                    codegen.kernel_name(kcfg.to_codegen_config()).endswith(
                        f"_c{c}_c2x2"
                    )
                )
                self.assertTrue(kcfg._fallback_name().endswith(f"_c{c}_c2x2"))
        with self.assertRaisesRegex(ValueError, "c_datatype must be one of"):
            codegen.kernel_name(_cfg(c_datatype="fp32"))
        # The other pipelines write fp16 only.
        other = {"pipeline": "comp_tdm", "tile_config": {**TILE, "warp_tile_m": 16}}
        for dtype in ("fp4", "fp8"):
            with self.assertRaisesRegex(
                ValueError, f"does not write bf16 from {dtype}"
            ):
                codegen.kernel_name(_cfg(datatype=dtype, c_datatype="bf16", **other))
        # A sweep drops the kernels of pipelines that do not write the C type.
        path = _MX / "configs" / "bridge_ci_config_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp4", c_datatype="bf16")
        self.assertTrue(cfgs)
        self.assertEqual({c.pipeline for c in cfgs}, {"comp_tdm_scheduled"})
        self.assertTrue(all("_cbf16" in c.name for c in cfgs))

    def test_runner_takes_the_library_c_type(self):
        self.assertEqual(mx.library_c_dtype("mx_gemm_fp4_..._16x16x128_c4x4"), "fp16")
        self.assertEqual(mx.library_c_dtype("mx_gemm_..._16x16x128_cbf16_c2x2"), "bf16")
        self.assertEqual(mx.library_c_dtype("mx_gemm_..._16x16x128_cfp8"), "fp8")

        class FakeLib:
            def __init__(self, so_path, *args, **kwargs):
                pass

            def kernel_name(self):
                return "mx_gemm_fp4_..._16x16x128_cbf16_c2x2"

        with mock.patch.object(mx, "MxGemmDispatcherLib", FakeLib):
            self.assertEqual(
                mx.GpuMxGemmRunner("x.so", dtype="fp4", arch="gfx1250").c_dtype, "bf16"
            )
            with self.assertRaisesRegex(ValueError, "does not match"):
                mx.GpuMxGemmRunner("x.so", dtype="fp4", arch="gfx1250", c_dtype="fp16")
        self.assertEqual(mx.round_to_c(np.float32([1.5]), None).dtype, np.float16)

    def test_c_rounding(self):
        # bf16: to nearest, ties to even.
        x = np.array([1 + 2**-8, 1 + 3 * 2**-8, -(1 + 2**-7), 3.0], dtype=np.float32)
        self.assertEqual(
            mx.round_to_bf16(x).tolist(), [1.0, 1 + 2**-6, -(1 + 2**-7), 3.0]
        )
        self.assertEqual(
            mx.bf16_bits_to_float(np.array([0x3F80, 0xC040], np.uint16)).tolist(),
            [1.0, -3.0],
        )
        # e4m3: every finite code decodes to a value round_to_fp8_e4m3 keeps; ties go to even;
        # magnitudes past 448 saturate.
        codes = np.arange(256, dtype=np.uint8)
        vals = mx.decode_fp8_e4m3(codes)
        finite = np.isfinite(vals)
        self.assertEqual(int(np.count_nonzero(~finite)), 2)
        self.assertTrue(
            np.array_equal(mx.round_to_fp8_e4m3(vals[finite]), vals[finite])
        )
        self.assertEqual(
            mx.decode_fp8_e4m3(np.array([0x01, 0x08, 0x7E, 0xFE], np.uint8)).tolist(),
            [2.0**-9, 2.0**-6, 448.0, -448.0],
        )
        self.assertEqual(
            mx.round_to_fp8_e4m3(
                np.array([1.0625, 1.1875, 500.0, -1e6, 2.0**-10], np.float32)
            ).tolist(),
            [1.0, 1.25, 448.0, -448.0, 0.0],
        )
        self.assertEqual(mx.round_to_c(np.float32([1.5]), "fp16").dtype, np.float16)

    def test_tuning_config(self):
        path = _MX / "configs" / "comp_tdm_scheduled_tuning_gfx1250.json"
        tuning_config = json.loads(path.read_text())["tuning_config"]
        self.assertEqual(
            set(tuning_config), {*sched.TUNING_DEFAULTS, *sched.SHAPE_DEFAULTS}
        )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp4")
        self.assertTrue(cfgs)
        self.assertEqual({c.pipeline for c in cfgs}, {"comp_tdm_scheduled"})
        self.assertEqual({c.epilogue for c in cfgs}, {"tdm"})
        # Every value the sweep lists survives the rules on some tile, so no value is dead and
        # the unique names below include each value's suffix (_lb3 and the others).
        for key, entry in tuning_config.items():
            with self.subTest(key=key):
                want = {sched.normalize_tuning({key: v})[key] for v in entry["values"]}
                self.assertEqual({c.tuning[key] for c in cfgs}, want)
        names = [c.name for c in cfgs]
        self.assertEqual(len(set(names)), len(names))
        problems = json.loads(
            (_MX / "configs" / "comp_tdm_scheduled_problems.json").read_text()
        )["problems"]
        self.assertTrue(problems)
        for p in problems:
            self.assertEqual(set(p), {"M", "N", "K"})

    def test_tuned_instance_configs(self):
        # Example 56's maf, medium and mab256.
        expect = {
            "maf": "256x256x512_2x2x1_32x16x128_c4x4_hplrnone_noedge",
            "medium": "128x128x1024_2x2x1_16x16x128_c4x4_hplrnone_noedge",
            "mab": "256x16x512_4x1x1_16x16x128_c1x4_pf0_lp0_hplrnone_noedge",
        }
        for case, suffix in expect.items():
            with self.subTest(case=case):
                path = _MX / "configs" / f"comp_tdm_scheduled_{case}_gfx1250.json"
                cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp4")
                self.assertEqual(len(cfgs), 1)
                self.assertTrue(cfgs[0].name.endswith(suffix), cfgs[0].name)


class TestFp6(unittest.TestCase):
    def test_codegen(self):
        # 256x256x512 does not fit FP6 in LDS; 128x128x512 does.
        fp6_tile = {**TILE, "tile_m": 128, "tile_n": 128, "warp_tile_m": 16}
        fp6 = {"datatype": "fp6", "tile_config": fp6_tile}
        name = codegen.kernel_name(_cfg(c_datatype="bf16", **fp6))
        self.assertTrue(name.startswith("mx_gemm_fp6_rcr_comp_tdm_scheduled_"), name)
        self.assertTrue(name.endswith("_cbf16_c4x4"), name)
        with tempfile.TemporaryDirectory() as out:
            header = codegen.generate_kernel(Path(out), _cfg(**fp6)).read_text()
        self.assertIn("using ADataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using BDataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using CDataType = ck_tile::fp16_t;", header)
        # FP6 has no 32x16 atom, and the other MX pipelines do not take it.
        with self.assertRaisesRegex(ValueError, "mma"):
            codegen.kernel_name(
                _cfg(datatype="fp6", tile_config={**fp6_tile, "warp_tile_m": 32})
            )
        with self.assertRaisesRegex(
            ValueError, "fp6 runs on comp_tdm, comp_tdm_v2, comp_tdm_scheduled only"
        ):
            codegen.kernel_name(_cfg(pipeline="comp_async", **fp6))
        path = _MX / "configs" / "bridge_ci_config_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        self.assertTrue(cfgs)
        self.assertEqual(
            {c.pipeline for c in cfgs},
            {"comp_tdm", "comp_tdm_v2", "comp_tdm_scheduled"},
        )

    def test_instance_configs(self):
        # Example 56's FP6 instances: their policy and traits, with a bf16 C.
        expect = {
            "sm_fp6": (
                "64x128x512_2x2x1_16x16x128_cbf16_c4x4_pf2_hplrnone_lsi0_lb3_noedge",
                "<2, true, false, false, 3>",
                "<false, false, false, false, false, 0>",
            ),
            "mab_fp6": (
                "256x16x512_4x1x1_16x16x128_cbf16_c1x2_pf0_lp0_hplrnone_noedge",
                "<0, false, false, true>",
                "<false, false, false, false, false, 0>",
            ),
            "mab_fp6_t128_lb3": (
                "128x16x512_4x1x1_16x16x128_cbf16_c1x2_pf0_lp0_hplrnone_lsi0_lb3_noedge",
                "<0, false, false, false, 3>",
                "<false, false, false, false, false, 0>",
            ),
            "mab_fp6_wide": (
                "256x16x512_4x1x1_16x16x128_cbf16_c1x2_pf0_lp0_hplrnone_noedge_widea",
                "<0, false, false, true>",
                "<false, false, true, false, false, 0>",
            ),
            "med_fp6": (
                "128x128x512_2x2x1_16x16x128_cbf16_c2x4_hplrnone_lsi0_lb3_noedge",
                "<4, true, false, false, 3>",
                "<false, false, false, false, false, 0>",
            ),
            "maf_fp6": (
                "256x128x512_2x2x1_16x16x128_cbf16_c4x4_noedge",
                "<4, true, true, true>",
                "<false, false, false, false, false, 0>",
            ),
        }
        for case, (suffix, policy, traits) in expect.items():
            with self.subTest(case=case):
                path = _MX / "configs" / f"comp_tdm_scheduled_{case}_gfx1250.json"
                cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype="bf16")
                self.assertEqual(len(cfgs), 1)
                self.assertTrue(cfgs[0].name.endswith(suffix), cfgs[0].name)
                with tempfile.TemporaryDirectory() as out:
                    header = codegen.generate_kernel(
                        Path(out), cfgs[0].to_codegen_config()
                    ).read_text()
                self.assertIn(f"CompTDMScheduledPolicy{policy};", header)
                self.assertIn(f"MxTdmScheduledGemmTraits{traits};", header)
                self.assertIn("using CDataType = ck_tile::bf16_t;", header)

    def test_tuning_config(self):
        path = _MX / "configs" / "comp_tdm_scheduled_fp6_tuning_gfx1250.json"
        tuning_config = json.loads(path.read_text())["tuning_config"]
        self.assertEqual(
            set(tuning_config), {*sched.TUNING_DEFAULTS, *sched.SHAPE_DEFAULTS}
        )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        self.assertTrue(cfgs)
        self.assertEqual(
            {(c.datatype, c.pipeline) for c in cfgs}, {("fp6", "comp_tdm_scheduled")}
        )
        # Every value listed survives the rules on some tile.
        for key, entry in tuning_config.items():
            with self.subTest(key=key):
                want = {sched.normalize_tuning({key: v})[key] for v in entry["values"]}
                self.assertEqual({c.tuning[key] for c in cfgs}, want)
        problems = json.loads(
            (_MX / "configs" / "comp_tdm_scheduled_fp6_problems.json").read_text()
        )["problems"]
        self.assertEqual(len(problems), 6)
        for p in problems:
            self.assertEqual(set(p), {"M", "N", "K"})
            self.assertEqual(p["K"] % mx.FP6_PACK_K, 0)

    def test_k_tails_config(self):
        # The FP6 K-tail sweep: every listed value survives, every tail_steps value among them,
        # the clusters are one M tile high, and each M below or past a tile with each K tail and
        # K below tile_k has kernels with the scales in LDS and with register scales that run it
        # as given (the spec at the problem, its tail_steps the instance's).
        path = _MX / "configs" / "comp_tdm_scheduled_fp6_k_tails_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype="bf16")
        self.assertTrue(cfgs)
        self.assertEqual({c.tuning["tail_steps"] for c in cfgs}, {0, 1, 2, 3})
        # Every value listed survives the rules on some tile (register_scales true included), and
        # kernels with the scales in LDS and with register scales take every tail_steps value.
        tuning_config = json.loads(path.read_text())["tuning_config"]
        for key, entry in tuning_config.items():
            with self.subTest(key=key):
                want = {sched.normalize_tuning({key: v})[key] for v in entry["values"]}
                self.assertEqual({c.tuning[key] for c in cfgs}, want)
        self.assertEqual(
            {(c.tuning["register_scales"], c.tuning["tail_steps"]) for c in cfgs},
            set(itertools.product((False, True), range(4))),
        )
        self.assertEqual({c.tuning["cluster_dim"][1] for c in cfgs}, {1})
        instances = [({k: getattr(c, k) for k in TILE}, c.tuning) for c in cfgs]
        for M, K in itertools.product((1, 100, 512), (16, 48, 112, 400, 528, 1840)):
            with self.subTest(M=M, K=K):
                # Kernels with the scales in LDS and kernels with register scales.
                takes = {False: 0, True: 0}
                for tile, tuning in instances:
                    spec = sched.spec_from_tile(
                        tile, tuning, "fp6", "fp6", "bf16", M=M, N=2048, K=K
                    )
                    if (
                        spec.validate(check_shape=True) == "ok"
                        and spec.tail_steps == tuning["tail_steps"]
                    ):
                        takes[tuning["register_scales"]] += 1
                self.assertTrue(all(takes.values()), takes)

    def test_sreg_edges_config(self):
        # The register-scale edge config: FP6 64x64x128 4x1 (1 x 4 repeats, two B scale words per
        # lane with register_scales) at every combination of the scale placement, edge_m, edge_n
        # and 2 or 3 LDS buffers: 16 kernels.
        path = _MX / "configs" / "comp_tdm_scheduled_fp6_sreg_edges_gfx1250.json"
        tuning_config = json.loads(path.read_text())["tuning_config"]
        self.assertEqual(
            set(tuning_config), {*sched.TUNING_DEFAULTS, *sched.SHAPE_DEFAULTS}
        )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype="bf16")
        keys = ("register_scales", "edge_m", "edge_n", "lds_buffers")
        self.assertEqual(len(cfgs), 16)
        self.assertEqual(
            {tuple(c.tuning[k] for k in keys) for c in cfgs},
            set(itertools.product((False, True), (False, True), (False, True), (2, 3))),
        )
        for c in cfgs:
            with self.subTest(name=c.name):
                tile = {k: getattr(c, k) for k in TILE}
                spec = sched.spec_from_tile(tile, c.tuning, "fp6", "fp6", "bf16")
                self.assertEqual((spec.wave_repeat_m, spec.wave_repeat_n), (1, 4))
                self.assertEqual(spec.uses_register_scales, c.tuning["register_scales"])

    def test_codec(self):
        # Every E2M3 value round-trips; value k of a row sits at bits 6k..6k+5 of its bytes.
        values = mx._FP6_E2M3_VALUES
        self.assertEqual(values[0x07].item(), 0.875)
        self.assertEqual(values[0x08].item(), 1.0)
        self.assertEqual(values[0x1F].item(), 7.5)
        self.assertEqual(values[0x3F].item(), -7.5)
        row = np.array([v for c, v in enumerate(values) if c != 0x20], np.float32)
        row = np.concatenate([row, row[:1]])  # 64 values: four whole packs
        packed = mx.quantize_fp6_packed(row[None, :])
        self.assertEqual(packed.shape, (1, 48))
        self.assertTrue(np.array_equal(mx.dequantize_fp6_packed(packed, 64)[0], row))
        codes = list(range(1, 17))
        bits = sum(c << (6 * k) for k, c in enumerate(codes))
        packed = mx.quantize_fp6_packed(values[codes][None, :])
        self.assertEqual(packed[0].tobytes(), bits.to_bytes(12, "little"))

    def test_k_rules_and_reference(self):
        self.assertEqual(mx.k_multiple("fp6"), 16)
        prob = mx.MxGemmProblem(2, 3, 48, k_multiple=16)
        self.assertEqual(prob.scale_k, 2)
        for K, multiple in ((40, 16), (48, 32)):
            with self.subTest(K=K), self.assertRaises(ValueError):
                mx.MxGemmProblem(2, 3, K, k_multiple=multiple)
        # The last scale group covers the 16 values left: 32 x 1 + 16 x (2 x 2) = 96.
        a = np.ones((2, 48), np.float32)
        b = np.ones((48, 3), np.float32)
        sa = np.array([[127, 128]] * 2, np.uint8)
        sb = np.array([[127, 128]] * 3, np.uint8)
        c = mx.mx_gemm_reference(a, b, sa, sb, prob, c_dtype="bf16")
        self.assertTrue(np.all(c == 96.0), c)

    def test_runner_inputs(self):
        runner = mx.GpuMxGemmRunner.__new__(mx.GpuMxGemmRunner)
        runner.dtype, runner.c_dtype = "fp6", "bf16"
        prob = mx.MxGemmProblem(32, 16, 80, k_multiple=16)
        a_deq, b_deq, a, b, sa, sb = runner.make_inputs(prob, seed=3)
        self.assertEqual((a.shape, b.shape), ((32, 60), (16, 60)))
        self.assertEqual((sa.shape, sb.shape), ((32, 3), (16, 3)))
        self.assertTrue(np.array_equal(mx.dequantize_fp6_packed(a, 80), a_deq))
        self.assertTrue(np.array_equal(mx.dequantize_fp6_packed(b, 80), b_deq.T))


class TestCompileFlags(unittest.TestCase):
    def test_sched_flags_only_for_comp_tdm_scheduled(self):
        flags = mx._MX_TDM_SCHEDULED_FLAGS
        for pipeline, expect in (("comp_tdm_scheduled", True), ("comp_tdm", False)):
            run_result = mock.Mock(returncode=0, stderr="")
            with mock.patch.object(mx, "_mx_codegen_flags", return_value=()):
                with mock.patch.object(
                    mx.subprocess, "run", return_value=run_result
                ) as run:
                    self.assertTrue(
                        mx._compile_kernel(
                            Path("k.hpp"), Path("k.so"), "gfx1250", pipeline
                        )
                    )
            cmd = run.call_args.args[0]
            for flag in flags[1::2]:
                self.assertEqual(flag in cmd, expect, (pipeline, flag))


if __name__ == "__main__":
    unittest.main()
