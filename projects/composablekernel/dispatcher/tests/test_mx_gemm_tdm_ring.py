#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of comp_tdm_ring in tile_engine and the dispatcher.

The Python rules (one case per reason) and their parity rows with the C++ policy and pipeline,
the LDS layout, the tuning, the dispatcher codegen, configuration validation and kernel names,
the sweep configurations, the sweep driver's choice of problems per kernel, and that the
tile_engine CMake builder rejects the pipeline (it runs through the dispatcher). No GPU or hipcc
is required.
"""

import contextlib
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
_CONFIGS = _MX / "configs"
_HOST_TEST = _CK / "test" / "ck_tile" / "gemm_mx" / "tdm_ring"
_POLICY_HPP = (
    _CK
    / "include"
    / "ck_tile"
    / "ops"
    / "gemm"
    / "pipeline"
    / "mx_gemm_pipeline_ag_bg_cr_comp_tdm_ring_policy.hpp"
)
for _p in (_DISP / "python", _DISP / "codegen", _GEMM, _MX, _HOST_TEST):
    sys.path.insert(0, str(_p))

import gemm_validation_utils as vu  # noqa: E402
import mx_gemm_utils as mx  # noqa: E402
import parity_cases  # noqa: E402
import unified_mx_gemm_codegen as codegen  # noqa: E402

ring = vu.load_mx_tdm_ring()
BUILDER = _MX / "mx_gemm_instance_builder.py"
TILE = {
    "tile_m": 256,
    "tile_n": 256,
    "tile_k": 256,
    "warp_m": 2,
    "warp_n": 2,
    "warp_k": 1,
    "warp_tile_m": 16,
    "warp_tile_n": 16,
    "warp_tile_k": 128,
}
BASE = (
    "mx_gemm_fp6_rcr_comp_tdm_ring_tdm_intrawave_False_False_False_False_"
    "256x256x256_2x2x1_16x16x128"
)
#: The FP6 problems of the tuning work: 256 x 2048 x 2048, the two MAB, 2048 x 2048 x 65536 and
#: the two MAF.
FP6_PROBLEMS = [
    {"M": 256, "N": 2048, "K": 2048},
    {"M": 49152, "N": 16, "K": 32768},
    {"M": 65536, "N": 16, "K": 65536},
    {"M": 2048, "N": 2048, "K": 65536},
    {"M": 3072, "N": 4096, "K": 65536},
    {"M": 4096, "N": 4096, "K": 65536},
]
#: The tile pipeline's FP6 kernels for compute-bound and memory-bound problems.
FP6_COMP = _CONFIGS / "comp_tdm_scheduled_fp6_comp_gfx1250.json"
FP6_MEM = _CONFIGS / "comp_tdm_scheduled_fp6_mem_gfx1250.json"


def _ring_config(clusters=((4, 4),)):
    """A comp_tdm_ring sweep JSON of the 256 x 256 x 256 tile with GL2 prefetch distance 4 and no
    shape traits on the given clusters (example 56's MAF instance is 4 x 4)."""
    return {
        "tile_config": {key: {"values": [value]} for key, value in TILE.items()},
        "trait_config": {
            "pipeline": {"values": ["comp_tdm_ring"]},
            "scheduler": {"values": ["intrawave"]},
            "epilogue": {"values": ["tdm"]},
            "pad_m": {"values": [False]},
            "pad_n": {"values": [False]},
            "pad_k": {"values": [False]},
            "persistent": {"values": [False]},
        },
        "tuning_config": {
            "cluster_dim": {"values": [list(c) for c in clusters]},
            "gl2_prefetch_distance": {"values": [4]},
            "tail_steps": {"values": [0]},
            "wide_a": {"values": [False]},
            "wide_b": {"values": [False]},
            "wide_d": {"values": [False]},
        },
        "k_block_per_cu": 1,
    }


def _write_ring_config(directory, clusters=((4, 4),)):
    """_ring_config(clusters) written to directory/ring.json; its path."""
    path = Path(directory) / "ring.json"
    path.write_text(json.dumps(_ring_config(clusters)))
    return path


def _spec(tile=None, tuning=None, out="bf16", mnk=(0, 0, 0), **kw):
    return ring.spec_from_tile(
        {**TILE, **(tile or {})},
        tuning,
        out_dtype=out,
        M=mnk[0],
        N=mnk[1],
        K=mnk[2],
        **kw,
    )


class TestRules(unittest.TestCase):
    def test_instance_reasons(self):
        # One instance per rule of the policy's GetReason, in its order, then the tuning's limits.
        for kw, reason in (
            ({}, "ok"),
            ({"tile": {"tile_m": 128}}, "ok"),
            ({"tile": {"tile_n": 128}, "out": "fp16"}, "ok"),
            ({"out": "fp8e4m3"}, "ok"),
            ({"a_dtype": "fp8"}, "dtype"),
            ({"a_dtype": "fp4"}, "dtype"),
            ({"b_dtype": "fp4"}, "dtype"),
            ({"out": "fp32"}, "out_dtype"),
            ({"tile": {"tile_n": 64}}, "tile"),
            ({"tile": {"tile_m": 512}}, "tile"),
            ({"tile": {"tile_k": 512}}, "tile"),
            ({"tile": {"tile_k": 128}}, "tile"),
            ({"tile": {"warp_m": 4, "warp_n": 1}}, "wave_group"),
            ({"tile": {"warp_k": 2}}, "wave_group"),
            ({"tile": {"warp_tile_m": 32}}, "mma"),
            ({"tile": {"warp_tile_k": 64}}, "mma"),
            ({"tuning": {"tail_steps": 2}}, "traits"),
            ({"scheduler": "interwave"}, "scheduler"),
            ({"tuning": {"gl2_prefetch_distance": -1}}, "gl2_distance"),
            ({"tuning": {"gl2_prefetch_distance": 9}}, "gl2_distance"),
            ({"tuning": {"cluster_dim": (1, 0)}}, "cluster_dim"),
            ({"tuning": {"cluster_dim": (8, 4)}}, "cluster_size"),
            ({"tuning": {"cluster_dim": (2, 2, 2)}}, "cluster_size"),
        ):
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                spec = _spec(**kw)
                self.assertEqual(ring.validate_instance(spec, kw.get("tuning")), reason)
        # Every GL2 prefetch distance of 0 to 8 and every cluster of up to 16 workgroups.
        for gl2 in range(9):
            self.assertEqual(
                _spec(tuning={"gl2_prefetch_distance": gl2}).validate(False), "ok"
            )
        for cx, cy in itertools.product(range(1, 17), repeat=2):
            want = "ok" if cx * cy <= 16 else "cluster_size"
            got = _spec(tuning={"cluster_dim": (cx, cy)}).validate(False)
            self.assertEqual(got, want, (cx, cy))

    def test_shape_reasons(self):
        # One problem per rule of the pipeline's GetUnsupportedReason, in its order.
        c1 = {"cluster_dim": (1, 1)}
        tail = {**c1, "tail_steps": 1}
        for tuning, mnk, reason in (
            ({}, (3072, 4096, 65536), "ok"),
            ({}, (4096, 4096, 65536), "ok"),
            ({"cluster_dim": (2, 4)}, (2048, 2048, 65536), "ok"),
            (c1, (256, 256, 2048), "ok"),
            (c1, (0, 256, 2048), "shape"),
            (c1, (256, 0, 2048), "shape"),
            (c1, (256, 256, 0), "shape"),
            (c1, (256, 256, -2048), "shape"),
            (c1, (250, 256, 2048), "m_tile"),
            (c1, (256, 384, 2048), "n_tile"),
            (c1, (256, 256, 2048 + 128), "k_period"),
            (c1, (256, 256, 16), "k_period"),
            (tail, (256, 256, 16), "ok"),
            (tail, (256, 256, 2048 + 16), "ok"),
            (tail, (256, 256, 2048 + 8), "k_multiple"),
            # M not a multiple of the tile comes first.
            (tail, (250, 256, 2048 + 8), "m_tile"),
            ({}, (512, 512, 2048), "cluster_grid"),
            ({}, (1024, 512, 2048), "cluster_grid"),
            ({}, (512, 1024, 2048), "cluster_grid"),
            (c1, (11008, 256, 2048 * 127), "ok"),
            (c1, (11008, 256, 2048 * 128), "wide_a"),
            (c1, (256, 11008, 2048 * 128), "wide_b"),
            (c1, (32768, 33024, 2048), "ok"),
            (c1, (46592, 46592, 2048), "wide_d"),
            ({**c1, "wide_a": True}, (262144, 256, 2048 * 140), "scale_span"),
        ):
            with self.subTest(tuning=tuning, mnk=mnk):
                self.assertEqual(_spec(tuning=tuning, mnk=mnk).validate(), reason)

    def test_traits_lift_rules(self):
        c1 = {"cluster_dim": (1, 1)}
        for tuning, mnk in (
            ({**c1, "wide_a": True}, (11008, 256, 2048 * 128)),
            ({**c1, "wide_b": True}, (256, 11008, 2048 * 128)),
            ({**c1, "wide_d": True}, (46592, 46592, 2048)),
            ({**c1, "wide": True}, (65536, 256, 2048 * 128)),
            ({**c1, "tail_steps": 1}, (256, 256, 4096)),
        ):
            with self.subTest(tuning=tuning, mnk=mnk):
                self.assertEqual(_spec(tuning=tuning, mnk=mnk).validate(), "ok")
        # E's offsets are in elements, whatever its type: exactly 2^31 of them run.
        self.assertEqual(
            _spec(tuning=c1, out="fp8e4m3", mnk=(46592, 46592, 2048)).validate(),
            "wide_d",
        )
        self.assertEqual(_spec(tuning=c1, mnk=(32768, 65536, 2048)).validate(), "ok")
        # A wide instance takes only the operands it widens.
        self.assertEqual(
            _spec(
                tuning={**c1, "wide_a": True}, mnk=(256, 11008, 2048 * 128)
            ).validate(),
            "wide_b",
        )


class TestLayout(unittest.TestCase):
    """The Python half of the host test's Layout (test_mx_gemm_tdm_ring_host.cpp)."""

    def test_tiles(self):
        big = ring.make_layout(256, 256)
        self.assertEqual(big.group_bytes, (8 * 512 + 16, 8 * 512 + 16))
        self.assertEqual(big.scale_step_bytes, (544, 544))
        self.assertEqual(big.lds_bytes, 297984)
        wide = ring.make_layout(256, 128)
        self.assertEqual(wide.group_bytes[1], 4 * 512 + 16)
        self.assertEqual(wide.scale_step_bytes[1], 272)
        self.assertEqual(wide.part_rows, (128, 64))
        self.assertLessEqual(
            2 * ring.make_layout(128, 128).lds_bytes, ring.LDS_CAPACITY_BYTES
        )
        for tile_m, tile_n in itertools.product(ring.TILE_MN, repeat=2):
            with self.subTest(tile_m=tile_m, tile_n=tile_n):
                self.assertLessEqual(
                    ring.make_layout(tile_m, tile_n).lds_bytes, ring.LDS_CAPACITY_BYTES
                )


class TestTuning(unittest.TestCase):
    def test_keys(self):
        with self.assertRaisesRegex(ValueError, "unknown comp_tdm_ring tuning keys"):
            ring.normalize_tuning({"lds_buffers": 2})
        # The ring has no edge paths, so it takes no edge keys.
        for key in ("edge", "edge_m", "edge_n"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ring.normalize_tuning({key: False})
        t = ring.normalize_tuning({"cluster_dim": [2, 4], "wide": True, "wide_b": 0})
        self.assertEqual(t["cluster_dim"], (2, 4, 1))
        self.assertEqual(
            [t[k] for k in ("wide_a", "wide_b", "wide_d")], [True, False, True]
        )
        self.assertNotIn("wide", t)
        with self.assertRaisesRegex(ValueError, "give one or the other"):
            ring.normalize_tuning({**ring.normalize_tuning({}), "wide": True})
        self.assertTrue(ring.is_default_tuning(None))
        self.assertTrue(ring.is_default_tuning({"cluster_dim": [4, 4]}))
        self.assertFalse(ring.is_default_tuning({"tail_steps": 1}))

    def test_integers(self):
        self.assertEqual(ring.normalize_tuning({"tail_steps": 1.0})["tail_steps"], 1)
        for key, value in (
            ("tail_steps", 0.5),
            ("tail_steps", True),
            ("tail_steps", -1),
            ("gl2_prefetch_distance", "4"),
            ("gl2_prefetch_distance", 2.5),
        ):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                ring.normalize_tuning({key: value})

    def test_names_and_spelling(self):
        for tuning, suffix, policy, traits in (
            ({}, "_c4x4", "<4>", "<false, false, false, false>"),
            (
                {"cluster_dim": (2, 4), "gl2_prefetch_distance": 2},
                "_c2x4_pf2",
                "<2>",
                "<false, false, false, false>",
            ),
            (
                {"tail_steps": 1},
                "_c4x4_tail",
                "<4>",
                "<false, false, false, true>",
            ),
            (
                {"wide": True},
                "_c4x4_wide",
                "<4>",
                "<true, true, true, false>",
            ),
            (
                {"wide_a": True},
                "_c4x4_widea",
                "<4>",
                "<true, false, false, false>",
            ),
            (
                {"tail_steps": 1, "wide_b": True, "wide_d": True},
                "_c4x4_tail_widebd",
                "<4>",
                "<false, true, true, true>",
            ),
        ):
            with self.subTest(tuning=tuning):
                spec = _spec(tuning=tuning)
                self.assertEqual(ring.instance_name_suffix(spec, tuning), suffix)
                self.assertEqual(
                    ring.cpp_policy_type(tuning),
                    f"ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy{policy}",
                )
                self.assertEqual(
                    ring.cpp_kernel_traits(spec, tuning),
                    f"ck_tile::MxTdmRingGemmTraits{traits}",
                )
        # The alias takes a K tail flag: no TailSteps of 2.
        with self.assertRaisesRegex(ValueError, "tail_steps is 0 or 1"):
            ring.cpp_kernel_traits(_spec(tuning={"tail_steps": 2}))
        self.assertEqual(
            ring.cpp_cluster_sequence({"cluster_dim": (2, 4)}),
            "ck_tile::sequence<4, 2, 1>",
        )

    def test_expand(self):
        tunings = ring.expand_tuning_config(
            {"cluster_dim": {"values": [[4, 4], [2, 4]]}, "tail_steps": [0, 1]}
        )
        self.assertEqual(len(tunings), 4)
        self.assertEqual(
            {(t["cluster_dim"], t["tail_steps"]) for t in tunings},
            {((4, 4, 1), 0), ((4, 4, 1), 1), ((2, 4, 1), 0), ((2, 4, 1), 1)},
        )
        with self.assertRaises(ValueError):
            ring.expand_tuning_config({"tail_steps": {"values": []}})


class TestParity(unittest.TestCase):
    """The Python half of parity_cases.py; test_mx_gemm_tdm_ring_host.cpp checks the C++ half."""

    def test_rows(self):
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(parity_cases.python_reason(row), row["reason"])

    def test_render_inc(self):
        # CMake generates the C++ half at build time: one check per row.
        inc = parity_cases.render_inc()
        names = [row["name"] for row in parity_cases.PARITY_CASES]
        self.assertEqual(len(set(names)), len(names))
        for row in parity_cases.PARITY_CASES:
            with self.subTest(row=row["name"]):
                self.assertEqual(inc.count(f'("{row["name"]}", '), 1)
                self.assertIn(f'"{row["reason"]}");', inc)
        self.assertIn("ck_tile::GemmPipelineScheduler::Interwave>", inc)

    def test_every_reason_covered(self):
        rows = {row["reason"] for row in parity_cases.PARITY_CASES}
        unreachable = set(parity_cases.HOST_UNREACHABLE)
        self.assertFalse(rows & unreachable)
        self.assertEqual(rows | unreachable, set(ring.REASONS))

    def test_unreachable_reasons_are_unreachable(self):
        # Every FP6 tile the ring's rules name (tile_m and tile_n 16 to 512, tile_k 128 to 512) with
        # its wave group and atom: lds_capacity never comes back.
        sizes = (16, 32, 64, 128, 256, 512)
        for tile_m, tile_n, tile_k in itertools.product(sizes, sizes, (128, 256, 512)):
            reason = _spec(
                tile={"tile_m": tile_m, "tile_n": tile_n, "tile_k": tile_k}
            ).validate(False)
            self.assertNotIn(reason, parity_cases.HOST_UNREACHABLE)

    def test_problem_rows_sit_on_valid_instances(self):
        # check_problem instantiates the pipeline, whose static_assert needs the policy's
        # GetReason to be Ok.
        for row in parity_cases.PARITY_CASES:
            if row["mnk"] == (0, 0, 0):
                continue
            with self.subTest(row=row["name"]):
                spec = parity_cases.row_spec(row)
                self.assertEqual(ring.validate_instance(spec, row["tuning"]), "ok")

    def test_enum_matches_reasons(self):
        text = _POLICY_HPP.read_text()
        enum = re.search(r"enum class MxTdmRingReason : int\s*\{(.*?)\};", text, re.S)
        names = re.findall(r"\b([A-Z]\w*)\b", enum.group(1))
        start = text.index("mx_tdm_ring_reason_code(MxTdmRingReason r)")
        end = text.index("mx_tdm_ring_reason_message(MxTdmRingReason r)")
        cases = re.findall(
            r'case MxTdmRingReason::(\w+): return "(\w+)";', text[start:end]
        )
        self.assertEqual([name for name, _ in cases], names)
        self.assertEqual(tuple(code for _, code in cases), ring.REASONS)


class TestValidationUtils(unittest.TestCase):
    def test_registered_for_gfx1250_only(self):
        self.assertIn("comp_tdm_ring", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx1250"])
        self.assertNotIn("comp_tdm_ring", vu.GEMM_MX_PIPELINES_BY_ARCH["gfx950"])
        self.assertIn(
            "gfx1250",
            vu.mx_tdm_ring_reject_reason(
                *TILE.values(), "fp6", "fp6", "fp16", "gfx950"
            ),
        )

    def test_reject_reason(self):
        def reason(*types, tuning=None, **tile):
            return vu.mx_tdm_ring_reject_reason(
                *{**TILE, **tile}.values(), *types, "gfx1250", tuning
            )

        self.assertEqual(reason("fp6", "fp6", "bf16"), "")
        self.assertEqual(reason("fp6", "fp6", "fp8"), "")
        self.assertIn("dtype", reason("fp4", "fp4", "fp16"))
        self.assertIn("does not support", reason("fp6", "fp6", "fp32"))
        self.assertIn("tile", reason("fp6", "fp6", "bf16", tile_k=512))
        self.assertIn("traits", reason("fp6", "fp6", "bf16", tuning={"tail_steps": 2}))
        self.assertIn("unknown", reason("fp6", "fp6", "bf16", tuning={"edge": False}))

    def test_traits(self):
        ok = vu.is_trait_combination_valid
        args = ("mx_gemm", "rcr")
        self.assertTrue(
            ok("comp_tdm_ring", "tdm", "intrawave", False, *args, False, False, False)
        )
        for combo in (
            ("cshuffle", "intrawave", False, False),
            ("tdm", "interwave", False, False),
            ("tdm", "intrawave", True, False),
            ("tdm", "intrawave", False, True),
        ):
            epilogue, scheduler, persistent, pad = combo
            with self.subTest(combo=combo):
                self.assertFalse(
                    ok(
                        "comp_tdm_ring",
                        epilogue,
                        scheduler,
                        persistent,
                        *args,
                        pad,
                        pad,
                        False,
                    )
                )

    def test_tiles(self):
        def valid(dtype="fp6", **tile):
            dims = [{**TILE, **tile}[k] for k in TILE]
            return vu.is_tile_config_valid(
                *dims,
                dtype,
                dtype,
                "fp16",
                "comp_tdm_ring",
                "rcr",
                "gfx1250",
                "mx_gemm",
            )

        self.assertTrue(valid())
        self.assertTrue(valid(tile_m=128, tile_n=128))
        self.assertFalse(valid(dtype="fp4"))
        self.assertFalse(valid(tile_n=64))
        self.assertFalse(valid(tile_k=512))
        self.assertFalse(valid(warp_m=4, warp_n=1))
        self.assertFalse(valid(warp_tile_m=32))


class TestTileEngine(unittest.TestCase):
    def test_builder_rejects_comp_tdm_ring(self):
        with tempfile.TemporaryDirectory() as cfg_dir, tempfile.TemporaryDirectory() as tmp:
            config = _write_ring_config(cfg_dir)
            result = subprocess.run(
                [
                    sys.executable,
                    str(BUILDER),
                    "--working_path",
                    tmp,
                    "--datatype",
                    "fp8",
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
            self.assertIn("comp_tdm_ring runs through the dispatcher", result.stderr)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_one_tuning_config_per_tuned_pipeline(self):
        # A tuning_config's keys are those of one pipeline: with both tuned pipelines listed, the
        # enumeration refuses it; without a tuning_config both take their defaults.
        config = _ring_config()
        config["tile_config"]["tile_k"] = {"values": [256, 512]}
        config["trait_config"]["pipeline"]["values"] = [
            "comp_tdm_scheduled",
            "comp_tdm_ring",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "both.json"
            path.write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "give each its own config"):
                mx.expand_mx_sweep(path, "gfx1250", "fp6")
            del config["tuning_config"]
            path.write_text(json.dumps(config))
            cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        self.assertEqual(
            sorted((c.pipeline, c.tile_k) for c in cfgs),
            [("comp_tdm_ring", 256), ("comp_tdm_scheduled", 256)],
        )

    def test_ring_takes_fp6_only(self):
        reason = codegen.mx_datatype_pipeline_reject_reason
        self.assertEqual(reason("comp_tdm_ring", "fp6"), "")
        self.assertEqual(reason("comp_tdm_scheduled", "fp6"), "")
        self.assertEqual(reason("comp_tdm_ring", "fp4"), "comp_tdm_ring runs fp6 only")
        self.assertEqual(
            reason("comp_async", "fp6"),
            "fp6 runs on comp_tdm, comp_tdm_v2, comp_tdm_scheduled, comp_tdm_ring only",
        )
        for dtype in ("fp4", "fp8"):
            cfgs = mx.expand_mx_sweep(
                _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json", "gfx1250", dtype
            )
            self.assertEqual(cfgs, [], dtype)


def _cfg(**extra):
    return {
        "datatype": "fp6",
        "layout": "rcr",
        "gpu_target": "gfx1250",
        "pipeline": "comp_tdm_ring",
        "tile_config": dict(TILE),
        **extra,
    }


def _kernel_config(**extra):
    return mx.MxGemmKernelConfig(
        datatype="fp6", gpu_target="gfx1250", pipeline="comp_tdm_ring", **TILE, **extra
    )


class TestDispatcher(unittest.TestCase):
    def test_names(self):
        self.assertEqual(codegen.kernel_name(_cfg()), BASE + "_c4x4")
        self.assertEqual(
            codegen.kernel_name(
                _cfg(c_datatype="bf16", cluster_dim=[2, 4], gl2_prefetch_distance=2)
            ),
            BASE + "_cbf16_c2x4_pf2",
        )
        self.assertEqual(
            codegen.kernel_name(_cfg(tail_steps=1, wide_a=True)),
            BASE + "_c4x4_tail_widea",
        )

    def test_rejects(self):
        for cfg, pattern in (
            (_cfg(datatype="fp4"), "comp_tdm_ring runs fp6 only"),
            (_cfg(lds_buffers=3), "unknown comp_tdm_ring tuning keys"),
            (_cfg(edge=False), "unknown comp_tdm_ring tuning keys"),
            (_cfg(tail_steps=2), "traits"),
            (_cfg(cluster_dim=[8, 4]), "cluster_size"),
            (_cfg(pad_m=True), "takes no padding"),
            (_cfg(epilogue="cshuffle"), "epilogue"),
            (_cfg(gpu_target="gfx950"), "gfx950"),
            (_cfg(c_datatype="fp32"), "c_datatype must be one of"),
            (_cfg(tile_config={**TILE, "tile_k": 512}), "tile"),
            (_cfg(tile_config={**TILE, "tile_n": 64}), "tile"),
            (
                _cfg(pipeline="comp_tdm", datatype="fp4", cluster_dim=[2, 2]),
                "only for comp_tdm_scheduled and comp_tdm_ring",
            ),
        ):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(
                ValueError, pattern
            ):
                codegen.kernel_name(cfg)

    def test_header(self):
        cfg = _cfg(
            c_datatype="bf16",
            cluster_dim=[2, 4],
            tail_steps=1,
            wide=True,
            tile_config={**TILE, "tile_n": 128},
        )
        with tempfile.TemporaryDirectory() as out:
            path = codegen.generate_kernel(Path(out), cfg)
            header = path.read_text()
        self.assertTrue(
            path.name.endswith("_256x128x256_2x2x1_16x16x128_cbf16_c2x4_tail_wide.hpp")
        )
        self.assertIn("_comp_tdm_ring_tdm_", path.name)
        self.assertIn("// comp_tdm_ring (MxGemmPipelineAgBgCrCompTDMRing)", header)
        self.assertIn("using Cluster = ck_tile::sequence<4, 2, 1>;", header)
        self.assertIn(
            "using Policy = ck_tile::MxGemmPipelineAgBgCrCompTDMRingPolicy<4>;", header
        )
        self.assertIn(
            "using Traits = ck_tile::MxTdmRingGemmTraits<true, true, true, true>;",
            header,
        )
        self.assertIn(
            "using Pipeline = ck_tile::MxGemmPipelineAgBgCrCompTDMRing<", header
        )
        self.assertIn("ck_tile::MxGemmTdmProblem<", header)
        self.assertIn("ck_tile::MxTdmStoreEpilogue<P>", header)
        self.assertIn("KMajorScales = true", header)
        self.assertIn("using ADataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using BDataType = ck_tile::pk_fp6x16_t;", header)
        self.assertIn("using CDataType = ck_tile::bf16_t;", header)

    def test_kernel_config(self):
        kcfg = _kernel_config(
            c_datatype="bf16", tuning={"cluster_dim": (2, 4), "wide": True}
        )
        cfg = kcfg.to_codegen_config()
        self.assertEqual(cfg["epilogue"], "tdm")
        self.assertEqual(cfg["cluster_dim"], [2, 4, 1])
        self.assertNotIn("lds_buffers", cfg)
        self.assertTrue(kcfg.is_valid())
        name = codegen.kernel_name(cfg)
        self.assertEqual(name, BASE + "_cbf16_c2x4_wide")
        # The local fallback name carries the same tuning suffix.
        self.assertTrue(kcfg._fallback_name().endswith("_cbf16_c2x4_wide"))
        # A key of comp_tdm_scheduled's tuning is not the ring's.
        typo = _kernel_config(tuning={"split_b_lds_read": False})
        self.assertFalse(typo.is_valid())
        with self.assertRaisesRegex(ValueError, "unknown comp_tdm_ring tuning keys"):
            typo.to_codegen_config()
        fp8 = mx.MxGemmKernelConfig(
            datatype="fp8", gpu_target="gfx1250", pipeline="comp_tdm_ring", **TILE
        )
        self.assertFalse(fp8.is_valid())

    def test_name_falls_back_per_tuning(self):
        failed = mock.Mock(returncode=1, stdout="", stderr="boom")
        with mock.patch.object(mx.subprocess, "run", return_value=failed):
            names = [
                _kernel_config(tuning={"cluster_dim": c}).name for c in ((1, 1), (2, 4))
            ]
        self.assertNotEqual(names[0], names[1])
        self.assertTrue(names[0].endswith("_16x16x128_c1x1"), names[0])
        self.assertTrue(names[1].endswith("_16x16x128_c2x4"), names[1])

    def test_problem_reason(self):
        maf = _kernel_config(c_datatype="bf16")
        self.assertEqual(maf.problem_reason(3072, 4096, 65536), "")
        self.assertEqual(maf.problem_reason(49152, 16, 32768), "n_tile")
        self.assertEqual(maf.problem_reason(256, 2048, 2048), "cluster_grid")
        self.assertEqual(maf.problem_reason(2048, 2048, 2048 + 16), "k_period")
        tail = _kernel_config(tuning={"cluster_dim": (1, 1), "tail_steps": 1})
        self.assertEqual(tail.problem_reason(256, 2048, 2048 + 16), "")
        # pad_k: at K padded with zeros to the smallest K the kernel's K rules take.
        self.assertEqual(maf.problem_reason(2048, 2048, 2048 + 16, pad_k=True), "")
        self.assertEqual(maf.problem_reason(256, 2048, 16, pad_k=True), "cluster_grid")
        self.assertEqual(
            maf.problem_reason(2048, 2048, (1 << 21) - 16, pad_k=True), "wide_a"
        )
        self.assertEqual(tail.problem_reason(256, 2048, 1008, pad_k=True), "")
        # The other pipelines' kernels check the problem when they run.
        sched = mx.MxGemmKernelConfig(
            datatype="fp6", gpu_target="gfx1250", pipeline="comp_tdm_scheduled", **TILE
        )
        self.assertEqual(sched.problem_reason(49152, 16, 32768), "")

    def test_compile_flags(self):
        run_result = mock.Mock(returncode=0, stderr="")
        with mock.patch.object(mx, "_mx_codegen_flags", return_value=()):
            with mock.patch.object(
                mx.subprocess, "run", return_value=run_result
            ) as run:
                self.assertTrue(
                    mx._compile_kernel(
                        Path("k.hpp"), Path("k.so"), "gfx1250", "comp_tdm_ring"
                    )
                )
        cmd = run.call_args.args[0]
        for flag in mx._MX_TDM_SCHEDULED_FLAGS[1::2]:
            self.assertIn(flag, cmd)


class TestConfigs(unittest.TestCase):
    def test_tuned_instance_in_tuning_config(self):
        # The tuning sweep holds example 56's ring instance (MAF), here with a bf16 C.
        path = _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6", c_datatype="bf16")
        [cfg] = [c for c in cfgs if c.name == BASE + "_cbf16_c4x4"]
        with tempfile.TemporaryDirectory() as out:
            header = codegen.generate_kernel(
                Path(out), cfg.to_codegen_config()
            ).read_text()
        self.assertIn("using Cluster = ck_tile::sequence<4, 4, 1>;", header)
        self.assertIn("CompTDMRingPolicy<4>;", header)
        self.assertIn("MxTdmRingGemmTraits<false, false, false, false>;", header)

    def test_tuning_config(self):
        path = _CONFIGS / "comp_tdm_ring_fp6_tuning_gfx1250.json"
        config = json.loads(path.read_text())
        tuning_config = config["tuning_config"]
        self.assertEqual(
            set(tuning_config), {*ring.TUNING_DEFAULTS, *ring.SHAPE_DEFAULTS}
        )
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        self.assertEqual(
            {(c.datatype, c.pipeline) for c in cfgs}, {("fp6", "comp_tdm_ring")}
        )
        # Every tile and every value listed survives the rules: the full product.
        tiles = {(c.tile_m, c.tile_n) for c in cfgs}
        self.assertEqual(tiles, set(itertools.product(ring.TILE_MN, repeat=2)))
        product = 1
        for entry in tuning_config.values():
            product *= len(entry["values"])
        self.assertEqual(len(cfgs), len(tiles) * product)
        for key, entry in tuning_config.items():
            with self.subTest(key=key):
                want = {ring.normalize_tuning({key: v})[key] for v in entry["values"]}
                self.assertEqual({c.tuning[key] for c in cfgs}, want)
        names = [c.name for c in cfgs]
        self.assertEqual(len(set(names)), len(names))

    def test_bridge_ci_config(self):
        path = _CONFIGS / "bridge_ci_config_gfx1250.json"
        cfgs = mx.expand_mx_sweep(path, "gfx1250", "fp6")
        ring_cfgs = [c for c in cfgs if c.pipeline == "comp_tdm_ring"]
        self.assertEqual(
            sorted((c.tile_m, c.tile_n) for c in ring_cfgs), [(128, 128), (128, 256)]
        )
        # The example problems each ring kernel runs.
        problems = json.loads((_CONFIGS / "example_problems.json").read_text())[
            "problems"
        ]
        for c in ring_cfgs:
            with self.subTest(name=c.name):
                self.assertTrue(
                    any(not c.problem_reason(p["M"], p["N"], p["K"]) for p in problems)
                )


class TestSweepDriver(unittest.TestCase):
    """mx_gemm_full_benchmark.py with the builds and the measurements replaced: the ring's
    kernels run beside the tile pipeline's on the problems the ring's rules take, and a ring
    kernel that runs none of the problems is not built."""

    @classmethod
    def setUpClass(cls):
        import mx_gemm_full_benchmark

        cls.drv = mx_gemm_full_benchmark
        cls._tmp = tempfile.TemporaryDirectory()
        cls.fp6_problems = Path(cls._tmp.name) / "fp6_problems.json"
        cls.fp6_problems.write_text(json.dumps({"problems": FP6_PROBLEMS}))
        # Two ring kernels: clusters 4 x 4 (example 56's MAF instance) and 2 x 4.
        cls.ring_config = _write_ring_config(cls._tmp.name, ((4, 4), (2, 4)))

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _main(self, *configs, problems=None, extra=()):
        drv = self.drv
        problems = problems or self.fp6_problems
        built, measured = [], {}

        def build(configs, **kwargs):
            built.extend(configs)
            return [Path(f"/nonexistent/{c.name}.so") for c in configs]

        def bench(problems, pairs, kernels, *args, **kwargs):
            measured.update(problems=problems, pairs=pairs, kernels=kernels)
            return {"measurements": 0, "failures": 0, "skipped": 0, "seconds": 0.0}

        argv = [
            "mx_gemm_full_benchmark.py",
            *map(str, configs),
            "--arch",
            "gfx1250",
            "--dtype",
            "fp6",
            "--c-dtype",
            "bf16",
            "--problems",
            str(problems),
            "--devices",
            "0,",
            *extra,
        ]
        with contextlib.ExitStack() as stack:
            for patch in (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(drv, "setup_multiple_mx_gemm_dispatchers", build),
                mock.patch.object(drv.gfb, "resolve_devices", return_value=["0"]),
                mock.patch.object(drv.gfb, "benchmark_on_devices", bench),
                mock.patch.object(drv.gfb, "print_summary"),
                mock.patch("builtins.print"),
            ):
                stack.enter_context(patch)
            rc = drv.main()
        return rc, built, measured

    def test_side_by_side(self):
        rc, built, measured = self._main(FP6_COMP, self.ring_config)
        self.assertEqual(rc, 0)
        pipelines = [c.pipeline for c in built]
        self.assertEqual(pipelines.count("comp_tdm_ring"), 2)
        self.assertGreater(pipelines.count("comp_tdm_scheduled"), 0)
        names = [cfg.name for cfg, _ in measured["kernels"]]
        shapes = [(p["M"], p["N"], p["K"]) for p in measured["problems"]]
        ran = {
            shape: {
                names[i].rsplit("_", 1)[-1] if "ring" in names[i] else "tile"
                for i in idx
            }
            for shape, idx in zip(shapes, measured["pairs"])
        }
        # MAF and 2048 x 2048 x 65536 on the tile kernels and both ring kernels (both clusters
        # divide their tile grids); 256 x 2048 x 2048 and the MAB shapes on the tile kernels
        # only: 256 x 2048 has one M tile, which neither cluster divides, and N 16 is not a whole
        # ring tile.
        self.assertEqual(ran[(3072, 4096, 65536)], {"tile", "c4x4", "c2x4"})
        self.assertEqual(ran[(4096, 4096, 65536)], {"tile", "c4x4", "c2x4"})
        self.assertEqual(ran[(2048, 2048, 65536)], {"tile", "c4x4", "c2x4"})
        self.assertEqual(ran[(256, 2048, 2048)], {"tile"})
        self.assertEqual(ran[(49152, 16, 32768)], {"tile"})
        self.assertEqual(ran[(65536, 16, 65536)], {"tile"})

    def test_pad_k(self):
        # A K that is not a multiple of the ring's period: the ring kernels run it only with
        # --pad-k kernel, which pads K to the period, and are not built otherwise.
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp) / "k.json"
            problems.write_text(
                json.dumps({"problems": [{"M": 3072, "N": 4096, "K": 65000}]})
            )
            for pad_k in ("storage", "kernel"):
                with self.subTest(pad_k=pad_k):
                    rc, built, measured = self._main(
                        FP6_COMP,
                        self.ring_config,
                        problems=problems,
                        extra=("--pad-k", pad_k),
                    )
                    self.assertEqual(rc, 0)
                    pipelines = [c.pipeline for c in built]
                    self.assertEqual("comp_tdm_ring" in pipelines, pad_k == "kernel")
                    self.assertGreater(pipelines.count("comp_tdm_scheduled"), 0)
                    self.assertEqual(
                        measured["pairs"], [list(range(len(measured["kernels"])))]
                    )

    def test_ring_kernels_running_no_problem_are_not_built(self):
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp) / "mab.json"
            problems.write_text(
                json.dumps({"problems": [{"M": 49152, "N": 16, "K": 32768}]})
            )
            rc, built, measured = self._main(
                FP6_MEM,
                self.ring_config,
                problems=problems,
                extra=("--compile-only",),
            )
        self.assertEqual(rc, 0)
        self.assertEqual({c.pipeline for c in built}, {"comp_tdm_scheduled"})
        self.assertEqual(measured, {})


if __name__ == "__main__":
    unittest.main()
