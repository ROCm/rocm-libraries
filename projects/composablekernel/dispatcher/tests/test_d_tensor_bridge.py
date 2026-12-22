#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only tests of D tensors in the multi_d and batched GEMM bridges.

Covers the codegen's TDM multi-D epilogue (TdmMultiDEpilogue and its
row-broadcast mask), the D-tensor reject rules, batched GEMM with D tensors
(codegen, names, sweep), the problem ``d_tensors`` -> (row stride, batch stride)
mapping and the strided ctypes ABI (mocked .so). No GPU or hipcc.

CK_D_TENSOR_PROBLEM_FILES (os.pathsep-separated problem JSON files) adds every
problem of those files to the mapping test.

Run: python3 -m pytest dispatcher/tests/test_d_tensor_bridge.py -v
"""

import csv
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

DISPATCHER_DIR = Path(__file__).resolve().parents[1]
CODEGEN_DIR = DISPATCHER_DIR / "codegen"
sys.path[:0] = [str(DISPATCHER_DIR / "python"), str(CODEGEN_DIR)]

import batched_gemm_utils as bgu  # noqa: E402
import ctypes_utils as cu  # noqa: E402
import gemm_utils as gu  # noqa: E402
from arch_filter import ArchFilter, OperatorType  # noqa: E402
from codegen_common import (  # noqa: E402
    COMP_TDM_RA_BATCHED_REJECT_REASON,
    D_TENSORS_COMP_TDM_V3_REJECT_REASON,
    TDM_MULTI_D_LAYOUT_REJECT_REASON,
    TileConfig,
    d_row_broadcast_mask_reject_reason,
    gfx1250_pipeline_reject_reason,
)
from unified_gemm_codegen import (  # noqa: E402
    CKTileKernelGenerator,
    GemmVariant,
    KernelConfig,
    TraitConfig,
    UnifiedGemmCodegen,
)


def _codegen(cfg, variant, layout, arch, tmp):
    """Run the codegen CLI; return {header stem: header text}."""
    path = Path(tmp) / f"{variant}_{layout}_{arch}.json"
    path.write_text(json.dumps(cfg))
    out = Path(tmp) / f"out_{variant}_{layout}_{arch}"
    subprocess.run(
        [
            sys.executable,
            str(CODEGEN_DIR / "unified_gemm_codegen.py"),
            "--output-dir",
            str(out),
            "--datatype",
            "bf16",
            "--layout",
            layout,
            "--gpu-target",
            arch,
            "--config",
            str(path),
            "--variants",
            variant,
            "--no-parallel",
        ],
        check=True,
        capture_output=True,
        cwd=str(CODEGEN_DIR),
    )
    return {p.stem: p.read_text() for p in out.glob("*.hpp")}


def _sweep(pipelines, epilogues, warp_tile, pad=False, **blocks):
    cfg = {
        "tile_config": dict(
            tile_m=[128],
            tile_n=[128],
            tile_k=[64],
            warp_m=[2],
            warp_n=[2],
            warp_k=[1],
            warp_tile_m=[warp_tile[0]],
            warp_tile_n=[warp_tile[1]],
            warp_tile_k=[warp_tile[2]],
        ),
        "trait_config": dict(
            pipeline=pipelines,
            epilogue=epilogues,
            scheduler=["intrawave"],
            pad_m=[pad],
            pad_n=[pad],
            pad_k=[pad],
            persistent=[False],
        ),
    }
    cfg.update(blocks)
    return cfg


def _te_sweep(cfg):
    """The same sweep in the Tile Engine {"values": [...]} spelling."""
    return {
        k: {kk: {"values": vv} for kk, vv in v.items()} if isinstance(v, dict) else v
        for k, v in cfg.items()
    }


D_BLOCK = dict(
    elementwise_ops=["MultiDAdd"], num_d_tensors=[1, 2], d_row_broadcast_mask=[0, 1]
)
TDM_WT = (16, 16, 32)  # gfx1250 bf16 WMMA


class TestTdmMultiDCodegen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cfg = _sweep(
            ["comp_tdm", "comp_tdm_v3", "comp_async"],
            ["tdm", "tdmstaged", "cshuffle"],
            TDM_WT,
            multi_d_config=D_BLOCK,
        )
        cls.headers = _codegen(cfg, "multi_d", "rcrr", "gfx1250", cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_kernel_set(self):
        # comp_tdm x {tdm, tdmstaged} x num_d {1, 2} x mask {0, 1}; no comp_tdm_v3,
        # comp_async or TDM pipeline + cshuffle kernel.
        names = sorted(self.headers)
        self.assertEqual(len(names), 8, names)
        for n in names:
            self.assertIn("_comp_tdm_tdm", n)
            self.assertEqual(n.endswith("_bcast1"), "_bcast" in n)
        self.assertEqual(sum(n.endswith("_bcast1") for n in names), 4)

    def test_epilogue_types(self):
        stem = (
            "gemm_bf16_rcrr_comp_tdm_{}_intrawave_False_False_False_False"
            "_128x128x64_2x2x1_16x16x32_multid_MultiDAdd_{}"
        )
        tdm = self.headers[stem.format("tdm", "d1_bcast1")]
        self.assertIn("using GemmEpilogue = TdmMultiDEpilogue<EpilogueProblem, 1>;", tdm)
        self.assertIn('#include "ck_tile/ops/epilogue/tdm_multi_d_epilogue.hpp"', tdm)
        self.assertIn("ADataType, BDataType, DsDataType, AccDataType, CDataType,", tdm)
        self.assertIn("DsLayout, CLayout, ElementWiseFn,", tdm)
        staged = self.headers[stem.format("tdmstaged", "d2")]
        self.assertIn(
            "TdmMultiDEpilogueStagedForPipeline<EpilogueProblem, 1, GemmPipeline, 0>",
            staged,
        )

    def test_key_name_carries_mask(self):
        def key(mask):
            return KernelConfig(
                tile=TileConfig(128, 128, 64, 2, 2, 1, 16, 16, 32),
                trait=TraitConfig("comp_tdm", "tdm", "intrawave", False, False, False),
                variant=GemmVariant.MULTI_D,
                num_d_tensors=1,
                d_row_broadcast_mask=mask,
            ).key_name("bf16", "rcr")

        self.assertTrue(key(1).endswith("_bcast1"))
        self.assertNotIn("bcast", key(0))

    def test_mask_needs_tdm_epilogue(self):
        config = KernelConfig(
            tile=TileConfig(128, 128, 64, 2, 2, 1, 32, 32, 16),
            trait=TraitConfig("compv3", "cshuffle", "intrawave", True, True, True),
            variant=GemmVariant.MULTI_D,
            num_d_tensors=1,
            d_row_broadcast_mask=1,
        )
        with self.assertRaisesRegex(ValueError, "requires a TDM epilogue"):
            CKTileKernelGenerator("bf16", "rcr", "gfx942").generate(config)

    def test_col_major_d_or_e_rejected(self):
        cfg = _sweep(
            ["comp_tdm"], ["tdm", "tdmstaged"], TDM_WT, multi_d_config=D_BLOCK
        )
        for bad_layout in ("rcrc", "rccr", "rcc"):
            with self.subTest(layout=bad_layout):
                self.assertEqual(
                    _codegen(cfg, "multi_d", bad_layout, "gfx1250", self.tmp.name),
                    {},
                )
        # Direct generator guard (_tdm_epilogue_code) also rejects col-major D or E.
        tdm_cfg = KernelConfig(
            tile=TileConfig(128, 128, 64, 2, 2, 1, 16, 16, 32),
            trait=TraitConfig("comp_tdm", "tdm", "intrawave", False, False, False),
            variant=GemmVariant.MULTI_D,
            num_d_tensors=1,
            d_layout="c",
        )
        with self.assertRaisesRegex(ValueError, "row-major E and row-major D"):
            CKTileKernelGenerator("bf16", "rcr", "gfx1250").generate(tdm_cfg)
        tdm_col_e = KernelConfig(
            tile=TileConfig(128, 128, 64, 2, 2, 1, 16, 16, 32),
            trait=TraitConfig("comp_tdm", "tdm", "intrawave", False, False, False),
            variant=GemmVariant.MULTI_D,
            num_d_tensors=1,
            d_layout="r",
        )
        with self.assertRaisesRegex(ValueError, "row-major E and row-major D"):
            CKTileKernelGenerator("bf16", "rcc", "gfx1250").generate(tdm_col_e)
        # Sweep gate (expand_sweep) rejects col-major D or E for TDM multi_d too.
        te_path = Path(self.tmp.name) / "tdm_multi_d_sweep.json"
        te_path.write_text(json.dumps(_te_sweep(cfg)))
        self.assertTrue(
            gu.expand_sweep(
                te_path, "gfx1250", dtype="bf16", layout="rcrr", variant="multi_d"
            )
        )
        for bad_layout in ("rcrc", "rccr", "rcc"):
            self.assertEqual(
                gu.expand_sweep(
                    te_path, "gfx1250", dtype="bf16", layout=bad_layout, variant="multi_d"
                ),
                [],
                bad_layout,
            )


class TestDTensorRejects(unittest.TestCase):
    def _reason(self, pipeline, epilogue="tdm", **kw):
        kw.setdefault("variant_supported", True)
        kw.setdefault("layout", "rcr")
        return gfx1250_pipeline_reject_reason(
            "gfx1250",
            pipeline,
            epilogue,
            "intrawave",
            num_waves=16 if pipeline == "comp_tdm_v3" else 4,
            warp_tile_k=32,
            dtype_a="bf16",
            dtype_b="bf16",
            waves=(4, 4, 1) if pipeline == "comp_tdm_v3" else (2, 2, 1),
            **kw,
        )

    def test_gfx1250_rules(self):
        # multi_d: the TDM pipelines with a TDM epilogue, even though the variant
        # itself is not a plain-GEMM one.
        md = dict(variant_supported=False, variant_name="multi_d", d_tensors=True)
        self.assertEqual(self._reason("comp_tdm", **md), "")
        self.assertEqual(self._reason("comp_tdm_ra", "tdmstaged", **md), "")
        v3_reason = D_TENSORS_COMP_TDM_V3_REJECT_REASON
        self.assertIn("requires epilogue=tdm", self._reason("comp_tdm_pc", "cshuffle", **md))
        self.assertIn("supported for multi_d", self._reason("comp_async", "cshuffle", **md))
        self.assertEqual(self._reason("comp_tdm_v3", "cshuffle", **md), v3_reason)
        # Batched with D: also no comp_tdm_v3; comp_tdm_ra is batched-rejected anyway.
        bd = dict(batched=True, d_tensors=True)
        self.assertEqual(self._reason("comp_tdm_pc", **bd), "")
        self.assertEqual(self._reason("comp_tdm_v3", "cshuffle", **bd), v3_reason)
        ra_reason = COMP_TDM_RA_BATCHED_REJECT_REASON
        self.assertEqual(self._reason("comp_tdm_ra", **bd), ra_reason)
        # Without D tensors batched GEMM keeps comp_tdm_v3.
        self.assertEqual(self._reason("comp_tdm_v3", "cshuffle", batched=True), "")

    def test_mask_rules(self):
        self.assertEqual(d_row_broadcast_mask_reject_reason(0, 1, "cshuffle"), "")
        self.assertEqual(d_row_broadcast_mask_reject_reason(3, 2, "tdmstaged"), "")
        reason = d_row_broadcast_mask_reject_reason(1, 1, "cshuffle")
        self.assertIn("TDM epilogue", reason)
        self.assertIn("beyond", d_row_broadcast_mask_reject_reason(2, 1, "tdm"))

    def test_tdm_multi_d_layout_rules(self):
        md = dict(variant_supported=False, variant_name="multi_d", d_tensors=True)
        # Row-major E + D accepted; col-major E or D rejected across all gates.
        self.assertEqual(self._reason("comp_tdm", layout="rcrr", **md), "")
        self.assertEqual(
            self._reason("comp_tdm", layout="rcrc", **md),
            TDM_MULTI_D_LAYOUT_REJECT_REASON,
        )
        self.assertEqual(
            self._reason("comp_tdm", layout="rcr", d_layout="c", **md),
            TDM_MULTI_D_LAYOUT_REJECT_REASON,
        )
        self.assertEqual(
            self._reason("comp_tdm", layout="rcc", **md),
            TDM_MULTI_D_LAYOUT_REJECT_REASON,
        )
        self.assertEqual(
            self._reason("comp_tdm", layout="rcc", batched=True, d_tensors=True),
            TDM_MULTI_D_LAYOUT_REJECT_REASON,
        )
        # Plain TDM (no D tensors) still allows column-major C.
        self.assertEqual(self._reason("comp_tdm", layout="rcc"), "")
        # ArchFilter and ctypes_utils mirror the same rejection.
        af = ArchFilter("gfx1250")
        common = dict(
            datatype_a="bf16", datatype_b="bf16", datatype_c="fp32",
            tile_m=128, tile_n=128, tile_k=64,
            warp_m=2, warp_n=2, warp_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", scheduler="intrawave",
            pad_m=False, pad_n=False, pad_k=False,
            operator=OperatorType.GEMM_MULTI_D,
        )
        self.assertTrue(af.is_kernel_valid(layout="rcrr", **common))
        self.assertFalse(af.is_kernel_valid(layout="rcrc", **common))
        self.assertFalse(af.is_kernel_valid(layout="rccr", **common))
        ct_ok = gu.GemmKernelConfig(
            dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            layout_a="row", layout_b="col", layout_c="row", d_layout="row",
            tile_m=128, tile_n=128, tile_k=64,
            wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", scheduler="intrawave",
            pad_m=False, pad_n=False, pad_k=False,
            gfx_arch="gfx1250", variant="multi_d",
        )
        self.assertTrue(cu.validate_kernel_config(ct_ok.to_ctypes_config()).is_valid)
        ct_col_d = gu.GemmKernelConfig(
            **{**ct_ok.__dict__, "d_layout": "col"}
        )
        self.assertFalse(cu.validate_kernel_config(ct_col_d.to_ctypes_config()).is_valid)
        ct_col_e = gu.GemmKernelConfig(
            **{**ct_ok.__dict__, "layout_c": "col"}
        )
        self.assertFalse(cu.validate_kernel_config(ct_col_e.to_ctypes_config()).is_valid)

    def test_arch_filter_rejects_tdm_for_multi_abd(self):
        # multi_abd shares the GEMM_MULTI_D operator but has no TDM D epilogue.
        trait = dict(pipeline="comp_tdm", epilogue="tdm", scheduler="intrawave")
        for variant, ok in (("multi_d", True), ("multi_abd", False)):
            got = gu._arch_filter_accepts(
                "gfx1250", "bf16", "rcrr", variant,
                (128, 128, 64), (2, 2, 1), (16, 16, 32), **trait,
            )  # fmt: skip
            self.assertEqual(got, ok, variant)
        with tempfile.TemporaryDirectory() as tmp:
            gen = UnifiedGemmCodegen(tmp, "bf16", "rcrr", "gfx1250")
            if gen.arch_filter is None:
                self.skipTest("arch filter unavailable")
            tile = TileConfig(128, 128, 64, 2, 2, 1, 16, 16, 32)
            for variant, ok in ((GemmVariant.MULTI_D, True), (GemmVariant.MULTI_ABD, False)):
                self.assertEqual(gen._is_tile_arch_valid(tile, variant, **trait), ok, variant)


class TestBatchedDTensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = _sweep(["compv3"], ["cshuffle", "default"], (32, 32, 16), pad=True)
        cls.plain = _codegen(base, "batched", "rrr", "gfx942", cls.tmp.name)
        d_cfg = dict(base, batched_d_config=dict(D_BLOCK, num_d_tensors=[1]))
        cls.with_d = _codegen(d_cfg, "batched", "rcr", "gfx942", cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_plain_batched_unchanged(self):
        self.assertEqual(len(self.plain), 2)
        for stem, text in self.plain.items():
            self.assertTrue(stem.endswith("x16_batched"), stem)
            self.assertNotIn("DsDataType", text)
            self.assertIn("launch(const ck_tile::BatchedGemmHostArgs& args", text)

    def test_batched_with_d(self):
        # mask 1 needs a TDM epilogue, so one kernel per epilogue.
        self.assertEqual(
            sorted(self.with_d),
            [
                "gemm_bf16_rcrr_compv3_cshuffle_intrawave_True_True_True_False_128x128x64"
                "_2x2x1_32x32x16_multid_MultiDAdd_d1_batched",
                "gemm_bf16_rcrr_compv3_default_intrawave_True_True_True_False_128x128x64"
                "_2x2x1_32x32x16_multid_MultiDAdd_d1_batched",
            ],
        )
        for text in self.with_d.values():
            for line in (
                "using GemmMultiDArgs = BatchedGemmMultiDHostArgs<NumDTensor>;",
                "launch(const GemmMultiDArgs& args",
                "ADataType, BDataType, DsDataType, AccDataType, CDataType,",
            ):
                self.assertIn(line, text)
            self.assertIn("#define GEMM_KEY_NUM_D_TENSORS 1", text)

    def test_d_tensor_rejects_mismatched_c_d_layout_and_keeps_valid_4char(self):
        cfg = _sweep(["compv3"], ["cshuffle", "default"], (32, 32, 16), pad=True)
        cfg["batched_d_config"] = {"elementwise_ops": ["MultiDAdd"], "num_d_tensors": [1]}
        cfg["multi_d_config"] = {"elementwise_ops": ["MultiDAdd"], "num_d_tensors": [1]}
        with tempfile.TemporaryDirectory() as td:
            # Mismatched C/D layouts are rejected before generation for both
            # batched-with-D and multi_d (UniversalGemmKernel::IsSupportedArgument
            # rejects every launch where DiLayout != CLayout).
            for variant in ("batched", "multi_d"):
                for bad_layout in ("rcrc", "rccr"):
                    with self.subTest(variant=variant, layout=bad_layout):
                        self.assertEqual(
                            _codegen(cfg, variant, bad_layout, "gfx942", td),
                            {},
                        )

            # Valid matching 4-char layouts (rcrr vs rccc) emit distinct headers.
            out = Path(td) / "shared_out"
            cfg_path = Path(td) / "cfg.json"
            cfg_path.write_text(json.dumps(cfg))
            for layout in ("rcrr", "rccc"):
                subprocess.run(
                    [
                        sys.executable,
                        str(CODEGEN_DIR / "unified_gemm_codegen.py"),
                        "--output-dir", str(out),
                        "--datatype", "bf16",
                        "--layout", layout,
                        "--gpu-target", "gfx942",
                        "--config", str(cfg_path),
                        "--variants", "batched",
                        "--no-parallel",
                    ],
                    check=True,
                    capture_output=True,
                    cwd=str(CODEGEN_DIR),
                )
            headers = {p.stem: p.read_text() for p in out.glob("*.hpp")}
        by_layout = {}
        for stem, txt in headers.items():
            by_layout.setdefault(stem.split("_")[2], []).append((stem, txt))
        self.assertEqual(set(by_layout), {"rcrr", "rccc"})
        for stem, txt in by_layout["rcrr"]:
            self.assertIn("using DsLayout = tuple<tensor_layout::gemm::RowMajor>;", txt)
            self.assertIn(f'KERNEL_NAME = "{stem}"', txt)
        for stem, txt in by_layout["rccc"]:
            self.assertIn("using DsLayout = tuple<tensor_layout::gemm::ColumnMajor>;", txt)
            self.assertIn(f'KERNEL_NAME = "{stem}"', txt)

        # Direct generator and ctypes validator also reject mismatched C/D.
        gen = CKTileKernelGenerator("bf16", "rcr", "gfx942")
        bad_kc = KernelConfig(
            tile=TileConfig(128, 128, 64, 2, 2, 1, 32, 32, 16),
            trait=TraitConfig("compv3", "cshuffle", "intrawave", True, True, True, False),
            variant=GemmVariant.BATCHED,
            elementwise_op="MultiDAdd",
            num_d_tensors=1,
            d_layout="c",
        )
        with self.assertRaisesRegex(ValueError, "must match C layout"):
            gen.generate(bad_kc)

        bad_ct = cu.KernelConfig(
            dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            layout_a="row", layout_b="col", layout_c="row", d_layout="col",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_m=32, warp_n=32, warp_k=16, pipeline="compv3",
            epilogue="cshuffle", scheduler="intrawave",
            pad_m=True, pad_n=True, pad_k=True,
            gfx_arch="gfx942", variant="batched", num_d_tensors=1,
        )
        self.assertFalse(cu.validate_kernel_config(bad_ct).is_valid)
        self.assertEqual(
            gu._layout_from_kernel_name(
                "gemm_bf16_rrrr_compv3_cshuffle_intrawave_batched"
            ),
            "rrr",
        )

    def test_config_name_matches_codegen(self):
        cfg = bgu.BatchedGemmKernelConfig(
            dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            layout_a="row", layout_b="col", layout_c="row",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=32, warp_tile_n=32, warp_tile_k=16,
            pipeline="compv3", epilogue="cshuffle", num_d_tensors=1,
        )  # fmt: skip
        self.assertIn(cfg.header_stem, self.with_d)
        self.assertEqual(cfg.name, cfg.header_stem)
        self.assertEqual(cfg.to_codegen_json()["batched_d_config"]["num_d_tensors"], [1])
        plain = bgu.BatchedGemmKernelConfig(**{**cfg.__dict__, "num_d_tensors": 0})
        self.assertNotIn("batched_d_config", plain.to_codegen_json())
        self.assertNotIn("multid", plain.name)

    def test_sweep_rejects_plain_gemm_only_pipelines(self):
        cfg = _sweep(["comp_tdm", "comp_tdm_v3"], ["tdm", "cshuffle"], TDM_WT)
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(_te_sweep(cfg), f)
            f.flush()
            plain = bgu.expand_sweep(f.name, "gfx1250", dtype="bf16", layout="rrr")
            with_d = bgu.expand_sweep(
                f.name, "gfx1250", dtype="bf16", layout="rrr", num_d_tensors=1
            )
        self.assertEqual({c.pipeline for c in plain}, {"comp_tdm", "comp_tdm_v3"})
        self.assertEqual({(c.pipeline, c.epilogue) for c in with_d}, {("comp_tdm", "tdm")})
        for c in with_d:
            self.assertTrue(c.name.endswith("_multid_MultiDAdd_d1_batched"), c.name)


def _problem(M, N, *ds, batch=1):
    return {
        "M": M,
        "N": N,
        "K": 64,
        "batch_count": batch,
        "d_tensors": [{"shape": s, "stride": st, "dtype": dt} for s, st, dt in ds],
    }


class TestProblemDStrides(unittest.TestCase):
    def test_gemm_rules(self):
        M, N = 48, 256
        self.assertIsNone(gu.problem_d_strides({"M": M, "N": N}))
        bias = _problem(M, N, ([N], [1], "bf16"))
        self.assertEqual(gu.problem_d_strides(bias), [(0, 0)])
        self.assertEqual(
            gu.problem_d_strides(_problem(M, N, ([1, N], [N, 1], "bf16"))), [(0, 0)]
        )
        self.assertEqual(
            gu.problem_d_strides(_problem(M, N, ([M, N], [N + 8, 1], "bf16"))),
            [(N + 8, 0)],
        )
        with self.assertRaises(ValueError):
            gu.problem_d_strides(_problem(M, N, ([M, N], [1, M], "bf16")))
        # Non-unit inner stride or rank mismatch on bias tensors must fail.
        for bad in (
            ([N], [2], "bf16"),
            ([1, N], [N, 2], "bf16"),
            ([N], [1, 1], "bf16"),
            ([1, N], [1], "bf16"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gu.problem_d_strides(_problem(M, N, bad))

    def test_batched_rules(self):
        M, N, B = 48, 256, 4
        p = _problem(
            M,
            N,
            ([B, N], [N, 1], "bf16"),  # per-batch bias
            ([B], [1], "int64"),  # index_select indices: skipped
            ([B, M * N], [M * N, 1], "bf16"),  # per-batch M x N
            ([B, 2 * M * N], [2 * M * N, 1], "bf16"),  # first half of a slab
            ([1, N], [N, 1], "bf16"),  # singleton-batch bias -> batch stride 0
            ([1, M * N], [M * N, 1], "bf16"),  # singleton-batch slab -> batch stride 0
            batch=B,
        )
        self.assertEqual(
            gu.problem_d_strides(p, batched=True),
            [(0, N), (N, M * N), (N, 2 * M * N), (0, 0), (N, 0)],
        )
        for bad in (
            ([B, N + 1], [N + 1, 1], "bf16"),
            ([2, N], [N, 1], "bf16"),  # mismatched batch extent
            ([B, N], [N, 2], "bf16"),  # non-unit inner stride
            ([B, N], [-N, 1], "bf16"),  # negative batch stride
            ([B, N], [N], "bf16"),  # rank mismatch
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                gu.problem_d_strides(_problem(M, N, bad, batch=B), batched=True)

    def test_dtype_validation(self):
        M, N, B = 48, 256, 4
        p_bf16 = _problem(M, N, ([N], [1], "bf16"), ([B], [1], "int64"))
        self.assertEqual(gu.problem_d_strides(p_bf16, output_dtype="bf16"), [(0, 0)])
        self.assertEqual(
            gu.problem_d_strides(
                _problem(M, N, ([N], [1], "bfloat16")), output_dtype="bf16"
            ),
            [(0, 0)],
        )
        with self.assertRaisesRegex(ValueError, "output dtype"):
            gu.problem_d_strides(
                _problem(M, N, ([N], [1], "fp32")), output_dtype="bf16"
            )
        # fp8 batched GEMM outputs fp16: fp16 D passes, fp8 D fails.
        fp8_out = gu._output_dtype("fp8")
        self.assertEqual(
            gu.problem_d_strides(
                _problem(M, N, ([B, N], [N, 1], "fp16"), batch=B),
                batched=True,
                output_dtype=fp8_out,
            ),
            [(0, N)],
        )
        with self.assertRaisesRegex(ValueError, "output dtype"):
            gu.problem_d_strides(
                _problem(M, N, ([B, N], [N, 1], "fp8"), batch=B),
                batched=True,
                output_dtype=fp8_out,
            )

    def test_problem_files(self):
        """Every problem of CK_D_TENSOR_PROBLEM_FILES maps to 1 or 2 Ds that stay
        inside the tensors the problem gives."""
        files = os.environ.get("CK_D_TENSOR_PROBLEM_FILES", "").split(os.pathsep)
        files = [f for f in files if f]
        if not files:
            self.skipTest("CK_D_TENSOR_PROBLEM_FILES not set")
        count = 0
        for f in files:
            for p in json.loads(Path(f).read_text())["problems"]:
                with self.subTest(file=f, problem=p.get("name")):
                    M, N, B = p["M"], p["N"], int(p.get("batch_count", 1))
                    ds = gu.problem_d_strides(p, batched=B > 1)
                    self.assertIn(len(ds), (1, 2))
                    sizes = [
                        int(np.prod(d["shape"]))
                        for d in p["d_tensors"]
                        if "int" not in d["dtype"]
                    ]
                    for (rs, bs), size in zip(ds, sizes):
                        self.assertLessEqual(gu.d_tensor_elems(M, N, rs, B, bs), size)
                    count += 1
        print(f"\n  mapped {count} problems from {len(files)} files")

    def test_max_rel_reference(self):
        """d_tensor_max_rel broadcasts a per-batch bias and reads a per-batch slab,
        also on the cached sweep inputs a worker feeds every kernel."""
        batch, M, N, K = 2, 4, 8, 16
        A, B = gu._sweep_inputs((batch, M, K), (batch, K, N))
        runner = mock.Mock(_use_ocp=None)
        runner.kernel_name = "gemm_fp16_rrr_compv3_multid_MultiDAdd_d2_batched"
        runner.reference = gu.GpuGemmRunner.reference.__get__(runner)
        runner._kernel_name = runner.kernel_name
        d_strides = [(0, N), (N, 2 * M * N)]
        Ds = gu.d_tensor_inputs(M, N, d_strides, batch)
        q = [d.astype(np.float16).astype(np.float32) for d in Ds]
        bias = np.stack([q[0][b * N : (b + 1) * N] for b in range(batch)])[:, None, :]
        full = np.stack([q[1][b * 2 * M * N :][: M * N].reshape(M, N) for b in range(batch)])
        ab = A.astype(np.float16).astype(np.float32) @ B.astype(np.float16).astype(np.float32)
        out = ab + bias + full
        for _ in range(2):  # the second call reuses the cached A @ B
            self.assertLess(gu.d_tensor_max_rel(runner, A, B, Ds, d_strides, out), 1e-6)
        self.assertGreater(gu.d_tensor_max_rel(runner, A, B, Ds, d_strides, ab + bias), 0.05)

    def test_problem_operations_drive_sweeps_and_pairing(self):
        mul = {"elementwise_op": "MultiDMultiply"}
        problems = [{}, mul, mul, {}]
        strides = [[(0, 0)], [(0, 0)], [(0, 0)], None]
        specs = gu.problem_d_specs(problems, strides)
        self.assertEqual(specs, [("MultiDAdd", 1), ("MultiDMultiply", 1), ("MultiDAdd", 2)])
        with self.assertRaisesRegex(ValueError, "elementwise_op"):
            gu.problem_d_specs([{"elementwise_op": "unknown"}], [None])

        self.assertEqual(
            gu.problem_d_specs([{}, mul], [[], []], batched=True), [("MultiDAdd", 0)]
        )
        masks = {"d_row_broadcast_mask": [0, 1]}
        sweep = _sweep(
            ["comp_tdm"], ["tdm"], TDM_WT, multi_d_config=masks, batched_d_config=masks
        )
        with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
            json.dump(_te_sweep(sweep), f)
            f.flush()
            configs = gu.expand_sweep(
                f.name, "gfx1250", dtype="bf16", layout="rcrr",
                variant="multi_d", d_specs=specs,
            )
            batched = bgu.expand_sweep(
                f.name, "gfx1250", dtype="bf16", layout="rrr",
                num_d_tensors=1, elementwise_op="MultiDMultiply",
            )
        self.assertEqual({(c.elementwise_op, c.num_d_tensors) for c in configs}, set(specs))
        self.assertEqual({c.elementwise_op for c in batched}, {"MultiDMultiply"})
        for kernels in (configs, batched):
            self.assertEqual(
                {c.d_row_broadcast_mask for c in kernels if c.elementwise_op == "MultiDMultiply"},
                {0, 1},
            )
        pairs, missing = gu.filter_d_tensor_pairs(
            problems, [list(range(len(configs)))] * 4, [(c, None) for c in configs], strides
        )
        self.assertFalse(missing)
        for indices, expected in zip(pairs, [specs[0], specs[1], specs[1], specs[2]]):
            self.assertEqual(
                {(configs[i].elementwise_op, configs[i].num_d_tensors) for i in indices},
                {expected},
            )

    def test_d_tensor_fits(self):
        cfg = gu.GemmKernelConfig(
            variant="multi_d", elementwise_op="MultiDAdd", num_d_tensors=2,
            d_row_broadcast_mask=1, epilogue="tdm",
        )  # fmt: skip
        cfg_mask0 = gu.GemmKernelConfig(
            variant="multi_d", elementwise_op="MultiDAdd", num_d_tensors=2,
            d_row_broadcast_mask=0, epilogue="tdm",
        )  # fmt: skip
        self.assertFalse(gu.d_tensor_fits(cfg, None))  # packed default != bcast1
        self.assertTrue(gu.d_tensor_fits(cfg_mask0, None))
        # Default packed Ds need a kernel with D tensors.
        no_d = gu.GemmKernelConfig(variant="multi_d", num_d_tensors=0)
        self.assertFalse(gu.d_tensor_fits(no_d, None))
        self.assertTrue(gu.d_tensor_fits(cfg, [(0, 0), (64, 0)]))
        self.assertFalse(gu.d_tensor_fits(cfg, [(64, 0), (0, 0)]))  # D0 not a bias
        self.assertFalse(gu.d_tensor_fits(cfg, [(0, 0)]))  # D count
        mul = gu.GemmKernelConfig(
            variant="multi_d", elementwise_op="MultiDMultiply", num_d_tensors=1
        )
        self.assertFalse(gu.d_tensor_fits(mul, [(0, 0)]))
        # Mixed batched file: plain problem normalized to [] only fits 0-D kernels.
        plain_k = bgu.BatchedGemmKernelConfig(num_d_tensors=0)
        d1_k = bgu.BatchedGemmKernelConfig(
            num_d_tensors=1, elementwise_op="MultiDAdd"
        )
        plain_ds = gu.problem_d_strides({"M": 16, "N": 16, "batch_count": 2}, True) or []
        self.assertTrue(gu.d_tensor_fits(plain_k, plain_ds))
        self.assertFalse(gu.d_tensor_fits(d1_k, plain_ds))
        self.assertFalse(gu.d_tensor_fits(plain_k, [(0, 16)]))
        self.assertTrue(gu.d_tensor_fits(d1_k, [(0, 16)]))


class TestStridedAbi(unittest.TestCase):
    """The strided D entry points marshal pointers and strides (mocked .so)."""

    def test_multi_d_strided(self):
        fake = mock.MagicMock()
        fake.dispatcher_run_multi_d_gemm_strided.return_value = 0
        with mock.patch("ctypes.CDLL", return_value=fake):
            lib = gu.GemmDispatcherLib(Path("/nonexistent/multi_d.so"))
        x = np.zeros(4, np.uint16)
        status, _ = lib.run_multi_d(x, x, [x, x], x, 2, 2, 2, stride_ds=[0, 2])
        self.assertEqual(status, 0)
        args = fake.dispatcher_run_multi_d_gemm_strided.call_args[0]
        self.assertEqual(list(args[3][:2]), [0, 2])
        self.assertEqual(args[4], 2)
        fake.dispatcher_run_multi_d_gemm.assert_not_called()
        for bad_strides in ([0], [0, 2, 2]):
            with self.assertRaisesRegex(ValueError, "stride_ds must have 2 entries"):
                lib.run_multi_d(x, x, [x, x], x, 2, 2, 2, stride_ds=bad_strides)

    def test_multi_d_runner_rejects_mismatched_stride_ds(self):
        runner = object.__new__(gu.GpuMultiDGemmRunner)
        runner.lib = mock.MagicMock()
        runner._kernel_name = "gemm_bf16_rcrr_compv3_cshuffle_intrawave"
        runner._num_d = 2
        a = np.zeros((2, 2), np.float32)
        short_d = np.zeros(1, np.float32)
        prob = gu.MultiDGemmProblem(M=2, N=2, K=2, num_d=2, stride_ds=[0])
        with self.assertRaisesRegex(ValueError, "stride_ds must have 2 entries"):
            runner.run(a, a, [np.zeros(2, np.float32), short_d], prob)

    def test_batched_multi_d(self):
        fake = mock.MagicMock()
        fake.dispatcher_run_batched.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 15 + [ctypes.POINTER(ctypes.c_float)]
        )
        fake.dispatcher_run_batched_multi_d.return_value = 0
        with mock.patch("ctypes.CDLL", return_value=fake):
            lib = bgu.BatchedGemmDispatcherLib(Path("/nonexistent/batched.so"))
        self.assertEqual(len(fake.dispatcher_run_batched_multi_d.argtypes), 23)
        x = np.zeros(8, np.uint16)
        lib.run(x, x, x, 2, 2, 2, 2, Ds=[x], d_strides=[(0, 2)])
        args = fake.dispatcher_run_batched_multi_d.call_args[0]
        self.assertEqual((args[3][0], args[4][0], args[5]), (0, 2, 1))
        self.assertEqual(len(args), 23)
        fake.dispatcher_run_batched.assert_not_called()
        for bad_strides in (None, [(0, 2)], [(0, 2), (0, 2), (0, 2)]):
            with self.assertRaisesRegex(ValueError, "d_strides must have 2 entries"):
                lib.run(x, x, x, 2, 2, 2, 2, Ds=[x, x], d_strides=bad_strides)

    def test_batched_runner_rejects_incomplete_d_strides(self):
        runner = object.__new__(bgu.GpuBatchedGemmRunner)
        runner.lib = mock.MagicMock()
        runner.lib.num_d_tensors.return_value = 2
        runner._kernel_name = "gemm_bf16_rcrr_compv3_cshuffle_intrawave_batched"
        runner._arch = "gfx942"
        runner._use_ocp = None
        a = np.zeros((2, 2, 2), np.float32)
        d_ok = np.zeros(4, np.float32)
        d_short = np.zeros(1, np.float32)
        for bad_strides in (None, [(0, 2)], [(0, 2), (0, 2), (0, 2)]):
            prob = bgu.BatchedGemmProblem(
                batch_count=2, M=2, N=2, K=2, d_strides=bad_strides
            )
            with self.assertRaisesRegex(ValueError, "d_strides must have 2 entries"):
                runner.run(a, a, prob, Ds=[d_ok, d_short])
        # Non-row-major D kernel is rejected before copying host buffers.
        runner._kernel_name = "gemm_bf16_rcrc_compv3_cshuffle_intrawave_batched"
        runner.lib.num_d_tensors.return_value = 1
        prob = bgu.BatchedGemmProblem(batch_count=2, M=2, N=2, K=2, d_strides=[(2, 4)])
        with self.assertRaisesRegex(ValueError, "batched D tensors must be row-major"):
            runner.run(a, a, prob, Ds=[np.zeros(8, np.float32)])

    def test_batched_problem_dict_keeps_d_strides(self):
        prob = bgu.BatchedGemmProblem(2, 16, 32, 8, d_strides=[(0, 32), (32, 0)])
        again = bgu.BatchedGemmProblem.from_dict(json.loads(json.dumps(prob.to_dict())))
        self.assertEqual(again, prob)
        self.assertNotIn("d_strides", bgu.BatchedGemmProblem(2, 16, 32, 8).to_dict())

    def test_multi_d_worker_packed_abi_and_shared_inputs(self):
        import contextlib
        import io

        gemm_te = DISPATCHER_DIR.parent / "tile_engine" / "ops" / "gemm"
        sys.path.insert(0, str(gemm_te))
        import run_one_gemm_multi_d_kernel as worker

        def run(d_strides):
            runner = mock.Mock(num_d_tensors=2)
            runner.run.return_value = mock.Mock(success=False, status=1)
            prob = {"M": 16, "N": 32, "K": 8}
            if d_strides is not None:
                prob["d_strides"] = d_strides
            with (
                mock.patch.object(worker, "GpuMultiDGemmRunner", return_value=runner),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                worker._run_one(0, "x.so", prob, "k")
            return runner.run.call_args.args

        A, B, packed_ds, problem = run(None)
        self.assertIsNone(problem.stride_ds)  # original ABI: no strided symbol needed
        self.assertIs(A, gu._sweep_inputs((16, 8), (8, 32))[0])
        self.assertIs(B, gu._sweep_inputs((16, 8), (8, 32))[1])
        # Packed default Ds are 2D (M, N) so column-major kernels transpose them.
        self.assertEqual([d.shape for d in packed_ds], [(16, 32), (16, 32)])
        _, _, strided_ds, strided_problem = run([(0, 0), (32, 0)])
        self.assertEqual(strided_problem.stride_ds, [0, 32])
        self.assertEqual([d.ndim for d in strided_ds], [1, 1])

        # End-to-end check on a packed column-major C/D (rccc) kernel: the runner
        # transposes each (M, N) D into (N, M) column-major layout, matching
        # d_tensor_max_rel.
        rccc_runner = object.__new__(gu.GpuMultiDGemmRunner)
        rccc_runner.lib = mock.MagicMock()
        rccc_runner._kernel_name = "gemm_bf16_rccc_compv3_cshuffle_intrawave_multid_MultiDAdd_d1"
        rccc_runner._num_d = 1
        captured = {}

        def _fake_run_multi_d(A_h, B_h, D_h, C_h, M, N, K, stride_ds):
            captured["D_h"] = D_h[0].copy()
            # Simulate column-major C = (A @ B + D)^T in bf16.
            ab = gu._bf16_u16_to_fp32(A_h) @ gu._bf16_u16_to_fp32(B_h).T
            d_mat = gu._bf16_u16_to_fp32(D_h[0]).T
            C_h[...] = gu._fp32_to_bf16_u16((ab + d_mat).T)
            return 0, 0.1

        rccc_runner.lib.run_multi_d.side_effect = _fake_run_multi_d
        buf = io.StringIO()
        with (
            mock.patch.object(worker, "GpuMultiDGemmRunner", return_value=rccc_runner),
            contextlib.redirect_stdout(buf),
        ):
            worker._run_one(
                0,
                "x.so",
                {"M": 16, "N": 32, "K": 8},
                rccc_runner._kernel_name,
                verify=True,
                verify_tol=1e-2,
            )
        self.assertEqual(captured["D_h"].shape, (32, 16))
        res = json.loads(buf.getvalue().strip())
        self.assertTrue(res["ok"])
        self.assertTrue(res["verified"], res)
        self.assertLess(res["max_rel"], 1e-2)

    def test_d_tensor_inputs_shares_buffers_across_d_counts(self):
        d1 = gu.d_tensor_inputs(16, 32, [(32, 0)])
        d2 = gu.d_tensor_inputs(16, 32, [(32, 0), (32, 0)])
        d1_again = gu.d_tensor_inputs(16, 32, [(32, 0)])
        d2_again = gu.d_tensor_inputs(16, 32, [(32, 0), (32, 0)])
        self.assertIs(d1[0], d2[0])
        self.assertIs(d1[0], d1_again[0])
        self.assertIs(d2[1], d2_again[1])
        self.assertFalse(np.array_equal(d2[0], d2[1]))
        self.assertFalse(d2[0].flags.writeable)
        # Moving to a new shape replaces the active-shape cache.
        gu.d_tensor_inputs(32, 32, [(32, 0)])
        self.assertEqual(gu._D_TENSOR_CACHE["shape"], (32, 32, 1))
        self.assertEqual(len(gu._D_TENSOR_CACHE["bufs"]), 1)

    def test_gpu_correctness_always_checks_dispatcher_static_lib(self):
        import dispatcher_build
        import test_d_tensor_gpu_correctness as gpu_corr

        with tempfile.TemporaryDirectory() as td:
            fake_build = Path(td)
            (fake_build / "libck_tile_dispatcher.a").write_bytes(b"stale")
            called = []

            def _ensure():
                called.append(True)
                raise RuntimeError("stale archive")

            with (
                mock.patch.object(gu._cu, "get_build_dir", return_value=fake_build),
                mock.patch.object(
                    dispatcher_build, "ensure_dispatcher_static_lib", side_effect=_ensure
                ),
                mock.patch.object(gpu_corr.shutil, "which", return_value="/usr/bin/hipcc"),
                mock.patch.object(sys, "argv", ["test_d_tensor_gpu_correctness.py", "--gfx", "gfx942"]),
            ):
                rc = gpu_corr.main()
        self.assertEqual(called, [True])
        self.assertEqual(rc, 1)


class TestDriverDTensorHandling(unittest.TestCase):
    """Uncovered problems after D filtering fail --verify, and gemm_full_benchmark
    routes gemm_multi_d to run_one_gemm_multi_d_kernel.py."""

    @classmethod
    def setUpClass(cls):
        gemm_te = DISPATCHER_DIR.parent / "tile_engine" / "ops" / "gemm"
        common = gemm_te.parent / "common"
        for p in (str(gemm_te), str(common)):
            if p not in sys.path:
                sys.path.insert(0, p)

    def test_batched_driver_fails_verify_on_uncovered_problem(self):
        import batched_gemm_full_benchmark as bdrv

        bias_cfg = bgu.BatchedGemmKernelConfig(
            dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", gfx_arch="gfx1250",
            num_d_tensors=1, elementwise_op="MultiDAdd", d_row_broadcast_mask=1,
        )  # fmt: skip
        problems = [
            _problem(128, 128, ([2, 128], [128, 1], "bf16"), batch=2),
            _problem(128, 128, ([2, 16384], [16384, 1], "bf16"), batch=2),
        ]
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "probs.json"
            pfile.write_text(json.dumps({"problems": problems}))
            cfile = Path(td) / "cfg.json"
            cfile.write_text(json.dumps(_te_sweep(_sweep(["comp_tdm"], ["tdm"], TDM_WT))))
            fake_so = Path(td) / "libbias.so"
            fake_so.write_text("")
            csv_out = Path(td) / "out.csv"

            def run_once(extra_args):
                argv = [
                    "batched_gemm_full_benchmark.py",
                    str(cfile),
                    "--arch", "gfx1250",
                    "--dtype", "bf16",
                    "--problems", str(pfile),
                    "--devices", "0,",
                    "--csv", str(csv_out),
                    *extra_args,
                ]
                with (
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(bdrv, "expand_sweep", return_value=[bias_cfg]),
                    mock.patch.object(
                        bdrv, "setup_multiple_batched_gemm_dispatchers",
                        return_value=[fake_so],
                    ),
                    mock.patch.object(
                        bdrv, "_run_batch_on_device",
                        return_value=([], [], 0),
                    ),
                ):
                    return bdrv.main()

            self.assertEqual(run_once(["--verify"]), 1)
            self.assertEqual(run_once([]), 0)

    def test_multi_d_driver_fails_verify_on_uncovered_problem(self):
        import gemm_multi_d_full_benchmark as mdrv

        bias_cfg = gu.GemmKernelConfig(
            variant="multi_d", dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", gfx_arch="gfx1250",
            num_d_tensors=1, elementwise_op="MultiDAdd", d_row_broadcast_mask=1,
        )  # fmt: skip
        problems = [
            _problem(128, 128, ([128], [1], "bf16")),
            _problem(128, 128, ([128, 128], [128, 1], "bf16")),
        ]
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "probs.json"
            pfile.write_text(json.dumps({"problems": problems}))
            cfile = Path(td) / "cfg.json"
            cfile.write_text(json.dumps(_te_sweep(_sweep(["comp_tdm"], ["tdm"], TDM_WT))))
            fake_so = Path(td) / "libbias.so"
            fake_so.write_text("")
            csv_out = Path(td) / "out.csv"

            def run_once(extra_args):
                argv = [
                    "gemm_multi_d_full_benchmark.py",
                    str(cfile),
                    "--arch", "gfx1250",
                    "--dtype", "bf16",
                    "--problems", str(pfile),
                    "--devices", "0,",
                    "--csv", str(csv_out),
                    *extra_args,
                ]
                with (
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(mdrv, "expand_sweep", return_value=[bias_cfg]),
                    mock.patch.object(
                        mdrv, "setup_multiple_gemm_dispatchers",
                        return_value=[fake_so],
                    ),
                    mock.patch.object(
                        mdrv, "_run_batch_on_device",
                        return_value=([], [], 0),
                    ),
                ):
                    return mdrv.main()

            self.assertEqual(run_once(["--verify"]), 1)
            self.assertEqual(run_once([]), 0)

    def test_gemm_full_benchmark_routes_multi_d_worker_and_fails_verify_if_uncovered(self):
        import gemm_full_benchmark as gdrv

        self.assertEqual(
            gdrv.worker_setup("gemm_multi_d")[0].name,
            "run_one_gemm_multi_d_kernel.py",
        )
        self.assertEqual(gdrv.worker_setup()[0].name, "run_one_gemm_kernel.py")

        bias_cfg = gu.GemmKernelConfig(
            variant="multi_d", dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", gfx_arch="gfx1250",
            num_d_tensors=1, elementwise_op="MultiDAdd", d_row_broadcast_mask=1,
        )  # fmt: skip
        problems = [
            _problem(128, 128, ([128], [1], "bf16")),
            _problem(128, 128, ([128, 128], [128, 1], "bf16")),
        ]
        captured = {}

        def fake_bench(problems_arg, pairs_arg, built_arg, devices, args, worker_path, *a, **kw):
            captured["worker"] = worker_path.name
            captured["pairs"] = pairs_arg
            captured["problems"] = problems_arg
            return {"measurements": 1, "failures": 0, "skipped": 0, "seconds": 0.0}

        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "probs.json"
            pfile.write_text(json.dumps({"problems": problems}))
            cfile = Path(td) / "cfg.json"
            cfile.write_text(json.dumps(_te_sweep(_sweep(["comp_tdm"], ["tdm"], TDM_WT))))
            fake_so = Path(td) / "libbias.so"
            fake_so.write_text("")
            csv_out = Path(td) / "out.csv"
            argv = [
                "gemm_full_benchmark.py",
                str(cfile),
                "--variant", "gemm_multi_d",
                "--arch", "gfx1250",
                "--dtype", "bf16",
                "--problems", str(pfile),
                "--devices", "0,",
                "--csv", str(csv_out),
                "--verify",
            ]
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(gdrv, "expand_sweep", return_value=[bias_cfg]),
                mock.patch.object(
                    gdrv, "setup_multiple_gemm_dispatchers", return_value=[fake_so]
                ),
                mock.patch.object(gdrv, "benchmark_on_devices", side_effect=fake_bench),
            ):
                rc = gdrv.main()
        self.assertEqual(rc, 1)
        self.assertEqual(captured["worker"], "run_one_gemm_multi_d_kernel.py")
        self.assertEqual(captured["pairs"], [[0], []])
        self.assertEqual(captured["problems"][0]["d_strides"], [(0, 0)])

    def _run_generic_driver(self, problems, configs, *extra):
        """gemm_full_benchmark --variant gemm_multi_d with mocked expansion and
        build; returns (rc, the configs handed to the build or None)."""
        import gemm_full_benchmark as gdrv

        built = {}

        def fake_build(cfgs, **kw):
            built["configs"] = list(cfgs)
            return [Path("lib.so")] * len(cfgs)

        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "probs.json"
            pfile.write_text(json.dumps({"problems": problems}))
            cfile = Path(td) / "cfg.json"
            cfile.write_text(json.dumps(_te_sweep(_sweep(["comp_tdm"], ["tdm"], TDM_WT))))
            argv = [
                "gemm_full_benchmark.py", str(cfile),
                "--variant", "gemm_multi_d", "--arch", "gfx1250", "--dtype", "bf16",
                "--problems", str(pfile), "--devices", "0,",
                "--csv", str(Path(td) / "out.csv"), *extra,
            ]  # fmt: skip
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch.object(gdrv, "expand_sweep", return_value=configs),
                mock.patch.object(gdrv, "setup_multiple_gemm_dispatchers", fake_build),
                mock.patch.object(
                    gdrv,
                    "benchmark_on_devices",
                    return_value={"measurements": 0, "failures": 0, "skipped": 0, "seconds": 0.0},
                ),
            ):
                rc = gdrv.main()
        return rc, built.get("configs")

    def _d_cfg(self, num_d, mask):
        return gu.GemmKernelConfig(
            variant="multi_d", dtype_a="bf16", dtype_b="bf16", dtype_c="bf16",
            tile_m=128, tile_n=128, tile_k=64, wave_m=2, wave_n=2, wave_k=1,
            warp_tile_m=16, warp_tile_n=16, warp_tile_k=32,
            pipeline="comp_tdm", epilogue="tdm", gfx_arch="gfx1250",
            num_d_tensors=num_d, elementwise_op="MultiDAdd", d_row_broadcast_mask=mask,
        )  # fmt: skip

    def test_generic_driver_rejects_d_dtype_that_differs_from_output(self):
        rc, built = self._run_generic_driver(
            [_problem(128, 128, ([128], [1], "fp32"))], [self._d_cfg(1, 1)]
        )
        self.assertEqual(rc, 1)
        self.assertIsNone(built)

    def test_generic_driver_filters_d_incompatible_configs_before_max_kernels(self):
        one_d, two_d = self._d_cfg(1, 1), self._d_cfg(2, 0)
        rc, built = self._run_generic_driver(
            [_problem(128, 128, ([128, 128], [128, 1], "bf16"), ([128, 128], [128, 1], "bf16"))],
            [one_d, two_d],
            "--max-kernels", "1",
        )  # fmt: skip
        self.assertEqual(rc, 0)
        self.assertEqual(built, [two_d])

    def test_problem_key_separates_d_signatures(self):
        import gemm_full_benchmark as gdrv

        base = {"M": 128, "N": 128, "K": 64}
        keys = {
            gdrv.problem_key(base),
            gdrv.problem_key({**base, "d_strides": [(0, 0)]}),
            gdrv.problem_key({**base, "d_strides": [(0, 0), (128, 0)]}),
        }
        keys.add(gdrv.problem_key({**base, "d_strides": [(0, 0)], "elementwise_op": "MultiDMultiply"}))
        self.assertEqual(len(keys), 4)
        self.assertEqual(gdrv.problem_key(base), "128x128x64")

    def test_failures_csv_records_unmeasured_d_pair_shape(self):
        # The 2-D kernel is listed for the bias problem, which it cannot run.
        one_d, two_d = self._d_cfg(1, 1), self._d_cfg(2, 0)
        full = ([128, 128], [128, 1], "bf16")
        problems = [
            _problem(128, 128, ([128], [1], "bf16")),
            _problem(128, 128, full, full),
        ]
        with tempfile.TemporaryDirectory() as td:
            pairs = Path(td) / "pairs.json"
            pairs.write_text(json.dumps({"128x128x64:d=0/0": [two_d.name]}))
            fails = Path(td) / "fails.csv"
            self._run_generic_driver(
                problems, [one_d, two_d],
                "--pairs", str(pairs), "--failures-csv", str(fails),
            )  # fmt: skip
            with open(fails, newline="") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(
            [(r["M"], r["N"], r["K"], r["kind"]) for r in rows],
            [("128", "128", "64", "not-measured")],
        )


if __name__ == "__main__":
    unittest.main()
