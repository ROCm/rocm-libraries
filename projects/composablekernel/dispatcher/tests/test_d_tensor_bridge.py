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
import gemm_utils as gu  # noqa: E402
from codegen_common import (  # noqa: E402
    COMP_TDM_RA_BATCHED_REJECT_REASON,
    D_TENSORS_COMP_TDM_V3_REJECT_REASON,
    TileConfig,
    d_row_broadcast_mask_reject_reason,
    gfx1250_pipeline_reject_reason,
)
from unified_gemm_codegen import (  # noqa: E402
    CKTileKernelGenerator,
    GemmVariant,
    KernelConfig,
    TraitConfig,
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


class TestDTensorRejects(unittest.TestCase):
    def _reason(self, pipeline, epilogue="tdm", **kw):
        kw.setdefault("variant_supported", True)
        return gfx1250_pipeline_reject_reason(
            "gfx1250",
            pipeline,
            epilogue,
            "intrawave",
            num_waves=16 if pipeline == "comp_tdm_v3" else 4,
            warp_tile_k=32,
            dtype_a="bf16",
            dtype_b="bf16",
            layout="rcr",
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
                "gemm_bf16_rcr_compv3_cshuffle_intrawave_True_True_True_False_128x128x64"
                "_2x2x1_32x32x16_multid_MultiDAdd_d1_batched",
                "gemm_bf16_rcr_compv3_default_intrawave_True_True_True_False_128x128x64"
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

    def test_batched_rules(self):
        M, N, B = 48, 256, 4
        p = _problem(
            M,
            N,
            ([B, N], [N, 1], "bf16"),  # per-batch bias
            ([B], [1], "int64"),  # index_select indices: skipped
            ([B, M * N], [M * N, 1], "bf16"),  # per-batch M x N
            ([B, 2 * M * N], [2 * M * N, 1], "bf16"),  # first half of a slab
            batch=B,
        )
        self.assertEqual(
            gu.problem_d_strides(p, batched=True),
            [(0, N), (N, M * N), (N, 2 * M * N)],
        )
        with self.assertRaises(ValueError):
            gu.problem_d_strides(_problem(M, N, ([B, N + 1], [N + 1, 1], "bf16")), True)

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

    def test_d_tensor_fits(self):
        cfg = gu.GemmKernelConfig(
            variant="multi_d", elementwise_op="MultiDAdd", num_d_tensors=2,
            d_row_broadcast_mask=1, epilogue="tdm",
        )  # fmt: skip
        self.assertTrue(gu.d_tensor_fits(cfg, None))
        self.assertTrue(gu.d_tensor_fits(cfg, [(0, 0), (64, 0)]))
        self.assertFalse(gu.d_tensor_fits(cfg, [(64, 0), (0, 0)]))  # D0 not a bias
        self.assertFalse(gu.d_tensor_fits(cfg, [(0, 0)]))  # D count
        mul = gu.GemmKernelConfig(
            variant="multi_d", elementwise_op="MultiDMultiply", num_d_tensors=1
        )
        self.assertFalse(gu.d_tensor_fits(mul, [(0, 0)]))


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


if __name__ == "__main__":
    unittest.main()
