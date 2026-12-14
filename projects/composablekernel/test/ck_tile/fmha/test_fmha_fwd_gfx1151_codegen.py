# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""FMHA forward codegen tests for the gfx1151 tile table (CPU only)."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_CK_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_CK_ROOT / "example" / "ck_tile" / "01_fmha"))

from codegen.ops.fmha_fwd import KernelComponentFactoryGfx1151, get_fwd_blobs  # noqa: E402


def _kernels(targets, kernel_filter="*_bf16_*"):
    _, kernels = get_fwd_blobs(
        targets=targets,
        kernel_filter=kernel_filter,
        receipt=0,
        optdim_list=[32, 64, 128, 256],
        mask_impl="simplified",
    )
    return kernels


def _whole_kv(kernel):
    t = kernel.F_tile
    return t.F_bk0 == t.F_bk0max and t.F_bk1 == t.F_bn0


def _whole_k(kernel):
    t = kernel.F_tile
    return t.F_bk0 == t.F_bk0max


def _biased(kernel):
    p = kernel.F_pipeline
    return p.F_bias == "bias" and p.F_dropout == "f" and p.F_dpad == "f"


class TestGfx1151Codegen(unittest.TestCase):
    def test_gfx1151_has_its_own_arch(self):
        archs = {k.F_arch.name for k in _kernels(["gfx1151"])}
        self.assertEqual(archs, {"gfx1151"})

    def test_other_gfx115_targets_keep_the_family_tiles(self):
        for target in ("gfx1150", "gfx1152", "gfx1153"):
            with self.subTest(target=target):
                kernels = _kernels([target])
                self.assertEqual({k.F_arch.name for k in kernels}, {"gfx115"})
                self.assertFalse(
                    any(_whole_kv(k) for k in kernels if k.F_hdim in (64, 128))
                )

    def test_family_arch_is_not_compiled_for_gfx1151(self):
        kernels = _kernels(["gfx1150"])
        self.assertIn("!defined(__gfx1151__)", kernels[0].F_arch.preprocessor_check)

    def test_family_target_covers_gfx1151(self):
        # A build that passes only the family target must still get gfx1151 kernels.
        archs = {k.F_arch.name for k in _kernels(["gfx115"])}
        self.assertEqual(archs, {"gfx115", "gfx1151"})

    def test_d128_whole_k_tiles_only_pair_with_biased_pipelines(self):
        d128 = [k for k in _kernels(["gfx1151"]) if k.F_hdim == 128]
        whole = [k for k in d128 if _whole_k(k)]
        self.assertTrue(whole)
        self.assertTrue(all(_biased(k) for k in whole))

    def test_d128_biased_has_both_whole_k_tiles_and_the_family_fallback(self):
        d128 = [k for k in _kernels(["gfx1151"]) if k.F_hdim == 128 and _biased(k)]
        tiles = {(k.F_tile.F_bm0, k.F_tile.F_bn0, k.F_tile.F_bk0) for k in d128}
        self.assertEqual(
            {t for t in tiles if t[2] == 128}, {(64, 32, 128), (128, 64, 128)}
        )
        # Inputs outside the whole-K ranges fall back to the gfx115 tile: every biased
        # pipeline keeps one.
        fallback = {k.F_pipeline.name for k in d128 if k.F_tile.F_bk0 != 128}
        self.assertEqual(fallback, {k.F_pipeline.name for k in d128})

    def test_d128_whole_k_tiles_are_bounded_by_sequence_length(self):
        d128 = [k for k in _kernels(["gfx1151"]) if k.F_hdim == 128 and _biased(k)]
        constraints = {
            k.F_tile.F_bm0: str(k.F_tile.F_constraint)
            for k in d128
            if k.F_tile.F_bk0 == 128
        }
        for c in constraints.values():
            self.assertIn("bias_enum::elementwise_bias", c)
        self.assertIn("a.max_seqlen_q >= 64", constraints[64])
        self.assertIn("a.max_seqlen_q <= 384", constraints[64])
        self.assertIn("a.seqlen_k <= 4096", constraints[64])
        self.assertIn("a.max_seqlen_q > 384", constraints[128])

    def test_d128_tiles_are_ordered_by_rows(self):
        # The generator asserts this ordering; keep the invariant visible here.
        rows = [
            t.F_bm0
            for t in KernelComponentFactoryGfx1151.get_hdim_tile_size_dict("bf16")[
                (128, 128)
            ]
        ]
        self.assertEqual(rows, sorted(rows))

    def test_other_pipelines_match_the_family_tiles(self):
        # Everything except elementwise-bias D128 keeps the family tile table,
        # including the runtime constraints.
        for dtype in ("bf16", "fp16"):

            def tiles(target):
                return {
                    (
                        k.F_hdim,
                        k.F_tile.name,
                        str(k.F_tile.F_constraint),
                        k.F_pipeline.name,
                    )
                    for k in _kernels([target], f"*_{dtype}_*")
                    if not (k.F_hdim == 128 and _biased(k))
                }

            with self.subTest(dtype=dtype):
                self.assertEqual(tiles("gfx1151"), tiles("gfx1150"))

    @staticmethod
    def _tune_config_kernels(target, tile):
        cfg = {
            "schema_version": 1,
            "target": target,
            "dtypes": ["fp16"],
            "tiles": {"fp16": {"128,128": [tile]}},
            "filters": {"mode": ["batch"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tune.json"
            path.write_text(json.dumps(cfg))
            with mock.patch.dict(
                os.environ, {"CK_TILE_FMHA_FWD_CUSTOM_TUNE_CONFIG_FILE": str(path)}
            ):
                return _kernels([target], "*")

    _TILE = dict(
        F_bm0=128, F_bn0=64, F_bk0=32, F_bn1=128, F_bk1=32, F_bk0max=128,
        F_rm0=8, F_rn0=1, F_rk0=1, F_rm1=8, F_rn1=1, F_rk1=1,
        F_wm0=16, F_wn0=16, F_wk0=16, F_wm1=16, F_wn1=16, F_wk1=16,
        F_occupancy=6,
    )  # fmt: skip

    def test_family_tune_config_still_covers_gfx1151(self):
        kernels = self._tune_config_kernels("gfx115", self._TILE)
        self.assertTrue(kernels)
        # Compiled for gfx1151 too, and generated once.
        for k in kernels:
            self.assertEqual(k.F_arch.preprocessor_check, "defined(__gfx115__)")
        self.assertEqual(len({k.name for k in kernels}), len(kernels))

    def test_gfx1151_tune_config_keeps_whole_k_tiles_on_every_pipeline(self):
        whole_k = dict(self._TILE, F_bm0=64, F_rm0=4, F_rm1=4, F_bk0=128)
        kernels = self._tune_config_kernels("gfx1151", whole_k)
        self.assertEqual({k.F_arch.name for k in kernels}, {"gfx1151"})
        self.assertTrue(any(not _biased(k) for k in kernels))
        self.assertEqual(
            len(kernels), len(self._tune_config_kernels("gfx1150", whole_k))
        )


if __name__ == "__main__":
    unittest.main()
