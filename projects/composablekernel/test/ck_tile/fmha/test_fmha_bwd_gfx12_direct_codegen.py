#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Codegen tests for the gfx12 direct-gradient backward kernels: the per-wave
kernels for hdim 32/64/128 (ck_tile/ops/fmha/kernel/fmha_bwd_gfx12_kernel.hpp)
and the head-dimension-split kernels for hdim 256
(ck_tile/ops/fmha/kernel/fmha_bwd_d256_gfx12_kernel.hpp).

These instances write dQ directly, so the contract is two-sided:

1. Exactly the unpadded batch-mode fp16/bf16 gfx12 instances without bias,
   dropout or determinism use the direct kernels; every other instance of the
   same hdim keeps the generic pipeline.
2. The API dispatch of those instances runs no convert_dq kernel, and every
   other dispatch of the same hdim still does. For hdim 32/64/128 it runs no
   dot_do_o kernel either (void dot trait): the dQ kernel computes D and the
   sink gradient.

Other architectures must not pick the direct kernels up at all.

Pure Python -- no GPU and no HIP toolchain required, only the codegen step.
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_FMHA_EX = (_HERE / ".." / ".." / ".." / "example" / "ck_tile" / "01_fmha").resolve()
_GENERATE_PY = _FMHA_EX / "generate.py"

_HDIMS = (32, 64, 128, 256)


def _kernel_type(hdim):
    return "ck_tile::FmhaBwdD256Gfx12<" if hdim == 256 else "ck_tile::FmhaBwdGfx12<"


_ANY_DIRECT = ("ck_tile::FmhaBwdD256Gfx12<", "ck_tile::FmhaBwdGfx12<")


# Generated file names of the instances that must use the direct kernels.
def _eligible_name_re(hdim):
    return re.compile(
        rf"fmha_bwd_d{hdim}_(bf16|fp16)_batch_.*_maxq0_npad_nbias_ndbias_(mask|nmask)_"
        r"ndropout_ndeterministic_ntl_gfx12\.cpp"
    )


# Dispatch trait arguments of the same instances in fmha_bwd_api.cpp.
_TRAIT_RE = re.compile(r"using dq_dk_dv_trait_ = fmha_bwd_dq_dk_dv_traits_<(.*?)>;\n")


def _eligible_trait_re(hdim):
    return re.compile(
        rf"{hdim}, FmhaBwd(Bf16|Fp16), false, [^,]*Mask<(true|false)>, "
        r"ck_tile::BlockDropoutBwd<false, true,  false>, "
        r"ck_tile::BlockAttentionBiasEnum::NO_BIAS, false, 0, 0, false, false, "
    )


_CONVERT_RE = re.compile(r"std::conditional_t<(true|false), convert_dq_trait_, void>")


def _generate(target, output_dir):
    cmd = [
        sys.executable,
        str(_GENERATE_PY),
        "--targets",
        target,
        "--api",
        "bwd",
        "--receipt",
        "2",
        "--optdim",
        ",".join(str(h) for h in _HDIMS),
        "--output_dir",
        str(output_dir),
    ]
    return subprocess.run(cmd, cwd=_FMHA_EX, capture_output=True, text=True)


class TestFmhaBwdGfx12DirectCodegen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _GENERATE_PY.is_file():
            raise unittest.SkipTest(f"generate.py not found at {_GENERATE_PY}")

    _cache = {}

    def _blobs(self, target, hdim):
        if target not in self._cache:
            tmp = tempfile.TemporaryDirectory()
            self.addClassCleanup(tmp.cleanup)
            self._cache[target] = (tmp.name, _generate(target, tmp.name))
        out_dir, res = self._cache[target]
        self.assertEqual(
            res.returncode,
            0,
            msg=(
                f"generate.py failed for {target}.\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            ),
        )
        out = Path(out_dir)
        kernels = {
            p.name: p.read_text()
            for p in out.glob(f"fmha_bwd_d{hdim}_*.cpp")
            if "convert_dq" not in p.name and "dot_do_o" not in p.name
        }
        self.assertTrue(kernels, msg=f"no hdim {hdim} dq_dk_dv instances for {target}")
        return kernels, (out / "fmha_bwd_api.cpp").read_text()

    def test_gfx12_uses_direct_kernels_for_exactly_the_eligible_instances(self):
        for hdim in _HDIMS:
            with self.subTest(hdim=hdim):
                kernels, _ = self._blobs("gfx1201", hdim)
                users = {
                    name for name, text in kernels.items() if _kernel_type(hdim) in text
                }
                eligible = {
                    name for name in kernels if _eligible_name_re(hdim).fullmatch(name)
                }
                self.assertEqual(
                    len(eligible), 4, msg=f"expected bf16/fp16 x mask/nmask: {eligible}"
                )
                self.assertEqual(users, eligible)
                for name in users:
                    with self.subTest(instance=name):
                        self.assertNotIn("BlockFmhaBwdDQDKDVPipeline<", kernels[name])
                        self.assertIn(
                            "fmha_bwd_dq_dk_dv_needs_zero_dq_acc_", kernels[name]
                        )

    def test_gfx12_direct_dispatch_skips_convert_dq(self):
        for hdim in _HDIMS:
            with self.subTest(hdim=hdim):
                _, api = self._blobs("gfx1201", hdim)
                eligible_traits = set()
                for block in api.split("using dot_do_o_trait_ = ")[1:]:
                    trait = _TRAIT_RE.search(block)
                    if not trait or not trait.group(1).startswith(f"{hdim}, "):
                        continue
                    convert = _CONVERT_RE.search(block)
                    self.assertIsNotNone(convert, msg=block[:400])
                    eligible = (
                        _eligible_trait_re(hdim).match(trait.group(1)) is not None
                    )
                    with self.subTest(trait=trait.group(1)):
                        self.assertEqual(convert.group(1) == "true", not eligible)
                        self.assertEqual(
                            block.startswith("void;"), eligible and hdim != 256
                        )
                    if eligible:
                        eligible_traits.add(trait.group(1))
                self.assertEqual(len(eligible_traits), 4, msg=f"{eligible_traits}")

    def test_other_architectures_keep_the_generic_pipeline(self):
        for target in ("gfx950", "gfx1100", "gfx1151", "gfx1250"):
            for hdim in _HDIMS:
                with self.subTest(target=target, hdim=hdim):
                    kernels, api = self._blobs(target, hdim)
                    users = [
                        name
                        for name, text in kernels.items()
                        if any(t in text for t in _ANY_DIRECT)
                    ]
                    self.assertEqual(users, [])
                    self.assertNotIn("using dot_do_o_trait_ = void;", api)


if __name__ == "__main__":
    unittest.main()
