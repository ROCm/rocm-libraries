#!/usr/bin/env python3

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""
Codegen tests for the per-file CK_CMAKE_GPU_TARGET_IDS override of generated FMHA
kernel sources.

ck_tile derives the MMA layout of a translation unit from the first id in
CK_CMAKE_GPU_TARGET_IDS. A build for several families (e.g. gfx1100 and gfx1201)
passes one list to every file, so a kernel file generated for one family would get
the layout of another and fail to compile. Each generated kernel file therefore
narrows the list to the targets of its own arch before any ck_tile include.

The override is only valid because the kernel body is compiled for the host and for
the file's own arch, so the tests also hold that guard in place.

Pure Python -- no GPU and no HIP toolchain required, only the codegen step.
"""

import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_CK_ROOT = Path(__file__).resolve().parents[3]
_FMHA_EX = _CK_ROOT / "example" / "ck_tile" / "01_fmha"
_GENERATE_PY = _FMHA_EX / "generate.py"

sys.path.insert(0, str(_FMHA_EX))
from codegen.arch import _target_to_id  # noqa: E402

_APIS = ("fwd", "fwd_splitkv", "fwd_appendkv", "bwd")
_MACRO = "CK_CMAKE_GPU_TARGET_IDS"
_DEFINE_RE = re.compile(rf"^#define {_MACRO} (\S+)$", re.MULTILINE)
_ARCH_SUFFIX_RE = re.compile(r"_(gfx[0-9a-z]+)\.cpp$")
_BODY_GUARD = "#if !defined(__HIP_DEVICE_COMPILE__) || ("


def _generate(targets, output_dir):
    """Run generate.py once per API; return {api: {file name: text}}."""
    sources = {}
    for api in _APIS:
        out = Path(output_dir) / api
        out.mkdir()
        cmd = [sys.executable, str(_GENERATE_PY), "--targets", targets, "--api", api]
        cmd += ["--receipt", "4", "--optdim", "128", "--output_dir", str(out)]
        res = subprocess.run(cmd, cwd=_FMHA_EX, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"generate.py --api {api} failed:\n{res.stderr}")
        sources[api] = {p.name: p.read_text() for p in out.glob("*.cpp")}
    return sources


def _prologue(text):
    """Everything before the first #include, i.e. what ck_tile headers will see."""
    return text[: text.index("#include")]


def _ids(text):
    """The ids a file narrows the macro to, or None if it leaves it alone."""
    match = _DEFINE_RE.search(_prologue(text))
    return match.group(1).split(",") if match else None


def _arch(name):
    match = _ARCH_SUFFIX_RE.search(name)
    return match.group(1) if match else None


class TestTargetToId(unittest.TestCase):
    def test_known_devices(self):
        self.assertEqual(_target_to_id("gfx1201"), "0x1201")
        self.assertEqual(_target_to_id("gfx942"), "0x0942")
        self.assertEqual(_target_to_id("gfx90a:xnack+"), "0x090A")
        self.assertEqual(_target_to_id("GFX1151"), "0x1151")

    def test_names_without_a_device_id(self):
        # Generic targets, family names and unknown devices keep the build-wide list.
        for target in ("gfx11-generic", "gfx115", "gfx125", "gfx9", "gfx1252"):
            with self.subTest(target=target):
                self.assertIsNone(_target_to_id(target))


class TestMixedFamilyTargetIds(unittest.TestCase):
    """--targets gfx1100,gfx1201,gfx1151: gfx11 listed first, as in the failing build."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.sources = _generate("gfx1100,gfx1201,gfx1151", cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _kernels(self, api):
        return {n: t for n, t in self.sources[api].items() if _arch(n) is not None}

    def test_every_api_generates_both_families(self):
        for api in _APIS:
            archs = {_arch(name) for name in self._kernels(api)}
            with self.subTest(api=api):
                self.assertIn("gfx12", archs)
                self.assertTrue(archs & {"gfx11", "gfx115"}, msg=sorted(archs))

    def test_gfx12_files_select_the_gfx12_target(self):
        for api in _APIS:
            for name, text in self._kernels(api).items():
                if _arch(name) == "gfx12":
                    with self.subTest(api=api, file=name):
                        self.assertEqual(_ids(text), ["0x1201"])

    def test_gfx11_files_select_only_gfx11_targets(self):
        for api in _APIS:
            for name, text in self._kernels(api).items():
                if _arch(name) in ("gfx11", "gfx115"):
                    with self.subTest(api=api, file=name):
                        ids = _ids(text)
                        self.assertTrue(ids)
                        self.assertLessEqual(set(ids), {"0x1100", "0x1151"})

    def test_override_is_conditional_and_precedes_every_include(self):
        for api in _APIS:
            for name, text in self._kernels(api).items():
                with self.subTest(api=api, file=name):
                    prologue = _prologue(text)
                    self.assertIn(f"#if defined({_MACRO})\n#undef {_MACRO}\n", prologue)
                    self.assertEqual(len(_DEFINE_RE.findall(text)), 1)

    def test_kernel_body_is_guarded_to_host_and_own_arch(self):
        # Narrowing the ids is only correct while no other device pass instantiates
        # the kernel, so a file that narrows them must keep this guard.
        for api in _APIS:
            for name, text in self._kernels(api).items():
                with self.subTest(api=api, file=name):
                    self.assertIn(_BODY_GUARD, text)

    def test_api_files_keep_the_build_wide_list(self):
        for api in _APIS:
            api_files = [n for n in self.sources[api] if _arch(n) is None]
            self.assertTrue(api_files, msg=f"no dispatch file generated for {api}")
            for name in api_files:
                with self.subTest(api=api, file=name):
                    self.assertNotIn(_MACRO, self.sources[api][name])


class TestTargetsWithoutDeviceId(unittest.TestCase):
    """A generic target has no single device id, so its arch keeps the build's list."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.sources = _generate("gfx11-generic,gfx1201", cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_generic_arch_emits_no_override_and_others_still_do(self):
        for api in _APIS:
            seen = set()
            for name, text in self.sources[api].items():
                arch = _arch(name)
                seen.add(arch)
                with self.subTest(api=api, file=name):
                    if arch == "gfx11":
                        self.assertNotIn(_MACRO, text)
                    elif arch == "gfx12":
                        self.assertEqual(_ids(text), ["0x1201"])
            with self.subTest(api=api):
                self.assertLessEqual({"gfx11", "gfx12"}, seen)


if __name__ == "__main__":
    unittest.main()
