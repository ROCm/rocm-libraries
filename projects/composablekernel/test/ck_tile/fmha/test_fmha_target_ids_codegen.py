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
from types import SimpleNamespace

_CK_ROOT = Path(__file__).resolve().parents[3]
_FMHA_EX = _CK_ROOT / "example" / "ck_tile" / "01_fmha"
_GENERATE_PY = _FMHA_EX / "generate.py"
_ARCH_HPP = _CK_ROOT / "include" / "ck_tile" / "core" / "arch" / "arch.hpp"

sys.path.insert(0, str(_FMHA_EX))
from codegen.arch import (  # noqa: E402
    _KNOWN_TARGET_IDS,
    _NAMED_TARGET_IDS,
    ArchTrait,
    _target_to_id,
    target_ids_prologue,
)

_APIS = ("fwd", "fwd_splitkv", "fwd_appendkv", "pagedkv_prefill", "bwd")
_MACRO = "CK_CMAKE_GPU_TARGET_IDS"
_DEFINE_RE = re.compile(rf"^#define {_MACRO} (\S+)$", re.MULTILINE)
_OVERRIDE_BLOCK_RE = re.compile(
    rf"#if defined\({_MACRO}\)\n#undef {_MACRO}\n#define {_MACRO} \S+\n#endif\n"
)
_ARCH_SUFFIX_RE = re.compile(r"_(gfx[0-9a-z]+)\.cpp$")
_GUARD_OPEN_RE = re.compile(
    r"^#if !defined\(__HIP_DEVICE_COMPILE__\) \|\| \((.+)\)$", re.MULTILINE
)
_GUARD_CLOSE = "#endif // !defined(__HIP_DEVICE_COMPILE__)"


def _generate(targets, output_dir):
    """Run generate.py once per API; return {api: {file name: text}}."""
    sources = {}
    for api in _APIS:
        out = Path(output_dir) / api
        out.mkdir()
        cmd = [sys.executable, str(_GENERATE_PY), "--targets", targets, "--api", api]
        # Receipt 5 emits kernels for every API here, including the main split-KV ones.
        cmd += ["--receipt", "5", "--optdim", "128", "--output_dir", str(out)]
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
    def test_devices(self):
        self.assertEqual(_target_to_id("gfx1201"), "0x1201")
        self.assertEqual(_target_to_id("gfx942"), "0x0942")
        self.assertEqual(_target_to_id("gfx90a:xnack+"), "0x090A")
        self.assertEqual(_target_to_id("GFX1151"), "0x1151")

    def test_named_targets(self):
        # The names _ck_gpu_target_string_to_id() in CMakeLists.txt maps as well.
        self.assertEqual(_target_to_id("gfx11-generic"), "0x11FF")
        self.assertEqual(_target_to_id("gfx11-7-generic"), "0x117F")
        self.assertEqual(_target_to_id("gfx12-generic"), "0x12FF")
        self.assertEqual(_target_to_id("gfx10-3-generic"), "0x103F")
        self.assertEqual(_target_to_id("gfx1250-strict"), "0x1250")

    def test_names_without_an_id(self):
        # Family names and unknown devices are not targets CMake maps either.
        for target in ("gfx115", "gfx125", "gfx9", "gfx1252"):
            with self.subTest(target=target):
                self.assertIsNone(_target_to_id(target))

    def test_ids_match_the_amdgcn_target_id_enum(self):
        # A device added to arch.hpp but not to codegen/arch.py would silently keep
        # the build-wide list.
        text = _ARCH_HPP.read_text()
        body = re.search(
            r"enum\s+(?:class|struct)\s+amdgcn_target_id\b[^{;]*\{(.*?)\};", text, re.S
        )
        self.assertIsNotNone(body, msg="amdgcn_target_id enum not found in arch.hpp")
        enum_ids = {
            int(value, 16)
            for name, value in re.findall(
                r"(GFX\w+)\s*=\s*(0x[0-9A-Fa-f]+)", body.group(1)
            )
        }
        self.assertTrue(enum_ids)
        self.assertEqual(enum_ids, _KNOWN_TARGET_IDS | set(_NAMED_TARGET_IDS.values()))


class TestTargetIdsPrologue(unittest.TestCase):
    """target_ids_prologue() on its own, with a stand-in for an ops get_factory."""

    _GFX11 = ArchTrait("gfx11")
    _GFX12 = ArchTrait("gfx12")

    @classmethod
    def _get_factory(cls, target):
        return SimpleNamespace(
            arch=cls._GFX12 if target.startswith("gfx12") else cls._GFX11
        )

    def _ids(self, arch, targets):
        return _ids(target_ids_prologue(arch, targets, self._get_factory) + "#include")

    def test_only_the_archs_own_targets_in_the_given_order(self):
        targets = ["gfx1151", "gfx1201", "gfx1100"]
        self.assertEqual(self._ids(self._GFX11, targets), ["0x1151", "0x1100"])
        self.assertEqual(self._ids(self._GFX12, targets), ["0x1201"])

    def test_targets_without_an_id_are_skipped(self):
        # One unmapped target must not cost the arch its override: the build-wide
        # list could start with another family.
        self.assertEqual(
            self._ids(self._GFX11, ["gfx1201", "gfx115", "gfx1100"]), ["0x1100"]
        )

    def test_no_override_without_any_id(self):
        self.assertEqual(
            target_ids_prologue(self._GFX11, ["gfx1201", "gfx115"], self._get_factory),
            "",
        )
        self.assertEqual(
            target_ids_prologue(self._GFX11, ["gfx1201"], self._get_factory), ""
        )


class _GeneratedSources(unittest.TestCase):
    TARGETS = None

    @classmethod
    def setUpClass(cls):
        if cls.TARGETS is None:
            raise unittest.SkipTest("base class")
        cls._tmp = tempfile.TemporaryDirectory()
        cls.sources = _generate(cls.TARGETS, cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _kernels(self, api):
        return {n: t for n, t in self.sources[api].items() if _arch(n) is not None}

    def _assert_ids(self, expected):
        """expected: {arch: ids or set of allowed ids}, for every kernel file."""
        for api in _APIS:
            seen = set()
            for name, text in self._kernels(api).items():
                arch = _arch(name)
                seen.add(arch)
                with self.subTest(api=api, file=name):
                    self.assertIn(arch, expected)
                    if isinstance(expected[arch], set):
                        self.assertTrue(_ids(text))
                        self.assertLessEqual(set(_ids(text)), expected[arch])
                    else:
                        self.assertEqual(_ids(text), expected[arch])
            with self.subTest(api=api):
                self.assertIn("gfx12", seen)
                self.assertTrue(seen & {"gfx11", "gfx115"}, msg=sorted(seen))


class TestMixedFamilyTargetIds(_GeneratedSources):
    """gfx11 listed first, as in the build that failed."""

    TARGETS = "gfx1100,gfx1201,gfx1151"

    def test_each_file_selects_the_targets_of_its_own_family(self):
        gfx11_ids = {"0x1100", "0x1151"}
        self._assert_ids({"gfx12": ["0x1201"], "gfx11": gfx11_ids, "gfx115": gfx11_ids})

    def test_split_kv_emits_main_kernels(self):
        # The combine kernels alone would leave the main-kernel write path untested.
        main = [n for n in self._kernels("fwd_splitkv") if "_combine_" not in n]
        self.assertTrue(main)

    def test_override_is_conditional_and_precedes_every_include(self):
        for api in _APIS:
            for name, text in self._kernels(api).items():
                with self.subTest(api=api, file=name):
                    self.assertRegex(_prologue(text), _OVERRIDE_BLOCK_RE)
                    self.assertEqual(text.count(f"#define {_MACRO} "), 1)

    def test_kernel_body_is_guarded_to_host_and_own_arch(self):
        # Narrowing the ids is only correct while no other device pass instantiates
        # the kernel, so every guard must name the file's arch and run to its #endif.
        for api in _APIS:
            for name, text in self._kernels(api).items():
                with self.subTest(api=api, file=name):
                    predicates = _GUARD_OPEN_RE.findall(text)
                    self.assertTrue(predicates)
                    for predicate in predicates:
                        self.assertIn(f"defined(__{_arch(name)}__)", predicate)
                        self.assertIn(f"{_GUARD_CLOSE} || ({predicate})", text)
                    self.assertEqual(text.count(_GUARD_CLOSE), len(predicates))
                    last_line = text.rstrip().splitlines()[-1]
                    self.assertTrue(last_line.startswith(_GUARD_CLOSE), msg=last_line)

    def test_api_files_keep_the_build_wide_list(self):
        for api in _APIS:
            api_files = [n for n in self.sources[api] if _arch(n) is None]
            self.assertTrue(api_files, msg=f"no dispatch file generated for {api}")
            for name in api_files:
                with self.subTest(api=api, file=name):
                    self.assertNotIn(_MACRO, self.sources[api][name])


class TestGenericTargetFirst(_GeneratedSources):
    TARGETS = "gfx11-generic,gfx1201"

    def test_generic_target_selects_its_generic_id(self):
        self._assert_ids({"gfx11": ["0x11FF"], "gfx12": ["0x1201"]})


class TestGenericTargetLast(_GeneratedSources):
    """The build-wide list starts with gfx12 here, so gfx11 files need the override."""

    TARGETS = "gfx1201,gfx11-generic"

    def test_generic_target_selects_its_generic_id(self):
        self._assert_ids({"gfx11": ["0x11FF"], "gfx12": ["0x1201"]})


if __name__ == "__main__":
    unittest.main()
