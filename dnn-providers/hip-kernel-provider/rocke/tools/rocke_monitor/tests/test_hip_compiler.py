# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""tools/pytest_plugins/rkmon_hip_compiler.py: the monitor checks the HIP compiler rocKE compiles with, found where
rocKE finds it, in the device-only form rocKE compiles in. While the package sits in rocKE's tree, the name and that
form are checked against rocKE's own (rocke.tests.compiler_tools.require_hip_compiler,
rocke.helpers.compile.compile_kernel_via_hip): a change of compiler in rocKE fails the monitor's next test run until
the monitor follows it. No CI job runs these tests (TESTING.md), so a rocKE pull request that makes the change is not
stopped by them.
"""

import ast
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PLUGINS = ROOT / "tools" / "pytest_plugins"
sys.path.insert(0, str(PLUGINS))
# Imported by its folder alone, as the plugin, the node probe and the image's build load it: no rkmon_lib on the path.
import rkmon_hip_compiler as hip  # noqa: E402

SCRIPT = PLUGINS / "rkmon_hip_compiler.py"
# rocKE's Python sources, while the package sits in rocKE's tree: two folders up, at rocKE's top.
ROCKE_PYTHON = ROOT.parent.parent / "platform" / "python" / "rocke"

# A stand-in compiler: it compiles when the folder above its own holds include/hip/hip_runtime.h (as a ROCm release's
# LLVM tools find the release's headers), writes the object -o names, and logs each --offload-arch it is given.
FAKE_COMPILER = """#!/bin/sh
top=$(dirname "$(dirname "$0")")
[ -f "$top/include/hip/hip_runtime.h" ] || {
    echo "rkmon_probe.hip:1:10: fatal error: 'hip/hip_runtime.h' file not found" >&2; exit 1; }
while [ $# -gt 0 ]; do
    case "$1" in -o) out=$2; shift ;; --offload-arch=*) echo "$1" >> "$top/archs" ;; esac; shift
done
echo obj > "$out"
"""


def fake_release(top: pathlib.Path, headers: bool = True, body: str = FAKE_COMPILER):
    """A folder laid out as a release's: bin/<COMPILER> (the stand-in) and, with HEADERS, the HIP header."""
    (top / "bin").mkdir(parents=True)
    compiler = top / "bin" / hip.COMPILER
    compiler.write_text(body)
    compiler.chmod(0o755)
    if headers:
        (top / "include" / "hip").mkdir(parents=True)
        (top / "include" / "hip" / "hip_runtime.h").write_text("")
    return compiler


@unittest.skipUnless(
    (ROCKE_PYTHON / "tests" / "compiler_tools.py").is_file(),
    "the package is not in rocKE's tree",
)
class TestTheCompilerRockeRuns(unittest.TestCase):
    def test_the_name_is_the_one_rocke_looks_for_on_path(self):
        """require_hip_compiler, the gate of rocKE's HIP compile tests, looks COMPILER up on PATH by that name."""
        text = (ROCKE_PYTHON / "tests" / "compiler_tools.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(f'shutil.which("{hip.COMPILER}")', text)

    def test_the_probe_runs_the_compiler_and_flags_rocke_compiles_hip_with(self):
        """compile_kernel_via_hip's compiler argv starts with the name and the device-only flags probe_argv gives, in
        their order."""
        tree = ast.parse(
            (ROCKE_PYTHON / "helpers" / "compile.py").read_text(encoding="utf-8")
        )
        function = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "compile_kernel_via_hip"
        )
        argv = next(
            n.args[0]
            for n in ast.walk(function)
            if isinstance(n, ast.Call)
            and ast.unparse(n.func) == "subprocess.run"
            and n.args
            and isinstance(n.args[0], ast.List)
        )
        leading = []
        for element in argv.elts:
            if not isinstance(element, ast.Constant):
                break
            leading.append(element.value)
        probe = hip.probe_argv(hip.COMPILER, None, "src.hip", "out.co")
        self.assertEqual(leading, probe[: probe.index("src.hip")])


class TestFind(unittest.TestCase):
    def test_found_by_name_on_the_search_path_and_nowhere_else(self):
        with tempfile.TemporaryDirectory() as d:
            compiler = fake_release(pathlib.Path(d) / "release")
            elsewhere = pathlib.Path(d) / "elsewhere"
            elsewhere.mkdir()
            search = os.pathsep.join([str(elsewhere), str(compiler.parent)])
            self.assertEqual(hip.find(search), str(compiler))
            self.assertEqual(hip.find(str(elsewhere)), "")


class TestCompiles(unittest.TestCase):
    def test_a_compile_that_writes_its_object_compiles(self):
        with tempfile.TemporaryDirectory() as d:
            top = pathlib.Path(d) / "release"
            compiler = fake_release(top)
            work = pathlib.Path(d) / "work"
            work.mkdir()
            self.assertEqual(
                hip.compiles(str(compiler), "gfx942", str(work)), (True, "")
            )
            self.assertEqual(
                (top / "archs").read_text().split(), ["--offload-arch=gfx942"]
            )

    def test_without_the_hip_header_it_does_not_and_says_why(self):
        with tempfile.TemporaryDirectory() as d:
            compiler = fake_release(pathlib.Path(d) / "release", headers=False)
            ok, detail = hip.compiles(str(compiler), "gfx942", d)
        self.assertFalse(ok)
        self.assertTrue(detail.startswith("exit 1: "), detail)
        self.assertIn("'hip/hip_runtime.h' file not found", detail)

    def test_exit_0_without_an_object_compiled_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            compiler = fake_release(
                pathlib.Path(d) / "release", body="#!/bin/sh\nexit 0\n"
            )
            self.assertEqual(
                hip.compiles(str(compiler), "gfx942", d), (False, "exit 0")
            )

    def test_a_compiler_past_its_time_does_not_compile(self):
        with tempfile.TemporaryDirectory() as d:
            compiler = fake_release(
                pathlib.Path(d) / "release", body="#!/bin/sh\nexec sleep 30\n"
            )
            self.assertEqual(
                hip.compiles(str(compiler), "gfx942", d, timeout=1),
                (False, "exit 124: timed out after 1s"),
            )

    def test_a_target_with_features_names_an_object_any_file_system_takes(self):
        seen = []

        def run(argv, timeout):
            seen.append(argv[argv.index("-o") + 1])
            return 1, ""

        with tempfile.TemporaryDirectory() as d:
            hip.compiles("cc", "gfx942:xnack+", d, run=run)
        self.assertEqual(pathlib.Path(seen[0]).name, "rkmon_probe-gfx942_xnack_.co")

    def test_a_compiler_that_cannot_start_does_not_compile(self):
        with tempfile.TemporaryDirectory() as d:
            ok, detail = hip.compiles(os.path.join(d, "missing"), "gfx942", d)
        self.assertFalse(ok)
        self.assertTrue(detail.startswith("exit 127: "), detail)

    def test_the_probe_compiles_the_hip_header_for_the_target_or_the_default_one(self):
        seen = []

        def run(argv, timeout):
            seen.append(argv)
            self.assertEqual(
                pathlib.Path(argv[argv.index("-o") - 1]).read_text(), hip.PROBE_SOURCE
            )
            return 1, ""

        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(
                hip.compiles("cc", "gfx950", d, run=run), (False, "exit 1")
            )
            hip.compiles("cc", None, d, run=run)
        self.assertIn("#include <hip/hip_runtime.h>", hip.PROBE_SOURCE)
        self.assertIn("__global__", hip.PROBE_SOURCE)
        self.assertEqual(
            seen[0][:5],
            ["cc", "--offload-device-only", "-x", "hip", "--offload-arch=gfx950"],
        )
        self.assertFalse([a for a in seen[1] if a.startswith("--offload-arch")])


class TestScript(unittest.TestCase):
    def script(self, *args, env=None):
        return subprocess.run(
            [sys.executable, "-I", "-B", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=60,
            env=env,
        )

    def test_it_prints_the_compiler_that_compiles_for_each_target(self):
        with tempfile.TemporaryDirectory() as d:
            top = pathlib.Path(d) / "release"
            compiler = fake_release(top)
            p = self.script("--path", str(compiler.parent), "gfx942", "gfx950")
            self.assertEqual(
                (p.returncode, p.stdout.strip()), (0, str(compiler)), p.stderr
            )
            self.assertEqual(
                (top / "archs").read_text().split(),
                ["--offload-arch=gfx942", "--offload-arch=gfx950"],
            )

    def test_a_compiler_that_cannot_compile_names_the_target(self):
        with tempfile.TemporaryDirectory() as d:
            compiler = fake_release(pathlib.Path(d) / "release", headers=False)
            p = self.script("--path", str(compiler.parent), "gfx942")
        self.assertEqual(p.returncode, hip.EXIT_CANNOT_COMPILE)
        first, _, rest = p.stderr.partition("\n")
        self.assertEqual(
            first, f"{compiler} cannot compile <hip/hip_runtime.h> for gfx942"
        )
        self.assertEqual(first, hip.cannot_compile(str(compiler), "gfx942"))
        self.assertIn("'hip/hip_runtime.h' file not found", rest)

    def test_no_compiler_on_the_search_path_or_on_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.script("--path", d, "gfx942")
            self.assertEqual(
                (p.returncode, p.stderr.strip()),
                (hip.EXIT_NOT_FOUND, f"no {hip.COMPILER} on {d}"),
            )
            p = self.script("gfx942", env={"PATH": d})
        self.assertEqual(
            (p.returncode, p.stderr.strip()),
            (hip.EXIT_NOT_FOUND, f"no {hip.COMPILER} on PATH"),
        )

    def test_its_own_failures_exit_with_codes_no_compiler_fact_uses(self):
        """Python exits 1 on an uncaught error and argparse 2 on a bad command line: neither is a fact about the
        compiler, so the probe's two facts use other codes, and a caller tells them apart.
        """
        self.assertEqual(len({0, 1, 2, hip.EXIT_NOT_FOUND, hip.EXIT_CANNOT_COMPILE}), 5)
        p = self.script()
        self.assertEqual(p.returncode, 2, p.stderr)
        p = self.script("--path", "", "gfx942")
        self.assertEqual(p.returncode, 2, p.stderr)
        self.assertIn("--path is empty: give the folders to look in, as PATH", p.stderr)


if __name__ == "__main__":
    unittest.main()
