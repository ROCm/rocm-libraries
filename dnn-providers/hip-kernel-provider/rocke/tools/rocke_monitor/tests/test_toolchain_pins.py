# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The toolchain the checks run with is the live one, pinned: the image's ROCm release and its clang (one pin,
rkmon_lib/build_plan.py's, which the build gives the Dockerfile and the build template suggests), the venvs from their
locks (the image and rk provision alike), and rk doctor's checks of the HIP compiler with the HIP headers and of a
checks venv without torch.
"""

import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from rkmon_lib import (
    build_plan,
    deploy,
    doctor,
    file_types,
    paths,
    settings_file,
)  # noqa: E402
from rkmon_lib.settings_file import FileType  # noqa: E402
import test_build_plan as plans  # noqa: E402  (its build settings documents; its own tests run in their module)

DOCKER = ROOT / "docker"


class TestRocmPin(unittest.TestCase):
    def test_one_pin_everywhere(self):
        """The release and the clang the gates are tuned on, and the GPU targets ROCm's libraries are installed for and
        the HIP compiler is checked with: rkmon_lib/build_plan.py's alone. The build gives each to the Dockerfile as a
        build argument (no ARG there has a default, so a build that is not given one stops), the build template suggests
        the release, by value and in its description, and the package's defaults name no clang: rk doctor compares with
        build_plan's commit."""
        dockerfile = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"(?m)^ARG \w+=.*$", dockerfile), [])
        for value in (
            build_plan.ROCM_RELEASE,
            build_plan.ROCM_CLANG_COMMIT,
            *build_plan.ROCM_LIBRARY_TARGETS,
            *build_plan.HIP_CHECK_TARGETS,
        ):
            self.assertNotIn(value, dockerfile)
        self.assertIn(
            '"${ROCM_CLANG_COMMIT?not given (rkmon build gives it)}"', dockerfile
        )  # the installer checks it
        args = plans.make_plan().args
        self.assertEqual(
            (
                args["ROCM_CLANG_COMMIT"],
                args["ROCM_LIBRARY_TARGETS"],
                args["HIP_CHECK_TARGETS"],
            ),
            (
                build_plan.ROCM_CLANG_COMMIT,
                ",".join(build_plan.ROCM_LIBRARY_TARGETS),
                ",".join(build_plan.HIP_CHECK_TARGETS),
            ),
        )
        defaults = (ROOT / "config.defaults.json").read_text(encoding="utf-8")
        self.assertNotIn(build_plan.ROCM_CLANG_COMMIT, defaults)
        version = file_types.BUILD.load()["properties"]["rocm"]["properties"]["version"]
        self.assertEqual(version["x-template"], build_plan.ROCM_RELEASE)
        self.assertIn(
            f'Keep "{build_plan.ROCM_RELEASE}"',
            settings_file.description(version, "rocm.version"),
        )

    def test_the_build_template_takes_the_release_from_its_one_home(self):
        """The build schema's file names no ROCm release: the build template's value and its description's take
        build_plan.ROCM_RELEASE, whatever it is (file_types.build_values)."""
        text = (ROOT / "schema" / "build_settings.schema.json").read_text(
            encoding="utf-8"
        )
        self.assertNotIn(build_plan.ROCM_RELEASE, text)
        build = file_types.BUILD
        with mock.patch.object(build_plan, "ROCM_RELEASE", "9.8.7"):
            fresh = FileType(
                build.kind,
                build.version,
                build.schema,
                coherence=build.coherence,
                upgrades=build.upgrades,
                template_command=build.template_command,
                template_values=build.template_values,
            )
            written = settings_file.template(fresh)
        self.assertIn('Keep "9.8.7" unless your team needs another', written)
        self.assertRegex(written, r'(?m)^  version: "9\.8\.7"$')

    def test_the_installer_takes_a_release_and_checks_the_clang(self):
        """The installer's fourth argument is the pinned clang commit: a clang that names another stops the build
        (exit 4); the pinned one, or no pin, goes on."""
        install = (DOCKER / "install_rocm.sh").read_text(encoding="utf-8")
        p = subprocess.run(["sh", "-n", str(DOCKER / "install_rocm.sh")])
        self.assertEqual(p.returncode, 0)
        args = install[
            install.index("version=${1:-}") : install.index('case "$version" in')
        ]
        check = install[
            install.index('llvm_bin="$core/lib/llvm/bin"') : install.index(
                "# The HIP compiler and the HIP headers"
            )
        ]
        with tempfile.TemporaryDirectory() as d:
            core = pathlib.Path(d) / "core-10.1"
            (core / "lib/llvm/bin").mkdir(parents=True)
            clang = core / "lib/llvm/bin/clang"
            clang.write_text(
                "#!/bin/sh\necho 'AMD clang version 22.0.0git "
                "(https://github.com/ROCm/llvm-project roc-10.1.0 abc123 aaaa1111)'\n"
            )
            clang.chmod(0o755)

            def run(*argv):
                return subprocess.run(
                    [
                        "sh",
                        "-c",
                        f"set -eu\n{args}core={core}\nname=rocm-installer-10.1.0-5.run\n"
                        f"{check}echo checked\n",
                        "install_rocm.sh",
                        *argv,
                    ],
                    capture_output=True,
                    text=True,
                )

            p = run("10.1.0", "", "gfx942", "bbbb2222")
            self.assertEqual(p.returncode, 4, p.stdout + p.stderr)
            self.assertIn("not the pinned compiler (bbbb2222)", p.stderr)
            self.assertNotIn("checked", p.stdout)
            for pin in ("aaaa1111", ""):
                p = run("10.1.0", "", "gfx942", pin)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                self.assertIn("checked", p.stdout)

    def test_the_installer_brings_the_hip_headers_and_the_hip_compiler_compiles_them(
        self,
    ):
        """The installer runs with the core-dev component (the HIP headers: its default, core, has none), and the
        build stops (exit 3) unless the HIP compiler rocKE's tests run, in the release's LLVM tools, compiles
        <hip/hip_runtime.h> for each GPU target of its third argument, which the build gives from
        build_plan.HIP_CHECK_TARGETS, the targets rk doctor's check compiles for; the compiler's path is recorded. The
        probe is tools/pytest_plugins/rkmon_hip_compiler.py, found by one relative path from the script's folder in
        the package and in the image's build, where the Dockerfile copies it; a probe that fails to run stops the build
        too, never blamed on the release. A blank or malformed list stops it before any download (exit 2).
        """
        install = (DOCKER / "install_rocm.sh").read_text(encoding="utf-8")
        self.assertIn("compo=core,core-dev\n", install)
        self.assertIn(
            'args="deps=install gfx=$gfx rocm compo=$compo gpu-access=user assumeyes"',
            install,
        )
        self.assertEqual(build_plan.HIP_CHECK_TARGETS, ("gfx942", "gfx950"))
        self.assertEqual(build_plan.ROCM_LIBRARY_TARGETS, ("gfx942",))
        targets = plans.make_plan().args["HIP_CHECK_TARGETS"]
        args = install[install.index("version=${1:-}") : install.index("url=$(")]
        snippet = install[
            install.index("# The HIP compiler and the HIP headers") : install.index(
                "mkdir -p /etc/rkmon"
            )
        ]
        # The release's own compiler, in its LLVM tools: it finds the release's HIP headers three folders up.
        fake_compiler = (
            "#!/bin/sh\n"
            'core=$(cd "$(dirname "$0")/../../.." && pwd)\n'
            '[ -f "$core/include/hip/hip_runtime.h" ] || '
            "{ echo \"probe.hip:1:10: fatal error: 'hip/hip_runtime.h' file not found\" >&2; exit 1; }\n"
            'while [ $# -gt 0 ]; do case "$1" in -o) out=$2; shift ;; '
            '--offload-arch=*) echo "$1" >> "$core/archs" ;; esac; shift; done\n'
            'echo obj > "$out"\n'
        )
        hip = paths.plugin_module("rkmon_hip_compiler")
        # The image's build layout: the script in /opt/rkmon/build/, the probe where the Dockerfile's rocm stage copies
        # it.
        dockerfile = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        rocm_stage = dockerfile[dockerfile.index("\nFROM base AS rocm\n") :]
        rocm_stage = rocm_stage[: rocm_stage.index("\nFROM ", 1)]
        self.assertIn("\nCOPY docker/install_rocm.sh /opt/rkmon/build/\n", rocm_stage)
        self.assertIn(
            "\nCOPY tools/pytest_plugins/rkmon_hip_compiler.py /opt/rkmon/tools/pytest_plugins/\n",
            rocm_stage,
        )
        self.assertIn("sh /opt/rkmon/build/install_rocm.sh ", rocm_stage)

        def run(core, hip_targets, here=DOCKER):
            return subprocess.run(
                [
                    "sh",
                    "-c",
                    f"set -eu\nHERE={here}\n{args}core={core}\nllvm_bin={core}/lib/llvm/bin\n"
                    f"work={core / 'work'}\ncompo=core,core-dev\n" + snippet,
                    "install_rocm.sh",
                    "10.1.0",
                    "",
                    hip_targets,
                ],
                capture_output=True,
                text=True,
            )

        def release(name, headers=True, compiler=True):
            core = pathlib.Path(d) / name
            (core / "lib" / "llvm" / "bin").mkdir(parents=True)
            (core / "work").mkdir()
            if compiler:
                (core / "lib" / "llvm" / "bin" / hip.COMPILER).write_text(fake_compiler)
                (core / "lib" / "llvm" / "bin" / hip.COMPILER).chmod(0o755)
            if headers:
                (core / "include" / "hip").mkdir(parents=True)
                (core / "include" / "hip" / "hip_runtime.h").write_text("")
            return core

        with tempfile.TemporaryDirectory() as d:
            image = pathlib.Path(d) / "opt-rkmon"  # /opt/rkmon in the image's build
            (image / "build").mkdir(parents=True)
            (image / "tools" / "pytest_plugins").mkdir(parents=True)
            shutil.copy(hip.__file__, image / "tools" / "pytest_plugins")
            build = image / "build"
            for where, here in (("in the package", DOCKER), ("in the build", build)):
                with self.subTest(where=where):
                    core = release(f"core-dev-{where.split()[-1]}")
                    p = run(core, targets, here)
                    out = p.stdout + p.stderr
                    self.assertEqual(p.returncode, 0, out)
                    self.assertIn(
                        f"{core}/lib/llvm/bin/{hip.COMPILER} compiles <hip/hip_runtime.h> for gfx942 gfx950",
                        out,
                    )
                    self.assertEqual(
                        (core / "archs").read_text().split(),
                        ["--offload-arch=gfx942", "--offload-arch=gfx950"],
                    )
            with self.subTest(case="core alone"):
                p = run(release("core-alone", headers=False), targets)
                out = p.stdout + p.stderr
                self.assertEqual(p.returncode, 3, out)
                self.assertIn("cannot compile <hip/hip_runtime.h> for gfx942", out)
                self.assertIn("'hip/hip_runtime.h' file not found", out)
                self.assertIn("components should bring the HIP compiler", out)
            with self.subTest(case="no compiler"):
                core = release("no-compiler", compiler=False)
                p = run(core, targets)
                self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
                self.assertIn(f"no {hip.COMPILER} on {core}/lib/llvm/bin", p.stderr)
                self.assertIn("components should bring the HIP compiler", p.stderr)
            with self.subTest(case="a probe that fails to run"):
                broken = pathlib.Path(d) / "broken"
                (broken / "build").mkdir(parents=True)
                (broken / "tools" / "pytest_plugins").mkdir(parents=True)
                (
                    broken / "tools" / "pytest_plugins" / "rkmon_hip_compiler.py"
                ).write_text("raise RuntimeError('the probe broke')\n")
                p = run(release("probe-broken"), targets, broken / "build")
                self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
                self.assertIn("the HIP compiler probe failed (exit 1):", p.stderr)
                self.assertIn("RuntimeError: the probe broke", p.stderr)
                self.assertNotIn("components should bring", p.stderr)
            with self.subTest(case="no probe"):
                p = run(release("probe-missing"), targets, pathlib.Path(d) / "nowhere")
                self.assertEqual(p.returncode, 3, p.stdout + p.stderr)
                self.assertIn("no HIP compiler probe at", p.stderr)
            for given in ("", "gfx942;gfx950"):
                with self.subTest(given=given):
                    p = run(pathlib.Path(d) / "core-dev-package", given)
                    self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
                    self.assertIn("is no list of GPU targets", p.stderr)

    def test_the_core_taken_is_the_one_the_installer_added(self):
        """The release's core folder is core-<major.minor> of its version, else the newest one its installer added,
        never merely the newest there: an image that already holds a release (the image test's rocm stage runs its
        fake installs in one) keeps its own apart."""
        install = (DOCKER / "install_rocm.sh").read_text(encoding="utf-8")
        start = install.index("before=$(ls -d /opt/rocm/core-*")
        snippet = install[start : install.index("reported=$(")]
        run_line = '(cd "$work" && sh "$HERE/masked.sh" package_mirror -- bash ./installer.run $args)'
        self.assertIn(run_line, snippet)
        cases = (
            (
                "another release is there",
                ["core-10.1"],
                "core-9.10",
                "9.10.0-2",
                "core-9.10",
            ),
            ("the first install", [], "core-10.1", "10.1.0-5", "core-10.1"),
            (
                "again over itself",
                ["core-9.10", "core-10.1"],
                "core-9.10",
                "9.10.0-2",
                "core-9.10",
            ),
            (
                "a folder named otherwise",
                ["core-10.1"],
                "core-11",
                "11.0.0-1",
                "core-11",
            ),
        )
        with tempfile.TemporaryDirectory() as d:
            for i, (case, there, adds, version, want) in enumerate(cases):
                with self.subTest(case=case):
                    top = pathlib.Path(d) / str(i)
                    top.mkdir()
                    for c in there:
                        (top / c).mkdir()
                    script = snippet.replace(
                        run_line, f"mkdir -p {top}/{adds}"
                    ).replace("/opt/rocm", str(top))
                    p = subprocess.run(
                        [
                            "sh",
                            "-c",
                            "set -eu"
                            + chr(10)
                            + f"version={version}"
                            + chr(10)
                            + f"release={version.split('-')[0]}"
                            + chr(10)
                            + script
                            + 'echo "$core"',
                        ],
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(p.stdout.strip(), str(top / want), p.stderr)


class TestLocks(unittest.TestCase):
    def test_the_image_and_rk_provision_install_the_locks(self):
        dockerfile = (DOCKER / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("requirements/checks.lock.txt", dockerfile)
        self.assertIn("requirements/gen.lock.txt", dockerfile)
        self.assertNotRegex(
            dockerfile, r"-r /opt/rkmon/build/requirements/(checks|gen)\.txt"
        )
        self.assertIn('! /opt/rkmon/venv/bin/python -c "import torch"', dockerfile)
        with tempfile.TemporaryDirectory() as d:
            cfg = {"paths": {"working_dir": d}}
            for which in ("checks", "gen"):
                pip = [
                    c
                    for c in deploy.venv_commands(cfg, which)
                    if c[1:4] == ["-m", "pip", "install"]
                ]
                self.assertTrue(pip[0][-1].endswith(f"requirements/{which}.lock.txt"))

    def test_each_lock_pins_every_line_and_carries_no_torch(self):
        for name, must in (
            (
                "checks.lock.txt",
                (
                    "pytest==9.1.1",
                    "numpy==2.5.4",
                    "ml_dtypes==0.6.0",
                    "pybind11==3.1.0",
                    "cmake==4.4.4",
                ),
            ),
            ("gen.lock.txt", ("Jinja2==3.1.6", "PyYAML==6.0.3")),
        ):
            with self.subTest(lock=name):
                lines = [
                    ln.strip()
                    for ln in (ROOT / "requirements" / name).read_text().splitlines()
                    if ln.strip() and not ln.startswith("#")
                ]
                self.assertTrue(
                    all(re.fullmatch(r"[A-Za-z0-9_.-]+==[\w.]+", ln) for ln in lines),
                    lines,
                )
                for m in must:
                    self.assertIn(m, lines)
                self.assertFalse([ln for ln in lines if ln.lower().startswith("torch")])


class TestDoctorRocm(unittest.TestCase):
    def test_the_hip_compiler_and_the_hip_headers(self):
        hip = paths.plugin_module("rkmon_hip_compiler")
        name = f"{hip.COMPILER} and the HIP headers"
        seen = []

        def run(cmd, timeout=20):
            seen.append(cmd)
            self.assertEqual(timeout, doctor.HIP_PROBE_TIMEOUT_S)
            src = pathlib.Path(cmd[cmd.index("-o") - 1]).read_text()
            self.assertIn("#include <hip/hip_runtime.h>", src)
            self.assertIn("__global__", src)
            pathlib.Path(cmd[cmd.index("-o") + 1]).write_text("obj")
            return 0, ""

        compiler = f"/opt/rocm/core-x/lib/llvm/bin/{hip.COMPILER}"
        ok = doctor.hip_check("", run_=run, compiler=compiler)
        self.assertEqual((ok.name, ok.status), (name, "PASS"))
        self.assertIn("gfx942, gfx950", ok.found)
        # One device-only compile, as rocKE's, for each of the review's GPU targets.
        self.assertEqual(
            [c[:5] for c in seen],
            [
                [
                    compiler,
                    "--offload-device-only",
                    "-x",
                    "hip",
                    "--offload-arch=gfx942",
                ],
                [
                    compiler,
                    "--offload-device-only",
                    "-x",
                    "hip",
                    "--offload-arch=gfx950",
                ],
            ],
        )
        # A compiler that exits 0 but writes no object compiled nothing.
        empty = doctor.hip_check(
            "", run_=lambda cmd, timeout=20: (0, ""), compiler="/x/c"
        )
        self.assertEqual(empty.status, "WARN")
        self.assertIn("for gfx942 (exit 0)", empty.found)

        def only_942(cmd, timeout=20):
            if "--offload-arch=gfx942" in cmd:
                pathlib.Path(cmd[cmd.index("-o") + 1]).write_text("obj")
                return 0, ""
            return 1, "error: cannot find ROCm device library for gfx950"

        one = doctor.hip_check("", run_=only_942, compiler="/x/c")
        self.assertEqual(one.status, "WARN")
        self.assertIn(
            "for gfx950 (exit 1: error: cannot find ROCm device library", one.found
        )
        self.assertIn("docker/install_rocm.sh installs them", str(one.fix))
        bad = doctor.hip_check(
            "",
            run_=lambda cmd, timeout=20: (
                1,
                "fatal error: 'hip/hip_runtime.h' file not found",
            ),
            compiler="/x/c",
        )
        self.assertEqual(bad.status, "WARN")
        self.assertIn("hip_runtime.h", bad.found)
        none = doctor.hip_check("", compiler="")
        self.assertEqual((none.name, none.status), (name, "WARN"))
        self.assertIn(f"no {hip.COMPILER} in ROCm's LLVM tools or on PATH", none.found)
        self.assertIn("they skip", none.found)
        # Without the compiler the fix is an image of this package, which carries ROCm, wherever the doctor runs.
        self.assertEqual(str(none.fix), str(doctor.image_fix()))

        with mock.patch.dict(doctor.os.environ, {"RKMON_CONTAINER": "1"}):
            boxed = doctor.hip_check("", compiler="")
        self.assertIn("run an image built by this package", str(boxed.fix))
        # In the container, without the HIP headers: the image built again, named to the deployment by image.tag, then
        # the confirm.
        with mock.patch.dict(doctor.os.environ, {"RKMON_CONTAINER": "1"}):
            rebuilt = doctor.hip_check(
                "",
                run_=lambda cmd, timeout=20: (
                    1,
                    "fatal error: 'hip/hip_runtime.h' file not found",
                ),
                compiler="/x/c",
            )
            wrapper = doctor.wrapper_name()
        self.assertEqual(
            str(rebuilt.fix),
            "build the image again (QUICK_BUILD_GUIDE.md; docker/install_rocm.sh installs them), then set image.tag "
            f"in your deploy settings file to its tag, then {wrapper} confirm",
        )

    def test_the_hip_compiler_is_found_as_the_checks_tests_find_it(self):
        """In ROCm's LLVM tools, which the checks put on their tests' PATH first, else on PATH: where rocKE's tests
        look for it (rocke.tests.compiler_tools.require_hip_compiler)."""
        hip = paths.plugin_module("rkmon_hip_compiler")
        with tempfile.TemporaryDirectory() as d:
            llvm_bin = pathlib.Path(d) / "core-10.1" / "lib" / "llvm" / "bin"
            on_path = pathlib.Path(d) / "on-path"
            for folder in (llvm_bin, on_path):
                folder.mkdir(parents=True)
                (folder / hip.COMPILER).write_text("#!/bin/sh\n")
                (folder / hip.COMPILER).chmod(0o755)
            empty = pathlib.Path(d) / "empty"
            empty.mkdir()
            with mock.patch.dict(doctor.os.environ, {"PATH": str(on_path)}):
                self.assertEqual(
                    doctor.hip_compiler_path(str(llvm_bin)),
                    str(llvm_bin / hip.COMPILER),
                )
                self.assertEqual(
                    doctor.hip_compiler_path(""), str(on_path / hip.COMPILER)
                )
            with mock.patch.dict(doctor.os.environ, {"PATH": str(empty)}):
                self.assertEqual(doctor.hip_compiler_path(str(empty)), "")
                # hipcc, which rocKE no longer runs, is not the HIP compiler.
                (empty / "hipcc").write_text("#!/bin/sh\n")
                (empty / "hipcc").chmod(0o755)
                self.assertEqual(doctor.hip_compiler_path(str(empty)), "")

    def test_the_checks_venv_has_no_torch(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "bin").mkdir()
            (pathlib.Path(d) / "bin" / "python").write_text("")
            self.assertEqual(
                doctor.venv_torch_check(d, run_=lambda cmd: (1, "")).status, "PASS"
            )
            bad = doctor.venv_torch_check(d, run_=lambda cmd: (0, ""))
            self.assertEqual(bad.status, "FAIL")
            # the checks venv is the image's: its fix is an image of this package
            self.assertEqual(str(bad.fix), str(doctor.image_fix()))
        self.assertEqual(doctor.venv_torch_check("/nonexistent").status, "SKIP")


if __name__ == "__main__":
    unittest.main()
