# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


DRIVER = (
    Path(__file__).resolve().parents[5]
    / ".github/scripts/run_rocjitsu_hipblaslt_gemm_race_checks.sh"
)


class GemmDriverTests(unittest.TestCase):
    def test_fetched_rocjitsu_and_runtime_reach_workload(self):
        for layout in ("", os.uname().machine + "-unknown-linux-gnu"):
            with self.subTest(
                runtime_layout=layout
            ), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                payload = root / "payload"
                tools = root / "tools"
                tools.mkdir()
                for name in ("mkdir", "dirname", "date", "tee", "uname", "sed"):
                    (tools / name).symlink_to(shutil.which(name))
                (tools / "python3").symlink_to(sys.executable)
                for name in (
                    "hipblaslt-bench",
                    "hipblaslt_gentest.py",
                    "hipblaslt_template.yaml",
                    "hipblaslt_common.yaml",
                ):
                    path = payload / "bin" / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                runtime = payload / "lib/llvm/lib" / layout
                runtime.mkdir(parents=True)
                (runtime / "libomp.so").touch()
                config = payload / "share/rocjitsu/configs/gfx950_mi350x_kmd.json"
                config.parent.mkdir(parents=True)
                config.write_text("{}")
                emulator = payload / "bin/rocjitsu"
                emulator.write_text(
                    "#!/bin/sh\necho 'rocjitsu 0.3.0'\necho 'git revision: abc123'\n"
                )
                emulator.chmod(0o755)
                recorder = (
                    f"#!{sys.executable}\n"
                    "import json, os, sys\n"
                    "with open(os.environ['CAPTURE'], 'a') as output:\n"
                    " json.dump({'argv': sys.argv, 'env': dict(os.environ)}, output)\n"
                    " output.write('\\n')\n"
                )
                runner = root / "runner"
                runner.mkdir()
                (runner / "rocjitsu_random_gemms.py").write_text(recorder)
                capture = root / "calls.jsonl"
                result = subprocess.run(
                    ["/bin/bash", str(DRIVER)],
                    cwd=root,
                    env={
                        "PATH": str(tools),
                        "LD_LIBRARY_PATH": str(root / "inherited-libs"),
                        "ROCM_PATH": str(payload),
                        "AMDGPU_TARGETS": "gfx950",
                        "RUNNER_DIR": str(runner),
                        "CAPTURE": str(capture),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                calls = [json.loads(line) for line in capture.read_text().splitlines()]
                self.assertEqual(len(calls), 1)
                argv = calls[0]["argv"]
                self.assertEqual(argv[0], str(runner / "rocjitsu_random_gemms.py"))
                for option, value in (
                    ("--rocjitsu", emulator),
                    ("--config", config),
                    ("--rocjitsu-revision", "abc123"),
                ):
                    self.assertEqual(argv[argv.index(option) + 1], str(value))
                self.assertEqual(calls[0]["env"]["ROCM_PATH"], str(payload))
                libraries = calls[0]["env"]["LD_LIBRARY_PATH"].split(os.pathsep)
                for directory in (
                    payload / "lib",
                    payload / "lib/rocm_sysdeps/lib",
                    runtime,
                    root / "inherited-libs",
                ):
                    self.assertIn(str(directory), libraries)


if __name__ == "__main__":
    unittest.main()
