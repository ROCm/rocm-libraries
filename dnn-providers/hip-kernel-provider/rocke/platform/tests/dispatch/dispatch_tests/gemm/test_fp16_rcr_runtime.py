# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU smoke tests for the CK DSL FP16 GEMM dispatcher.

Each run launches the kernel once through ``rocke.run_manifest --untimed``: these
are correctness checks and time nothing.
"""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

import pytest
from rocke.dispatch import GemmRequest, dispatch_gemm_fp16
from rocke.dispatch.gemm import build_kernel
from rocke.helpers import compile_kernel, make_gemm_manifest, write_artifact
from rocke.run_manifest import UNTIMED_LAUNCH_LINE
from rocke.instances.common.gemm_universal import launch_shape_error
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.arch_marks import COVERED_ARCHES
from rocke.tests.subprocess_launcher import (
    rocke_python_command,
    rocke_subprocess_env,
)

pytestmark = pytest.mark.gpu

# The runtime body below builds+launches a code object for the device arch, so gate on
# the exact arch (via the rocke HIP runtime, no torch): on any other device the launch
# would fail with hipError(209) no kernel image.
_ARCH = get_device_arch(0)


@unittest.skipUnless(_ARCH in COVERED_ARCHES, "requires a gfx942 or gfx950 GPU")
class TestDispatchGemmRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = Path(tempfile.mkdtemp(prefix="rocke_dispatch_gemm_test_"))
        req = GemmRequest(M=4096, N=4096, K=4096, arch=_ARCH)
        cls.dispatch_result = dispatch_gemm_fp16(req)
        cls.spec = cls.dispatch_result.spec
        artifact = compile_kernel(build_kernel(cls.dispatch_result), arch=req.arch)
        manifest = make_gemm_manifest(
            artifact=artifact,
            block_m=cls.spec.tile.tile_m,
            block_n=cls.spec.tile.tile_n,
            block_k=cls.spec.tile.tile_k,
            threads_per_block=cls.spec.block_size,
            default_shape=(128, 128, 64),
            args_signature=list(cls.dispatch_result.signature),
            atoms=["dispatcher-fp16-gemm-runtime-test"],
            extra={"dispatcher_kernel_id": cls.dispatch_result.kernel_id.as_dict()},
        )
        write_artifact(artifact, cls.work_dir, manifest)
        cls.hsaco = cls.work_dir / f"{artifact.kernel_name}.hsaco"
        cls.manifest = cls.work_dir / "manifest.json"

    def _run_manifest(
        self, shape: tuple[int, int, int], *, verify: bool, timeout: int = 180
    ) -> str:
        env = rocke_subprocess_env()
        cmd = rocke_python_command(
            "-m",
            "rocke.run_manifest",
            str(self.hsaco),
            str(self.manifest),
            "--shape",
            ",".join(str(x) for x in shape),
            "--untimed",
        )
        if verify:
            cmd.append("--verify")
        proc = subprocess.run(
            cmd,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
        output = (proc.stdout or "") + (proc.stderr or "")
        self.assertEqual(proc.returncode, 0, output[-2500:])
        self.assertIn(UNTIMED_LAUNCH_LINE, output)
        self.assertNotIn("Perf:", output)
        return output

    def test_small_shapes_verify_against_cpu_reference(self):
        # The kernel is the 4096^3 pick, reused at smaller shapes: only shapes
        # inside its launch-shape validity are meaningful (a body without
        # pad_m / pad_n / pad_k has no bounds checks, so a shape below its
        # output tile reads and writes out of bounds). Derive them from the
        # dispatched tile instead of hardcoding one tile size.
        t = self.spec.tile
        for shape in (
            (t.tile_m, t.tile_n, 2 * t.tile_k),
            (2 * t.tile_m, 2 * t.tile_n, 4 * t.tile_k),
        ):
            with self.subTest(shape=shape):
                self.assertIsNone(launch_shape_error(self.spec, *shape))
                out = self._run_manifest(shape, verify=True, timeout=120)
                self.assertIn("bad=0/", out)

    def test_large_example_shapes_launch_without_hang(self):
        # Shapes come from the gfx1151 GEMM README and gfx950 square GEMM study.
        # They are launch-only here because full CPU NumPy references for these
        # sizes are impractical in a smoke test.
        shapes = (
            (512, 512, 8192),
            (1024, 1024, 1024),
            (8192, 512, 512),
            (2048, 2048, 2048),
            (4096, 4096, 512),
            (4096, 4096, 4096),
            (8192, 8192, 8192),
        )
        for shape in shapes:
            with self.subTest(shape=shape):
                self._run_manifest(shape, verify=False, timeout=180)


if __name__ == "__main__":
    unittest.main()
