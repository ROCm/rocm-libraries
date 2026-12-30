# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""gfx950 MXFP8 subtile: pre-shuffled A or B past the 12-bit DTL immediate (DepthU 512, 1024).

A pre-shuffled K step is ``mmaTileShape[0]`` (16) times the unit-stride byte count, which
exceeds the 4095 of MUBUF offset12 from DepthU 512 on. The K steps that do not fit ride in
soffset instead. The DTL immediate offsets the LDS write as well as the global address, so
an immediate-carried step is cancelled in m0 and a soffset-carried step must leave m0 alone.

CPU-only. No GPU, no compile, no hardware access.
"""

import functools
import re

import pytest

from config_harness import emit_kernels_from_config

pytestmark = pytest.mark.unit

_CONFIG = """\
GlobalParameters:
  MXScaleFormat: 1
  PrintSolutionRejectionReason: True
BenchmarkProblems:
  -
    - OperationType: GEMM
      DataType: F8
      DestDataType: B
      ComputeDataType: S
      HighPrecisionAccumulate: True
      MXBlockA: 32
      MXBlockB: 32
      TransposeA: True
      TransposeB: False
      UseBeta: True
      Batched: True
      %(swizzle)s: True
    - InitialSolutionParameters:
      BenchmarkCommonParameters:
        - KernelLanguage: ["Assembly"]
      ForkParameters:
        - MatrixInstruction:
          - [16, 16, 128, 1, 1, %(waveTile)s]
        - DepthU: [%(depthU)d]
        - AssertSummationElementMultiple: [256]
        - PrefetchGlobalRead: [%(pgr)d]
        - PrefetchLocalRead: [1]
        - ScheduleIterAlg: [3]
        - DirectToLds: [1]
        - TransposeLDS: [1]
        - StreamK: [0]
        - StaggerU: [0]
        - InnerUnroll: [1]
        - UseSubtileImpl: [True]
      BenchmarkJoinParameters:
      BenchmarkFinalParameters:
        - ProblemSizes:
          - Exact: [128, 128, 1, 2048]
"""

# MIWT and WG of two MT32x32 tiles (the largest that fits the LDS at DepthU 1024): four waves
# with one MFMA tile each, and one wave with 2x2, whose later subtile rows carry a per-row
# soffset next to the K step.
_WAVE_TILES = (pytest.param("1, 1, 2, 2", id="four_waves"), pytest.param("2, 2, 1, 1", id="one_wave"))

_STEP_MOV = re.compile(r"s_mov_b32 (s\d+), (0x[0-9a-f]+)\s+// (\w): K step (\d+) bytes exceeds offset12")


@functools.lru_cache(maxsize=None)
def _asm(swizzle, depthU, waveTile, tmp_dir, pgr=1):
    path = f"{tmp_dir}/{swizzle}_{depthU}_{waveTile.replace(', ', 'x')}_pgr{pgr}.yaml"
    with open(path, "w") as f:
        f.write(_CONFIG % {"swizzle": swizzle, "depthU": depthU, "waveTile": waveTile, "pgr": pgr})
    results = emit_kernels_from_config(path, limit=2, arch="gfx950", expected_fork_count=1)
    assert len(results) == 1, f"expected 1 kernel, got {len(results)}"
    base, src, err = results[0]
    assert err == 0, f"kernel {base!r} failed to emit: {err}"
    return src


@pytest.fixture(scope="module")
def tmp_dir(tmp_path_factory):
    return str(tmp_path_factory.mktemp("r11"))


def _steps(asm, tc):
    """K step byte counts moved into soffset for tensor tc, in program order."""
    return [int(m.group(4)) for m in _STEP_MOV.finditer(asm) if m.group(3) == tc]


def _immediates(asm):
    return [int(v) for v in re.findall(r"buffer_load_dwordx4[^\n]*\boffset:(\d+)", asm)]


@pytest.mark.parametrize("waveTile", _WAVE_TILES)
@pytest.mark.parametrize("depthU,expectedSteps", [(512, [4096, 6144]), (1024, [4096, 6144, 8192, 10240, 12288, 14336])])
@pytest.mark.parametrize("swizzle,tc", [("SwizzleTensorA", "A"), ("SwizzleTensorB", "B")])
def test_high_k_steps_ride_soffset(swizzle, tc, depthU, expectedSteps, waveTile, tmp_dir):
    """Every K step above 4095 is an s_mov of its exact byte count; no immediate exceeds 4095."""
    asm = _asm(swizzle, depthU, waveTile, tmp_dir)

    steps = _steps(asm, tc)
    assert steps, "no K step moved into soffset"
    assert sorted(set(steps)) == expectedSteps
    assert all(offset <= 4095 for offset in _immediates(asm))


@pytest.mark.parametrize("swizzle,tc", [("SwizzleTensorA", "A"), ("SwizzleTensorB", "B")])
def test_depthu_256_keeps_the_immediate(swizzle, tc, tmp_dir):
    """At DepthU 256 every K step fits offset12, so no K step SGPR is emitted."""
    asm = _asm(swizzle, 256, "1, 1, 2, 2", tmp_dir)

    assert not _steps(asm, tc)
    assert max(_immediates(asm)) == 2048


@pytest.mark.parametrize("pgr", [1, 2, 3])
@pytest.mark.parametrize("swizzle,tc", [("SwizzleTensorA", "A"), ("SwizzleTensorB", "B")])
def test_soffset_k_step_does_not_shift_the_lds_write(swizzle, tc, pgr, tmp_dir):
    """A step carried by soffset leaves the LDS target alone: m0 gets the plain subtile offset."""
    asm = _asm(swizzle, 512, "1, 1, 2, 2", tmp_dir, pgr)

    lines = asm.splitlines()
    movs = [i for i, line in enumerate(lines) if _STEP_MOV.search(line)]
    assert movs
    for i in movs:
        sgprName = _STEP_MOV.search(lines[i]).group(1)
        m0, load = lines[i + 1], lines[i + 2]
        assert re.fullmatch(rf"s_add_u32 m0, s\[sgprLocalWriteBaseAddr{tc}\], \d+", m0.split("//")[0].strip()), m0
        assert f"{sgprName} offen offset:0 lds" in load, load


def test_soffset_k_step_adds_the_subtile_row_soffset(tmp_dir):
    """A subtile row past the first has its own soffset, folded into the K step SGPR."""
    asm = _asm("SwizzleTensorA", 512, "2, 2, 1, 1", tmp_dir)

    assert re.search(r"s_mov_b32 (s\d+), 0x1000\s+// A: K step 4096 bytes exceeds offset12\n"
                     r"s_add_u32 \1, \1, s\d+\s+// A: \+ subtile-row M soffset", asm)
