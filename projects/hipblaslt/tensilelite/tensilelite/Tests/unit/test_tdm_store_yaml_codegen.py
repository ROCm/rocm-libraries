# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the tdm_store yamls: every configuration they list is a TDMStoreInst solution of its own, and
every kernel generates and stores D through the TDM block."""
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_FP8 = "tdm_store_fp8_gfx1250.yaml"
_GROUPS = [(config, index) for config in ("tdm_store_gfx1250.yaml", "tdm_store_beta_gfx1250.yaml", _FP8)
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# The groups that list one MatrixInstruction per vector width: bf16 D and int8 D.
_WIDTH_GROUPS = {("tdm_store_gfx1250.yaml", 0), ("tdm_store_gfx1250.yaml", 2), ("tdm_store_beta_gfx1250.yaml", 0),
                 ("tdm_store_beta_gfx1250.yaml", 3)}


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_tdm_store_configuration_generates(config, index):
  """Each group sets TDMStoreInst on and lists only the configurations it tests. A benchmark run drops a configuration
  the solution checks reject, merges configurations that give one solution, and drops a kernel whose generation fails,
  on an SGPR overflow for instance, with a warning only, so the yaml tests pass without them. Here every configuration
  of the group gives a TDMStoreInst solution that no other configuration gives, and every kernel generates without the
  error code of such a drop and stores D with tensor_store_from_lds. The store vector widths of a group that lists one
  MatrixInstruction per vector width are 1, 2, 4 and 8 for bf16 and int8. Both unswapped fp8 tiles use width 16."""
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import DebugConfig, makeDebugConfig
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly

  assembler, iim = config_harness._toolchain_for("gfx1250")
  path = _DIR / config
  yamlConfig = config_harness._load_config(path)
  problem = config_harness._select_benchmark_problem(yamlConfig["BenchmarkProblems"], path, index, None)
  debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
  with config_harness._isolated_globals_with_isa(iim):
    process = BenchmarkProcess(problem[0], problem[1], False)
    step = process[0]
    solutions = []
    for fork in constructForkPermutations(step.forkParams, step.paramGroups):
      # The loop model covers the StaticGrid persistent loops, DataParallel and StreamK 3. The dynamic
      # queues (StreamK 4 and 5) are rejected with it by design (Solution.assignDerivedParameters). Pin
      # the reject rather than skip it, so the pairing cannot start generating unnoticed.
      settings = dict(step.constantParams)
      settings.update(fork)
      dynamic_streamk = settings.get("StreamK", 0) > 3 and not settings.get("StreamKForceDPOnly")
      stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      forked = runBuildStages([stages], 1)[0].result()
      if settings.get("UseLoopModel") and dynamic_streamk:
        assert not forked, (config, index, fork, "loop model + dynamic StreamK must reject")
        continue
      assert len(forked) == 1 and forked[0]["TDMStoreInst"], (config, index, fork)
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    if (config, index) in _WIDTH_GROUPS:
      assert sorted({solution["StoreVectorWidth"] for solution in solutions}) == [1, 2, 4, 8], (config, index)
    if config == _FP8:
      assert problem[0]["UseBeta"] and yamlConfig["GlobalParameters"]["DataInitTypeBeta"] == 1
      assert sorted((s["VectorWidthA"], s["StoreVectorWidth"]) for s in solutions) == [(4, 16), (8, 16)]
      assert all(not s["SourceSwap"] and s["ProblemType"]["DestDataType"].isFloat8() for s in solutions)
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for name, source, error in results:
    assert error == 0 and "tensor_store_from_lds" in source, (config, index, name, error)
