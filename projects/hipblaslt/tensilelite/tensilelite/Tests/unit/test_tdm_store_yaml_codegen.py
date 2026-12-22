# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the tdm_store yamls: every configuration they list is a TDMStoreInst solution of its own, and
every kernel generates and stores D through the TDM block."""
from pathlib import Path
import re

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_GROUPS = [(config, index) for config in ("tdm_store_gfx1250.yaml", "tdm_store_beta_gfx1250.yaml")
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# The groups that list one MatrixInstruction per vector width: bf16 D and int8 D.
_WIDTH_GROUPS = {("tdm_store_gfx1250.yaml", 0), ("tdm_store_gfx1250.yaml", 2), ("tdm_store_beta_gfx1250.yaml", 0),
                 ("tdm_store_beta_gfx1250.yaml", 3)}


_PLAIN = "tdm_store_gfx1250.yaml"
_BETA = "tdm_store_beta_gfx1250.yaml"
# Explicit indices guard against a deleted group quietly disappearing during collection.
_PAP = {
  _PLAIN: {16: (3, 2, False), 17: (0, 2, False), 18: (3, 2, True), 19: (3, 1, False)},
  _BETA: {17: (3, 2, False), 18: (0, 2, False), 19: (3, 1, False)},
}


def _checkPapGroups(config, doc):
  assert doc["TestParameters"]["pap_grid"] == 5 and "client_env" not in doc["TestParameters"]
  assert doc["GlobalParameters"]["DataInitTypeBeta"] == int(config == _BETA)
  found = {}
  for index, (pt, group) in enumerate(doc["BenchmarkProblems"]):
    params = {k: v for item in group["ForkParameters"] for k, v in item.items()}
    if "PrefetchAcrossPersistent" not in params:
      continue
    for key, value in (("PrefetchAcrossPersistent", 1), ("TDMStoreInst", True), ("ScheduleIterAlg", 4),
                       ("PrefetchLocalRead", 1), ("StreamK", 3), ("StreamKForceDPOnly", 1), ("DepthU", 64)):
      assert params[key] == [value], (index, key)
    tdm, = params["TDMInst"]
    pgr, = params["PrefetchGlobalRead"]
    vectors = bool(pt.get("UseBias"))
    assert bool(pt.get("UseScaleAlphaVec")) == vectors
    mi = [[16, 16, 32, 1, 1, 4, 4, 2, 2]]
    if tdm:
      mi.insert(0, [16, 16, 32, 1, 1, 2, 1, 4, 1])
    assert params["MatrixInstruction"] == mi
    found[index] = (tdm, pgr, vectors)
  assert found == _PAP[config]


@pytest.mark.parametrize("config", [_PLAIN, _BETA])
def test_pap_groups_and_strict_twins(config):
  doc = config_harness._load_config(_DIR / config)
  strict = config_harness._load_config(_DIR / config.replace(".yaml", "-strict.yaml"))
  for d in (doc, strict):
    _checkPapGroups(config, d)
    d["TestParameters"].pop("marks")
    d["GlobalParameters"].pop("Architecture")
  assert doc == strict


@pytest.mark.parametrize("remove", [True, False], ids=["missing", "disabled"])
def test_pap_group_check_detects_lost_coverage(remove):
  doc = config_harness._load_config(_DIR / _PLAIN)
  if remove:
    doc["BenchmarkProblems"].pop()
  else:
    next(p for p in doc["BenchmarkProblems"][-1][1]["ForkParameters"]
         if "PrefetchAcrossPersistent" in p)["PrefetchAcrossPersistent"] = [0]
  with pytest.raises(AssertionError):
    _checkPapGroups(_PLAIN, doc)


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_tdm_store_configuration_generates(config, index):
  """Each group sets TDMStoreInst on and lists only the configurations it tests. A benchmark run drops a configuration
  the solution checks reject, merges configurations that give one solution, and drops a kernel whose generation fails,
  on an SGPR overflow for instance, with a warning only, so the yaml tests pass without them. Here every configuration
  of the group gives a TDMStoreInst solution that no other configuration gives, and every kernel generates without the
  error code of such a drop and stores D with tensor_store_from_lds. The store vector widths of a group that lists one
  MatrixInstruction per vector width are 1, 2, 4 and 8."""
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
    pap = _PAP[config].get(index)
    solutions = []
    for fork in constructForkPermutations(step.forkParams, step.paramGroups):
      # The persistent loop is a second dynamic axis the loop model does not model, so that one
      # pairing is rejected by design (Solution.assignDerivedParameters). Pin the reject rather
      # than skip it, so the pairing cannot start generating again unnoticed.
      settings = dict(step.constantParams)
      settings.update(fork)
      persistent = bool(settings.get("StreamK") or settings.get("ReuseAcrossPersistent"))
      stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      forked = runBuildStages([stages], 1)[0].result()
      if settings.get("UseLoopModel") and persistent:
        assert not forked, (config, index, fork, "loop model + persistent must reject")
        continue
      assert len(forked) == 1 and forked[0]["TDMStoreInst"], (config, index, fork)
      if pap:
        sol = forked[0]
        assert sol["PrefetchAcrossPersistent"] and sol["_PrefetchAcrossPersistentEnabled"], (config, index, fork)
        assert (sol["TDMInst"], sol["PrefetchGlobalRead"]) == pap[:2]
        assert sol["TileProcessingStrategy"] == "DataParallel" and sol["WorkAssignment"] == "StaticGrid"
        assert sol["ScheduleIterAlg"] == 4 and not any(x != 1 for x in sol["ClusterDim"])
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    if (config, index) in _WIDTH_GROUPS:
      assert sorted({solution["StoreVectorWidth"] for solution in solutions}) == [1, 2, 4, 8], (config, index)
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for name, source, error in results:
    assert error == 0 and "tensor_store_from_lds" in source, (config, index, name, error)
    if pap:
      assert "STINKY_TOTAL_INST_BYTES" in source and "label_PersistentLoopStart:" in source
      # A store by itself does not prove that the successor reservation issues a prefetch.
      branch = re.search(r"s_cbranch_scc1 (label_PersistentSkipPrefetch\w*)", source)
      assert branch, (config, index, name)
      body = source[branch.end():source.index(branch.group(1) + ":", branch.end())]
      assert ("tensor_load_to_lds " if pap[0] else "buffer_load_") in body
      assert re.search(r"s_(?:c?mov|or)_b32 s\[sgprPersistentPrefetchState\],", body)
