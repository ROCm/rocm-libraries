# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the tdm_store yamls: every configuration they list is a TDMStoreInst solution of its own, and
every kernel generates and stores D through the TDM block."""
from pathlib import Path

import pytest

import config_harness
from test_TDMStoreInst import _PARTIAL_STORE, _SLOT_STORE, _TD_STORE

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_GROUPS = [(config, index) for config in ("tdm_store_gfx1250.yaml", "tdm_store_beta_gfx1250.yaml")
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# The groups that list one MatrixInstruction per vector width: bf16 D and int8 D, and the fp32 workspace of a GSU
# MultipleBuffer kernel, at GlobalSplitU=-1 and at a static GlobalSplitU, and of the StreamK partial tiles, and the
# int32 workspace of an int8 GEMM at GlobalSplitU=-1.
_WIDTH_GROUPS = {("tdm_store_gfx1250.yaml", 0), ("tdm_store_gfx1250.yaml", 2), ("tdm_store_gfx1250.yaml", 16),
                 ("tdm_store_gfx1250.yaml", 19), ("tdm_store_gfx1250.yaml", 20),
                 ("tdm_store_beta_gfx1250.yaml", 0), ("tdm_store_beta_gfx1250.yaml", 3)}
# The groups of a static GlobalSplitU MultipleBuffer kernel whose workspace keeps buffer_store, which TDMStoreInst takes
# for the final-D store of its GSU == 1 path and of its PostGSU kernel.
_WORKSPACE_ON_BUFFER_STORE_GROUPS = {("tdm_store_gfx1250.yaml", 18)}
# The groups of the fp32 workspace of a GSU MultipleBuffer kernel, at a static GlobalSplitU of 1 (group 0), whose GSU>1
# pass a split-K setting reaches at run time, as at -1 and 2, and of a StreamK 3 kernel, which the TDM block takes:
# every kernel sets _TDMStoreWorkspace and stores its workspace, MB, as one TDM block, and a StreamK kernel also stores
# its partial tiles through the block, with no buffer_store to SrdWS.
_FP32_WORKSPACE_TDM_GROUPS = {("tdm_store_gfx1250.yaml", 0), ("tdm_store_gfx1250.yaml", 16),
                              ("tdm_store_gfx1250.yaml", 17), ("tdm_store_gfx1250.yaml", 19)}
_STREAMK_WORKSPACE_TDM_GROUPS = {("tdm_store_gfx1250.yaml", 19)}
# The groups whose GSU>1 pass writes a workspace the TDM block takes beyond the fp32 MultipleBuffer kernel: int32,
# complex float and complex double partials and the MB store of AdaptiveGemmGSUA. Every kernel that takes it stores
# its workspace, MB, as one TDM block.
_WORKSPACE_TDM_GROUPS = {("tdm_store_gfx1250.yaml", 20), ("tdm_store_gfx1250.yaml", 21), ("tdm_store_gfx1250.yaml", 22),
                         ("tdm_store_gfx1250.yaml", 23)}
# The groups of an AdaptiveGemmGSUA kernel, whose GSU>1 pass also holds the MBSK store: its slots keep buffer_store,
# to SrdTD.
_GSUA_GROUPS = {("tdm_store_gfx1250.yaml", 22)}


def _workspaceBlocks(stores):
  """The MB blocks of beta 0 among the store blocks of a kernel: its workspace store."""
  return [block for key, block in stores.items() if key[0].split("_")[-1] == "MB" and key[1] == "0"]


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_tdm_store_configuration_generates(config, index):
  """Each group sets TDMStoreInst on and lists only the configurations it tests. A benchmark run drops a configuration
  the solution checks reject, merges configurations that give one solution, and drops a kernel whose generation fails,
  on an SGPR overflow for instance, with a warning only, so the yaml tests pass without them. Here every configuration
  of the group gives a TDMStoreInst solution that no other configuration gives, and every kernel generates without the
  error code of such a drop and stores D with tensor_store_from_lds. The store vector widths of a group that lists one
  MatrixInstruction per vector width are 1, 2, 4 and 8. A MultipleBufferSingleKernel kernel keeps the buffer_store of
  its workspace slots, which keeps them in L2 for the workgroup that reads them back; without AdaptiveGemmGSUA it takes
  no other workspace store through the TDM block, and with it it also holds the MB store, which the block takes. A
  static GlobalSplitU MultipleBuffer kernel whose workspace keeps buffer_store stores the
  workspace slices of its GSU>1 pass, MB, with its buffer_store cascade, stores D through the block in both betas of
  its GSU == 1 path, and has a PostGSU kernel of the TDMStoreInst name that stores D with tensor_store_from_lds. The
  fp32 workspace of a GSU MultipleBuffer and of a StreamK 3 kernel goes through the block, so a workspace that falls
  back to buffer_store fails here, the partial tiles of a StreamK kernel included."""
  from test_TDMStoreInst import _stores
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import DebugConfig, makeDebugConfig
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions
  from tensilelite.KernelHelperNaming import initConversionKernelObjects
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly
  from tensilelite.KernelWriterConversion import TDM_STORE_INST_SUFFIX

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
      stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      forked = runBuildStages([stages], 1)[0].result()
      assert len(forked) == 1 and forked[0]["TDMStoreInst"], (config, index, fork)
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    if (config, index) in _WIDTH_GROUPS:
      assert sorted({solution["StoreVectorWidth"] for solution in solutions}) == [1, 2, 4, 8], (config, index)
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
    workspaceOnBufferStore = (config, index) in _WORKSPACE_ON_BUFFER_STORE_GROUPS
    postGSU = [writer for solution in solutions for writer in initConversionKernelObjects(solution, iim)] \
      if workspaceOnBufferStore else []
    postGSU = [(writer.getKernelName(), writer.getSourceFileString()[1]) for writer in postGSU]
  assert kernels and len(results) == len(kernels)
  dualPath = 0
  for kernel, (name, source, error) in zip(kernels, results):
    assert error == 0 and "tensor_store_from_lds" in source, (config, index, name, error)
    if kernel["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel" and not kernel["AdaptiveGemmGSUA"]:
      assert _SLOT_STORE.search(source) and not kernel.get("_TDMStoreWorkspace"), (config, index, name)
    if workspaceOnBufferStore:
      stores = _stores(source)
      assert kernel["GlobalSplitU"] > 1 and not kernel.get("_TDMStoreWorkspace"), (config, index, name)
      assert stores[("MB", "0")]["stores"] and not stores[("MB", "0")]["tdm"], (config, index, name, stores[("MB", "0")])
      assert all(stores[("GSU1", beta)]["tdm"] for beta in "01"), (config, index, name)
    # The fp32 workspace of these groups goes through the block in every kernel: one TDM block with no NonEdge block and
    # no buffer_store, and no partial tile of a StreamK kernel left on buffer_store.
    if (config, index) in _FP32_WORKSPACE_TDM_GROUPS:
      assert kernel.get("_TDMStoreWorkspace"), (config, index, name)
      workspace = _workspaceBlocks(_stores(source))
      assert workspace and all(len(block["then"]) == 1 and block["tdm"] == block["then"] and not block["nonEdge"]
                               and not block["buffer"] for block in workspace), (config, index, name, workspace)
    # The partial-tile flushes lie outside the store blocks, so the kernel holds more tensor stores than its blocks.
    if (config, index) in _STREAMK_WORKSPACE_TDM_GROUPS:
      inBlocks = sum(len(block["tdm"]) + block["nonEdgeTdm"] for block in _stores(source).values())
      assert not _PARTIAL_STORE.search(source) and source.count("tensor_store_from_lds ") > inBlocks, (config, index, name)
    # The occupancy guard may keep the 4-byte workspace of a larger tile of 1-byte D on buffer_store.
    if (config, index) in _WORKSPACE_TDM_GROUPS and kernel.get("_TDMStoreWorkspace"):
      workspace = _workspaceBlocks(_stores(source))
      assert workspace and all(len(block["then"]) == 1 and block["tdm"] == block["then"] for block in workspace), \
        (config, index, name)
    # A MultipleBuffer kernel whose batch stores one element at a time holds the MB store alone; a
    # MultipleBufferSingleKernel kernel holds both.
    if (config, index) in _GSUA_GROUPS and kernel["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel":
      assert ("MBSK", "0") in _stores(source) and ("MB", "0") in _stores(source), (config, index, name)
    if (config, index) in _GSUA_GROUPS and ("MBSK", "0") in _stores(source):
      dualPath += 1
      assert _stores(source)[("MBSK", "0")]["stores"] and _TD_STORE.search(source), (config, index, name)
  assert (config, index) not in _WORKSPACE_TDM_GROUPS or any(k.get("_TDMStoreWorkspace") for k in kernels), (config, index)
  assert (config, index) not in _GSUA_GROUPS or dualPath, (config, index)
  assert not workspaceOnBufferStore or postGSU
  for name, source in postGSU:
    assert name.endswith(TDM_STORE_INST_SUFFIX) and "tensor_store_from_lds" in source, (config, index, name)
