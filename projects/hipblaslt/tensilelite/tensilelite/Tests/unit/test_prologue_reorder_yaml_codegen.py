# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check of the gfx1250 TDM prologue on existing test configs: the first tensor load is issued ahead of the
PrefetchGL2 and LDS address setup it does not read, and cluster kernels carry no WG-unit WGM / WGMXCC block.
Persistent kernels without PrefetchAcrossPersistent do the same in every compute section (tile). Without a shadow init,
a LoopModel kernel's first load set stays back to back."""
import re
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common"
# (config, BenchmarkProblems index, size group index): TDM A+B kernels with shadow init, so the setup moves.
_CASES = [
  # f32 NN, PrefetchGL2 0 / 1 / 2, no cluster
  ("gemm/gfx12/prefetch_gl2.yaml", 0, 0),
  # f8 TN, PrefetchGL2 1 / 2, ClusterDim 1x1 / 2x2 / 4x4, ClusterAIDMapping -1 / -2
  ("gemm/gfx12/tdm_multicast_gfx1250.yaml", 2, 0),
  # persistent: StreamK StaticGrid, PrefetchGL2 1, ClusterDim 1x1 / 2x2
  ("persistent/gfx1250/streamk/static_cluster_multicast_boundaries.yaml", 0, 4),
  # persistent: DataParallel, PrefetchGL2 1 / 2, ClusterDim 2x2
  ("persistent/gfx1250/data_parallel/cluster_multicast_boundaries.yaml", 0, 4),
  # persistent: StreamK StaticGrid / DynamicWorkQueue / Hybrid
  ("persistent/gfx1250/streamk/tdm_general_batched.yaml", 0, 0),
  # persistent: DataParallel + ReuseAcrossPersistent, two compute sections
  ("gemm/gfx12/tdm_store_gfx1250.yaml", 14, 0),
]


def _instructions(source):
  lines = []
  for line in source.splitlines():
    text = line.split("//")[0].strip()
    if text and not text.startswith(("/*", ".")):
      lines.append(text)
  return lines


def _first(lines, pattern, start=0):
  return next((i for i in range(start, len(lines)) if re.search(pattern, lines[i])), None)


def _check_prologue(kernel, name, source):
  lines = _instructions(source)
  start = _first(lines, r"^label_ASM_Start")
  firstLoad = _first(lines, r"^tensor_load_to_lds")
  shadowInits = [i for i, line in enumerate(lines) if re.match(r"^label_ShadowInitStart(_RAPIterN)?:", line)]
  assert None not in (start, firstLoad) and shadowInits, name
  # One compute section per tile entry: the kernel start, or the persistent loop heads (PersistentLoopStart, and
  # RAP_IterN for ReuseAcrossPersistent's second copy).
  entries = [i for i, line in enumerate(lines) if re.match(r"^label_(PersistentLoopStart|RAP_IterN):", line)]
  assert len(shadowInits) == (2 if kernel["ReuseAcrossPersistent"] else 1), name
  for shadowInit in shadowInits:
    entry = max([i for i in entries if i < shadowInit], default=start)
    sectionStart = start if shadowInit == shadowInits[0] else entry
    sectionLoad = _first(lines, r"^tensor_load_to_lds", entry)
    assert sectionLoad is not None and sectionLoad < shadowInit, name
    # The PrefetchGL2 address setup and the LDS read/write addresses follow the section's first tensor load;
    # nothing before ShadowInitStart reads or writes them, and they are ready before the first global_prefetch /
    # LDS access.
    for i in range(sectionStart, shadowInit):
      assert not re.search(r"vgprLocal(Read|Write)Addr|GL2Prefetch(Addr|Inc|Base)", lines[i]), (name, lines[i])
    lds = _first(lines, r"vgprLocal(Read|Write)Addr", shadowInit)
    assert lds is not None and lds < _first(lines, r"^ds_(load|store)", shadowInit), name
    if kernel["PrefetchGL2"]:
      gl2 = _first(lines, r"GL2Prefetch(Addr|Inc|Base)", shadowInit)
      prefetch = _first(lines, r"^global_prefetch", shadowInit)
      assert gl2 is not None and gl2 < lds and prefetch is not None and gl2 < prefetch, name
  # ClusterAIDMapping -2: the cluster remap (its GET_SE_AID_ID message) is kept, ahead of the first tensor load.
  clustered = kernel["ClusterDim"][0] * kernel["ClusterDim"][1] > 1
  message = _first(lines, r"^s_sendmsg_rtn_b32")
  assert (message is not None) == (clustered and kernel["ClusterAIDMapping"] == -2), name
  assert message is None or message < firstLoad, name
  # Cluster kernels take their work-group ids from the cluster remap: no WG-unit WGM or WGMXCC block.
  assert ("label_WGMPositive" in source) == (not clustered), name
  assert ("label_skip_WGMXCC" in source) == (not clustered), name


def _generate(config, index, group):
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
    process = BenchmarkProcess(problem[0], problem[1 + group], False)
    step = process[0]
    forks = list(constructForkPermutations(step.forkParams, step.paramGroups))
    stages = _candidateSolutionStages(process.problemType, step.constantParams, forks, assembler, debugConfig, iim)
    solutions = runBuildStages([stages], 1)[0].result()
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for name, _source, error in results:
    assert error == 0, (config, index, name, error)
  return [(kernel, name, source) for kernel, (name, source, _error) in zip(kernels, results)]


@pytest.mark.parametrize("config,index,group", _CASES, ids=["%s:%u:%u" % case for case in _CASES])
def test_prologue_reorder_configuration_generates(config, index, group):
  for kernel, name, source in _generate(config, index, group):
    _check_prologue(kernel, name, source)


def test_first_load_set_stays_together_without_shadow_init():
  """No label ends the set without a shadow init: nothing may wait on or read the first load before the last is issued."""
  checked = 0
  for kernel, name, source in _generate("gemm/gfx12/segment_interleave_gfx1250.yaml", 0, 0):
    # A split tile has one load per half; the config's other kernels start with a single load.
    if not (kernel["UseLoopModel"] and kernel["PrefetchGlobalRead"] == 1 and kernel["ForceDisableShadowInit"]
            and kernel["TDMSplitA"] and kernel["TDMSplitB"]):
      continue
    lines = _instructions(source)
    firstLoad = _first(lines, r"^tensor_load_to_lds")
    firstUse = _first(lines, r"^(s_wait_tensorcnt|s_barrier|ds_load)", firstLoad)
    assert sum(line.startswith("tensor_load_to_lds") for line in lines[firstLoad:firstUse]) == 2, name
    checked += 1
  assert checked
