# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check of the gfx1250 TDM prologue on existing test configs: the first tensor load is issued ahead of the
PrefetchGL2 and LDS address setup it does not read, and cluster kernels carry no WG-unit WGM / WGMXCC block."""
import re
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
# (config, BenchmarkProblems index): non-persistent TDM A+B kernels with shadow init, so the setup moves.
_CASES = [
  # f32 NN, PrefetchGL2 0 / 1 / 2, no cluster
  ("prefetch_gl2.yaml", 0),
  # f8 TN, PrefetchGL2 1 / 2, ClusterDim 1x1 / 2x2 / 4x4, ClusterAIDMapping -1 / -2
  ("tdm_multicast_gfx1250.yaml", 2),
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
  shadowInit = _first(lines, r"^label_ShadowInitStart:")
  assert None not in (start, firstLoad, shadowInit), name
  if kernel.get("UseLoopModel", False):
    # The GIR prologue issues the first loads after ShadowInitStart, so the setup stays in front of it.
    assert any(re.search(r"vgprLocal(Read|Write)Addr", lines[i]) for i in range(start, shadowInit)), name
  else:
    assert firstLoad < shadowInit, name
    # The PrefetchGL2 address setup and the LDS read/write addresses follow the first tensor load; nothing before
    # ShadowInitStart reads or writes them, and they are ready before the first global_prefetch / LDS access.
    for i in range(start, shadowInit):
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


@pytest.mark.parametrize("config,index", _CASES, ids=["%s:%u" % case for case in _CASES])
def test_prologue_reorder_configuration_generates(config, index):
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
    forks = list(constructForkPermutations(step.forkParams, step.paramGroups))
    stages = _candidateSolutionStages(process.problemType, step.constantParams, forks, assembler, debugConfig, iim)
    solutions = runBuildStages([stages], 1)[0].result()
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for kernel, (name, source, error) in zip(kernels, results):
    assert error == 0, (config, index, name, error)
    _check_prologue(kernel, name, source)
