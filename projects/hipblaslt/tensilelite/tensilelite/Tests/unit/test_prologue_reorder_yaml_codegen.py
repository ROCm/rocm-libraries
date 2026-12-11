# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over prologue_reorder_gfx1250.yaml: the gfx1250 TDM prologue issues the first tensor load ahead of the
PrefetchGL2 and LDS address setup it does not read, and cluster kernels carry no WG-unit WGM / WGMXCC block."""
import re
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_CONFIG = "prologue_reorder_gfx1250.yaml"
_GROUPS = [index for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / _CONFIG)]


def _instructions(source):
  lines = []
  for line in source.splitlines():
    text = line.split("//")[0].strip()
    if text and not text.startswith(("/*", ".")):
      lines.append(text)
  return lines


def _first(lines, pattern, start=0):
  return next((i for i in range(start, len(lines)) if re.search(pattern, lines[i])), None)


def _params(name):
  """The parameters the prologue depends on, from the kernel name (TDMStoreInst and ClusterAIDMapping are named only
  when set)."""
  cd = re.search(r"_CD(\d+)_(\d+)_", name)
  return dict(PrefetchGL2=int(re.search(r"_PGL(\d)_", name).group(1)), TDMStoreInst="_TDMSI1" in name,
              ClusterDim=[int(cd.group(1)), int(cd.group(2))] if cd else [1, 1],
              ClusterAIDMapping=-2 if "_CAIDMn2_" in name else -1)


def _check_prologue(name, source):
  # The emitter names a kernel by its file base; the parameters come from the full kernel symbol in the source.
  solution = _params(re.search(r"^(Cijk\w+):", source, re.M).group(1))
  lines = _instructions(source)
  start = _first(lines, r"^label_ASM_Start")
  firstLoad = _first(lines, r"^tensor_load_to_lds")
  shadowInit = _first(lines, r"^label_ShadowInitStart:")
  assert None not in (start, firstLoad, shadowInit), name
  assert firstLoad < shadowInit, name
  # The PrefetchGL2 address setup and the LDS read/write addresses follow the first tensor load; nothing before
  # ShadowInitStart reads or writes them, and they are ready before the first global_prefetch / LDS access.
  for i in range(start, shadowInit):
    assert not re.search(r"vgprLocal(Read|Write)Addr|GL2Prefetch(Addr|Inc|Base)", lines[i]), (name, lines[i])
  lds = _first(lines, r"vgprLocal(Read|Write)Addr", shadowInit)
  assert lds is not None and lds < _first(lines, r"^ds_(load|store)", shadowInit), name
  if solution["PrefetchGL2"]:
    gl2 = _first(lines, r"GL2Prefetch(Addr|Inc|Base)", shadowInit)
    prefetches = [i for i, line in enumerate(lines) if line.startswith("global_prefetch")]
    assert gl2 is not None and gl2 < lds and len(prefetches) > 1 and gl2 < prefetches[1], name
  # TDMStoreInst: the wave-start no-op atomic and its wait stay ahead of the first tensor load.
  atomics = [i for i, line in enumerate(lines[:firstLoad]) if line.startswith("ds_or_b32")]
  assert len(atomics) == (1 if solution["TDMStoreInst"] else 0), name
  if atomics:
    wait = _first(lines, r"^s_wait_dscnt 0", atomics[0] + 1)
    assert wait is not None and wait < firstLoad, name
  # ClusterAIDMapping -2: the cluster remap (its GET_SE_AID_ID message) is kept, ahead of the first tensor load.
  clustered = solution["ClusterDim"][0] * solution["ClusterDim"][1] > 1
  message = _first(lines, r"^s_sendmsg_rtn_b32")
  assert (message is not None) == (clustered and solution["ClusterAIDMapping"] == -2), name
  assert message is None or message < firstLoad, name
  # Cluster kernels take their work-group ids from the cluster remap: no WG-unit WGM or WGMXCC block.
  assert ("label_WGMPositive" in source) == (not clustered), name
  assert ("label_skip_WGMXCC" in source) == (not clustered), name


@pytest.mark.parametrize("index", _GROUPS, ids=["%s:%u" % (_CONFIG, index) for index in _GROUPS])
def test_prologue_reorder_configuration_generates(index):
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import DebugConfig, makeDebugConfig
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly

  assembler, iim = config_harness._toolchain_for("gfx1250")
  path = _DIR / _CONFIG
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
      assert len(forked) == 1, (index, fork)
      solutions += forked
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels) == len(solutions)
  for name, source, error in results:
    assert error == 0, (index, name, error)
    _check_prologue(name, source)
