# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the tdm_store yamls: every configuration they list is a TDMStoreInst solution of its own, and
every kernel generates and stores D through the TDM block."""
import re
from collections import Counter
from pathlib import Path

import pytest

import config_harness
from tdm_store_b_rotate_checks import BRotateChecks

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_B_ROTATE = ("tdm_store_b_rotate_gfx1250.yaml", "tdm_store_b_rotate_beta_gfx1250.yaml")
_GROUPS = [(config, index) for config in ("tdm_store_gfx1250.yaml", "tdm_store_beta_gfx1250.yaml")
           for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config)]
# The groups that list one MatrixInstruction per vector width: bf16 D and int8 D.
_WIDTH_GROUPS = {("tdm_store_gfx1250.yaml", 0), ("tdm_store_gfx1250.yaml", 2), ("tdm_store_beta_gfx1250.yaml", 0),
                 ("tdm_store_beta_gfx1250.yaml", 3)}


def _rotationChecks(kernel):
  """Capture the resolved layout before emission, not the automatic width requested in the yaml."""
  from tensilelite.Components.TDMStoreInst import tdmStoreAbsorbsBRotate
  assert kernel["LDSSegmentBRotate"] and kernel["GlobalSplitU"] in (1, -1) and tdmStoreAbsorbsBRotate(kernel)
  assert kernel["WavefrontSize"] == 32 and kernel["NumThreads"] == 128
  assert kernel["ProblemType"]["UseBeta"] and kernel["ProblemType"]["DestDataType"].numBytes() == 1
  width = kernel["StoreVectorWidth"]
  assert width == kernel["VectorWidthA"] == kernel["GlobalWriteVectorWidth"]
  pad = kernel["_TDMStoreLdsPad"]
  assert pad == (0 if kernel["SourceSwap"] else 8)
  groups = kernel["MIWaveTile"][1] // kernel["VectorWidthB"]
  layout = (kernel["MacroTile0"], kernel["MacroTile1"], groups, pad, width)
  return layout, BRotateChecks(*layout)


def _generateGroup(config, index, forks=(), sources=None):
  """Each group sets TDMStoreInst on and lists only the configurations it tests. A benchmark run drops a configuration
  the solution checks reject, merges configurations that give one solution, and drops a kernel whose generation fails,
  on an SGPR overflow for instance, with a warning only, so the yaml tests pass without them. Here every configuration
  of the group gives a TDMStoreInst solution that no other configuration gives, and every kernel generates without the
  error code of such a drop and stores D with tensor_store_from_lds. The store vector widths of a group that lists one
  MatrixInstruction per vector width are 1, 2, 4 and 8. Entries of forks join the group's ForkParameters, and sources,
  when given, collects the assembly of each kernel."""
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
  if forks:
    problem = [problem[0], dict(problem[1], ForkParameters=problem[1]["ForkParameters"] + list(forks))]
  debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
  with config_harness._isolated_globals_with_isa(iim):
    process = BenchmarkProcess(problem[0], problem[1], False)
    step = process[0]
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
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    if (config, index) in _WIDTH_GROUPS:
      assert sorted({solution["StoreVectorWidth"] for solution in solutions}) == [1, 2, 4, 8], (config, index)
    kernels = generateKernelObjectsFromSolutions(solutions)
    rotations = []
    if config in _B_ROTATE:
      assert len(kernels) == len(solutions), (config, index)
      rotations = [_rotationChecks(kernel) for kernel in kernels]
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels)
  for i, (name, source, error) in enumerate(results):
    assert error == 0 and "tensor_store_from_lds" in source, (config, index, name, error)
    if sources is not None:
      sources.append(source)
    if config in _B_ROTATE:
      layout, checks = rotations[i]
      problems = checks.swapProblems(source) + checks.stagingProblems(source)
      assert not problems, (config, index, name, layout, problems)
      # A plain TDM store still emits when the GSU == 1 skip is lost.
      broken, count = re.subn(r"(?m)^(\s*)s_cbranch_scc1\s+label_BRotate_Unswap_End\w*", r"\1s_nop 0", source, count=1)
      assert count and checks.swapProblems(broken), (config, index, name)
      for op, tag in (("load", "load C"), ("store", "stage D")):
        pattern = rf"\b(ds_{op}_)([bu]\d+)(?=[^\n]*//\s*{tag} element )"
        broken, count = re.subn(pattern, lambda m: m[1] + ("b64" if m[2] == "b32" else "b32"), source, count=1)
        assert count and checks.stagingProblems(broken), (config, index, name, op)
  return [layout for layout, _ in rotations]


@pytest.mark.parametrize("config, index", _GROUPS, ids=["%s:%u" % group for group in _GROUPS])
def test_every_tdm_store_configuration_generates(config, index):
  _generateGroup(config, index)


def _checkBRotateLayouts(config, groups, required):
  actual = Counter(layout for group in groups for layout in group)
  expected = Counter(required)
  assert actual == expected, (config, "missing", expected - actual, "unexpected", actual - expected)


def test_b_rotate_layout_cardinality():
  a, b, extra = (256, 256, 2, 0, 8), (256, 128, 2, 0, 8), (256, 256, 2, 8, 8)
  _checkBRotateLayouts("reordered", [[b, a]], [a, b])
  for groups in ([[a]], [[a, b], [a]], [[a, b, b]], [[a, b, extra]]):
    with pytest.raises(AssertionError, match="unexpected"):
      _checkBRotateLayouts("mutation", groups, [a, b])


@pytest.mark.parametrize("config", _B_ROTATE)
def test_b_rotate_yaml_absorbs_each_layout(config):
  """Require each resolved layout exactly once across all groups and forks."""
  groups = (_generateGroup(config, index) for index, _ in config_harness.benchmark_problem_fingerprints(_DIR / config))
  # MT0, MT1, vIdx groups, pad, resolved vector width. Only the beta yaml adds the narrow read-backs.
  required = [(256, 256, 2, 0, 8), (256, 128, 2, 0, 8), (256, 256, 2, 8, 8), (256, 192, 3, 0, 8)]
  if config == "tdm_store_b_rotate_beta_gfx1250.yaml":
    required.extend([(32, 256, 2, 0, 1), (64, 256, 2, 0, 2), (128, 192, 3, 0, 4)])
  _checkBRotateLayouts(config, groups, required)


# The beta yaml's scalar group, which reads C back one byte at a time, with the loop model added.
_SCALAR = ("tdm_store_b_rotate_beta_gfx1250.yaml", 6)
_LOOP_MODEL = [{"UseLoopModel": [True]}]


def _firstCReadProblems(source):
  """StinkyTofu turns the hardware VA_VDST check off, so the first C read through each segment base of the GSU1 beta
  block needs an s_wait_alu that leaves at most the VALUs younger than the base write outstanding; a stronger wait
  passes as well."""
  from test_TDMStoreInst import _waitCovers
  raw = source.splitlines()
  lines = [line.partition("//")[0].strip() for line in raw]
  start = next((i for i, line in enumerate(raw) if re.match(r"label_GW_B1_FD0_VW\d+_GSU1_\w+:", line)), None)
  if start is None:
    return ["no GSU1 beta block"]
  stop = next((i for i in range(start + 1, len(raw)) if re.match(r"label_(?:GW_B\d|TDMStoreSkip)\w*:", raw[i])),
              len(raw))
  bases = [i for i in range(start, stop)
           if re.match(r"v_(?:add|sub)\w*_u32 ", lines[i]) and re.search(r"//.*(?:upper|lower) segment", raw[i])]
  problems = [] if len(bases) == 2 else ["%u segment bases, expected 2" % len(bases)]
  for i in bases:
    base = lines[i].split()[1].rstrip(",")
    address = re.compile(r"ds_load\w*\s+\S+,\s*" + re.escape(base) + r"(?![\w\]])")
    read = next((k for k in range(i + 1, stop) if address.match(lines[k]) and "load C element" in raw[k]), None)
    if read is None:
      problems.append("no C read through %s" % base)
    elif not _waitCovers(lines, i, read, "va_vdst", ("v_",)):
      problems.append("the first C read through %s does not wait for its base" % base)
  return problems


def test_scalar_beta_group_under_the_loop_model(monkeypatch):
  """The scalar group of the beta yaml (MT32x256x256, HalfPLR 0, ClusterDim [4,4], GSU 1) with UseLoopModel on: the
  kernel emits through the GIR stages, the GSU1 arm skips the register unswap, C is read back and D staged one byte at
  a time through the lower and upper segments, and the first C read through each segment waits for its base."""
  from tensilelite.Components.LoopModel import Emit
  stages, emitStage = [], Emit.girEmitStage

  def girEmitStage(writer, kernel, *args, **kwargs):
    stages.append(kernel["UseLoopModel"])
    return emitStage(writer, kernel, *args, **kwargs)

  monkeypatch.setattr(Emit, "girEmitStage", girEmitStage)
  sources = []
  assert _generateGroup(*_SCALAR, _LOOP_MODEL, sources) == [(32, 256, 2, 0, 1)]
  assert stages and all(stages), "the scalar group must emit through the GIR stages"
  assert [_firstCReadProblems(source) for source in sources] == [[]]
