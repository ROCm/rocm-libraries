# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Codegen check over the DecouplePGR yamls: every configuration they list is a solution of its own, and every
kernel of a divergent pair runs the thin-first schedule in its main loop: one TENSORcnt gate per trip, and the
single-buffered refill first in each trip, behind an LDS wait that retires every read of the single-buffered side,
the workgroup barrier and, under a cluster, the trip's cluster wait."""
import functools
import re
from pathlib import Path

import pytest

import config_harness

pytestmark = pytest.mark.unit
_DIR = Path(__file__).resolve().parents[1] / "common/gemm/gfx12"
_YAMLS = ("decouple_pgr_gfx1250.yaml", "decouple_pgr_cluster_gfx1250.yaml", "decouple_pgr_persistent_gfx1250.yaml")
# (yaml, BenchmarkProblems entry, size group within it): every group, not only an entry's first
_GROUPS = [(config, problem, group) for config in _YAMLS
           for problem, entry in enumerate(config_harness._load_config(_DIR / config)["BenchmarkProblems"])
           for group in range(1, len(entry))]
_TDM = re.compile(r"tensor_load_to_lds s\[sgprtdm(\w+?)Group0")
_SET = re.compile(r"^\.set sgpr(tdm\w+?Group0), (\d+)$", re.M)
_DSOP = re.compile(r"ds_\w+ ")
_DSREAD = re.compile(r"ds_load\w* v\[[^\]]*\], v\[vgprLocalReadAddr(\w+?)[+\]]")


@functools.lru_cache(maxsize=None)
def _emit(config, problemIndex, group):
  """The group's forks, one solution each: (fork, solution, kernel name, source, error) per kernel."""
  from tensilelite.BenchmarkBuild import runBuildStages
  from tensilelite.BenchmarkProblems import _candidateSolutionStages
  from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
  from tensilelite.Common.Types import DebugConfig, makeDebugConfig
  from tensilelite.create_library.run import generateKernelObjectsFromSolutions
  from tensilelite.KernelWriterAssembly import KernelWriterAssembly

  assembler, iim = config_harness._toolchain_for("gfx1250")
  path = _DIR / config
  yamlConfig = config_harness._load_config(path)
  problem = config_harness._select_benchmark_problem(yamlConfig["BenchmarkProblems"], path, problemIndex, None)
  debugConfig = makeDebugConfig(yamlConfig.get("GlobalParameters", {}))
  index = (problemIndex, group)
  with config_harness._isolated_globals_with_isa(iim):
    process = BenchmarkProcess(problem[0], problem[group], False)
    step = process[0]
    forks, solutions = [], []
    for fork in constructForkPermutations(step.forkParams, step.paramGroups):
      stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork], assembler, debugConfig, iim)
      forked = runBuildStages([stages], 1)[0].result()
      assert len(forked) == 1, (config, index, fork)
      forks.append(fork)
      solutions += forked
    assert len(set(solutions)) == len(solutions), (config, index, [str(solution) for solution in solutions])
    kernels = generateKernelObjectsFromSolutions(solutions)
    results = config_harness._ch.emit_prepared_kernels(KernelWriterAssembly(assembler, DebugConfig()), kernels,
                                                       splitGSU=False, canonical=False)
  assert kernels and len(results) == len(kernels) == len(solutions), (config, index)
  return tuple((fork, solution, name, source, error)
               for fork, solution, (name, source, error) in zip(forks, solutions, results))


def _mainLoop(source):
  """The main loop's instructions, comments and blank lines dropped."""
  body = source[source.index("label_LoopBeginL:"):source.index("label_LoopEndL:")]
  return [c for c in (line.split("//")[0].strip() for line in body.split("\n")) if c]


def _drained(window, thinTensors):
  """True when, at the last s_wait_dscnt ahead of the last workgroup barrier in window, no read of the
  single-buffered side can still be in flight. LDS operations retire in order, so the N that s_wait_dscnt N lets
  through are the N most recent ones, and none of them may read the single-buffered side."""
  barrier = [k for k, c in enumerate(window) if c == "s_barrier_wait -1"]
  waits = [k for k, c in enumerate(window[:barrier[-1]]) if c.startswith("s_wait_dscnt ")] if barrier else []
  if not waits:
    return False
  inFlight = int(window[waits[-1]].split()[1], 0)
  ops = [c for c in window[:waits[-1]] if _DSOP.match(c)]
  if inFlight > len(ops):
    return False
  return not any(m and m.group(1) in thinTensors
                 for m in (_DSREAD.match(c) for c in ops[len(ops) - inFlight:] if inFlight))


def thinFirstViolations(code, sets, thin, cluster):
  """The thin-first rules one main loop breaks. code: its instructions; sets: descriptor name -> SGPR; thin: the
  single-buffered tensor; cluster: whether the kernel runs under a cluster. The single-buffered side is its tensor's
  descriptor set and its scale's own set where it has one; a trip is one refill of the double-buffered tensor (a NULL
  one on the last trips), so a loop with several trips has one per trip."""
  thick = "B" if thin == "A" else "A"
  thinSets = {sets[n] for n in ("tdm%sGroup0" % thin, "tdmMXS%sGroup0" % thin) if n in sets}
  tdms = [(i, sets.get("tdm%sGroup0" % m.group(1)) in thinSets, sets.get("tdm%sGroup0" % m.group(1)) == sets["tdm%sGroup0" % thick])
          for i, c in enumerate(code) for m in [_TDM.match(c)] if m]
  trips = [i for i, _, isData in tdms if isData]
  if not trips or not any(isThin for _, isThin, _ in tdms):
    return ["no single-buffered and double-buffered refill pair in the loop"]
  bad = []
  gates = sum(1 for c in code if c.startswith("s_wait_tensorcnt"))
  if gates != len(trips):
    bad.append("%d TENSORcnt gates for %d trips" % (gates, len(trips)))
  if not tdms[0][1]:
    bad.append("the loop's first refill is not the single-buffered one")
  prev = -1
  for t in trips:
    if not any(prev < i < t for i, isThin, _ in tdms if isThin):
      bad.append("a trip that refills the double-buffered tensor without a single-buffered refill ahead of it")
    prev = t
  lastThin, prevWasThin = -1, False
  for i, isThin, _ in tdms:
    if isThin and not prevWasThin:
      ahead = code[lastThin + 1:i]
      if not _drained(ahead, (thin, "MXS" + thin)):
        bad.append("a single-buffered refill not behind the drained single-buffered reads and the workgroup barrier")
      if cluster and "s_barrier_wait -3" not in ahead:
        bad.append("a single-buffered refill not behind the trip's cluster wait")
    if isThin:
      lastThin = i
    prevWasThin = isThin
  return bad


def _param(solution, key, default):
  try:
    return solution[key]
  except KeyError:
    return default


def _check(fork, solution, source):
  pgr = _param(solution, "PrefetchGlobalRead", 0)
  pgrA, pgrB = _param(solution, "PrefetchGlobalReadA", pgr), _param(solution, "PrefetchGlobalReadB", pgr)
  if pgrA == pgrB:
    return []
  sets = {name: int(reg) for name, reg in _SET.findall(source)}
  return thinFirstViolations(_mainLoop(source), sets, "A" if pgrA < pgrB else "B",
                             list(solution["ClusterDim"]) != [1, 1])


@pytest.mark.parametrize("config, problem, group", _GROUPS, ids=["%s:%u.%u" % g for g in _GROUPS])
def test_every_decouple_pgr_configuration_runs_the_thin_first_schedule(config, problem, group):
  """Each group lists only configurations the thin-first schedule accepts, with every option pinned. A benchmark run
  drops a configuration the solution checks reject, merges configurations that give one solution, and drops a kernel
  whose generation fails, with a warning only, so the yaml tests pass without them. Here every configuration gives a
  solution no other configuration gives, every kernel generates without an error code, and every kernel of a
  divergent pair has one TENSORcnt gate per trip and its single-buffered refill first in each trip, behind the
  retired single-buffered reads, the workgroup barrier and, under a cluster, the cluster wait."""
  for fork, solution, name, source, error in _emit(config, problem, group):
    assert error == 0, (config, problem, group, name, error)
    bad = _check(fork, solution, source)
    assert not bad, (config, problem, group, name, bad)


def _drop(code, pred, first=True):
  hit = [i for i, c in enumerate(code) if pred(c)]
  assert hit
  return [c for i, c in enumerate(code) if i not in (hit[:1] if first else hit)]


@pytest.mark.parametrize("config, mutate", [
    ("decouple_pgr_gfx1250.yaml", "gate"),
    ("decouple_pgr_gfx1250.yaml", "order"),
    ("decouple_pgr_gfx1250.yaml", "barrier"),
    ("decouple_pgr_gfx1250.yaml", "drain"),
    ("decouple_pgr_cluster_gfx1250.yaml", "cluster"),
])
def test_thin_first_rules_fail_on_their_mutation(config, mutate):
  """Each rule fails on a loop that breaks it: the trip gate removed, the double-buffered refill moved ahead of the
  single-buffered one, the workgroup barrier ahead of the single-buffered refill removed, the LDS wait ahead of it
  relaxed so a single-buffered read can still be in flight, the cluster wait removed."""
  fork, solution, name, source, error = _emit(config, 0, 1)[0]
  sets = {n: int(reg) for n, reg in _SET.findall(source)}
  thin = "A" if _param(solution, "PrefetchGlobalReadA", 0) < _param(solution, "PrefetchGlobalReadB", 0) else "B"
  cluster = list(solution["ClusterDim"]) != [1, 1]
  code = _mainLoop(source)
  assert not thinFirstViolations(code, sets, thin, cluster), name
  thinSets = {sets[n] for n in ("tdm%sGroup0" % thin, "tdmMXS%sGroup0" % thin) if n in sets}
  isThin = lambda c: bool(_TDM.match(c)) and sets.get("tdm%sGroup0" % _TDM.match(c).group(1)) in thinSets
  if mutate == "gate":
    code = _drop(code, lambda c: c.startswith("s_wait_tensorcnt"))
  elif mutate == "order":
    t = next(i for i, c in enumerate(code) if isThin(c))
    k = next(i for i, c in enumerate(code) if _TDM.match(c) and not isThin(c))
    code[t], code[k] = code[k], code[t]
  elif mutate == "drain":
    t = next(i for i, c in enumerate(code) if isThin(c))
    w = max(i for i, c in enumerate(code[:t]) if c.startswith("s_wait_dscnt "))
    code[w] = "s_wait_dscnt 63"
  elif mutate == "barrier":
    t = next(i for i, c in enumerate(code) if isThin(c))
    code = [c for i, c in enumerate(code) if not (i < t and c == "s_barrier_wait -1")]
  else:
    assert cluster, name
    code = _drop(code, lambda c: c == "s_barrier_wait -3", first=False)
  assert thinFirstViolations(code, sets, thin, cluster), (name, mutate)
