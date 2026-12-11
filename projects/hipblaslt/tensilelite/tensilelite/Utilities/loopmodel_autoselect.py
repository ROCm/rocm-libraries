# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Expand LoopModelAutoSelect into a config that benchmarks the search's top candidates.

    python -m tensilelite.Utilities.loopmodel_autoselect CONFIG --out OUT.yaml [--top-k 8]
        [--problem 0] [--size-group 0] [--arch gfx1250]
        [--include '{"WmmaInnerOrder": 2, ...}'] ...

Each fork of the selected problem group is derived with its free LoopModel parameters (-1, as
`LoopModelAutoSelect` reads them) at their defaults, searched, and its top-k candidates written
as one `Groups:` fork in OUT.yaml in place of the free parameters, so a Tensile run of OUT.yaml
ranks them on the GPU.  `--include` adds a group of its own -- a hand-tuned reference, say;
the free parameters it leaves out are filled with what Solution derives for them, so it is not
listed twice when the search ranks the same kernel.  The ranking is printed; nothing is
emitted, so a candidate listed may still fail to emit.
"""

import argparse
import copy
import json
import sys

import yaml


def _toolchain(arch):
  from ..Common.Architectures import gfxToIsa
  from ..Common.Capabilities import makeIsaInfoMap
  from ..Toolchain.Assembly import makeAssemblyToolchain
  from ..Toolchain.Validators import ToolchainDefaults, validateToolchain

  isa = gfxToIsa(arch)
  if isa is None:
    raise SystemExit("unknown architecture %r" % arch)
  cxx = validateToolchain(ToolchainDefaults.CXX_COMPILER)
  bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
  assembler = makeAssemblyToolchain(cxx, bundler, "default").assembler
  return assembler, makeIsaInfoMap([isa], cxx)


def _forks(config, problem, sizeGroup):
  from ..BenchmarkStructs import BenchmarkProcess, constructForkPermutations

  entry = config["BenchmarkProblems"][problem]
  process = BenchmarkProcess(entry[0], entry[1 + sizeGroup], False)
  step = process[0]
  perms = list(constructForkPermutations(step.forkParams, step.paramGroups)) \
      if entry[1 + sizeGroup].get("ForkParameters") else [{}]
  problems = tuple(tuple(p.sizes) for p in step.problemSizes.problems)
  return process.problemType, step.constantParams, perms, problems


def resolveInclude(pristine, free, extra, deriveProbe):
  """`extra` with each free parameter it leaves out set to what Solution derives for it.

  A parameter left out derives (`WmmaFactorK: -1` is the factor a TDM split pins, else 1),
  so the same kernel written with and without it must compare equal.  When Solution refuses
  `extra`, it is returned as given.
  """
  state = copy.deepcopy(pristine)
  state.update(extra)
  derived = deriveProbe(state)
  if derived is None:
    print("--include %s: Solution refuses it; kept as given" % json.dumps(extra), file=sys.stderr)
    return dict(extra)
  resolved = {name: int(derived[name]) for name in free if derived.get(name) is not None}
  resolved.update(extra)
  return resolved


def rank(configPath, topK=8, problem=0, sizeGroup=0, arch="gfx1250", include=()):
  """`(config, [(fork, free, AutoResult)], includes)`: the search of every fork of the problem
  group that leaves a parameter free, and the `include` groups resolved against those forks
  (`resolveInclude`)."""
  from .. import LibraryIO
  from ..BenchmarkProblems import _build_and_validate_solution
  from ..Common.GlobalParameters import assignGlobalParameters
  from ..Common.Types import makeDebugConfig
  from ..Components.LoopModel.Auto import space
  from ..Components.LoopModel.Auto.search import rankSplits

  config = LibraryIO.read(configPath)
  assembler, isaInfoMap = _toolchain(arch)
  assignGlobalParameters(config.get("GlobalParameters", {}), isaInfoMap)
  debugConfig = makeDebugConfig(config.get("GlobalParameters", {}))
  asmCaps = next(iter(isaInfoMap.values())).asmCaps
  problemType, constantParams, perms, problems = _forks(config, problem, sizeGroup)

  def build(state):
    return _build_and_validate_solution(state, assembler, debugConfig, isaInfoMap, silent=True)

  def deriveProbe(state):
    built = build(state)
    return None if built is None else dict(built._state)

  out, includes = [], []
  for perm in perms:
    pristine = {"ProblemType": copy.deepcopy(problemType.state),
                "ISA": next(iter(isaInfoMap.keys()))}
    pristine.update(constantParams)
    pristine.update(perm)
    pristine["LoopModelAutoSelect"] = 0
    free = space.freeParams(pristine)
    if not free:
      continue
    for extra in include:
      resolved = resolveInclude(pristine, free, extra, deriveProbe)
      if resolved not in includes:
        includes.append(resolved)
    result = rankSplits(pristine, set(free), deriveProbe, asmCaps, topK=topK, problems=problems)
    if not result.ranked:
      print("fork %s: nothing buildable -- %s" % (perm, result.reason()), file=sys.stderr)
    out.append((perm, free, result))
  return config, out, includes or [dict(extra) for extra in include]


def expand(config, ranked, problem=0, sizeGroup=0, topK=8, include=()):
  """`config` with the problem group's free parameters replaced by one `Groups:` fork."""
  config = copy.deepcopy(config)
  group = config["BenchmarkProblems"][problem][1 + sizeGroup]
  forks = group.setdefault("ForkParameters", [])
  names, choices = set(), []
  for _perm, free, result in ranked:
    for item in result.ranked[:topK]:
      chosen = {name: [value] for name, value in sorted(item.params.items()) if name in free}
      if chosen not in choices:
        choices.append(chosen)
      names |= set(chosen)
  for extra in include:
    chosen = {name: [value] for name, value in sorted(extra.items())}
    names |= set(chosen)
    if chosen not in choices:
      choices.insert(0, chosen)
  forks[:] = [entry for entry in forks
              if not (isinstance(entry, dict) and len(entry) == 1
                      and next(iter(entry)) in names | {"LoopModelAutoSelect"})]
  forks.append({"Groups": [choices]})
  return config


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("config")
  parser.add_argument("--out", required=True)
  parser.add_argument("--top-k", type=int, default=8)
  parser.add_argument("--problem", type=int, default=0)
  parser.add_argument("--size-group", type=int, default=0)
  parser.add_argument("--arch", default="gfx1250")
  parser.add_argument("--include", action="append", default=[], type=json.loads)
  args = parser.parse_args(argv)

  config, ranked, includes = rank(args.config, args.top_k, args.problem, args.size_group,
                                  args.arch, args.include)
  for perm, _free, result in ranked:
    print("fork %s" % json.dumps(perm, default=str))
    print(result.summary(top=args.top_k))
  if not any(result.ranked for _perm, _free, result in ranked) and not args.include:
    raise SystemExit("no fork has a buildable candidate")
  with open(args.out, "w") as handle:
    yaml.safe_dump(expand(config, ranked, args.problem, args.size_group, args.top_k,
                          includes), handle, sort_keys=False, default_flow_style=None)
  print("wrote %s" % args.out)


if __name__ == "__main__":
  main()
