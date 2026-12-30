# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`LoopModelAutoSelect: N`: a fork becomes the search's N best candidates that build and emit.

Each candidate is written as stated parameters with `LoopModelAutoSelect` cleared, so the
benchmark builds and times it like any other fork and the GPU picks among them.  The emit is
the correctness gate: the writer lowers each candidate to GIR, whose dataflow checks refuse a
ring that reads the wrong tile.  The expansion runs before the fork's Solutions are built
(`BenchmarkProblems._auto_select_forks`); a Solution built with `LoopModelAutoSelect` set
anywhere else is refused.

Tier 0 ranks from the parameters, and its order stands: the fork's candidates are its first N
that build and emit.
"""

import copy
import re
import time

from . import space
from .search import SGPR_STAGE, acceptInOrder, drive, mergedSplits, splitPairs, unjudged

KEY = "LoopModelAutoSelect"
#: The kernel writer's overflowedResources code for "too many sgprs".
_SGPR_OVERFLOW = 2
_SGPR_REASON = "the kernel writer needs more SGPRs than the target has"
#: The keys of a fork's derived state that tier 0 reads, besides the problem type and the ISA's
#: caps, which one benchmark step's forks share.  Forks whose derived
#: states agree on these, for every split pair, are ranked alike: tier 0 is a function of what
#: it reads, so they share one ranking (`tier0Inputs`, `searches`).  A unit test records what
#: tier 0 reads and holds this list to it.  Whether a candidate builds and emits can still
#: differ between such forks (a kernel's registers are counted over the whole kernel), so each
#: judges the shared ranking with its own build and emit (`ForkPlan.share`).
TIER0_INPUTS = frozenset((
    "1LDSBuffer", "BufferLoad", "ClusterBarrier", "ClusterDim", "ClusterLocalRead",
    "ClusterLocalReadA", "ClusterLocalReadB", "DepthU", "DirectToVgprA", "DirectToVgprB",
    "DirectToVgprMXSA", "DirectToVgprMXSB", "EnableMatrixInstruction", "ExpandPointerSwap",
    "FuseRows", "FuseView", "GlobalReadVectorWidthA", "GlobalReadVectorWidthB", "HalfPLRA",
    "HalfPLRB", "ISA", "InnerUnroll", "LDSBufferA", "LDSBufferB", "LDSBufferMXSA", "LDSBufferMXSB",
    "LDSBufferMetadata", "LDSSegInterleaveOffsets", "LDSSegmentBRotate", "LDSSegmentInterleave",
    "LdsNumElementsAlignedA", "LdsNumElementsAlignedB", "LdsNumElementsAlignedMXSA",
    "LdsNumElementsAlignedMXSB", "LocalReadVectorWidth", "LocalReadVectorWidthA",
    "LocalReadVectorWidthB", "LocalReadVectorWidthMXS", "LocalSplitU", "LoopIters", "LoopOrder",
    "MIInputPerThreadA", "MIInputPerThreadB", "MIInputPerThreadMXSA", "MIInputPerThreadMXSB",
    "MIInputPerThreadMetadata", "MIWaveGroup", "MIWaveTile", "MIWaveTileA", "MIWaveTileB",
    "MXBlockA", "MXBlockB", "MXSA", "MXSB", "MXScaleFormat", "MacroTile0", "MacroTile1",
    "MacroTileA", "MacroTileB", "MatrixInstK", "MatrixInstM", "MatrixInstN", "MatrixInstruction",
    "Metadata", "Multicast", "NoTailLoop", "NumLdsBlk", "NumThreads", "NumWaves", "OrderShape",
    "PerRegionCompletion", "Persistent", "PrefetchAcrossPersistent", "PrefetchGL2", "PrefetchGL2SAddr",
    "PrefetchGlobalRead",
    "PrefetchGlobalReadA", "PrefetchGlobalReadB", "PrefetchGlobalReadC", "PrefetchGlobalReadMXSA",
    "PrefetchGlobalReadMXSB", "PrefetchLocalRead", "PrefetchLocalReadA", "PrefetchLocalReadB",
    "PrefetchLocalReadC", "ReadAgentGroup", "ReadCoverage", "ReadCoverageStride", "ReadInstances", "ReadVectorElems",
    "ReuseAcrossPersistent",
    "Sparse", "StinkyTofuRegisterAllocation", "StoreSwapAddr", "SuppressNoLoadLoop", "TDMFuse",
    "TDMInst", "TDMSplit", "TDMSplitA", "TDMSplitB", "TDMSplitWaveRegions",
    "TileProcessingStrategy", "UnrollMajorLDSA",
    "UnrollMajorLDSMXSA", "UnrollMajorLDSMXSB", "UseF32XEmulation", "UseLoopModel",
    "UseSubtileImpl", "VectorWidthA", "VectorWidthB", "VectorWidthMXSA", "VectorWidthMXSB",
    "VectorWidthMetadata", "VgprAllocA", "VgprAllocB", "VgprAllocExplicitA", "VgprAllocExplicitB",
    "VgprGroupA", "VgprGroupB", "WavePartitions", "WaveSeparateGlobalReadA",
    "WaveSeparateGlobalReadB", "WaveSeparated", "WavefrontSize", "WmmaFactorK", "WmmaFactorM",
    "WmmaFactorN", "WmmaInnerOrder", "WmmaOuterOrder", "WorkAssignment",     "_HalfPLR",
    "_PersistentLoop", "_RAPNumResidentKTiles", "_UseSgprForGRO", "enableTDMA",
    "enableTDMB", "enableTDMMetadata", "_LoopModelWriterFixedVgpr",
))


def count(params):
  return int(params.get(KEY, 0) or 0)


def sharing(share=None):
  """Whether forks share a tier 0 ranking: `share`, or the global parameter `LoopModelAutoSelectShare`."""
  if share is None:
    from ....Common.GlobalParameters import globalParameters
    share = globalParameters.get("LoopModelAutoSelectShare", True)
  return bool(share)


def _frozen(value):
  if isinstance(value, dict):
    return tuple(sorted((key, _frozen(item)) for key, item in value.items()))
  if isinstance(value, (list, tuple)):
    return tuple(_frozen(item) for item in value)
  try:
    hash(value)
  except TypeError:
    return repr(value)
  return value


def inputsOf(state):
  """The values of `TIER0_INPUTS` in a derived `state`, hashable (None for a key it lacks)."""
  return tuple((name, _frozen(state.get(name))) for name in sorted(TIER0_INPUTS))


def probeState(built):
  """The derived state tier 0 ranks a split pair from: Solution `built`'s, with the writer's
  count of the VGPRs outside the rings (`resources.writerFixedVgpr`)."""
  from . import resources
  state = dict(built._state)
  state[resources.WRITER_FIXED] = resources.writerFixedVgpr(built)
  return state


def tier0Inputs(pristine, n, build):
  """What tier 0 ranks `pristine` from, hashable: `n`, the free parameters, and `inputsOf`
  each split pair's derived state (None where Solution refuses it).  None when nothing is
  free, a fork stated as it is.  `build` is `expandFork`'s."""
  pristine = copy.deepcopy(pristine)
  pristine[KEY] = 0
  free = space.freeParams(pristine)
  if not free:
    return None
  derived = []
  for split in splitPairs(pristine, set(free)):
    state = copy.deepcopy(pristine)
    state.update(split)
    built = build(state)
    derived.append(None if built is None else inputsOf(probeState(built)))
  return n, tuple(sorted(free)), tuple(derived)


def searches(keys, share=None):
  """`[(first, indices)]`: the tier 0 rankings forks with `keys` (`tier0Inputs` of each fork
  of one benchmark step; None for a fork ranked on its own) need, in the order of each one's
  first fork.  `first` is the fork the ranking runs for and `indices` every fork that judges
  it, `first` among them (`ForkPlan.share`)."""
  share = sharing(share)
  found, order = {}, []
  for index, key in enumerate(keys):
    key = ("fork", index) if key is None or not share else ("search", key)
    if key not in found:
      found[key] = []
      order.append(key)
    found[key].append(index)
  return [(found[key][0], found[key]) for key in order]


def wanted(constantParams, forkPermutations):
  """Whether any fork of `forkPermutations` asks for candidates.  `constantParams` may be None
  (a step with no constant parameter)."""
  if count(constantParams or {}) > 0:
    return True
  forkParams = getattr(forkPermutations, "forkParams", None)
  if forkParams is None:
    return any(count(perm) > 0 for perm in forkPermutations)
  values = list(forkParams.get(KEY, []))
  for groups in getattr(forkPermutations, "paramGroups", []):
    values.extend(group.get(KEY, 0) for group in groups)
  return any(int(value or 0) > 0 for value in values)


def expandFork(pristine, n, build, asmCaps, emits=None):
  """`(choices, result)`: the free parameters of `pristine`'s `n` best candidates that build
  (and, with `emits`, emit), in tier 0's order over every split pair, and the search's
  `AutoResult` (None when nothing is free).

  `build(state)` returns the Solution for a state, or None when Solution refuses it;
  `emits(solution)` says whether the kernel writer emits it.  The search asks both of each
  candidate as it reaches it, in ranking order, and stops once `n` pass; one either refuses
  is counted in `result.rejected` and the next one in the ranking takes its place.  Near the
  VGPR budget most of a tied band can fail to emit.
  """
  plan = planFork(pristine, n, build, asmCaps)
  if plan is None:
    return [{}], None
  drive(plan.acceptance(batch=1),
        lambda params: candidateStage(plan.pristine, params, build, emits))
  return plan.finish()


class ForkPlan:
  """An `expandFork` search of one fork up to its first candidate built: every split pair's
  tier 0, merged.  What is left is to judge candidates in that order (`acceptance`), which the
  benchmark does for many forks at once, and to state the kept ones (`finish`)."""

  def __init__(self, pristine, free, n, merged, judged=None):
    self.pristine, self.free, self.n, self.merged = pristine, free, n, merged
    self.judged = judged or {}
    #: Tier 0's result before any candidate is accepted, for the forks that share it.
    self.ranking = copy.deepcopy(merged.result)

  def acceptance(self, batch=None):
    """`search.acceptInOrder` over this fork's ranking: yields the params of candidates to
    build and emit, and is sent each one's stage (`candidateStage`)."""
    return acceptInOrder(self.merged, batch, self.judged)

  def finish(self):
    """`expandFork`'s `(choices, result)` once `acceptance` has run."""
    return _stated(self.merged.result, self.free, self.n), self.merged.result

  def share(self, pristine, build):
    """The plan of a fork with this one's `tier0Inputs`: this fork's tier 0 ranking, accepted
    with the other fork's own build and emit.  Tier 0 ranks both forks the same, so it keeps
    what a search of its own would."""
    pristine = copy.deepcopy(pristine)
    pristine[KEY] = 0
    merged = self.merged._replace(result=copy.deepcopy(self.ranking), started=time.time())
    return ForkPlan(pristine, space.freeParams(pristine), self.n, merged,
                    _solutionVerdicts(pristine, merged, build))


def _solutionVerdicts(pristine, merged, build):
  """Solution's verdicts, cheap beside an emit, for the candidates of `merged` judged if every
  one that builds emits: the emits are then judged together, with no batch lost to a
  "build"."""
  judged, built = {}, {}
  while True:
    todo = unjudged(merged, {**judged, **built})
    if not todo:
      break
    for at in todo:
      if candidateStage(pristine, merged.entries[at][4].params, build) is None:
        built[at] = True
      else:
        judged[at] = "build"
  return judged


def planFork(pristine, n, build, asmCaps):
  """The `ForkPlan` of `expandFork`, or None when nothing is free."""
  pristine = copy.deepcopy(pristine)
  pristine[KEY] = 0
  free = space.freeParams(pristine)
  if not free:
    return None

  def deriveProbe(state):
    built = build(state)
    return None if built is None else probeState(built)

  merged = mergedSplits(pristine, set(free), deriveProbe, asmCaps, topK=n)
  return ForkPlan(pristine, free, n, merged, _solutionVerdicts(pristine, merged, build))


def candidateStage(pristine, params, build, emits=None):
  """The stage that refuses `params` stated in `pristine` -- "build" when Solution refuses
  it, "emit" when `emits(solution)` says the writer emits none, or the stage `emits` names
  (`emitVerdict`) -- or None."""
  state = copy.deepcopy(pristine)
  state.update(params)
  state[KEY] = 0
  solution = build(state)
  if solution is None:
    return "build"
  if emits is not None:
    verdict = emits(solution)
    if isinstance(verdict, str):
      return verdict
    if not verdict:
      return "emit"
  return None


def emitVerdict(emits, reason):
  """`candidateStage`'s `emits` verdict from `emitsApart`'s `(emits, reason)`: True, False, or
  `SGPR_STAGE` when the writer refused the kernel for its SGPRs."""
  if emits:
    return True
  return SGPR_STAGE if reason == _SGPR_REASON else False


def _stated(result, free, n=None):
  """The free parameters of `result`'s first `n` distinct candidates (all of them: None)."""
  choices = []
  for item in result.ranked:
    if n is not None and len(choices) >= n:
      break
    chosen = {name: value for name, value in item.params.items() if name in free}
    if chosen not in choices:
      choices.append(chosen)
  return choices


_BACK_EDGE = re.compile(r"\s*s_cbranch_\w+\s+label_LoopBeginL\b")


def loopBody(source):
  """The steady-loop instructions of an emitted kernel, from `label_LoopBeginL:` to its back
  edge, or None when it has no LoopBeginL."""
  lines = source.splitlines()
  try:
    start = next(i for i, line in enumerate(lines) if line.startswith("label_LoopBeginL:"))
  except StopIteration:
    return None
  ends = [i for i, line in enumerate(lines) if _BACK_EDGE.match(line)]
  if not ends:
    return None
  body = []
  for line in lines[start + 1:ends[-1] + 1]:
    line = line.split("//")[0].strip()
    if line and not line.endswith(":"):
      body.append(line)
  return body


def emittedLoop(solution, assembler):
  """`(body, reason)`: the steady loop StinkyTofu emits for `solution`'s kernel, or None and
  why it emits none."""
  import shutil
  import rocisa
  from ....Common.Types import DebugConfig
  from ....KernelWriterAssembly import KernelWriterAssembly
  from ....SolutionStructs.Naming import getKernelFileBase
  from ....create_library.run import processKernelSource

  kernel = solution.getKernels()[0]
  isa = tuple(kernel["ISA"])
  instance = rocisa.rocIsa.getInstance()
  instance.init(isa, shutil.which("amdclang++") or "/usr/bin/amdclang++")
  instance.setKernel(isa, kernel["WavefrontSize"])
  kernel["BaseName"] = getKernelFileBase(False, kernel)
  writer = KernelWriterAssembly(assembler, DebugConfig())
  try:
    result = processKernelSource(writer, instance.getData(), instance.getOutputOptions(), False,
                                 kernel)
  except Exception as error:  # noqa: BLE001 -- the writer only turns RuntimeError into an err
    return None, "the kernel writer raised %s: %s" % (
        type(error).__name__, (str(error).splitlines() or [""])[0][:200])
  source = result.src
  if isinstance(source, (bytes, bytearray)):
    source = source.decode(errors="replace")
  if result.err == _SGPR_OVERFLOW:
    return None, _SGPR_REASON
  if result.err or not source:
    return None, "the kernel writer failed (err %s); its warning above says why" % result.err
  body = loopBody(source)
  return (body, None) if body is not None else (None, "the emitted kernel has no steady loop")


def emitsApart(solution, assembler):
  """`(emits, reason)`: `emittedLoop` run in a forked child, so a candidate that aborts the
  process (a StinkyTofu UNREACHABLE, say) is refused at "emit" instead of ending the build."""
  import os
  import pickle
  import signal
  read, write = os.pipe()
  pid = os.fork()
  if pid == 0:
    os.close(read)
    try:
      body, reason = emittedLoop(solution, assembler)
      out = (body is not None, reason)
    except BaseException as error:  # noqa: BLE001 -- the parent reports it as a refusal
      out = (False, "the emit raised %s: %s" % (type(error).__name__, str(error)[:200]))
    with os.fdopen(write, "wb") as handle:
      pickle.dump(out, handle)
    os._exit(0)
  os.close(write)
  with os.fdopen(read, "rb") as handle:
    data = handle.read()
  _pid, status = os.waitpid(pid, 0)
  if os.WIFSIGNALED(status):
    return False, "the emit died of %s" % signal.Signals(os.WTERMSIG(status)).name
  if not data:
    return False, "the emit exited with status %d" % os.WEXITSTATUS(status)
  return pickle.loads(data)
