################################################################################
#
# Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

import hashlib
import functools
import json
import os
import shutil
import yaml
import sys
import time

import rocisa

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional, Tuple, TypedDict

from . import SolutionLibrary, LibraryIO
from .KernelWriter import DebugConfig
from .KernelHelperNaming import KernelHelperEnum, HelperKernelObjectsMemo
from .Toolchain.Component import Assembler, Compiler
from .SolutionStructs.Problem import ProblemType, ProblemSizes
from .SolutionStructs import ActivationArgs, BiasTypeArgs, FactorDimArgs, GateTypeArgs, \
    ScaleAlphaVecTypeArgs
from .SolutionStructs.Solution import Solution
from .Common.TypeValidationErrors import ConfigTypeError
from .SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters, \
                                                                 validateMIParameters
from .SolutionStructs.Validators.WorkGroup import rejectUnlistedWorkGroup
from .SolutionStructs.Naming import RegisterAllocationMerges, getSolutionNameMin, \
    getKernelNameMin

from .BenchmarkBuild import BuildStage, DeferredExit, EarlyBenchmarkExit, Phase, runBuildStages
from .BenchmarkStructs import BenchmarkProcess
from .backends import BackendFactory
from .backends.config import parse_backend_config
from .Contractions import ProblemType as ContractionsProblemType
from .ClientWriter import runClient, writeClientConfig, writeClientConfigIni, getClientExecutablePath
from .KernelWriterAssembly import KernelWriterAssembly
from .create_library import BenchmarkKernelBuild, benchmarkPoolSize, copyStaticFiles, \
        benchmarkKernelStages, helperCompileExecutor, libraryDir, \
        prepareSolutionsAndKernels, tensileLibraryFile
from .CustomKernels import getCustomKernelConfig
from .Toolchain.Assembly import AssemblyToolchain
from .Toolchain.Source import SourceToolchain
from .Common import HR, print1, print2, IsaInfo, IsaVersion, \
        printExit, printWarning, ensurePath, tqdm, state, \
        BENCHMARK_PROBLEMS_DIR, BENCHMARK_DATA_DIR, ParallelMap2
from .Common.Architectures import (ARCH_CAP_OVERRIDES, archNamesByIsa, capOverrideKeyOf,
                                   isaToGfx, gfxToVariants, xnackQualifierOf)
from .Common.GlobalParameters import globalParameters, startTime
from .Common.TimingInstrumentation import timing_context

_CACHE_FIELDS = {
    "ConstantParams": "constantParams",
    "ForkParams": "forkParams",
    "ParamGroups": "paramGroups",
    "CustomKernels": "customKernels",
    "InternalSupportParams": "internalSupportParams",
    "CustomKernelWildcard": "customKernelWildcard",
}
_KERNEL_NAMING_VERSION = 2

# Deterministic synthetic GFlops value emitted per (problem size, solution) cell in the
# --cpu-only results CSV. Fixed (never random / never timestamped) so the file is
# byte-identical across runs (T8) and the value is large enough that addFromCSV's winner
# selection has a well-defined winner. See the synthetic-perf caveat in
# tensilelite/Tests/unit/characterization/_codegen/GPU-MOCK.md.
_CPU_ONLY_SYNTHETIC_GFLOPS = 1000.0


def _poolSize():
    """Use the kernel build's worker count for multi-task solution batches."""
    return benchmarkPoolSize(globalParameters["GenerateSourcesAndExit"])


def _writeSyntheticResultsCSV(resultsFileName, problemSizes, gfxName, numSolutions):
    """Write a deterministic synthetic results CSV in the schema LibraryLogic.addFromCSV
    consumes, for the GPU-less --cpu-only path.

    The real client writes one CSV row per benchmarked problem size; column 0 is the perf
    unit header ("GFlops"), the next ``numIndices`` columns are the problem-size indices,
    and the trailing ``numSolutions`` columns are per-solution GFlops. We mirror exactly
    that layout (data-stub style of ProblemSizesMock in SolutionStructs/Problem.py): the
    first data-row column repeats the gfx arch name (matching the captured real-CSV
    fixtures), the size columns come straight from ``problemSizes.problems[*].sizes``, and
    every solution cell is the fixed ``_CPU_ONLY_SYNTHETIC_GFLOPS`` so the file is
    deterministic / byte-identical across runs.
    """
    problems = list(problemSizes.problems)
    numIndices = len(problems[0].sizes) if problems else 0
    # At least one solution column so addFromCSV's solutionStartIdx is well-defined.
    numSolutions = max(int(numSolutions), 1)

    header = ["GFlops"]
    header += ["Size%d" % i for i in range(numIndices)]
    hasWorld = bool(problems) and problems[0].world is not None
    if hasWorld:
        header += ["World", "A2AExtent"]
    header += ["Solution_%d" % i for i in range(numSolutions)]

    lines = [",".join(header)]
    for problem in problems:
        row = [gfxName]
        row += [str(int(s)) for s in problem.sizes]
        if hasWorld:
            row += [str(problem.world), str(problem.a2aExtent)]
        row += [repr(_CPU_ONLY_SYNTHETIC_GFLOPS)] * numSolutions
        lines.append(",".join(row))

    with open(resultsFileName, "w", newline="") as f:
        f.write("\n".join(lines) + "\n")


def _updateResultsFileConfig(configPath, resultsFileName):
    """Update reporting in a cached INI without changing its tile sizes or other settings."""
    with open(configPath, "r", newline="") as f:
        lines = [
            line for line in f
            if line.partition("=")[0].strip() not in ("results-file", "no-results-file")
        ]
    policy = (
        f"results-file={resultsFileName}\n" if resultsFileName is not None else
        "no-results-file=True\n"
    )
    with open(configPath, "w", newline="") as f:
        f.write(policy)
        f.writelines(lines)


# 12 hex chars = 48 bits. Birthday-collision likely around 2^24 (~16M) entries
# in one caches/ dir; tuning sweeps produce <<1k entries, so collision risk is
# negligible. Lookup re-validates by content so a collision becomes a recompile,
# never a wrong-cache hit.
_CACHE_KEY_LEN = 12


def _cacheDataMatches(cacheData, benchmarkStep):
    """Check if cached data matches the current benchmark step parameters."""
    return cacheData.get("KernelNamingVersion") == _KERNEL_NAMING_VERSION and all(
        cacheData[f] == getattr(benchmarkStep, attr) for f, attr in _CACHE_FIELDS.items()
    )


def cmdLineArchsFor(archNames, isaInfoMap, compiler: Compiler) -> List[str]:
    """The compiler targets a build for these ISAs will actually be given.

    A stepping shares its architecture's ISA, so the ISA-derived name would tune
    with the other stepping's compiler target and produce code objects the
    tuned-for silicon cannot load. The requested names win where they cover an
    ISA; the rest fall back to that ISA's own name.

    The targets carry no xnack feature, so the helper kernels are compiled once,
    xnack-agnostic, as the library build compiles them for GPU_TARGETS; the
    runtime looks for Kernels.so-000-<arch>.hsaco first. Under a sanitizer the
    library build asks for xnack+ on the architectures that have it, which the
    device address sanitizer needs, and so does this.
    """
    buildArchNames = archNamesByIsa(archNames or [])
    targets = [buildArchNames.get(isa) or isaToGfx(isa) for isa in isaInfoMap.keys()]
    if any(str(arg).startswith("-fsanitize=") for arg in compiler.default_args):
        return [_xnackOnTarget(gfx) for gfx in targets]
    return targets


def _xnackOnTarget(gfx: str) -> str:
    """gfx:xnack+ where gfx has an xnack+ variant, else gfx."""
    xnackOn = f"{gfx}:xnack+"
    return xnackOn if xnackOn in gfxToVariants(gfx) else gfx


def _computeCacheKey(benchmarkStep, cmdLineArchs, archNames=None):
    """Compute a deterministic hash from the cache-relevant parameter fields.

    The compiler targets belong in the key because they decide what the cached
    code objects contain while leaving every benchmark parameter untouched: two
    architectures sharing an ISA are tuned by two runs that agree on every field
    here, and without the targets the second would load the first's objects and
    hand the wrong machine code to silicon that cannot run it.

    A qualified request is in the key for the same reason one step further on.
    ``cmdLineArchs`` has been through ``archNamesByIsa``, which drops the xnack
    qualifier, so gfx1250 and gfx1250:xnack- arrive here spelled alike -- yet
    their objects differ, because the qualifier selects ARCH_CAP_OVERRIDES and
    an xnack- build omits the replay drains. Without this the two runs share one
    entry, and whichever ran first decides what the other executes: an
    unqualified run reusing an xnack- run's objects gets kernels missing drains
    it needs.

    The field holds only what selects an override, and is left out entirely when
    nothing does. Both halves of that are about not splitting entries that
    should be shared: a build whose qualifier the table does not speak to --
    gfx942:xnack+ has no entry -- produces the same objects either way, so
    keying on it would retire that configuration's caches for nothing, and a
    build that never mentions xnack hashes exactly as it did before this field
    existed. Predicates go for the same reason, as does the order two qualifiers
    were written in, since ``capOverrideKeyOf`` reduces all of those to the one
    thing that does change the objects.
    """
    cacheFields = {f: getattr(benchmarkStep, attr) for f, attr in _CACHE_FIELDS.items()}
    cacheFields["KernelNamingVersion"] = _KERNEL_NAMING_VERSION
    cacheFields["_Architectures"] = ",".join(sorted(cmdLineArchs))
    # An xnack qualifier specifically: a bare stepping name is in the table too
    # (gfx1250-strict carries deltas of its own), but it is an architecture, and
    # _Architectures already tells those apart. Only the qualifier is invisible
    # there, so only the qualifier belongs here.
    overriding = sorted({k for a in (archNames or [])
                         if xnackQualifierOf(a)
                         and (k := capOverrideKeyOf(a)) in ARCH_CAP_OVERRIDES})
    if overriding:
        cacheFields["_RequestedArchitectures"] = ",".join(overriding)
    canonical = json.dumps(cacheFields, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:_CACHE_KEY_LEN]


class CacheEntry(TypedDict):
    CodeObjectFiles: List[str]
    LibraryFile: str


def _readCacheIfValid(cachePath, benchmarkStep, mismatchMessage) -> Optional[CacheEntry]:
    """Return the cache entry from cachePath iff its params match benchmarkStep, else None.

    Returning None triggers a recompile, which is the right thing for any
    cache.yaml that doesn't contain everything --use-cache needs.
    """
    if not os.path.isfile(cachePath):
        return None
    try:
        c = LibraryIO.read(cachePath)
    except (OSError, yaml.YAMLError) as e:
        printWarning(f"Ignoring unreadable cache entry {cachePath}: {e}")
        return None
    try:
        if _cacheDataMatches(c, benchmarkStep):
            return {"CodeObjectFiles": c["CodeObjectFiles"], "LibraryFile": c["LibraryFile"]}
    except KeyError as e:
        printWarning(f"Ignoring incompatible cache entry {cachePath} (missing field {e})")
        return None
    printWarning(mismatchMessage.format(path=cachePath))
    return None


def _loadCacheIfMatches(cacheDir, benchmarkStep) -> Optional[CacheEntry]:
    """Return the cache entry from the hash-keyed cacheDir/cache.yaml iff matching, else None."""
    cachePath = os.path.join(cacheDir, "cache.yaml")
    # Hash matched but content didn't: collision. Loser will be overwritten on the next write.
    return _readCacheIfValid(
        cachePath, benchmarkStep,
        "Cache hash collision at {path}; will overwrite on recompile",
    )


def _resetCacheDir(cacheDir):
    """Wipe and recreate cacheDir so a write fully replaces any prior content."""
    if os.path.exists(cacheDir):
        shutil.rmtree(cacheDir)
    os.makedirs(cacheDir)


def _generate_single_solution(perm, problemType, constantParams, assembler, debugConfig, isaInfoMap,
                              rocIsaData=None):
    """Helper function to generate a single solution from a permutation.

    This function handles standard permutations without group_ parameter expansion.
    For GA individuals that may have group_ parameters, use the GA backend's equivalent.

    A worker receives the global parameters separately from the parent's rocIsa
    capability data. When rocIsaData is supplied, install it so validators that
    query the assembly backend see the same capabilities as the kernel emitter.
    """
    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)

    solution = {
        "ProblemType": deepcopy(problemType.state),
        "ISA": next(iter(isaInfoMap.keys()))
    }
    solution.update(constantParams)
    solution.update(perm)

    return _build_and_validate_solution(solution, assembler, debugConfig, isaInfoMap)


def _build_and_validate_solution(solution, assembler, debugConfig, isaInfoMap, silent=False,
                                 outcome=None):
    """Build and validate a solution from a parameterized dict.
    
    This is the core logic used by both fork and GA solution generation.
    Returns the Solution object if valid, None otherwise.

    The function returns None both when a check refuses the solution and when an
    exception is caught. A caller that must tell the two apart passes a dict as
    ``outcome``. The keys ``check``, ``solution`` and ``error`` are removed from it on
    entry. After a refusal ``check`` is "validateMIParameters", or it is "Valid" and
    ``solution`` holds the invalid Solution object. After a caught exception ``error``
    is "Type: message".
    """
    if outcome is not None:
        for key in ("check", "solution", "error"):
            outcome.pop(key, None)
    try:
        mi = solution["MatrixInstruction"]
        workgroup = solution["WorkGroup"]
        ptype = solution["ProblemType"]
        isa = solution["ISA"]

        if solution["WavefrontSize"] == -1:
            solution["WavefrontSize"] = 32 if isaInfoMap[isa].archCaps["HasWave32"] else 64
        wavefrontSize = solution["WavefrontSize"]

        if len(mi) == 9:
            miParams = matrixInstructionToMIParameters(mi, isa, wavefrontSize, ptype, workgroup, isaInfoMap, solution.get("SourceSwap", False))
            solution.update(miParams)
        elif len(mi) == 0:
            solution["EnableMatrixInstruction"] = False

        if validateMIParameters(solution, isaInfoMap):
            solutionObject = Solution(
                solution,
                debugConfig.splitGSU,
                debugConfig.printSolutionRejectionReason,
                debugConfig.printIndexAssignmentInfo,
                assembler,
                isaInfoMap,
            )
            # Config validation checks the requested WorkGroup. A 9-item MatrixInstruction
            # replaces the first two WorkGroup entries after that check.
            if solutionObject["Valid"]:
                rejectUnlistedWorkGroup(solution["WorkGroup"], solutionObject,
                                        debugConfig.printSolutionRejectionReason)
            if solutionObject["Valid"]:
                return solutionObject
            if outcome is not None:
                outcome.update(check="Valid", solution=solutionObject)
            if not silent and debugConfig.printSolutionRejectionReason:
                print1("rejecting solution " + str(solution))
        else:
            if outcome is not None:
                outcome["check"] = "validateMIParameters"
            if not silent and debugConfig.printSolutionRejectionReason:
                print1("rejecting solution " + str(solution))
    except ConfigTypeError:
        # Re-raise so this is not swallowed by the generic except below.
        raise
    except Exception as e:
        if outcome is not None:
            # Store text only. The exception's traceback would keep this frame alive.
            outcome["error"] = f"{type(e).__name__}: {e}"
        if not silent:
            print(f"Error processing permutation: {e}")
    return None

def _auto_select_pristine(perm, problemType, constantParams, isaInfoMap):
    isa = next(iter(isaInfoMap.keys()))
    pristine = {"ProblemType": deepcopy(problemType.state), "ISA": isa}
    pristine.update(constantParams)
    pristine.update(perm)
    return pristine


def _auto_select_stated(perm, pristine, n, choices, result):
    """What `LoopModelAutoSelect: N` states for `perm`, one dict for each fork that replaces it,
    from `expand.ForkPlan.finish`'s `(choices, result)`: the N candidates kept of those that
    build and emit (tier 0's first N).  A fork with no such candidate is dropped with the reason
    (no dict); when Solution refuses every starting derivation, it is kept with the search
    cleared so that Solution rejects it with its own reason."""
    from .Components.LoopModel.Auto import expand

    if result is not None:
        print1(result.summary(top=len(result.ranked)))
    if not choices:
        if result.everySplitRefused():
            return [{expand.KEY: 0}]
        printWarning("fork %s: %s" % (perm, result.reason()))
        return []
    if len(choices) < n:
        printWarning("fork %s: LoopModelAutoSelect asked for %d candidates, %d build and emit%s"
                     % (perm, n, len(choices), result.capNote() if result else ""))
    return [dict(chosen, **{expand.KEY: 0}) for chosen in choices]


def _auto_select_plan(perm, problemType, constantParams, assembler, debugConfig, isaInfoMap,
                      rocIsaData=None):
    """`LoopModelAutoSelect: N` of `perm` up to its first candidate built:
    `(perm, pristine, n, plan)`, where `plan` is the search's `expand.ForkPlan`, or
    `(perm, pristine, n, stated)` when there is nothing left to build -- no free parameter,
    or no UseLoopModel."""
    from .Components.LoopModel.Auto import expand

    n = expand.count(dict(constantParams, **perm))
    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)
    pristine = _auto_select_pristine(perm, problemType, constantParams, isaInfoMap)
    if not pristine.get("UseLoopModel", False):
        printWarning("fork %s: LoopModelAutoSelect requires UseLoopModel" % perm)
        return perm, pristine, n, []

    def build(state):
        return _build_and_validate_solution(state, assembler, debugConfig, isaInfoMap, silent=True)

    plan = expand.planFork(pristine, n, build, isaInfoMap[pristine["ISA"]].asmCaps)
    if plan is None:
        return perm, pristine, n, _auto_select_stated(perm, pristine, n, [{}], None)
    return perm, pristine, n, plan


def _auto_select_inputs(perm, problemType, constantParams, assembler, debugConfig, isaInfoMap,
                        rocIsaData=None):
    """`expand.tier0Inputs` of `perm`, or None for a fork ranked on its own (no UseLoopModel)."""
    from .Components.LoopModel.Auto import expand

    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)
    pristine = _auto_select_pristine(perm, problemType, constantParams, isaInfoMap)
    if not pristine.get("UseLoopModel", False):
        return None

    def build(state):
        return _build_and_validate_solution(state, assembler, debugConfig, isaInfoMap, silent=True)

    return expand.tier0Inputs(pristine, expand.count(dict(constantParams, **perm)), build)


def _auto_select_share(perm, plan, problemType, constantParams, assembler, debugConfig,
                       isaInfoMap, rocIsaData=None):
    """`_auto_select_plan`'s tuple for `perm`, a fork with `plan`'s `expand.tier0Inputs`:
    `plan`'s tier 0 ranking, judged with `perm`'s own Solution (`expand.ForkPlan.share`)."""
    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)
    pristine = _auto_select_pristine(perm, problemType, constantParams, isaInfoMap)

    def build(state):
        return _build_and_validate_solution(state, assembler, debugConfig, isaInfoMap, silent=True)

    return perm, pristine, plan.n, plan.share(pristine, build)


def _auto_select_candidate(pristine, params, assembler, debugConfig, isaInfoMap,
                           rocIsaData=None):
    """`expand.candidateStage` of `params` in `pristine`, with the writer's emit as the gate."""
    from .Components.LoopModel.Auto import expand

    if rocIsaData is not None:
        rocisa.rocIsa.getInstance().setData(rocIsaData)

    def build(state):
        return _build_and_validate_solution(state, assembler, debugConfig, isaInfoMap, silent=True)

    def emits(solution):
        return expand.emitVerdict(*expand.emitsApart(solution, assembler))

    return expand.candidateStage(pristine, params, build, emits)


def _auto_select_waves(acceptances, assembler, debugConfig, isaInfoMap, rocIsaData):
    """Run acceptance generators (`expand.ForkPlan.acceptance`)
    together: each wave builds and emits every generator's batch in one parallel map, so the
    candidates of one search are emitted side by side as well as those of different ones.
    `acceptances` is `[(pristine, generator)]`."""
    pending = []
    for pristine, acceptance in acceptances:
        try:
            pending.append((pristine, acceptance, next(acceptance)))
        except StopIteration:
            pass
    while pending:
        tasks = [(pristine, params) for pristine, _acceptance, batch in pending for params in batch]
        stages = ParallelMap2(_auto_select_candidate,
                              ((pristine, params, assembler, debugConfig, isaInfoMap, rocIsaData)
                               for pristine, params in tasks),
                              "LoopModelAutoSelect (emit)", return_as="list", count=len(tasks))
        waiting, at = [], 0
        for pristine, acceptance, batch in pending:
            mine, at = stages[at:at + len(batch)], at + len(batch)
            try:
                waiting.append((pristine, acceptance, acceptance.send(mine)))
            except StopIteration:
                pass
        pending = waiting


def _auto_select_forks(problemType, constantParams, forks, assembler, debugConfig, isaInfoMap):
    """The forks to benchmark in place of `forks`: each `LoopModelAutoSelect: N` fork replaced
    by the candidates its search keeps, the others as given."""
    from .Components.LoopModel.Auto import expand

    if not expand.wanted(constantParams, forks):
        return forks
    print1("# Expanding LoopModelAutoSelect into its best candidates")
    perms = list(forks)
    common = (problemType, constantParams, assembler, debugConfig, isaInfoMap,
              rocisa.rocIsa.getInstance().getData())
    # Forks whose derived states agree on what tier 0 reads are ranked once
    # (expand.searches); each of the others judges that ranking with its own build and emit.
    asking = [index for index, perm in enumerate(perms)
              if expand.count(dict(constantParams, **perm)) > 0]
    keys = [None] * len(asking)
    if expand.sharing() and len(asking) > 1:
        keys = ParallelMap2(_auto_select_inputs, ((perms[index],) + common for index in asking),
                            "LoopModelAutoSelect (tier 0 inputs)", return_as="list",
                            count=len(asking))
    groups = [(asking[first], [asking[at] for at in indices])
              for first, indices in expand.searches(keys)]
    # Tier 0 of each search in parallel, then every fork's candidates built and emitted
    # together (_auto_select_waves), rather than each fork's one by one.
    planned = ParallelMap2(_auto_select_plan,
                           ((perms[first],) + common for first, _indices in groups),
                           "LoopModelAutoSelect", return_as="list", count=len(groups))
    firsts = {first: at for at, (first, _indices) in enumerate(groups)}
    sharers = [(index, planned[firsts[first]][3]) for first, indices in groups
               for index in indices if index != first]
    nothingToBuild = [(index, plan) for index, plan in sharers
                      if not isinstance(plan, expand.ForkPlan)]
    sharing = [(index, plan) for index, plan in sharers if isinstance(plan, expand.ForkPlan)]
    if sharers:
        print1("LoopModelAutoSelect: %d search(es) for %d fork(s); the others agree with a "
               "searched fork on what tier 0 reads (expand.tier0Inputs) and judge its "
               "ranking" % (len(groups), len(groups) + len(sharers)))
    if sharing:
        planned += ParallelMap2(_auto_select_share,
                                ((perms[index], plan) + common for index, plan in sharing),
                                "LoopModelAutoSelect (shared)", return_as="list",
                                count=len(sharing))
    _auto_select_waves([(plan.pristine, plan.acceptance())
                        for _perm, _pristine, _n, plan in planned
                        if isinstance(plan, expand.ForkPlan)],
                       *common[2:6])
    indices = [first for first, _indices in groups] + [index for index, _plan in sharing]
    expanded = [[perm] for perm in perms]
    for index, (perm, pristine, n, plan) in zip(indices, planned):
        stated = (_auto_select_stated(perm, pristine, n, *plan.finish())
                  if isinstance(plan, expand.ForkPlan) else plan)
        expanded[index] = [dict(perm, **chosen) for chosen in stated]
    # A search with nothing to build (no UseLoopModel, or nothing free) states the same for
    # every fork that shares it.
    for index, stated in nothingToBuild:
        expanded[index] = [dict(perms[index], **chosen) for chosen in stated]
    return [perm for perms_ in expanded for perm in perms_]


def _candidateSolutionStages(problemType, constantParams, permutations, assembler, debugConfig,
                             isaInfoMap, customNames=(), internalSupportParams=None, failOnMismatch=False):
    """Yield one derivation stage for the step's fork permutations and custom kernel names.

    Return the valid fork solutions in input order, keeping the first of each
    duplicate, followed by the accepted custom kernels in the requested order.
    """
    data = rocisa.rocIsa.getInstance().getData()
    deriveFork = functools.partial(_generate_single_solution, problemType=problemType,
                                   constantParams=constantParams, assembler=assembler, debugConfig=debugConfig,
                                   isaInfoMap=isaInfoMap, rocIsaData=data)
    def derive(candidate):
        if isinstance(candidate, str):  # Custom kernel name, not a fork parameter dictionary.
            rocisa.rocIsa.getInstance().setData(data)
            return _generateCustomKernelSolutions(problemType, [candidate], internalSupportParams,
                                                  failOnMismatch, assembler, debugConfig, isaInfoMap)
        return deriveFork(candidate)

    forks = _auto_select_forks(problemType, constantParams, list(permutations), assembler,
                               debugConfig, isaInfoMap)
    category = None
    if forks and customNames:
        category = "python_solution_generation"
    elif forks:
        category = "python_solgen_forked_solutions"
    elif customNames:
        category = "python_solgen_custom_kernels"
    raw = yield BuildStage(Phase.DERIVE, derive if customNames else deriveFork,
                           forks + list(customNames), batchLimit=32, timingCategory=category)

    # Filter out None and duplicates. Solutions compare by name, and that name
    # records only the register-allocation mode, so two configs with one mode
    # are one solution: the first stays, and the others are reported.
    firstByName = {}
    solutions = []
    merges = RegisterAllocationMerges()
    for sol in tqdm(raw[:len(forks)], "Remove duplicate solutions"):
        if sol is None:
            continue
        first = firstByName.setdefault(sol, sol)
        if first is sol:
            solutions.append(sol)
        else:
            merges.add(first, sol, str(sol))
    merges.warn("Benchmark it in a separate run.")
    numForked = len(solutions)
    for custom in raw[len(forks):]:
        solutions.extend(custom)
    maxPossible = len(forks) + (len(solutions) - numForked)
    print1("# Actual Solutions: {} / {} after SolutionStructs\n".format(len(solutions), maxPossible))
    return solutions


def _getCustomKernelSolutionObj(
        kernelName,
        internalSupportParams,
        assembler: Assembler,
        debugConfig: DebugConfig,
        isaInfoMap: Dict[IsaVersion, IsaInfo],
        directory=None
    ):
    """Creates the Solution object for a custom kernel"""
    sol = getCustomKernelConfig(kernelName, internalSupportParams, directory)

    mi = sol["MatrixInstruction"]
    isa = next(iter(isaInfoMap.keys()))
    wavefrontSize = sol["WavefrontSize"]
    ptype = sol["ProblemType"]
    workgroup = sol.get("WorkGroup", None)

    if len(mi) == 9:
        miParams = matrixInstructionToMIParameters(mi, isa, wavefrontSize, ptype, workgroup, isaInfoMap, sol.get("SourceSwap", False))
        sol.update(miParams)
    elif len(mi) == 0:
        sol["EnableMatrixInstruction"] = False

    sol = Solution(
               sol,
               debugConfig.printIndexAssignmentInfo,
               debugConfig.printSolutionRejectionReason,
               debugConfig.printIndexAssignmentInfo,
               assembler,
               isaInfoMap,
           )

    return sol


def _hashableProblemTypeKV(k, v):
    """Make (k, v) hashable for set-difference comparisons of ProblemType.

    Lists become tuples; otherwise we fall back to repr(v) for unhashable
    nested values (e.g. dict-valued problem-type fields). Note: repr is
    insertion-order-sensitive for dicts, so equivalent dicts with different
    insertion orders compare as different. Acceptable for the diagnostic
    "differing parameters" message produced below.
    """
    if isinstance(v, list):
        return (k, tuple(v))
    try:
        hash(v)
        return (k, v)
    except TypeError:
        return (k, repr(v))


def _generateCustomKernelSolutions(
        problemType,
        customKernels,
        internalSupportParams,
        failOnMismatch,
        assembler: Assembler,
        debugConfig: DebugConfig,
        isaInfoMap: Dict[str, IsaInfo]
    ):
    """Creates a list with a Solution object for each name in customKernel"""
    solutions = []
    for kernelName in customKernels:
        print1("# Processing custom kernel {}".format(kernelName))
        try:
            solution = _getCustomKernelSolutionObj(kernelName, internalSupportParams, assembler, debugConfig, isaInfoMap)
        except (RuntimeError, KeyError, TypeError) as e:
            printWarning(f"Skipping custom kernel '{kernelName}': missing or invalid custom.config ({e})")
            continue
        # The ActivationType setting in YAML is meaningless in customKernel case.
        # Therefore, we override the customKernel setting with the ActivationType value from ProblemType to avoid false alarms during subsequent problemType checks.
        solution["ProblemType"]["ActivationType"] = problemType["ActivationType"]
        if solution["ProblemType"] != problemType:
            # Raise error if this kernel was specifically requested and problem type doesn't match
            if failOnMismatch:
                benchmarkSet = {_hashableProblemTypeKV(k, v) for k, v in problemType.items()}
                customSet = {_hashableProblemTypeKV(k, v) for k, v in solution["ProblemType"].items()}

                msg = "The problem type in the config file does not match " \
                        "that of the custom kernel, {}.".format(kernelName) \
                        + "\nDiffering parameters:\n" \
                        + "\tConfig values:\n\t" \
                        + str(sorted(benchmarkSet - (customSet & benchmarkSet))) \
                        + "\n\tCustom kernel values:\n\t" \
                        +  str(sorted(customSet - (customSet & benchmarkSet)))
                printExit(msg)
            else:
                print1("# Rejected {}: Problem Type doesn't match".format(kernelName))
        else:
            print1("# Added {} to solutions".format(kernelName))
            if solution["Valid"]:
                solutions.append(solution)
            elif debugConfig.printSolutionRejectionReason:
                print1("rejecting solution " + str(solution))

    return solutions

def _create_solution_from_state(solutionState, problemType,
                                splitGSU, printSolutionRejectionReason,
                                printIndexAssignmentInfo, assembler, isaInfoMap, srcFile):
    """Top-level function for parallel Solution construction from a pool solution state dict.

    Preserves the AssignedDerivedParameters flags from the lib so that the
    Solution constructor uses the parameters as-is without re-applying
    derivation rules.
    """
    try:
        solutionState.pop("SolutionIndex", None)
        solutionState["ProblemType"] = problemType
        return Solution(
            solutionState, splitGSU, printSolutionRejectionReason,
            printIndexAssignmentInfo, assembler, isaInfoMap, srcFile
        )
    except Exception as e:
        print(f"Error creating solution from pool: {e}")
        return None

def _poolSolutionStages(poolEntries, assembler, debugConfig, isaInfoMap):
    """Yield the derivation work for one problem type's nonempty list of (file, logic) pairs.

    A worker constructs each solution from a copy of its saved state so the parsed
    logic can be reused. Return successfully constructed solutions in file and entry order.
    Duplicate entries remain separate until the kernel builder groups them.
    """
    problemType = ProblemType(poolEntries[0][1]["ProblemType"], debugConfig.printIndexAssignmentInfo)
    inputs = [(state, poolFile) for poolFile, data in poolEntries for state in data["Solutions"]]
    data = rocisa.rocIsa.getInstance().getData()

    def construct(item):
        rocisa.rocIsa.getInstance().setData(data)
        solutionState, srcFile = item
        return _create_solution_from_state(solutionState.copy(), problemType, debugConfig.splitGSU,
                                           debugConfig.printSolutionRejectionReason,
                                           debugConfig.printIndexAssignmentInfo, assembler, isaInfoMap, srcFile)
    raw = yield BuildStage(Phase.DERIVE, construct, inputs, batchLimit=32,
                           timingCategory="python_solution_pool_construction")
    return [s for s in raw if s is not None]

def _parsePoolFile(poolFile):
    """Read a logic file and return (problem type string, file path, parsed logic)."""
    data = LibraryIO.read(poolFile, customizedLoader=True)
    if isinstance(data, list):
        data = LibraryIO.parseLibraryLogicList(data, poolFile)
    ptStr = str(ProblemType(data["ProblemType"], False))
    return (ptStr, poolFile, data)

def _loadSolutionPool(solutionPoolFiles):
    """Parse all pool files and index by ProblemType string.

    Returns {ptStr: [(poolFile, parsedData), ...]}.
    Each file is parsed once; the parsed data is cached for later solution construction.
    """
    def indexFiles():
        entries = yield BuildStage(Phase.INDEX, _parsePoolFile, list(solutionPoolFiles))
        poolIndex = {}
        for ptStr, poolFile, data in entries:
            print2("# Pool file {}: ProblemType={}, {} solutions".format(poolFile, ptStr, len(data["Solutions"])))
            poolIndex.setdefault(ptStr, []).append((poolFile, data))
        return poolIndex

    return runBuildStages([indexFiles()], _poolSize())[0].result()

class _BenchmarkFilesContext(NamedTuple):
    """Inputs retained until a prepared benchmark step writes its remaining files."""

    stepBaseDir: Path
    solutions: List[Solution]
    problemSizes: ProblemSizes
    biasTypeArgs: BiasTypeArgs
    scaleAlphaVecTypeArgs: ScaleAlphaVecTypeArgs
    factorDimArgs: FactorDimArgs
    activationArgs: ActivationArgs
    icacheFlushArgs: List[bool]
    stepName: str
    solutionSummationSizes: List[int]
    asmToolchain: AssemblyToolchain
    sourcePath: Path
    debugConfig: DebugConfig
    gateTypeArgs: Optional[GateTypeArgs]
    deviceId: int
    gfxName: str
    isaInfoMap: Dict[IsaVersion, IsaInfo]
    probSolMap: dict
    writeResultsFile: bool
    problemType: ProblemType
    cmdLineArchs: List[str]


class BenchmarkFilesBuild(NamedTuple):
    """Kernel build state and the writer that turns its linked outputs into benchmark files."""

    kernels: BenchmarkKernelBuild
    # Write the step library and client INIs once the code objects are ready.
    finish: Callable[[List[Path]], Tuple[List[str], str]]


def writeBenchmarkFiles(*args, **kwargs):
    """Build a single step's kernels, benchmark library and client configuration.

    Accept the arguments to prepareBenchmarkFiles and supply the helper executor.
    Wait for the helper build, then return (code object paths, library path), both
    relative to the step's source directory.
    """
    with helperCompileExecutor() as helperExecutor:
        build = prepareBenchmarkFiles(*args, helperExecutor=helperExecutor, **kwargs)
        objects = runBuildStages([benchmarkKernelStages(build.kernels)], build.kernels.poolSize)[0].result()
        build.kernels.finish()
        return build.finish(objects)


def prepareBenchmarkFiles(
        stepBaseDir,
        solutions,
        problemSizes,
        biasTypeArgs,
        scaleAlphaVecTypeArgs,
        factorDimArgs,
        activationArgs,
        icacheFlushArgs,
        stepName,
        solutionSummationSizes,
        asmToolchain: AssemblyToolchain,
        srcToolchain: SourceToolchain,
        sourcePath: Path,
        debugConfig: DebugConfig,
        gateTypeArgs,
        deviceId: int,
        gfxName: str,
        isaInfoMap: Dict[IsaVersion, IsaInfo],
        probSolMap: dict,
        archNames: Optional[List[str]] = None,
        writeResultsFile: bool = True,
        *,
        helperExecutor,
    ) -> BenchmarkFilesBuild:
    """Collect a step's kernels and write its C++ helper sources under sourcePath.

    When the build needs helper code objects, queue their compilation on helperExecutor.
    The returned BenchmarkFilesBuild supplies the state for benchmarkKernelStages and a
    finish function that takes the linked code object paths and writes the benchmark
    library and client configuration. Setting writeResultsFile=False configures the
    client to skip writing a results CSV.
    """

    ensurePath(sourcePath)
    copyStaticFiles(sourcePath)

    kernels = []
    kernelHelperObjs = []
    kernelHelperNames = set()

    # get unique kernels and kernel helpers
    with timing_context("python_kernel_bench_setup"):
        # Helper objects depend on a few solution fields only: build them once per distinct
        # input; the name-based dedupe below keeps the same helpers in the same order.
        helperKernelObjects = HelperKernelObjectsMemo(KernelHelperEnum.All,
                                                      str(asmToolchain.assembler.path),
                                                      isaInfoMap)
        for solution in tqdm(solutions, "Finding unique solutions"):
            solutionKernels = solution.getKernels()
            for kernel in solutionKernels:
                kernels.append(kernel)

            for ko in helperKernelObjects(solution):
                kname = ko.getKernelName()
                if kname not in kernelHelperNames:
                    kernelHelperObjs.append(ko)
                    kernelHelperNames.add(kname)

        kernelWriterAssembly = KernelWriterAssembly(asmToolchain.assembler, debugConfig)

        cmdLineArchs = cmdLineArchsFor(archNames, isaInfoMap, srcToolchain.compiler)
    # write solution, kernels and CMake
    problemType = solutions[0]["ProblemType"]
    kernelBuild = prepareSolutionsAndKernels( \
                            sourcePath,
                            asmToolchain,
                            srcToolchain,
                            solutions,
                            kernels,
                            kernelHelperObjs,
                            kernelWriterAssembly,
                            debugConfig.splitGSU,
                            cmdLineArchs,
                            helperExecutor,
                            disableAsmComments=globalParameters["DisableAsmComments"],
                            errorTolerant=True,
                            generateSourcesAndExit=globalParameters["GenerateSourcesAndExit"], # put in debug config
                            compress=False,
                            removeTemporaries=not globalParameters["KeepBuildTmp"],
                        )
    context = _BenchmarkFilesContext(
        stepBaseDir=stepBaseDir,
        solutions=solutions,
        problemSizes=problemSizes,
        biasTypeArgs=biasTypeArgs,
        scaleAlphaVecTypeArgs=scaleAlphaVecTypeArgs,
        factorDimArgs=factorDimArgs,
        activationArgs=activationArgs,
        icacheFlushArgs=icacheFlushArgs,
        stepName=stepName,
        solutionSummationSizes=solutionSummationSizes,
        asmToolchain=asmToolchain,
        sourcePath=sourcePath,
        debugConfig=debugConfig,
        gateTypeArgs=gateTypeArgs,
        deviceId=deviceId,
        gfxName=gfxName,
        isaInfoMap=isaInfoMap,
        probSolMap=probSolMap,
        writeResultsFile=writeResultsFile,
        problemType=problemType,
        cmdLineArchs=cmdLineArchs,
    )
    finish = functools.partial(_finishBenchmarkFiles, context)
    return BenchmarkFilesBuild(kernelBuild, finish)


def _indexAndWriteSolutions(solutions, filename, step, splitGSU):
    """Assign final indices and minimal names to surviving solutions and write them to filename."""
    with timing_context("python_solution_indexing"):
        for index, solution in enumerate(solutions):
            solution["SolutionIndex"] = index
            solution["SolutionNameMin"] = getSolutionNameMin(solution, splitGSU)
            solution["KernelNameMin"] = getKernelNameMin(solution, splitGSU)
            if isinstance(solution, dict):
                solution.pop("_StinkyTofuParameters", None)
            else:
                solution.dropStinkyTofuParameters()
    with timing_context("python_write_solutions"):
        LibraryIO.writeSolutions(filename, step.problemSizes, step.biasTypeArgs, step.activationArgs,
                                 solutions, gateTypeArgs=getattr(step, "gateTypeArgs", None))


def _writeBuiltSolutions(writeFiles, solutions, filename, step, splitGSU, data, objects):
    """Write the benchmark files, then number the surviving solutions and save them to filename.

    Restore the supplied rocIsa data when writing in a worker. Return the code object
    and library paths from writeFiles. A batched build supplies a staging filename
    so the coordinator can publish the solutions YAML after the helper succeeds.
    """
    if data is not None:
        rocisa.rocIsa.getInstance().setData(data)
    with timing_context("python_kernel_compilation"):
        files = writeFiles(objects)
    _indexAndWriteSolutions(solutions, filename, step, splitGSU)
    return files


def _raiseNoBuiltSolutions():
    message = "No valid solutions found"
    print(f"Tensile::FATAL: {message}", flush=True)
    raise RuntimeError(message)


def _finishBenchmarkFiles(context: _BenchmarkFilesContext, codeObjectFiles):
    """Write the benchmark library and configure its client with the linked code objects.

    Return (code object paths, library path) relative to context.sourcePath for use
    in the cache manifest. The caller supplies the solutions that survived compilation.
    """
    if not context.solutions:
        _raiseNoBuiltSolutions()

    with timing_context("python_kernel_bench_postprocess"):
        with timing_context("python_benchpost_naming"):
            for s in context.solutions:
                s["SolutionNameMin"] = getSolutionNameMin(s, context.debugConfig.splitGSU)
                s["KernelNameMin"]   = getKernelNameMin(s, context.debugConfig.splitGSU)

            # Benchmark builds always target a single base arch; pick its subdir.
            newLibraryDir = ensurePath(libraryDir(context.sourcePath, context.cmdLineArchs[0]))
            newLibraryFile = os.path.join(newLibraryDir, "TensileLibrary")
            libraryExt = ".yaml" if globalParameters["LibraryFormat"] == "yaml" else ".dat"
            newLibraryFileFull = newLibraryFile + libraryExt

        with timing_context("python_benchpost_lib_construction"):
            newLibrary = SolutionLibrary.MasterSolutionLibrary.BenchmarkingLibrary(
                             context.solutions,
                             context.asmToolchain.assembler,
                             context.debugConfig.splitGSU,
                             context.debugConfig.printSolutionRejectionReason,
                             context.debugConfig.printIndexAssignmentInfo,
                             context.isaInfoMap,
                         )
            newLibrary.applyNaming(context.debugConfig.splitGSU)

        with timing_context("python_benchpost_library_write"):
            LibraryIO.write(newLibraryFile, state(newLibrary), globalParameters["LibraryFormat"])

        codeObjectFiles = [os.path.relpath(f, context.sourcePath)
                for f in codeObjectFiles]
        libraryFileRel = os.path.relpath(newLibraryFileFull, context.sourcePath)

        with timing_context("python_benchpost_client_config"):
            if "TileAwareSelection" in context.problemType and context.problemType["TileAwareSelection"]:
                maxMacroTile0 = 0
                maxMacroTile1 = 0
                for solution in context.solutions:
                    macroTile0 = solution["MacroTile0"]
                    macroTile1 = solution["MacroTile1"]
                    if macroTile0 > maxMacroTile0:
                        maxMacroTile0 = macroTile0
                    if macroTile1 > maxMacroTile1:
                        maxMacroTile1 = macroTile1
                idealM = 36 * maxMacroTile0
                idealN = 36 * maxMacroTile1
                idealSizes = []
                if context.problemType["Batched"]:
                    for idealK in context.solutionSummationSizes:
                        idealSize = {"Exact": [idealM, idealN, 1, idealK]}
                        idealSizes.append(idealSize)
                else:
                    for idealK in context.solutionSummationSizes:
                        idealSize = {"Exact": [idealM, idealN, idealK]}
                        idealSizes.append(idealSize)
                idealProblemSizes = ProblemSizes(context.problemType, idealSizes)
                writeClientConfig(
                    True, context.solutions, idealProblemSizes, context.biasTypeArgs,
                    context.scaleAlphaVecTypeArgs, context.factorDimArgs, context.activationArgs,
                    context.icacheFlushArgs,
                    context.stepName, context.stepBaseDir, newLibrary, codeObjectFiles, True,
                    context.deviceId, context.gfxName, libraryFile=newLibraryFileFull,
                    gateTypeArgs=context.gateTypeArgs, probSolMap=context.probSolMap,
                    sourceDir=str(context.sourcePath), writeResultsFile=context.writeResultsFile,
                )
            else:
                writeClientConfig(
                    True, context.solutions, context.problemSizes, context.biasTypeArgs,
                    context.scaleAlphaVecTypeArgs, context.factorDimArgs, context.activationArgs,
                    context.icacheFlushArgs,
                    context.stepName, context.stepBaseDir, newLibrary, codeObjectFiles, False,
                    context.deviceId, context.gfxName, libraryFile=newLibraryFileFull,
                    gateTypeArgs=context.gateTypeArgs, probSolMap=context.probSolMap,
                    sourceDir=str(context.sourcePath), writeResultsFile=context.writeResultsFile,
                )

    return codeObjectFiles, libraryFileRel


class _GroupCollection(NamedTuple):
    """Collect a group's results after its steps have finished."""

    benchmarkErrors: int
    collect: Callable[[int], None]


class _StepBatch:
    """Build independent benchmark steps together and collect their results in YAML order.

    addStep reserves a step's cache directory and endGroup registers its result
    destination. Callers use buildsInto and collectsInto to flush the batch before
    a later step reads or overwrites a pending output. finish runs one all-group
    map per CPU phase, then publishes steps, runs clients and collects groups in
    registration order. C++ helpers use the batch's ordered background executor.
    """

    def __init__(self, helperExecutor):
        self.helperExecutor = helperExecutor
        self._workflows = []
        self._pending = []
        self._cacheDirs = set()
        self._resultsFiles = set()
        self._failedSteps = 0

    def addStep(self, cacheDir, workflow):
        """Reserve cacheDir and register the step's build workflow for the next finish call.

        The generator yields CPU stages and returns a callable that publishes the
        step and produces (results CSV path, client return code). A cache hit can
        return that callable without yielding any kernel work.
        """
        self._cacheDirs.add(cacheDir)
        self._pending.append(len(self._workflows))
        self._workflows.append(workflow)

    def endGroup(self, newResultsFileName, benchmarkErrors: int, collect: Callable[[int], None]):
        """The steps added since the last group end make a problem size group whose results go to
        newResultsFileName: collect(errors) runs after them, with errors = benchmarkErrors plus
        their failed client runs."""
        self._resultsFiles.add(newResultsFileName)
        self._pending.append(_GroupCollection(benchmarkErrors=benchmarkErrors, collect=collect))

    def buildsInto(self, cacheDir) -> bool:
        """Whether an unfinished step builds into cacheDir."""
        return cacheDir in self._cacheDirs

    def collectsInto(self, newResultsFileName) -> bool:
        """Whether an unfinished group's results go to newResultsFileName."""
        return newResultsFileName in self._resultsFiles

    def finish(self):
        """Build the pending steps and collect group results. Return whether any events were pending.

        Detach the pending work first so a second call cannot replay a partially
        published batch. Read build outcomes in YAML order. A build exception stops
        publication at that step. A nonzero client return code counts toward its
        group's errors when the group is collected.
        """
        workflows, self._workflows = self._workflows, []
        pending, self._pending = self._pending, []
        self._cacheDirs.clear()
        self._resultsFiles.clear()
        outcomes = runBuildStages(workflows, _poolSize(), timeCompilation=True)
        ranEarlier = False
        for event in pending:
            if isinstance(event, int):
                try:
                    finish = outcomes[event].result()
                except SystemExit as error:
                    if ranEarlier:
                        raise EarlyBenchmarkExit(error.code) from error
                    raise
                _, returncode = finish()
                ranEarlier = True
                if returncode:
                    self._failedSteps += 1
            else:
                event.collect(event.benchmarkErrors + self._failedSteps)
                self._failedSteps = 0
                ranEarlier = True
        return bool(pending)


@contextmanager
def _stepBatchFor(batchSteps: bool):
    """Yield the batch for independent steps, or None for a result-dependent backend.

    Finish registered work on normal exit and before propagating a preparation
    error. If printExit already printed its reason, report it again by reference
    after the earlier steps' output. An exception during finish stops publication
    at the failing step. Leaving the helper executor cancels queued compiles and
    waits for any compile already running.
    """
    try:
        with helperCompileExecutor() as helperExecutor:
            stepBatch = _StepBatch(helperExecutor) if batchSteps else None
            try:
                yield stepBatch
            except SystemExit as error:
                if stepBatch is not None and stepBatch.finish():
                    raise EarlyBenchmarkExit(error.code) from error
                raise
            except Exception:
                if stepBatch is not None:
                    stepBatch.finish()
                raise
            if stepBatch is not None:
                stepBatch.finish()
    except EarlyBenchmarkExit as error:
        if error.code not in (None, 0):
            print("Tensile::FATAL: stopped by the error above.", flush=True)
        raise


def _benchmarkProblemType(backendConfig, problemTypeConfig, problemSizeGroupConfig, problemSizeGroupIdx,
                          outerBenchmarkIdx, configPath, useCache,
                         asmToolchain: AssemblyToolchain, srcToolchain: SourceToolchain, cCompiler: str,
                         buildTmpPath: Path, benchmarkProblemsPath: Path,
                         debugConfig: DebugConfig, deviceId: int,
                         gfxName: str, isaInfoMap: Dict[str, IsaInfo], probSolMap: dict,
                         buildOnly: bool = False,
                         solutionPoolIndex: dict = None,
                         archNames: Optional[List[str]] = None,
                         writeResultsFile: bool = True,
                         stepBatch: Optional["_StepBatch"] = None,
    ):
    """Run the benchmarking for a single entry in the BenchmarkProblems of a TensileLite config

    Args:
        buildOnly: If True, generate and build kernels but skip benchmarking.
        solutionPoolIndex: Mapping from a ProblemType string to parsed logic files.
            Only entries for the current problem type are constructed.
        writeResultsFile: If False, the client writes no results CSV
            (ClientParameters.ini sets no-results-file).
        stepBatch: Register independent step workflows for the caller to build
            and finish together. The returned failure count covers synchronous
            client runs only.
    """
    if solutionPoolIndex is None:
        solutionPoolIndex = {}
    benchmarkTestFails = 0

    print1("")
    print1(HR)
    print1("# Converting Config to BenchmarkProcess Object")
    print1(HR)
    print1("")
    # Pass the YAML location prefix so type-mismatch errors carry a clear
    # path like ``BenchmarkProblems[<outer>][<1+sizeGroup>].ForkParameters.<Key>``.
    keyPathPrefix = f"BenchmarkProblems[{outerBenchmarkIdx}][{1 + problemSizeGroupIdx}]"
    benchmarkProcess = BenchmarkProcess(
        problemTypeConfig, problemSizeGroupConfig, debugConfig.printIndexAssignmentInfo,
        keyPathPrefix=keyPathPrefix, srcFile=configPath, gfxName=gfxName,
    )

    enableTileSelection = benchmarkProcess.problemType["TileAwareSelection"]
    # outerBenchmarkIdx keeps two BenchmarkProblems that share a problem type
    # from writing the same directory. The second used to skip or overwrite
    # the first, so exact-size custom kernels never reached library logic.
    groupName = "{}_{:02d}_{:02d}".format(
        str(benchmarkProcess.problemType), outerBenchmarkIdx, problemSizeGroupIdx)
    groupNamePath = benchmarkProblemsPath / groupName
    ensurePath(groupNamePath / "Data")

    totalBenchmarkSteps = len(benchmarkProcess)
    resultsFileBaseFinal = None

    print1("# NumBenchmarkSteps: {}".format(totalBenchmarkSteps))
    print1("")
    print1(HR)
    print1("# Done Creating BenchmarkProcess Object")
    print1(HR)

    def runStep(benchmarkStepIdx):
        """One benchmark step. A function of its own, so that the functions it leaves in
        stepBatch keep this step's variables."""
        nonlocal resultsFileBaseFinal
        benchmarkStep = benchmarkProcess[benchmarkStepIdx]
        stepName = str(benchmarkStep)
        shortName = stepName

        print1("\n")
        print1(HR)
        currentTime = time.time()
        elapsedTime = currentTime - startTime
        print1("# Benchmark Step: {} - {} {:.3f}s".format(groupName, stepName, elapsedTime))
        print1("# Num Sizes: {}".format(benchmarkStep.problemSizes.totalProblemSizes))
        print1("# Factor Dim steps: {}".format(benchmarkStep.factorDimArgs.totalProblemSizes))
        print1("# Bias Type steps: {}".format(benchmarkStep.biasTypeArgs.totalProblemSizes))
        print1("# ScaleAlphaVec Type steps: {}".format(benchmarkStep.scaleAlphaVecTypeArgs.totalProblemSizes))
        print1("# Activation steps: {}".format(benchmarkStep.activationArgs.totalProblemSizes))
        print1("# ICacheFlush steps: {}".format(len(benchmarkStep.icacheFlushArgs)))
        if solutionPoolIndex:
            print1("# Solution Pool: (solutions loaded from library logic file)")
        else:
            print1("# Fork Parameters:")
            for k, v in benchmarkStep.forkParams.items():
                print1("#     {}: {}".format(k, v))
            if benchmarkStep.internalSupportParams:
                print("# InternalSupportParams: {}".format(benchmarkStep.internalSupportParams))

        shortNamePath = ensurePath(groupNamePath / shortName)
        stepBaseDir = shortNamePath
        resultsFileBase = os.path.normpath(shortNamePath / ".." / "Data" / shortName)

        if benchmarkStep.isFinal():
            resultsFileBaseFinal = resultsFileBase
        resultsFileName = resultsFileBase + ".csv"
        solutionsFileName = resultsFileBase + ".yaml"

        backend_name = str(backendConfig.get("Name", "tensile")).lower()

        # check if a solution cache exists and if it matches our solution parameters
        cacheKey = _computeCacheKey(
            benchmarkStep, cmdLineArchsFor(archNames, isaInfoMap, srcToolchain.compiler), archNames
        )
        cacheDir = os.path.join(stepBaseDir, "caches", cacheKey)
        sourcePath = Path(cacheDir) / "source"
        if stepBatch is not None and stepBatch.buildsInto(cacheDir):
            # An earlier step of the batch builds into the same directory (the cache key leaves
            # out the problem sizes): finish it before this step resets or reads the directory.
            stepBatch.finish()
        
        with timing_context("python_cache_check"):
            cacheValid = False
            cachedLibraryFile = None
            if useCache:
                cacheEntry = _loadCacheIfMatches(cacheDir, benchmarkStep)
                if cacheEntry is not None:
                    cacheValid = True
                    codeObjectFiles = cacheEntry["CodeObjectFiles"]
                    cachedLibraryFile = cacheEntry["LibraryFile"]
                elif os.path.isdir(os.path.join(stepBaseDir, "caches")):
                    printWarning("Cache data does not match config: redoing solution generation")

        def noValidSolutionsMessage():
            msg = "Your parameters resulted in 0 valid solutions."
            if debugConfig.printSolutionRejectionReason:
                msg += "\nExamine reject and backtrace messages above to see why" \
                        "and where solutions were rejected."
            else:
                msg += "\nYou should re-run with \"PrintSolutionRejectionReason: True\"" \
                        "to see why each parameter combination was rejected."
            return msg

        def buildStep(solutions, isCached, buildOnly, helperExecutor):
            """Build precomputed solutions for one step and return its finish callable.

            Yield the kernel and file-writing stages and stage the solutions YAML
            for publication in YAML order. Queue C++ helper compiles on helperExecutor.
            A cache hit goes straight to finishStep.
            """
            complete = None
            stagedSolutions = None
            files = None
            numSolutions = 1
            if not isCached:
                # New compiles always go to the hash-keyed dir, never overwrite legacy in place.
                _resetCacheDir(cacheDir)
                ensurePath(sourcePath)
                # handle no valid solutions
                if not solutions:
                    return DeferredExit(functools.partial(printExit, noValidSolutionsMessage()))

                for solution in solutions:
                    print2("#    ({}:{}) {}".format(0, 0, getSolutionNameMin(solution, debugConfig.splitGSU)))
                print2(HR)

                prevCount = len(solutions)
                filesArgs = (stepBaseDir, solutions, \
                        benchmarkStep.problemSizes, benchmarkStep.biasTypeArgs, \
                        benchmarkStep.scaleAlphaVecTypeArgs, \
                        benchmarkStep.factorDimArgs, benchmarkStep.activationArgs, \
                        benchmarkStep.icacheFlushArgs, shortName, [], asmToolchain, srcToolchain, \
                        sourcePath, debugConfig, getattr(benchmarkStep, "gateTypeArgs", None), deviceId, gfxName, isaInfoMap, probSolMap, archNames)
                with timing_context("python_kernel_compilation"):
                    filesBuild = prepareBenchmarkFiles(*filesArgs, writeResultsFile=writeResultsFile,
                                                       helperExecutor=helperExecutor)
                objects = yield from benchmarkKernelStages(filesBuild.kernels)
                if not solutions:
                    def exitNoSolutions():
                        with timing_context("python_kernel_compilation"):
                            filesBuild.kernels.finish()
                        _raiseNoBuiltSolutions()
                    return DeferredExit(exitNoSolutions)
                # Data/<step>.yaml is also read and updated by cache hits. Publish it
                # in order after the helper succeeds, together with the cache manifest.
                stagedSolutions = os.path.join(cacheDir, "pending-solutions.yaml")
                write = functools.partial(_writeBuiltSolutions, filesBuild.finish, solutions,
                                          stagedSolutions, benchmarkStep, debugConfig.splitGSU,
                                          filesBuild.kernels.rocisaData)
                files, = yield BuildStage(Phase.WRITE, write, [objects])
                complete = filesBuild.kernels.finish
                numSolutions = len(solutions)
                print1("# Actual Solutions: {} / {} after KernelWriter".format(numSolutions, prevCount))

            return functools.partial(finishStep, isCached, buildOnly, files, complete, stagedSolutions,
                                     numSolutions)

        def scheduleSolutions(stages, isCached, buildOnly):
            """Register candidate derivation and the resulting kernel build as one batched step."""
            def workflow():
                solutions = yield from stages
                return (yield from buildStep(solutions, isCached, buildOnly, stepBatch.helperExecutor))
            stepBatch.addStep(cacheDir, workflow())

        def benchmark_runner(solutions, isCached=False, buildOnly=False):
            """Build and benchmark the solutions supplied by an optimization backend.

            isCached reuses the step's library and code objects. buildOnly prepares
            the files and skips the client run. With stepBatch, register the workflow
            and return None. Otherwise finish synchronously and return
            (results CSV path, client return code). The code is zero when the client
            succeeds or its run is skipped.
            """
            nonlocal benchmarkTestFails
            if stepBatch is not None:
                stepBatch.addStep(cacheDir, buildStep(solutions, isCached, buildOnly, stepBatch.helperExecutor))
                return None
            with helperCompileExecutor() as helperExecutor:
                step = buildStep(solutions, isCached, buildOnly, helperExecutor)
                finish = runBuildStages([step], _poolSize(), timeCompilation=True)[0].result()
                resultsFileName, returncode = finish()
            if returncode:
                benchmarkTestFails += 1
            return resultsFileName, returncode

        def finishStep(isCached, buildOnly, files, complete, stagedSolutions, numSolutions):
            """Publish or restore this step's files before running its benchmark client.

            For a batched build, join the helper before publishing the staged
            solutions YAML and cache manifest. On a cache hit, refresh the client
            configuration for this step's problem sizes. Return the results CSV
            path and the client return code, including zero for a skipped run.
            """
            nonlocal codeObjectFiles, cachedLibraryFile

            if not isCached:
                if complete is not None:
                    with timing_context("python_kernel_compilation"):
                        complete()
                    os.replace(stagedSolutions, solutionsFileName)
                codeObjectFiles, libraryFileRel = files
                # write cache data
                with timing_context("python_write_cache"):
                    cachePath = os.path.join(cacheDir, "cache.yaml")
                    cacheData = {
                        "KernelNamingVersion": _KERNEL_NAMING_VERSION,
                        "CodeObjectFiles": codeObjectFiles,
                        "LibraryFile": libraryFileRel,
                        "ConstantParams": benchmarkStep.constantParams,
                        "ForkParams": benchmarkStep.forkParams,
                        "ParamGroups": benchmarkStep.paramGroups,
                        "CustomKernels": benchmarkStep.customKernels,
                        "InternalSupportParams": benchmarkStep.internalSupportParams,
                        "CustomKernelWildcard": benchmarkStep.customKernelWildcard
                    }
                    LibraryIO.writeYAML(cachePath, cacheData)

            else:
                print1("# Using cached solution data")

                ssProblemType = ProblemType(problemTypeConfig, debugConfig.printIndexAssignmentInfo)
                conProblemType = ContractionsProblemType.FromOriginalState(ssProblemType)
                outFile = os.path.join(sourcePath, "ClientParameters.ini")

                cachedLibraryFile = tensileLibraryFile(sourcePath, gfxName, globalParameters["LibraryFormat"])
                # writeMsgPack produces .dat.zlib; accept both on disk.
                if not os.path.isfile(cachedLibraryFile) \
                    and not os.path.isfile(str(cachedLibraryFile) + ".zlib"):
                    printExit(
                        f"cache.yaml refers to a library file that no longer "
                        f"exists on disk: {cachedLibraryFile}. The cache directory may "
                        f"have been partially deleted; remove the parent caches/ "
                        f"directory and re-run without --use-cache.")

                writeClientConfigIni(True, benchmarkStep.problemSizes, benchmarkStep.biasTypeArgs,
                                    benchmarkStep.scaleAlphaVecTypeArgs,
                                    benchmarkStep.factorDimArgs, benchmarkStep.activationArgs,
                                    benchmarkStep.icacheFlushArgs, conProblemType,
                                    sourcePath, codeObjectFiles,
                                    resultsFileName if writeResultsFile else None,
                                    outFile, deviceId, gfxName, libraryFile=cachedLibraryFile,
                                    gateTypeArgs=getattr(benchmarkStep, "gateTypeArgs", None), probSolMap=probSolMap)
                if enableTileSelection:
                    _updateResultsFileConfig(
                        sourcePath / "ClientParameters_Granularity.ini",
                        resultsFileBase + "_Granularity.csv" if writeResultsFile else None,
                    )

                with timing_context("python_write_solutions"):
                    LibraryIO.writeSolutions(solutionsFileName, benchmarkStep.problemSizes, benchmarkStep.biasTypeArgs,
                        benchmarkStep.activationArgs, None, gateTypeArgs=getattr(benchmarkStep, "gateTypeArgs", None), cache=True)

            returncode = 0
            # run benchmarking client
            if buildOnly:
                print1("# Build-only mode: skipping benchmark.")
            elif not os.path.exists(resultsFileName) or globalParameters["ForceRedoBenchmarkProblems"]:
                libraryLogicPath = None
                forBenchmark = True
                configPaths = [str(sourcePath / "ClientParameters.ini")]

                if enableTileSelection:
                    configPaths.append(str(sourcePath / "ClientParameters_Granularity.ini"))
                # A results CSV left by an earlier run into this output directory
                # (reached here only with ForceRedoBenchmarkProblems) would otherwise be
                # copied to 2_BenchmarkData as this run's results.
                if not writeResultsFile:
                    for staleFile in (resultsFileName, resultsFileBase + "_Granularity.csv"):
                        if os.path.isfile(staleFile):
                            os.remove(staleFile)
                returncode = runClient(libraryLogicPath, forBenchmark, enableTileSelection, srcToolchain.compiler, cCompiler, shortNamePath, configPaths=configPaths,
                                       deviceScalarAlphaModes=benchmarkStep.deviceScalarAlphaModes,
                                       pureGemmCallModes=getattr(benchmarkStep, "pureGemmCallModes", None))

                # --cpu-only plumbing: runClient covered the config/run-script writing then
                # stubbed the device launch (returncode 0). The device never produced a perf
                # CSV, so synthesize a deterministic one here in the addFromCSV schema. We are
                # inside the `not os.path.exists(resultsFileName)` branch, so this honors the
                # existing skip-if-already-benchmarked guard. It stands in for the client's
                # CSV, so it is written only when the client would write one.
                if globalParameters["CpuOnly"] and writeResultsFile:
                    _writeSyntheticResultsCSV(resultsFileName, benchmarkStep.problemSizes,
                                            gfxName, numSolutions)

                if returncode:
                    printWarning("BenchmarkProblems: Benchmark Process exited with code {}" \
                            .format(returncode))
            else:
                print1("# Already benchmarked; skipping.")

            return resultsFileName, returncode

        backend = BackendFactory.create(backend_name)

        try:
            cfg_name = Path(globalParameters["ConfigPath"][0]).stem
        except (KeyError, IndexError):
            cfg_name = "config" 

        benchmark_config = {
            "benchmarkStep": benchmarkStep,
            "forkParametersEnabled": problemSizeGroupConfig["ForkParameters"],
            "problemType": benchmarkProcess.problemType,
            "assembler": asmToolchain.assembler,
            "debugConfig": debugConfig,
            "isaInfoMap": isaInfoMap,
            "cacheValid": cacheValid,
            "rootPath": Path(benchmarkProblemsPath).parent,
            "sourcePath": sourcePath,
            "benchmarkStepIdx": benchmarkStepIdx,
            "totalBenchmarkSteps": totalBenchmarkSteps,
            "configName": cfg_name,
            # Additional config for TensileBackend (cache + solution pool)
            "solutionPoolIndex": solutionPoolIndex,
        }

        plan = backend.planSolutions(benchmark_config, cacheValid) if stepBatch is not None else None
        if plan is not None:
            stages, isCached = plan
            scheduleSolutions(stages, isCached, buildOnly)
        else:
            backend.run(backendConfig.get("Config", {}), benchmark_config, benchmark_runner,
                        cacheValid=cacheValid, buildOnly=buildOnly)

        # End Iteration
        currentTime = time.time()
        elapsedTime = currentTime - startTime
        print1("{}\n# {}\n# {}: End - {:.3f}s\n{}\n" \
                .format(HR, groupName, shortName, elapsedTime, HR))

    for benchmarkStepIdx in range(0, totalBenchmarkSteps):
        runStep(benchmarkStepIdx)

    return (resultsFileBaseFinal, benchmarkTestFails)


def main(
    backend,
    config,
    useCache,
    asmToolchain: AssemblyToolchain,
    srcToolchain: SourceToolchain,
    cCompiler: str,
    outputPath: Path,
    buildTmpPath: Path,
    debugConfig: DebugConfig,
    deviceId: int,
    gfxName: str,
    isaInfoMap: Dict[str, IsaInfo],
    probSolMap: dict,
    buildOnly: bool = False,
    solutionPoolFiles: list = None,
    archNames: Optional[List[str]] = None,
    hasLibraryLogic: bool = True,
):
    """Entry point for the "BenchmarkProblems" section of a TensileLite config yaml

    Args:
        backend: Backend configuration from config["Backend"] (defaults to {})
        buildOnly: If True, generate and build kernels but skip benchmarking.
        solutionPoolFiles: If non-empty, load solutions from matching pool files
            instead of generating from ForkParameters.
        archNames: The gfx names this build was asked for, when the caller knows
            them. Needed to tune a stepping, whose ISA cannot name its target.
        hasLibraryLogic: Whether the config has a LibraryLogic section, which reads
            the results CSVs. When neither LibraryLogic nor the backend reads the CSV
            and ForceResultsFile is off, the client omits it, so a rerun with
            ForceRedoBenchmarkProblems=False benchmarks again: the results CSV is the
            "already benchmarked" marker.
    """
    if config is None:
        print(f'No config specified in {globalParameters["ConfigPath"]}, built client only')
        return

    # A schedule override is external to the Solution parameters used by cache.yaml. Force
    # codegen so dumping sees every kernel and loading cannot reuse a pre-override code object.
    if globalParameters.get("GIRScheduleDumpPath") \
            or globalParameters.get("GIRScheduleLoadPath"):
        useCache = False

    # Parse and validate backend config using shared contract
    backend = parse_backend_config(backend if backend else None)
    backend_name = backend["Name"]
    backendImpl = BackendFactory.create(backend_name)
    usesBenchmarkResults = backendImpl.uses_benchmark_results()
    writeResultsFile = globalParameters["ForceResultsFile"] or hasLibraryLogic or usesBenchmarkResults

    if solutionPoolFiles and not backendImpl.supports_solution_pool():
        printWarning(f"Backend '{backend_name}' does not support solution pools; ignoring provided pool files.")
        solutionPoolFiles = None

    totalTestFails = 0
    # Recover the originating YAML path (or first of a list) so input-YAML
    # validation errors can carry a file:line prefix in their message.
    configPath = globalParameters.get("ConfigPath", "")
    if isinstance(configPath, (list, tuple)):
        configPath = configPath[0] if configPath else ""

    def collectResults(resultsFileBaseFinal, newResultsFileName, newSolutionsFileName,
                       newGranularityFileName, benchmarkErrors):
        """A problem size group's benchmark steps are done: count their failures and copy
        their results to 2_BenchmarkData."""
        nonlocal totalTestFails
        totalTestFails += benchmarkErrors

        if buildOnly:
            print1("# Build-only mode: skipping result collection.")
        else:
            # copy data
            resultsFileBase = resultsFileBaseFinal
            resultsFileName = resultsFileBase + ".csv"
            solutionsFileName = resultsFileBase + ".yaml"
            granularityFileName = resultsFileBase + "_Granularity.csv"
            resultsFileExists = os.path.isfile(resultsFileName)
            if writeResultsFile and not resultsFileExists:
                printWarning(f"Expected results CSV was not produced: {resultsFileName}")
                # A zero client exit does not establish that required results were written.
                if not benchmarkErrors:
                    totalTestFails += 1
            print("clientExit={} {} for {}" \
                    .format(totalTestFails, "(ERROR)" if totalTestFails else "(PASS)", \
                    globalParameters["ConfigPath"]) )

            if resultsFileExists:
                shutil.copy(resultsFileName, newResultsFileName)
            elif os.path.isfile(newResultsFileName):
                # From an earlier run (ForceRedoBenchmarkProblems): not this run's results.
                os.remove(newResultsFileName)
            shutil.copy(solutionsFileName, newSolutionsFileName)
            if writeResultsFile and os.path.isfile(granularityFileName):
                shutil.copy(granularityFileName, newGranularityFileName)
            elif not writeResultsFile and os.path.isfile(newGranularityFileName):
                os.remove(newGranularityFileName)

    # Feedback backends must consume a result before planning their next step.
    batchSteps = not usesBenchmarkResults

    with _stepBatchFor(batchSteps) as stepBatch:
        solutionPoolIndex = _loadSolutionPool(solutionPoolFiles) if solutionPoolFiles else None
        benchmarkDataPath = ensurePath(outputPath / BENCHMARK_DATA_DIR)
        for outerIdx, benchmarkProblemTypeConfig in enumerate(config):
            problemTypeConfig = benchmarkProblemTypeConfig[0]
            if len(benchmarkProblemTypeConfig) < 2:
                problemSizeGroupConfigs = [{}]
            else:
                problemSizeGroupConfigs = benchmarkProblemTypeConfig[1:]

            for idx, sizeGroupConfig in enumerate(problemSizeGroupConfigs):
                print2("ProblemTypeConfig: {}".format(problemTypeConfig))
                problemTypeObj = ProblemType(problemTypeConfig, debugConfig.printIndexAssignmentInfo)

                # using a suffix to check the csv version (for later addFromCSV())
                csvSuffix = "_CSVWinner" if globalParameters["CSVExportWinner"] else ""
                # results files will be named. outerIdx is part of the name so a
                # later BenchmarkProblem with the same type does not skip the file
                # written for an earlier exact-size custom kernel.
                newResultsFileName = os.path.join(benchmarkDataPath, "{}_{:02d}_{:02d}{}.csv" \
                        .format(str(problemTypeObj), outerIdx, idx, csvSuffix) )
                newSolutionsFileName = os.path.join(benchmarkDataPath, "{}_{:02d}_{:02d}{}.yaml" \
                        .format(str(problemTypeObj), outerIdx, idx, csvSuffix) )
                newGranularityFileName = os.path.join(benchmarkDataPath, "{}_{:02d}_{:02d}{}.gsp" \
                        .format(str(problemTypeObj), outerIdx, idx, csvSuffix) )

                # The check below reads the results of an earlier group of the same name.
                if stepBatch is not None and not globalParameters["ForceRedoBenchmarkProblems"] \
                        and stepBatch.collectsInto(newResultsFileName):
                    stepBatch.finish()

                # skip if possible
                if globalParameters["ForceRedoBenchmarkProblems"] \
                        or not os.path.exists(newResultsFileName):

                    # benchmark problem size group
                    benchmarkProblemsPath = ensurePath(outputPath / BENCHMARK_PROBLEMS_DIR)
                    (resultsFileBaseFinal, benchmarkErrors) = \
                            _benchmarkProblemType(
                                backendConfig=backend,
                                problemTypeConfig=problemTypeConfig,
                                problemSizeGroupConfig=sizeGroupConfig,
                                problemSizeGroupIdx=idx,
                                outerBenchmarkIdx=outerIdx,
                                configPath=configPath,
                                useCache=useCache,
                                asmToolchain=asmToolchain,
                                srcToolchain=srcToolchain,
                                cCompiler=cCompiler,
                                buildTmpPath=buildTmpPath,
                                benchmarkProblemsPath=benchmarkProblemsPath,
                                debugConfig=debugConfig,
                                deviceId=deviceId,
                                gfxName=gfxName,
                                isaInfoMap=isaInfoMap,
                                probSolMap=probSolMap,
                                buildOnly=buildOnly,
                                solutionPoolIndex=solutionPoolIndex,
                                archNames=archNames,
                                writeResultsFile=writeResultsFile,
                                stepBatch=stepBatch,
                            )
                    collect = functools.partial(collectResults, resultsFileBaseFinal,
                                                newResultsFileName, newSolutionsFileName,
                                                newGranularityFileName)
                    if stepBatch is None:
                        collect(benchmarkErrors)
                    else:
                        stepBatch.endGroup(newResultsFileName, benchmarkErrors, collect)
                else:
                    print1("# {}_{:02d}_{:02d} already benchmarked; skipping." \
                            .format(str(problemTypeObj), outerIdx, idx) )

    if globalParameters["ExitOnFails"] and totalTestFails:
        sys.exit(1)
