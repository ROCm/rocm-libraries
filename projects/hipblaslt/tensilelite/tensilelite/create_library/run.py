################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

import rocisa

import atexit
import copy
import functools
import gc
import glob
import itertools
import os
import random
import shutil
import stat
import subprocess
import sys
import pickle
import tempfile
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from timeit import default_timer as timer
from typing import AbstractSet, Callable, Collection, Dict, List, Mapping, NamedTuple, Optional, Union

from ..BenchmarkBuild import BuildStage, Phase
from .. import LibraryIO
from ..ExternalSolution import findExternalTargetFiles, resolveExternalSolutionRefs
from ..SolutionIdGen import draw_unused_solution_id, encode_solution_uid
from ..Common import (
    CHeader,
    CPUThreadCount,
    DebugConfig,
    ensurePath,
    HR,
    IsaVersion,
    ParallelMap2,
    poolSizeBudget,
    releaseFreedMemory,
    shutdownWorkerPool,
    print1,
    print2,
    printWarning,
    printExit,
    state,
    tqdm,
    setVerbosity,
    getVerbosity,
)
from ..Common.Architectures import archNamesByIsa, architectureMap, baseArchName, compilerTargetOf, gfxToIsa, isaCollisionFreeGroups, isaToGfx, splitArchsFromPredicates, filterLogicFilesByPredicates, expandAllArchitectures, steppingArchOf
from ..Common.Capabilities import applyArchCapOverrides, makeIsaInfoMap
from ..Common.GlobalParameters import assignGlobalParameters, globalParameters
from ..Common.TimingInstrumentation import timing_context
from ..SolutionStructs.Naming import RegisterAllocationMerges, getKernelCompileKey, \
    getKernelFileBase, getKeyNoInternalArgs, getKernelNameMin
from ..SolutionStructs import CompactSolution as _compact
from ..SolutionStructs.CompactSolution import CompactSolution, compactLibrarySolutions, hydrateSolution

from ..Components.LoopModel.Program import loopModelGirTextCached, loopModelIrTextCached
from ..CustomYamlLoader import load_logic_gfx_arch, archMatch
from ..KernelHelperNaming import kernelObjectNameCallables, initHelperKernelObjects
from ..MatchingTable import numpyAvailable
from ..KernelWriterAssembly import KernelWriterAssembly
from ..KernelWriterBase import (
    KERNEL_HELPER_FILENAME_CPP,
    KERNEL_HELPER_FILENAME_H,
)
from ..resources import copy_static_headers
from ..SolutionLibrary import MasterSolutionLibrary, PlaceholderLibrary
from ..SolutionStructs import Solution
from ..SolutionStructs.Solution import (
    raiseIfTypeMismatches,
    mergeTypeMismatchCollector,
    resetTypeMismatchCollector,
)
from ..verify_stinky_comment_vs_elf_text import verify_stinky_paths
from ..Toolchain.Assembly import makeAssemblyToolchain, buildAssemblyCodeObjectFiles, planAssemblyLinks, linkAndBundle
from ..Toolchain.HelperKernelChunks import chunkOf, supportsChunkedCompile
from ..Toolchain.Source import makeSourceToolchain, buildSourceCodeObjectFiles
from ..Toolchain.Validators import (
    ToolchainDefaults,
    validateToolchain,
)
from ..Toolchain.Component import Assembler
from ..Utilities.Decorators.Profile import profile
from ..Utilities.Decorators.Timing import timing

from .parse_arguments import parseArguments


def _parseLogicFileForLibrary(*args) -> LibraryIO.LibraryLogic:
    """parseLibraryLogicFile() minus the fields TensileCreateLibrary discards.

    Worker results are pickled back to this process, and the dropped solution
    list and raw exact logic are about 40% of that volume.
    """
    logic = LibraryIO.LibraryLogic._make(LibraryIO.parseLibraryLogicFile(*args))
    if isinstance(logic.library, MasterSolutionLibrary):
        # Compact before returning to the parent so it retains only the summary
        # and compressed generator state. splitGSU is the third positional argument.
        compactLibrarySolutions(logic.library, args[2], kernelObjectNameCallables())
    return logic._replace(solutions=None, exactLogic=None)


def libraryRoot(outputPath: Union[str, Path]) -> Path:
    """The library/ root directory under outputPath.

    Used as the dispatch root by builders that fan kernels out into per-base
    subdirectories at write time.
    """
    return Path(outputPath) / "library"


def libraryDir(outputPath: Union[str, Path], arch: str) -> Path:
    """The per-base-arch library subdirectory: <outputPath>/library/<base>/.

    Target features (xnack+/xnack-, sramecc, etc.) are stripped from the path —
    variants of one base co-locate in one directory, disambiguated by kernel
    filename suffix. Layout matches the runtime probe in tensile_host.cpp which
    strips at the first colon before looking up the subdirectory.
    """
    return libraryRoot(outputPath) / baseArchName(arch)


def _baseArchs(archs: Collection[str]) -> List[str]:
    """Unique base archs (predicates and qualifiers stripped), sorted for determinism."""
    return sorted({baseArchName(a) for a in archs})


# Set on the children of a fan-out. Only they share their scratch parent with a
# run they must not disturb, so only they have to leave siblings alone; every
# other run owns build_tmp outright and clears it as it always did.
_GROUP_BUILD_ENV = "TENSILE_GROUP_BUILD"
# Set on the children of a fan-out that writes a MatchTable: the directory, made
# for that fan-out alone, its children write their MatchTable parts to.
_MATCH_TABLE_PARTS_ENV = "TENSILE_MATCH_TABLE_PARTS"
# Fixed seed for the kernel-order shuffle in writeSolutionsAndKernelsTCL: the
# order is arbitrary but must be the same on every run of the same inputs.
_KERNEL_ORDER_SEED = 0x7E45


def buildTmpRoot(outputPath: Union[str, Path]) -> Path:
    """The scratch parent every run writing into one output directory shares.

    Derived from outputPath alone so cleanup can name it without going through
    a run's own scratch path, which a malformed OutputPath could otherwise make
    resolve to somewhere rmtree must never reach.
    """
    return Path(outputPath) / "build_tmp"


def buildTmpDir(outputPath: Union[str, Path], archs: Collection[str]) -> Path:
    """This run's scratch directory under buildTmpRoot(outputPath).

    Covering a stepping and the architecture it steps from takes two runs, since
    the two spell one ISA and a run names its target by the ISA. Pointed at one
    output directory, everything they write outside library/ collides: kernel
    basenames come from the ISA, so both name their .s and .o identically while
    the machine code inside differs.

    Only a run asked for a stepping is named apart, so architecture sets that
    predate steppings keep the directory they had. One suffix suffices: the two
    never share a group, and steppings of different base architectures share no
    ISA, so they arrive together in one group.

    Only names the architecture table knows become path components. A spec is
    otherwise free text -- gfxToIsa reads the leading gfx digits and ignores the
    rest -- so "gfx1250/.." would smuggle a segment into a name handed to rmtree.
    """
    steppings = sorted(
        {
            baseArchName(a)
            for a in archs
            if baseArchName(a) in architectureMap and steppingArchOf(a) is not None
        }
    )
    # A stem can be empty (Path("/").stem), and "<root>" / "" is <root> itself --
    # a run would then take the shared parent as its own scratch directory.
    stem = Path(outputPath).stem.upper() or "SCRATCH"
    return buildTmpRoot(outputPath) / (f"{stem}-{steppings[0]}" if steppings else stem)


def removeScratch(outputPath: Union[str, Path], buildTmpPath: Path) -> bool:
    """Remove this run's scratch, taking no more than this run owns.

    A fan-out child shares the scratch parent with a sibling still writing into
    it and may only take its own subdirectory; the parent is left for whichever
    of the two finishes last. Every other run owns the tree and clears it whole,
    which also reclaims scratch an earlier build left under a different name.

    The parent is named from outputPath rather than from buildTmpPath, so the
    architecture list cannot move what gets removed.

    Returns whether there was a scratch directory to remove, so a caller that
    wants to report its absence can.
    """
    if not buildTmpPath.is_dir():
        return False
    if os.environ.get(_GROUP_BUILD_ENV):
        shutil.rmtree(buildTmpPath)
        try:
            buildTmpRoot(outputPath).rmdir()
        except OSError:
            pass
    else:
        shutil.rmtree(buildTmpRoot(outputPath))
    return True


def tensileLibraryFile(outputPath: Union[str, Path], arch: str, library_format: str = "msgpack") -> Path:
    """The canonical TensileLibrary path for one base arch under outputPath.

    Composes ``<outputPath>/library/<base>/TensileLibrary.<ext>`` where ``ext``
    is ``.yaml`` for the YAML format and ``.dat`` for msgpack. The base arch
    is derived from ``arch`` via the same colon-strip rule as ``libraryDir``,
    so cooked variants like ``gfx942:sramecc+:xnack+`` resolve to the same
    file as the bare ``gfx942`` arch.

    This is the file that ``writeClientConfigIni``'s ``libraryFile`` argument
    must point to under the per-base layout. Callers (BenchmarkProblems'
    cache-hit branch, ClientWriter's benchmark-parameters helper) reach for
    it from different parts of the pipeline; the helper keeps the
    "library/<base>/TensileLibrary.<ext>" naming convention in one place so
    future format/extension changes touch a single call site.
    """
    ext = ".yaml" if library_format == "yaml" else ".dat"
    return libraryDir(outputPath, arch) / f"TensileLibrary{ext}"


class KernelCodeGenResult(NamedTuple):
    err: int
    # src and header are None in the results writeSolutionsAndKernelsTCL's
    # workers return: each worker writes its own source to disk.
    src: Optional[Union[str, bytes]]
    header: Optional[str]
    name: str
    targetObjFilename: str
    isa: IsaVersion
    wavefrontSize: int
    cuoccupancy: int
    pgr: int
    mathclk: int
    customKernelDef: Optional[dict] = None
    # The four fields below are values codegen sets on the kernel (LdsNumBytes and LoopIters
    # from the subtile LDS layout / ForceUnrollSubIter, then _subtileUnitScaleVgpr and
    # LdsOffsetBias). A worker process's kernel is a copy, so passPostKernelInfoToSolution
    # copies them back. Each is None when the kernel has no such key: custom kernels read from
    # a file set none of LdsNumBytes, LoopIters, _subtileUnitScaleVgpr or LdsOffsetBias.
    ldsNumBytes: Optional[int] = None
    loopIters: Optional[int] = None
    # Unit-scale VGPR of plain-FP8 subtile kernels (Components/Subtile/Kernel.py); None when
    # codegen did not set it, so the solution gets the key only when in-process codegen would.
    subtileUnitScaleVgpr: Optional[int] = None
    # The epilogue codegen switches LdsOffsetBias between its GSU / non-GSU values and leaves
    # the last one on the kernel (KernelWriterAssembly); returned so worker codegen records it too.
    ldsOffsetBias: Optional[int] = None
    ir: Optional[str] = None  # LoopModel θ-IR text dump (only when OutputLoopIR is set)
    gir: Optional[str] = None  # finalized GIR + emit plan (only when OutputLoopIR is set)

class KernelMinResult(NamedTuple):
    err: int
    cuoccupancy: int
    pgr: int
    mathclk: int


class KernelCompileGroup(NamedTuple):
    key: str
    representative: Solution
    aliases: tuple
    baseName: str


def groupKernelRecords(kernels, splitGSU: bool):
    """Group placement/runtime aliases by generated-assembly identity."""
    groups = {}
    artifactOwners = {}
    merges = RegisterAllocationMerges()
    for kernel in kernels:
        key = _compileKey(kernel, splitGSU)
        symbol = _symbolName(kernel, splitGSU)
        base = _fileBase(splitGSU, kernel)
        owner = artifactOwners.setdefault(base, key)
        if owner != key:
            raise RuntimeError(
                f"Distinct kernel compile keys share generated artifact {base!r}"
            )
        if key not in groups:
            kernel["BaseName"] = base
            groups[key] = {
                "representative": kernel,
                "aliases": [kernel],
                "symbol": symbol,
                "base": base,
            }
            continue
        group = groups[key]
        if group["symbol"] != symbol or group["base"] != base:
            raise RuntimeError(f"Compile key {key!r} maps to inconsistent kernel names")
        merges.add(group["representative"], kernel, symbol)
        if all(alias is not kernel for alias in group["aliases"]):
            group["aliases"].append(kernel)
    merges.warn("Their solutions run that kernel.")
    return [
        KernelCompileGroup(
            key,
            group["representative"],
            tuple(group["aliases"]),
            group["base"],
        )
        for key, group in groups.items()
    ]


def _normalizeKernelGroups(kernelsOrGroups, splitGSU: bool):
    entries = list(kernelsOrGroups)
    if all(isinstance(entry, KernelCompileGroup) for entry in entries):
        return entries
    if any(isinstance(entry, KernelCompileGroup) for entry in entries):
        raise TypeError("Kernel inputs must be all groups or all raw kernels")
    return groupKernelRecords(entries, splitGSU)


def _stinky_asm_verify_wanted(isa: IsaVersion) -> bool:
    """Return True if asm/.o Stinky size check should run for this kernel.

    Requires ``CheckASMCodeSize`` and gfx1250. When True, callers should avoid joblib for
    write+assemble so logs stay on one process.
    """
    return bool(globalParameters["CheckASMCodeSize"]) and isaToGfx(isa) == "gfx1250"


def _alignAmdgcnTargetToStepping(sPath, isa, targetGfx: str) -> None:
    """Make the ``.amdgcn_target`` directive match the assembler ``-mcpu``.

    rocisa derives the directive from the ISA alone (``isaToGfx(isa)``), so for a
    stepping that shares its base architecture's ISA -- e.g. ``gfx1250-strict``
    spells ISA 12.5.0 like ``gfx1250`` -- it emits the base name. But the build
    assembles that stepping with ``-mcpu=<stepping>`` (from ``archNamesByIsa``),
    and the assembler rejects the base target id against the stepping subarch:
        target id '...--gfx1250' specifies a processor that is not valid for
        subarch 'amdgpu12.50s'
    Rewrite the directive to the stepping name so the two agree. No-op for
    ordinary architectures, where ``targetGfx == isaToGfx(isa)``.
    """
    derived = isaToGfx(isa)
    if targetGfx == derived:
        return
    old = f'.amdgcn_target "amdgcn-amd-amdhsa--{derived}"'
    new = f'.amdgcn_target "amdgcn-amd-amdhsa--{targetGfx}"'
    text = Path(sPath).read_text()
    if old in text:
        Path(sPath).write_text(text.replace(old, new, 1))


def _stinky_out(msg: str) -> None:
    """Emit one user-visible log line for Stinky verify.

    Writes to stderr via ``os.write(2, ...)``. Under pytest-xdist, worker stdout may be
    hidden; stderr often still appears in the terminal.
    """
    try:
        os.write(2, (msg + "\n").encode("utf-8", errors="replace"))
    except OSError:
        pass


def _verify_stinky_asm_comment_vs_elf_text(s_path: Path, o_path: Path, kernel_base: str) -> None:
    """After assembling ``s_path`` → ``o_path``, verify Stinky vs ELF ``.text``.

    Call only when ``_stinky_asm_verify_wanted(isa)`` is True. Uses ``verify_stinky_comment_vs_elf_text``
    (``readelf`` / ``llvm-readelf`` from the selected ROCm installation). Forwards
    messages through ``_stinky_out``. Exits via ``printExit`` on mismatch (1) or
    tool/readelf error (2).

    Args:
        s_path: Path to the generated ``.s`` file.
        o_path: Path to the assembled ``.o`` file.
        kernel_base: Short name for messages (usually the asm stem).
    """
    _stinky_out(f"CheckASMCodeSize: running verify for {kernel_base}")
    try:
        code, out_s, err_s = verify_stinky_paths(s_path, o_path)
    except Exception as ex:
        printExit(f"CheckASMCodeSize: could not run verifier for {kernel_base}: {ex}")
    if out_s:
        for line in out_s.splitlines():
            _stinky_out(line)
    if err_s:
        for line in err_s.splitlines():
            _stinky_out(line)
    if code == 2:
        printExit(f"CheckASMCodeSize: verifier error for {kernel_base}")
    if code == 1:
        printExit(
            f"CheckASMCodeSize: STINKY_TOTAL_INST_BYTES vs ELF .text mismatch for {kernel_base}"
        )
    if code == 0:
        out = (out_s or "") + (err_s or "")
        matched = "OK STINKY" in out
        if matched:
            _stinky_out(
                f"CheckASMCodeSize: OK STINKY_TOTAL_INST_BYTES vs ELF .text match for {kernel_base}"
            )


def memCompress(obj):
    return zlib.compress(pickle.dumps(obj))

def memDecompress(byt):
    return pickle.loads(zlib.decompress(byt))

def _loopModelDumpTexts(kernelWriter):
    try:
        irText = loopModelIrTextCached(kernelWriter)
    except Exception as e:
        irText = f"# LoopModel IR unavailable (bridge error): {e}\n"
    try:
        girText = loopModelGirTextCached(kernelWriter)
    except Exception as e:
        girText = f"# GIR unavailable (dump error): {e}\n"
    return irText, girText


def _wantsLoopModelDump(kernel) -> bool:
    """Only a LoopModel kernel has an IR; the rest would dump an "unavailable" stub."""
    return bool(globalParameters.get("OutputLoopIR", False)) and bool(
        kernel.get("UseLoopModel", False)
    )


def _irDir(irPath) -> Path:
    """Create the OutputLoopIR dir on the first write, from whichever worker gets there first."""
    directory = Path(irPath)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _writeFailedLoopModelDumps(kernelWriter, kernel, kernelName, irPath):
    """Best-effort observability for an exception raised before KernelCodeGenResult exists."""
    if irPath is None or not _wantsLoopModelDump(kernel):
        return
    irText, girText = _loopModelDumpTexts(kernelWriter)
    try:
        directory = _irDir(irPath)
        (directory / f"{kernelName}.txt").write_text(irText, encoding="utf-8")
        (directory / f"{kernelName}.gir").write_text(girText, encoding="utf-8")
    except Exception as e:
        printWarning(f"Failed to write IR for failed kernel {kernelName}: {e}")


_GFX1250 = (12, 5)


def _assertCorrectBackendForKernel(kernel) -> None:
    """Fail loudly if native rocisa is not actually loaded for *this* worker,
    instead of silently emitting wrong assembly.

    Raises ``RuntimeError`` (not ``assert``) so the guard survives ``python -O``
    -- a safety net whose whole point is to fail the build loudly must not be
    optimised away.
    """
    if "rocisa._rocisa" not in sys.modules:
        raise RuntimeError(
            f"kernel {kernel.get('SolutionIndex')} (ISA={tuple(kernel['ISA'])}) "
            "is about to be generated but the native rocisa._rocisa extension is "
            "not loaded. Refusing to continue instead of silently emitting wrong "
            "assembly."
        )


def _emitKernel(kernelWriterAssembly, splitGSU, kernel, compress=False,
                irPath=None) -> KernelCodeGenResult:
    """Run codegen on a single kernel after rocisa state has been set up."""
    _assertCorrectBackendForKernel(kernel)
    asmFilename = getKernelFileBase(splitGSU, kernel)
    verifyOnly = bool(globalParameters.get("LoopModelIRVerifyOnly", False))
    try:
        if verifyOnly:
            err = kernelWriterAssembly.verifyLoopModel(kernel)
            src = ""
            if err:
                # `verifyLoopModel` REPORTS rather than raises, so the run can finish and name
                # every failure.  The dump below is the diagnosis, so it has to happen here too.
                _writeFailedLoopModelDumps(
                    kernelWriterAssembly, kernel, asmFilename, irPath)
        else:
            err, src = kernelWriterAssembly.getSourceFileString(kernel)
    except Exception:
        _writeFailedLoopModelDumps(kernelWriterAssembly, kernel, asmFilename, irPath)
        raise
    if compress:
        src = memCompress(src)
    header = "" if verifyOnly else kernelWriterAssembly.getHeaderFileString(kernel)
    objFilename = kernel._state.get("codeObjectFile", None)
    pgr = int(kernel["PrefetchGlobalRead"])
    customKernelDef = kernel._state.get("CustomKernel", None)
    cuocc = kernel["CUOccupancy"]
    if not verifyOnly and cuocc <= 0 and getVerbosity() >= 2:
        print2(
            f"[codegen] CUOccupancy={cuocc} (<=0) after codegen for kernel {asmFilename}; "
            f"runtime will clamp to 1."
        )
    irText = girText = None
    if _wantsLoopModelDump(kernel):
        # Observability only, and never allowed to break codegen: both render what the writer
        # already cached, so neither can disagree with the `.s` beside it.
        irText, girText = _loopModelDumpTexts(kernelWriterAssembly)
    return KernelCodeGenResult(
        err, src, header, asmFilename, objFilename, tuple(kernel["ISA"]),
        kernel["WavefrontSize"], cuocc,
        pgr, kernel["MathClocksUnrolledLoop"],
        customKernelDef, kernel._state.get("LdsNumBytes"), kernel._state.get("LoopIters"),
        kernel._state.get("_subtileUnitScaleVgpr"), kernel._state.get("LdsOffsetBias"),
        irText, girText
    )


def processKernelSource(kernelWriterAssembly, data, outOptions, splitGSU, kernel, compress = False,
                        irPath=None) -> KernelCodeGenResult:
    """Generate source for a single kernel."""
    kernelWriterAssembly.setRocIsa(data, outOptions)
    return _emitKernel(kernelWriterAssembly, splitGSU, hydrateSolution(kernel), compress, irPath)


def _checkInvalidSolutionsAndKernels(errorTolerant, result, kernel):
    if result.err != 0:
        if not errorTolerant:
            print(
                "\nKernel generation failed for kernel: {}".format(
                    kernel["SolutionIndex"]
                )
            )
            print(kernel["SolutionNameMin"])
        return True
    return False

def _checkInvalidSolutions(splitGSU, removeKernelNames, solutions):
    invalids = []
    for solution in solutions:
        solutionKernels = solution.getKernels()
        for kernel in solutionKernels:
            kName = getKernelCompileKey(kernel, splitGSU)
            if kName in removeKernelNames:
                invalids.append(True)
                break
        invalids.append(False)
    return invalids

def removeInvalidSolutionsAndKernels(results, kernels, solutions, errorTolerant, printLevel: bool, splitGSU: bool):
    # In the parent: the check is one attribute test per kernel. In a process pool each task
    # pickled the codegen result and the kernel's state to a worker and back, and the pool had to
    # be restarted or shrunk to the number of kernels and grown again for the next step.
    removeKernelsAndResultsFlag = [
        _checkInvalidSolutionsAndKernels(errorTolerant, result, kernel)
        for result, kernel in zip(results, kernels)
    ]

    if any(removeKernelsAndResultsFlag) and not errorTolerant:
        printExit("** kernel generation failure **")

    removeKernelNames = {getKernelCompileKey(kernel, splitGSU) for invalid, kernel in zip(removeKernelsAndResultsFlag, kernels) if invalid}
    kernels[:] = [kernel for invalid, kernel in zip(removeKernelsAndResultsFlag, kernels) if not invalid]

    removeSolutionsFlag = []
    for solution in (
        tqdm(solutions, "Finding invalid solutions")
        if printLevel > 1
        else solutions
    ):
        solutionKernels = solution.getKernels()
        flag = False
        for kernel in solutionKernels:
            kName = getKernelCompileKey(kernel, splitGSU)
            if kName in removeKernelNames:
                flag = True
                break
        removeSolutionsFlag.append(flag)

    solutions[:] = [solut for invalid, solut in zip(removeSolutionsFlag, solutions) if not invalid]
    results[:] = [rel for invalid, rel in zip(removeKernelsAndResultsFlag, results) if not invalid]

def passPostKernelInfoToSolution(results, kernels, solutions, splitGSU: bool):
    resultDict = {}
    for kernIdx, r in enumerate(results):
        kName = getKernelCompileKey(kernels[kernIdx], splitGSU)
        resultDict["%s"%kName] = (r, kernels[kernIdx])
    for solution in solutions:
        solutionKernels = solution.getKernels()
        for kernel in solutionKernels:
            kName = getKernelCompileKey(kernel, splitGSU)
            result, generated = resultDict["%s"%kName]
            solution._state["CUOccupancy"] = result.cuoccupancy
            solution._state["PrefetchGlobalRead"] = result.pgr
            solution._state["MathClocksUnrolledLoop"] = result.mathclk
            # Copied only when the generated kernel has them, so a solution never gets a key
            # in-process codegen would not leave on it.
            if result.ldsNumBytes is not None:
                solution._state["LdsNumBytes"] = result.ldsNumBytes
            if result.loopIters is not None:
                solution._state["LoopIters"] = result.loopIters
            # Codegen leaves these on the kernel it generated only (in-process, that is this
            # solution itself); placement aliases keep their own values, as they do in-process.
            if kernel is generated:
                if result.ldsOffsetBias is not None:
                    solution._state["LdsOffsetBias"] = result.ldsOffsetBias
                if result.subtileUnitScaleVgpr is not None:
                    solution._state["_subtileUnitScaleVgpr"] = result.subtileUnitScaleVgpr
            if result.customKernelDef is not None:
                solution._state["CustomKernel"] = result.customKernelDef

def _applyCustomKernelDefToSol(sol, result):
    """Copy codegen-emitted CustomKernel definition from a KernelCodeGenResult to a
    Contractions.Solution, updating both the originalSolution state and the
    Contractions-level customKernel attribute."""
    ckDef = getattr(result, 'customKernelDef', None)
    if ckDef is not None:
        _setSolutionState(sol.originalSolution, "CustomKernel", ckDef)
        from ..Contractions import CustomKernel as CK
        sol.customKernel = CK.FromOriginalState(ckDef)

def _setSolutionState(solution, key, value):
    """Write one state key of a Solution or CompactSolution.

    A real Solution is written through _state, as before, so its cached name
    is not invalidated; a CompactSolution records the write in its overlay.
    """
    if isinstance(solution, CompactSolution):
        solution[key] = value
    else:
        solution._state[key] = value


def _compileKey(kernel, splitGSU: bool) -> str:
    """getKernelCompileKey, served from the summary for a CompactSolution."""
    if isinstance(kernel, CompactSolution):
        kernel.checkSplitGSU(splitGSU)
        return kernel.kernelNameMin
    return getKernelCompileKey(kernel, splitGSU)


def _symbolName(kernel, splitGSU: bool) -> str:
    """getKernelNameMin, served from the summary for a CompactSolution."""
    if isinstance(kernel, CompactSolution):
        kernel.checkSplitGSU(splitGSU)
        return kernel.kernelNameMin
    return getKernelNameMin(kernel, splitGSU)


def _fileBase(splitGSU: bool, kernel) -> str:
    """getKernelFileBase, served from the summary for a CompactSolution."""
    if isinstance(kernel, CompactSolution):
        kernel.checkSplitGSU(splitGSU)
        return kernel.baseName
    return getKernelFileBase(splitGSU, kernel)


def _dedupeKey(kernel, splitGSU: bool) -> str:
    """getKeyNoInternalArgs, served from the summary for a CompactSolution."""
    if isinstance(kernel, CompactSolution):
        kernel.checkSplitGSU(splitGSU)
        return kernel.dedupeKey()
    return getKeyNoInternalArgs(kernel, splitGSU)


def passPostKernelInfoToLibrary(results, kernels, masterLibraries, splitGSU: bool):
    resultDict = {}
    for kernIdx, r in enumerate(results):
        kName = _compileKey(kernels[kernIdx], splitGSU)
        resultDict["%s"%kName] = r
    for archName, masterLibrary in masterLibraries.items():
        for solIdx, sol in masterLibrary.solutions.items():
            solutionKernels = sol.originalSolution.getKernels()
            for kernel in solutionKernels:
                kName = _compileKey(kernel, splitGSU)
                try:
                    result = resultDict["%s"%kName]
                    sol.sizeMapping.CUOccupancy = result.cuoccupancy
                    sol.sizeMapping.MathClocksUnrolledLoop = result.mathclk
                    sol.sizeMapping.PrefetchGlobalRead = kernel['PrefetchGlobalRead']
                    sol.sizeMapping.NonTemporalA = kernel['NonTemporalA']
                    sol.sizeMapping.NonTemporalB = kernel['NonTemporalB']
                    sol.sizeMapping.adaptiveGemmNTAB = kernel.get('AdaptiveGemmNTAB', 0)
                    sol.sizeMapping.NonTemporalD = kernel['NonTemporalD']
                    sol.sizeMapping.WaveSeparateGlobalReadA = kernel['WaveSeparateGlobalReadA']
                    sol.sizeMapping.WaveSeparateGlobalReadB = kernel['WaveSeparateGlobalReadB']
                    sol.sizeMapping.UnrollLoopSwapGlobalReadOrder = kernel['UnrollLoopSwapGlobalReadOrder']
                    sol.sizeMapping.DirectToVgprA = bool(kernel['DirectToVgprA'])
                    sol.sizeMapping.DirectToVgprB = bool(kernel['DirectToVgprB'])
                    _applyCustomKernelDefToSol(sol, result)
                except KeyError:
                    print(f"\n{'='*80}")
                    print(f"ERROR: KeyError in masterLibrary.solutions")
                    print(f"Architecture: {archName}")
                    print(f"Solution Index: {solIdx}")
                    print(f"Solution source file: {getattr(sol, 'srcName', 'Unknown')}")
                    print(f"Solution library logic index: {getattr(sol, 'libraryLogicIndex', 'Unknown')}")
                    print(f"Missing kernel name: {kName}")
                    print(f"{'='*80}\n")
                    raise
        masterLibrary.lazyLibraries = dict(sorted(masterLibrary.lazyLibraries.items()))
        for name, lib in masterLibrary.lazyLibraries.items():
            for solIdx, sol in lib.solutions.items():
                solutionKernels = sol.originalSolution.getKernels()
                for kernel in solutionKernels:
                    kName = _compileKey(kernel, splitGSU)
                    try:
                        result = resultDict["%s"%kName]
                        sol.sizeMapping.CUOccupancy = result.cuoccupancy
                        sol.sizeMapping.MathClocksUnrolledLoop = result.mathclk
                        sol.sizeMapping.PrefetchGlobalRead = kernel['PrefetchGlobalRead']
                        sol.sizeMapping.NonTemporalA = kernel['NonTemporalA']
                        sol.sizeMapping.NonTemporalB = kernel['NonTemporalB']
                        sol.sizeMapping.adaptiveGemmNTAB = kernel.get('AdaptiveGemmNTAB', 0)
                        sol.sizeMapping.NonTemporalD = kernel['NonTemporalD']
                        sol.sizeMapping.WaveSeparateGlobalReadA = kernel['WaveSeparateGlobalReadA']
                        sol.sizeMapping.WaveSeparateGlobalReadB = kernel['WaveSeparateGlobalReadB']
                        sol.sizeMapping.UnrollLoopSwapGlobalReadOrder = kernel['UnrollLoopSwapGlobalReadOrder']
                        sol.sizeMapping.DirectToVgprA = bool(kernel['DirectToVgprA'])
                        sol.sizeMapping.DirectToVgprB = bool(kernel['DirectToVgprB'])
                        _applyCustomKernelDefToSol(sol, result)
                    except KeyError:
                        print(f"\n{'='*80}")
                        print(f"ERROR: KeyError in lazyLibrary")
                        print(f"Architecture: {archName}")
                        print(f"LazyLibrary name: {name}")
                        print(f"Solution Index: {solIdx}")
                        print(f"Solution source file: {getattr(sol, 'srcName', 'Unknown')}")
                        print(f"Solution library logic index: {getattr(sol, 'libraryLogicIndex', 'Unknown')}")
                        print(f"Missing kernel name: {kName}")
                        print(f"Total kernels in this solution: {len(solutionKernels)}")
                        print(f"{'='*80}\n")
                        raise

def writeAssembly(asmPath: Union[Path, str], result: KernelCodeGenResult, irPath: Optional[Union[Path, str]] = None):
    if result.err:
        printExit(f"Failed to build kernel {result.name} because it has error code {result.err}")
    path = Path(asmPath) / f"{result.name}.s"
    isa = result.isa
    wfsize = result.wavefrontSize
    with open(path, "w", encoding="utf-8") as f:
        src = result.src
        if isinstance(src, bytes):
            src = memDecompress(src)
        f.write(src)

    # OutputLoopIR: mirror the .s write into the adjacent ir/ dir as a plain-text .txt.
    # The IR string is already ASCII-sanitized in adapter.kernel_to_ir_text.
    if irPath is not None and result.ir is not None:
        try:
            irFile = _irDir(irPath) / f"{result.name}.txt"
            with open(irFile, "w", encoding="utf-8") as f:
                f.write(result.ir)
        except Exception as e:
            printWarning(f"Failed to write LoopModel IR for {result.name}: {e}")

    # ...and the finalized GIR + emit plan as a sibling .gir, so a defect can be localized to a
    # layer by diffing the two dumps against the .s (LoopIR decided / GIR carried / L3 emitted).
    if irPath is not None and result.gir is not None:
        try:
            girFile = _irDir(irPath) / f"{result.name}.gir"
            with open(girFile, "w", encoding="utf-8") as f:
                f.write(result.gir)
        except Exception as e:
            printWarning(f"Failed to write GIR for {result.name}: {e}")

    minResult = KernelMinResult(result.err, result.cuoccupancy, result.pgr, result.mathclk)
    return path, isa, wfsize, minResult


# The start of Kernels.h and of every chunk header (see _writeHelperChunks).
_HELPER_HEADER_PREAMBLE = (
    "#pragma once\n"
    "#include <hip/hip_runtime.h>\n"
    "#include <hip/hip_ext.h>\n\n"
    '#include "KernelHeader.h"\n\n'
)


class _HelperText(NamedTuple):
    name: str
    sharedHeader: bool
    header: str
    source: str


def writeHelpers(
    outputPath,
    kernelHelperObjs,
    KERNEL_HELPER_FILENAME_CPP,
    KERNEL_HELPER_FILENAME_H,
    chunkCount: int = 1,
    chunkDir: Optional[Path] = None,
) -> List[Path]:
    """Writes the helper kernels to KERNEL_HELPER_FILENAME_CPP and KERNEL_HELPER_FILENAME_H in
    outputPath. With chunkCount > 1, also splits them into up to chunkCount chunks in chunkDir
    for a chunked compile (see _writeHelperChunks) and returns the chunk sources, or [] if fewer
    than two chunks have kernels."""
    kernelSourceFilename = os.path.join(os.path.normcase(outputPath), KERNEL_HELPER_FILENAME_CPP)
    kernelHeaderFilename = os.path.join(os.path.normcase(outputPath), KERNEL_HELPER_FILENAME_H)

    helpers = []
    with open(kernelHeaderFilename, "w", encoding="utf-8") as kernelHeaderFile, open(
        kernelSourceFilename, "w", encoding="utf-8"
    ) as kernelSourceFile:
        kernelSourceFile.write(CHeader)
        kernelHeaderFile.write(CHeader)
        kernelSourceFile.write('#include "Kernels.h"\n')
        kernelHeaderFile.write(_HELPER_HEADER_PREAMBLE)
        HeaderText = ""
        for ko in kernelHelperObjs:
            kernelName = ko.getKernelName()
            (err, src) = ko.getSourceFileString()

            kernelSourceFile.write(src)
            if err:
                print("*** warning: invalid kernel#%u" % kernelName)
            header = ko.getHeaderFileString()
            HeaderText += header
            if chunkCount > 1:
                helpers.append(_HelperText(kernelName, ko.sharedHeader, header, src))
        kernelHeaderFile.write(HeaderText)

    if chunkCount < 2:
        return []
    return _writeHelperChunks(Path(chunkDir), helpers, chunkCount)


def _writeLines(file, text: str):
    """Writes text and ends it with a line break if it has none: not every helper text does
    (the activation helpers' placeholder source), and a chunk joins texts that were not adjacent
    in Kernels.cpp/Kernels.h."""
    file.write(text)
    if not text.endswith("\n"):
        file.write("\n")


def _writeHelperChunks(chunkDir: Path, helpers: List[_HelperText], chunkCount: int) -> List[Path]:
    """Splits the helper kernels into chunks: Kernels_chunk<i>.cpp with the sources of the
    helpers in chunk i (chunkOf their name: adding or removing a helper changes its chunk only)
    and Kernels_chunk<i>.h with only what they need: the header of Kernels.h with the static
    headers, the shared headers (activation enum and functions, see
    KernelWriterBase.sharedHeader) and their own declarations and argument structs, all in
    Kernels.h's order. A shared helper's source (a placeholder) goes into the first chunk.
    Returns the chunk sources in chunk order, or [] if fewer than two chunks have helpers."""
    chunkIndices = [None if h.sharedHeader else chunkOf(h.name, chunkCount) for h in helpers]
    usedChunks = sorted({index for index in chunkIndices if index is not None})
    if len(usedChunks) < 2:
        return []
    chunkIndices = [usedChunks[0] if index is None else index for index in chunkIndices]
    ensurePath(chunkDir)
    chunkPaths = []
    for chunk in usedChunks:
        stem = f"Kernels_chunk{chunk}"
        with open(chunkDir / f"{stem}.h", "w", encoding="utf-8") as header:
            header.write(CHeader)
            header.write(_HELPER_HEADER_PREAMBLE)
            for helper, index in zip(helpers, chunkIndices):
                if helper.sharedHeader or index == chunk:
                    _writeLines(header, helper.header)
        with open(chunkDir / f"{stem}.cpp", "w", encoding="utf-8") as source:
            source.write(CHeader)
            source.write(f'#include "{stem}.h"\n')
            for helper, index in zip(helpers, chunkIndices):
                if index == chunk:
                    _writeLines(source, helper.source)
        chunkPaths.append(chunkDir / f"{stem}.cpp")
    return chunkPaths


def _timedBuildSourceCodeObjectFiles(*args):
    """buildSourceCodeObjectFiles under the python_kernel_build_src_co timer, which runs
    concurrently with kernel generation and assembly (see prepareSolutionsAndKernels)."""
    with timing_context("python_kernel_build_src_co"):
        return buildSourceCodeObjectFiles(*args)


def overlapsHelperCompile() -> bool:
    """Whether the benchmark helper kernels are compiled while the pools run: only with a pool
    budget above one, since the compile takes a slot of it (benchmarkPoolSize)."""
    return not globalParameters["PythonProfile"] and CPUThreadCount() > 1


# Most chunks one benchmark helper compile is split into: the compile wall time stops improving
# beyond 4, while every chunk adds the fixed per-file compile cost.
MAX_HELPER_CHUNKS = 4
# Pool budget per helper chunk process. Chunks shorten the helper compile that a build with little
# codegen waits for, while they run beside the pools. One per 6 gives 4 chunks from a budget of
# 24 and 2 from CI's 12 (25 CPUs, 4 xdist workers).
_BUDGET_PER_HELPER_CHUNK = 6


def helperCompileJobs() -> int:
    """How many processes a benchmark helper compile runs at once: its chunks (writeHelpers),
    each compiled by one process: one per _BUDGET_PER_HELPER_CHUNK of the pool budget, at least
    one and at most MAX_HELPER_CHUNKS. Only one of them comes out of the pool budget
    (benchmarkPoolSize); the others oversubscribe it while the compile runs. Without overlap (a
    budget of one) the compile runs alone, in one piece."""
    if not overlapsHelperCompile():
        return 1
    return max(1, min(MAX_HELPER_CHUNKS, CPUThreadCount() // _BUDGET_PER_HELPER_CHUNK))


def benchmarkPoolSize(generateSourcesAndExit: bool) -> int:
    """Return the CPU budget for a benchmark's shared build stages.

    When the helper compiles overlap (overlapsHelperCompile) they take one slot of the budget
    (helperCompileExecutor runs one compile at a time), so the pools get one process less. A
    chunked compile runs helperCompileJobs processes, so it oversubscribes the budget by the
    others for the few seconds it runs. Reserving a slot for every chunk instead idled them for
    the whole run and cost builds bound by kernel generation more than the oversubscription:
    at a budget of 12 (2 chunks), dtl 333 -> 349 s with the slots reserved, 327 s without, and
    the gains of the builds that wait for the helper compile were the same either way. All pools
    of the run use that size, also those that never run beside a compile, so the worker pools
    never change size.

    A sources-only build has the full CPU budget. Python profiling runs inline
    with a budget of one. The scheduler chooses the pool width from the combined
    work in a phase and runs a singleton inline.
    """
    if globalParameters["PythonProfile"]:
        return 1
    budget = CPUThreadCount()
    if overlapsHelperCompile() and not generateSourcesAndExit:
        return budget - 1
    return budget


@contextmanager
def helperCompileExecutor():
    """The thread that compiles the benchmark helper kernels (Kernels.cpp) of the builds prepared
    with it (prepareSolutionsAndKernels), one after the other and in the order they were
    prepared: the compiles take one slot of the pool budget (benchmarkPoolSize),
    and a step whose helper kernels an earlier step already compiled hits the helper-kernel
    cache, as when the steps were built one after the other. Leaving the block, also through an
    exception, waits for the running compile and cancels the queued ones, so no compile is left
    running."""
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        yield executor
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


@dataclass
class BenchmarkKernelBuild:
    """State shared by the CPU stages for one benchmark step.

    prepareSolutionsAndKernels records the representative kernels, their aliases,
    output directories and toolchains here. benchmarkKernelStages updates the
    surviving solutions in place. The coordinator keeps finish until publication
    so it can join any helper compile before removing the step's scratch files.
    """

    asmToolchain: object
    solutions: list
    kernelWriterAssembly: KernelWriterAssembly
    splitGSU: bool
    archNames: Dict[IsaVersion, str]
    errorTolerant: bool
    generateSourcesAndExit: bool
    compress: bool
    removeTemporaries: bool
    destRoot: Path
    assemblyTmpPath: Path
    asmGroups: list
    asmKernels: list
    rocisaData: object
    outOptions: object
    poolSize: int
    # Only this closure survives until publication. It owns the future and scratch
    # paths without retaining the candidates or the kernel writer.
    finish: Callable[[], None]
    # OutputLoopIR dump dir, None when no dump is wanted. The generate stage writes to it, so it
    # travels with the build rather than being re-derived from buildTmpPath.
    irOutputPath: Optional[Path] = None


def prepareSolutionsAndKernels(
    outputPath,
    asmToolchain,
    srcToolchain,
    solutions,
    kernels,
    kernelHelperObjs,
    kernelWriterAssembly,
    splitGSU: bool,
    cmdlineArchs: List[str],
    helperExecutor: ThreadPoolExecutor,
    disableAsmComments: bool=False,
    errorTolerant: bool=False,
    generateSourcesAndExit: bool=False,
    compress: bool=True,
    removeTemporaries: bool=True,
) -> BenchmarkKernelBuild:
    """The first phase of a benchmark step's kernel build: the build directories, the
    representative assembly kernels to generate, and the helper kernels, written to Kernels.cpp
    and queued for compiling on helperExecutor (helperCompileExecutor). Their compile only needs
    the helper kernels, so it runs while the assembly kernels are generated, assembled and
    linked. With a budget of one there is no slot to spare: the compile then finishes here."""

    archNames = archNamesByIsa(cmdlineArchs)

    with timing_context("python_kernel_setup"):
        outputPath = Path(outputPath)
        # Builders create <destRoot>/<arch>/ as they write, so this is not about
        # racing them; it is so an architecture that emits nothing still leaves a
        # subdirectory behind rather than a gap in the tree.
        destRoot = ensurePath(libraryRoot(outputPath))
        for base in _baseArchs(cmdlineArchs):
            ensurePath(libraryDir(outputPath, base))
        # Through buildTmpDir like every other scratch user, so the "one namer of
        # the scratch directory" rule holds by construction. Tuning never fans
        # out -- it rejects an ISA it cannot name rather than splitting -- so
        # this path only ever sees one group, and the name it gets back is the
        # one this directory always had unless a stepping was asked for.
        buildTmpPath = ensurePath(buildTmpDir(outputPath, cmdlineArchs))
        assemblyTmpPath = ensurePath(
            buildTmpPath / "assembly"
        )  # Temp path for generated assembly files (.s)
        objectTmpPath = ensurePath(
            buildTmpPath / "code_object_tmp"
        )  # Temp path for HSA code object files (.hsaco)
        # OutputLoopIR: ir/ dir ADJACENT to the assembly/ dir (both under build_tmp).
        # Named here, created by the first writer, so no LoopModel kernel leaves no dir.
        irOutputPath = (buildTmpPath / "ir") if globalParameters.get("OutputLoopIR", False) else None

        kernelGroups = _normalizeKernelGroups(kernels, splitGSU)
        asmGroups = [
            group
            for group in kernelGroups
            if group.representative["KernelLanguage"] == "Assembly"
        ]
        asmKernels = [group.representative for group in asmGroups]
        duplicates = sum(len(group.aliases) - 1 for group in asmGroups)
        print1(f"Number of duplicate kernels: {duplicates}")

        outOptions = rocisa.rocIsa.getInstance().getOutputOptions()
        outOptions.outputNoComment = disableAsmComments

        numAsmKernels = len(asmKernels)
        numKernels = len(asmKernels)
        assert numKernels == numAsmKernels, "Only assembly kernels are supported in TensileLite"

    # The helper kernels are split into one chunk per helper-compile process, if the compile
    # can be chunked (it falls back to Kernels.cpp in one piece if the chunked compile fails).
    chunkCount = 1
    if not generateSourcesAndExit and supportsChunkedCompile(srcToolchain.compiler, cmdlineArchs):
        chunkCount = helperCompileJobs()
    with timing_context("python_kernel_write_helpers"):
        chunkPaths = writeHelpers(
            outputPath,
            kernelHelperObjs,
            KERNEL_HELPER_FILENAME_CPP,
            KERNEL_HELPER_FILENAME_H,
            chunkCount,
            buildTmpPath / "helper_chunks",
        )
    srcKernelFile = outputPath / "Kernels.cpp"

    helperBuild = None
    if not generateSourcesAndExit:
        helperBuild = helperExecutor.submit(
            _timedBuildSourceCodeObjectFiles,
            srcToolchain.compiler,
            srcToolchain.bundler,
            destRoot,
            objectTmpPath,
            outputPath,
            srcKernelFile,
            cmdlineArchs,
            chunkPaths,
        )
        if not overlapsHelperCompile():
            with timing_context("python_kernel_build_src_co_wait"):
                helperBuild.result()
            helperBuild = None

    return BenchmarkKernelBuild(
        asmToolchain=asmToolchain,
        solutions=solutions,
        kernelWriterAssembly=kernelWriterAssembly,
        splitGSU=splitGSU,
        archNames=archNames,
        errorTolerant=errorTolerant,
        generateSourcesAndExit=generateSourcesAndExit,
        compress=compress,
        removeTemporaries=removeTemporaries,
        destRoot=destRoot,
        assemblyTmpPath=assemblyTmpPath,
        asmGroups=asmGroups,
        asmKernels=asmKernels,
        rocisaData=rocisa.rocIsa.getInstance().getData(),
        outOptions=outOptions,
        poolSize=benchmarkPoolSize(generateSourcesAndExit),
        finish=functools.partial(_finishBenchmarkKernels, helperBuild, outputPath,
                                 buildTmpPath if removeTemporaries and not generateSourcesAndExit else None),
        irOutputPath=irOutputPath,
    )


def _assembleKernel(assembler, archNames, source, isa, wavefrontSize, removeTemporaries, *,
                    tolerateAssemblerError=False):
    """Assemble source into the adjacent .o file for the requested ISA and wavefront.

    Return True on success and remove the source if removeTemporaries is set.
    An assembler RuntimeError propagates unless tolerateAssemblerError is set,
    in which case a warning and False let the caller reject that kernel.
    """
    obj = source.with_suffix(".o")
    target = archNames.get(isa) or isaToGfx(isa)
    _alignAmdgcnTargetToStepping(source, isa, compilerTargetOf(target, assembler.path))
    try:
        assembler(target, wavefrontSize, str(source), str(obj))
    except RuntimeError as error:
        if not tolerateAssemblerError:
            raise
        printWarning(f"Failed to assemble {source}: {error}")
        return False
    if _stinky_asm_verify_wanted(isa):
        _verify_stinky_asm_comment_vs_elf_text(source, obj, source.stem)
    if removeTemporaries:
        source.unlink()
    return True


def _writeBenchmarkSource(writer, data, options, splitGSU, asmDir, irPath, kernel):
    """Write the generated .s file in asmDir and return its status and kernel metadata.

    Drop source and header text before returning the result to the coordinator.
    A generation error returns its status and skips the file write.
    """
    # `irPath` is the OutputLoopIR dump, off by default: omit it when there is nothing to dump
    # so the ordinary call carries exactly the arguments it always did.
    irKwargs = {} if irPath is None else {"irPath": irPath}
    result = processKernelSource(writer, data, options, splitGSU, kernel, **irKwargs)
    try:
        if not result.err:
            writeAssembly(asmDir, result, **irKwargs)
        return result._replace(src=None, header=None)
    finally:
        del result
        releaseFreedMemory()


def _assembleBenchmarkSource(assembler, archNames, asmDir, removeTemporaries, metadata):
    """Assemble the source named by its generation metadata and report whether assembly succeeded."""
    try:
        return _assembleKernel(assembler, archNames, asmDir / f"{metadata.name}.s", metadata.isa,
                               metadata.wavefrontSize, removeTemporaries, tolerateAssemblerError=True)
    finally:
        releaseFreedMemory()


def _linkBenchmarkCodeObject(linker, bundler, compress, job, linkThreads):
    """Link and bundle one benchmark code object using the phase's per-job thread budget."""
    linkAndBundle(linker, bundler, compress, linkThreads, job)


def _linkObjectCount(job) -> int:
    """Priority key for scheduling larger code-object links first across all groups."""
    return len(job.objects)


def benchmarkKernelStages(build: BenchmarkKernelBuild):
    """Yield one step's source generation, assembly and link work to the shared phase maps.

    Generation results return in kernel order so validation and resource metadata
    can be applied to the owning solutions. An assembly failure excludes its
    compile group and every solution using that key from the linked library.
    Return the linked code object paths, or an empty list for a sources-only build.
    The caller joins the separate helper compile through build.finish().
    """
    generate = functools.partial(_writeBenchmarkSource, build.kernelWriterAssembly, build.rocisaData,
                                 build.outOptions, build.splitGSU, build.assemblyTmpPath,
                                 build.irOutputPath)
    results = yield BuildStage(Phase.GENERATE, generate, build.asmKernels)

    with timing_context("python_kernel_validate"):
        build.asmGroups[:] = [group for group, result in zip(build.asmGroups, results) if not result.err]
        removeInvalidSolutionsAndKernels(results, build.asmKernels, build.solutions,
                                         build.errorTolerant, getVerbosity(), build.splitGSU)
        passPostKernelInfoToSolution(results, build.asmKernels, build.solutions, build.splitGSU)
    if not results:
        return []

    # LoopModelIRVerifyOnly stops at the generated source: the point is the IR check, and the
    # kernels it refuses are expected not to assemble.
    if globalParameters.get("LoopModelIRVerifyOnly", False):
        if not build.generateSourcesAndExit:
            raise RuntimeError("LoopModelIRVerifyOnly requires GenerateSourcesAndExit=True")
        return []

    assemble = functools.partial(_assembleBenchmarkSource, build.asmToolchain.assembler, build.archNames,
                                 build.assemblyTmpPath, build.removeTemporaries)
    assembled = yield BuildStage(Phase.ASSEMBLE, assemble, results)
    failed = {group.key for group, ok in zip(build.asmGroups, assembled) if not ok}
    if failed:
        build.asmGroups[:] = [g for g in build.asmGroups if g.key not in failed]
        build.solutions[:] = [s for s in build.solutions if all(
            getKernelCompileKey(k, build.splitGSU) not in failed for k in s.getKernels())]
    if not build.asmGroups:
        return []

    codeObjects = []
    if not build.generateSourcesAndExit:
        jobs = planAssemblyLinks(build.asmToolchain.linker, build.asmGroups, build.destRoot,
                                 build.assemblyTmpPath, build.archNames)
        codeObjects = [job.output for job in jobs]
        link = functools.partial(_linkBenchmarkCodeObject, build.asmToolchain.linker,
                                 build.asmToolchain.bundler, build.compress)
        yield BuildStage(Phase.LINK, link, jobs, passThreads=True,
                         priorityKey=_linkObjectCount)
    return codeObjects


def _finishBenchmarkKernels(helperBuild, outputPath, scratch):
    """Join the helper before its files are consumed or its scratch directory is removed."""
    if helperBuild is not None:
        with timing_context("python_kernel_build_src_co_wait"):
            helperBuild.result()
    if scratch is not None:
        removeScratch(outputPath, scratch)


def writeSolutionsAndKernelsTCL(
    outputPath,
    asmToolchain,
    srcToolchain,
    solutions,
    kernels,
    kernelHelperObjs,
    kernelWriterAssembly,
    cmdlineArchs: List[str],
    disableAsmComments: bool=False,
    compress: bool=True,
    removeTemporaries: bool=True,
):
    archNames = archNamesByIsa(cmdlineArchs)
    outputPath = Path(outputPath)
    # Builders create <destRoot>/<arch>/ as they write, so this is not about
    # racing them. The master and mapping writes later iterate the full requested
    # list, so every architecture needs its subdirectory even if it emitted no
    # kernels at all.
    destRoot = ensurePath(libraryRoot(outputPath))
    for base in _baseArchs(cmdlineArchs):
        ensurePath(libraryDir(outputPath, base))
    buildTmpPath = ensurePath(buildTmpDir(outputPath, cmdlineArchs))
    assemblyTmpPath = ensurePath(
        buildTmpPath / "assembly"
    )  # Temp path for generated assembly files (.s)
    objectTmpPath = ensurePath(
        buildTmpPath / "code_object_tmp"
    )  # Temp path for HSA code object files (.hsaco)
    # The source kernels compile against these, so they belong beside the
    # Kernels.cpp written below rather than in the output root a concurrent run
    # also writes. HelperKernelCache keys on their contents read from this same
    # directory, so the three have to travel together.
    copyStaticFiles(buildTmpPath)
    # OutputLoopIR: ir/ dir ADJACENT to the assembly/ dir (both under build_tmp).
    # Named here, created by the first writer, so no LoopModel kernel leaves no dir.
    irOutputPath = (buildTmpPath / "ir") if globalParameters.get("OutputLoopIR", False) else None

    splitGSU = False
    kernelGroups = _normalizeKernelGroups(kernels, splitGSU)
    asmGroups = [
        group
        for group in kernelGroups
        if group.representative["KernelLanguage"] == "Assembly"
    ]
    uniqueAsmKernels = [group.representative for group in asmGroups]
    duplicates = sum(len(group.aliases) - 1 for group in asmGroups)
    print1(f"Number of duplicate kernels: {duplicates}")

    def assemble(ret, removeTemporaries: bool):
        asmPath, isa, wavefrontsize, result = ret
        _assembleKernel(asmToolchain.assembler, archNames, asmPath, isa, wavefrontsize, removeTemporaries)
        return result

    unaryAssemble = functools.partial(assemble, removeTemporaries=removeTemporaries)

    outOptions = rocisa.rocIsa.getInstance().getOutputOptions()
    outOptions.outputNoComment = disableAsmComments

    # No in-memory compression of the source: it is written to disk in the
    # worker that generated it and never returned to the parent.
    unaryProcessKernelSource = functools.partial(
        processKernelSource,
        kernelWriterAssembly,
        rocisa.rocIsa.getInstance().getData(),
        outOptions,
        splitGSU,
        **({} if irOutputPath is None else {"irPath": irOutputPath}),
    )

    # Same rule as the processKernelSource partial above: with no dump requested the call keeps
    # exactly the arguments it always had.
    unaryWriteAssembly = functools.partial(
        writeAssembly, assemblyTmpPath, **({} if irOutputPath is None else {"irPath": irOutputPath})
    )
    def compose(assemble, unaryWriteAssembly, unaryProcessKernelSource):
        def composed_function(kernel):
            processed_kernel = unaryProcessKernelSource(kernel)
            written_kernel = unaryWriteAssembly(processed_kernel)
            assembled_kernel = assemble(written_kernel)
            # The source is on disk (and assembled) by now; don't ship it back
            # to the parent, which only needs the post-codegen kernel info.
            slim = processed_kernel._replace(src=None, header=None)
            # Release free allocator pages after dropping the source and write results.
            # With CpuThreads 1 this runs in the parent beside the source
            # compile thread; glibc's malloc_trim takes the arena locks.
            del processed_kernel, written_kernel, assembled_kernel
            releaseFreedMemory()
            return slim
        return composed_function

    # The basename has to stay "Kernels": the emitted code object is named from
    # it, and the runtime opens Kernels.so-000-<arch>.hsaco by that name.
    writeHelpers(buildTmpPath, kernelHelperObjs, KERNEL_HELPER_FILENAME_CPP, KERNEL_HELPER_FILENAME_H)
    srcKernelFile = buildTmpPath / "Kernels.cpp"

    # The helper kernels in Kernels.cpp do not depend on the assembly kernels,
    # so compile them (one long single-threaded clang job) while the assembly
    # kernels are being generated instead of afterwards.
    with ThreadPoolExecutor(max_workers=1) as executor:
        srcCodeObjects = executor.submit(
            buildSourceCodeObjectFiles,
            srcToolchain.compiler,
            srcToolchain.bundler,
            destRoot,
            objectTmpPath,
            buildTmpPath,
            srcKernelFile,
            cmdlineArchs,
        )

        # Kernels arrive grouped by logic file, so the largest kernels (those
        # of the GridBased libraries) land on all workers at once and set the
        # build's memory peak. A fixed-seed shuffle spreads them over the run.
        # This lowers the expected number of large kernels in flight together;
        # it is not a bound on the peak, and a different logic set can still
        # draw an unlucky order. Results stay aligned with this list, and
        # nothing downstream depends on the order (code objects link sorted,
        # kernel info is keyed by kernel name).
        random.Random(_KERNEL_ORDER_SEED).shuffle(uniqueAsmKernels)
        results = ParallelMap2(
            compose(unaryAssemble, unaryWriteAssembly, unaryProcessKernelSource),
            uniqueAsmKernels, "Generating assembly kernels", multiArg=False, return_as="list",
        )
        # The link and bundle steps below need no workers; the pool would
        # otherwise sit idle holding the heap it grew during codegen.
        shutdownWorkerPool()

        buildAssemblyCodeObjectFiles(
            asmToolchain.linker,
            asmToolchain.bundler,
            asmGroups,
            destRoot,
            assemblyTmpPath,
            compress,
            archNames=archNames,
        )

        srcCodeObjects.result()

    return len(uniqueAsmKernels), uniqueAsmKernels, results


@timing
def copyStaticFiles(outputPath):
    return copy_static_headers(outputPath)


@timing
def generateKernelObjectsFromSolutions(solutions):
    kernels = []
    kernelNames = set()
    for solution in solutions:
        solutionKernels = solution.getKernels()
        for kernel in solutionKernels:
            kName = _dedupeKey(kernel, False)
            if kName not in kernelNames:
                kernels.append(kernel)
                kernelNames.add(kName)
    return kernels


def generateKernelHelperObjects(solutions: List[Solution], cxxCompiler: str, isaInfoMap):
    """
    Generates a unique list of kernel helpers.

    Kernel helpers are used to generate hip source code kernels called
    before/after gemm kernels. This function creates a minimal list of
    kernel helpers required to support the solutions reuested in a build.
    The list of kernel helpers is then used to write Kernels.cpp/h to
    disk. To ensure the ActivationEnumHeaders are written first, the
    list is sorted such that those kernel helpers appear first.

    Args:
        solutions: a list of solutions to process.
        cxxCompiler: the full path to the cxxCompiler.

    Returns:
        List of kernel helpers.
    """
    khos = []
    visited = set()
    nameCallables = kernelObjectNameCallables()
    for solution in solutions:
        # A CompactSolution carries the names its parse worker computed, so
        # only the few solutions that introduce a new helper are hydrated.
        precomputed = getattr(solution, "helperNames", None)
        if precomputed is not None:
            perType = precomputed
        else:
            perType = [(t, c(solution)) for t, c in nameCallables]
        for kernelHelperType, names in perType:
            buildMask = []
            if names:
                sortByEnum = lambda x: ("Enum" in x, names.index(x))
                names = sorted(names, key=sortByEnum, reverse=True)
                for name in names:
                    if name not in visited:
                        visited.add(name)
                        buildMask.append(True)
                    else:
                        buildMask.append(False)
                if any(buildMask):
                    kho = initHelperKernelObjects(hydrateSolution(solution), kernelHelperType, cxxCompiler, isaInfoMap)
                    kho = list(itertools.compress(kho, buildMask))
                    if kho:
                        khos.extend(kho)
    # fromkeys, not set: these are written into Kernels.cpp in this order, and
    # KernelWriterBase hashes its string form, so a set would order them by a
    # salted string hash.
    khos = list(dict.fromkeys(khos))
    sortByEnum = lambda x: ("Enum" in x.getKernelName(), khos.index(x))
    return sorted(khos, key=sortByEnum, reverse=True) # Ensure that we write Enum kernel helpers are first in list


def _renameFallbackPlaceholders(node, arch: str) -> None:
    """Walk a library tree, appending "_<arch>" to fallback PlaceholderLibrary names.

    Mutates `filenamePrefix` on every PlaceholderLibrary leaf whose existing
    prefix already encodes a fallback (i.e. came from the merged-in fallback
    master library and therefore ends with "_fallback") and which has not yet
    been arch-suffixed. Idempotent: a prefix already ending in "_<arch>"
    is left alone so a second pass cannot double-suffix.
    """
    if node is None:
        return
    if isinstance(node, PlaceholderLibrary):
        if "_fallback" in node.filenamePrefix and not node.filenamePrefix.endswith("_" + arch):
            node.filenamePrefix = node.filenamePrefix + "_" + arch
        return
    rows = getattr(node, "rows", None)
    if rows:
        for row in rows:
            _renameFallbackPlaceholders(row.get("library"), arch)
    mapping = getattr(node, "mapping", None)
    if mapping:
        for child in mapping.values():
            _renameFallbackPlaceholders(child, arch)


def archLibraryMapping(libraryMapping: Dict[int, str], archName: str) -> Dict[int, str]:
    """The entries of the lazy-library Mapping written for one architecture.

    Every shard name of an architecture ends in ``_<arch>``, fallback ones once
    ``renameFallbacksPerArch`` has run.

    Args:
        libraryMapping: First solution index to shard name, for every
            architecture.
        archName: The architecture's library name.

    Returns:
        The entries whose shard is this architecture's.

    Raises:
        None.
    """
    return {idx: name for idx, name in libraryMapping.items() if name.endswith("_" + archName)}


def renameFallbacksPerArch(masterLibraries) -> None:
    """Make merged-in fallback lazy-library filenames arch-specific.

    `MasterSolutionLibrary.merge` aliases the same fallback lazy library across
    every per-arch master that absorbs it (keys collide on the un-suffixed
    "_fallback" name). That alias means the per-arch *_fallback.dat files are
    written with overlapping filenames carrying different solution-index spaces,
    and the per-arch Mapping write loop's `name.endswith("_<arch>")` filter drops
    every fallback entry — runtime then can't resolve fallback-served dtypes.

    Per-arch deep-copy here splits the alias and arch-suffixes both the
    `lazyLibraries` dict keys and the matching PlaceholderLibrary nodes inside
    the master library tree, so:
      - on-disk filenames diverge (no overlay collision),
      - the per-arch Mapping filter matches "_fallback_<arch>" naturally, and
      - each arch keeps its own re-indexed copy of the fallback solutions.
    """
    for arch in list(masterLibraries.keys()):
        master = copy.deepcopy(masterLibraries[arch])
        masterLibraries[arch] = master
        renamed = {}
        for name, lib in master.lazyLibraries.items():
            if "_fallback" in name and not name.endswith("_" + arch):
                renamed[name + "_" + arch] = lib
            else:
                renamed[name] = lib
        master.lazyLibraries = renamed
        _renameFallbackPlaceholders(master.library, arch)


@contextmanager
def deferCyclicGC():
    """Suspend cyclic garbage collection while a large object graph is loaded.

    Note that this operates under the premise that the objects loaded during
    the lifetime of the context manager are needed later in the program and
    should not be freed when the context manager exits.

    On entering the context manager, we "freeze" garbage collection, which
    means that the garbage collector will consider all currently existing
    objects as permanent residents. It will also improve memory sharing with
    child processes in some situations, see
    https://docs.python.org/3/library/gc.html#gc.freeze. Then, we disable
    garbage collection.

    The `finally` block is entered after the code wrapped by this context
    manager has finished (or raised an exception).
    We freeze the currently existing objects again and re-enable garbage
    collection in case it was enabled before. This converts the objects that
    got added in the meantime to permanent residents, and, thus, avoids them to
    be analyzed by garbage collection now (remember that they shouldn't be
    freed at this point, anyway).
    We also register an exit hook, such that we "unfreeze" the "frozen" objects
    on program exit and make them available to be garbage collected. This makes
    leak checking tooling happy.
    """
    wasEnabled = gc.isenabled()
    gc.freeze()
    gc.disable()
    try:
        yield
    finally:
        gc.freeze()
        if wasEnabled:
            gc.enable()
        # Frozen objects survive even the collection CPython runs during
        # interpreter shutdown, so extension leak checkers -- nanobind, via
        # rocisa -- report every surviving instance and spray "leaked N
        # instances" over the build log. Unfreeze at exit: teardown is then
        # clean, and a collection at that point costs nothing we care about.
        atexit.register(gc.unfreeze)


@timing
def generateLogicDataAndSolutions(logicFiles, args, assembler: Assembler, isaInfoMap,
                                  externalTargetsOnly: Optional[Mapping[str, AbstractSet[int]]] = None):
    """Load the logic files into one master library per architecture.

    Args:
        logicFiles: The logic files, in the order that sets solution indices.
        args: TensileCreateLibrary's arguments.
        assembler: The assembler, for kernel checks.
        isaInfoMap: The ISA info of each target.
        externalTargetsOnly: Logic files loaded only for the solutions stubs
            of other files name, with those solutions' SolutionUIDs. Each keeps
            only those solutions, and none of its rows is dispatched.

    Returns:
        The solutions, the master library of each architecture, and the
        first solution index of each code object file.

    Raises:
        Exception: As the logic file parse does.
    """

    if ";" in args["Architecture"]:
        archs = args["Architecture"].split(";")  # user arg list format
    else:
        archs = args["Architecture"].split("_")  # workaround for cmake list in list issue

    solutions = []
    masterLibraries = {}
    nextSolIndex = 0
    splitGSU = False
    printSolutionRejectionReason = True
    printIndexAssignmentInfo = False

    fIter = zip(
        logicFiles,
        itertools.repeat(assembler),
        itertools.repeat(splitGSU),
        itertools.repeat(printSolutionRejectionReason),
        itertools.repeat(printIndexAssignmentInfo),
        itertools.repeat(isaInfoMap),
        itertools.repeat(args["LazyLibraryLoading"]),
    )

    def mergeTypeMismatchSnapshot(
        aggregate: dict,
        snapshot: dict,
    ) -> None:
        """Merge one parseLibraryLogicFile() mismatch snapshot into aggregate."""
        for key, entry in snapshot.items():
            target = aggregate.setdefault(key, {"count": 0, "values": set(), "files": set()})
            target["count"] += entry["count"]
            target["values"].update(entry["values"])
            target["files"].update(entry["files"])

    # parseLibraryLogicData() uses Solution.py's module-level type mismatch
    # collector as a per-file scratch buffer: it resets the collector at parse
    # start, builds the ProblemType/Solution objects, and returns a snapshot in
    # the LibraryLogic tuple. ParallelMap2 can execute those parses in worker
    # processes or in this process (notably when CpuThreads resolves to 1). In
    # the in-process path, the scratch buffer is the same global collector this
    # function can see, and after parsing it still contains the most recently
    # parsed file's mismatches.
    #
    # Keep the run-level aggregate detached from that global collector while
    # consuming parse results. Merging returned snapshots directly into the live
    # collector would mix aggregate state with parser scratch state: a later
    # parse can reset previously merged aggregate state, and the final file's
    # snapshot can be double-counted. Once every logic file has been parsed,
    # replace the global collector with this clean aggregate so
    # raiseIfTypeMismatches() can format the existing fatal aggregate error.
    typeMismatchAggregate: dict = {}
    # The parse workers share this interpreter's environment, so one warning
    # here covers every table they will keep as row dicts.
    if not numpyAvailable():
        printWarning(
            "NumPy is not installed: matching tables are kept as row dicts, which "
            "costs the parent several times the memory of the column form"
        )
    # Every library pulled out of the generator below is retained for the rest
    # of the run, which makes the cyclic collector the dominant cost of this
    # phase (5x) if left running. See deferCyclicGC.
    with deferCyclicGC():
        parsedLibraries = ParallelMap2(
            _parseLogicFileForLibrary, fIter, "Loading Logics...", return_as="generator"
        )
        # "generator" yields in input order, so each result is its file's.
        for logicFile, library in zip(logicFiles, parsedLibraries):
            _, architectureName, _, _, _, newLibrary, typeMismatches = library
            mergeTypeMismatchSnapshot(typeMismatchAggregate, typeMismatches)

            if architectureName == "":
                continue

            if externalTargetsOnly and logicFile in externalTargetsOnly:
                newLibrary.retainOnlySolutionsWithUids(externalTargetsOnly[logicFile],
                                                       architectureName)

            if architectureName in masterLibraries:
                nextSolIndex = masterLibraries[architectureName].merge(newLibrary, nextSolIndex)
            else:
                masterLibraries[architectureName] = newLibrary
                masterLibraries[architectureName].version = args["CodeObjectVersion"]

    # After all YAML files have been parsed and Solution objects created,
    # fail on any type mismatches that were collected.
    resetTypeMismatchCollector()
    mergeTypeMismatchCollector(typeMismatchAggregate)
    raiseIfTypeMismatches()

    # Sort masterLibraries to make global soln index values deterministic
    solnReIndex = 0
    masterLibraries = dict(sorted(masterLibraries.items()))
    for _, masterLibrary in masterLibraries.items():
        for _, sol in masterLibrary.solutions.items():
            sol.index = solnReIndex
            solnReIndex += 1
        # Sort masterLibrary to make global soln index values deterministic
        masterLibrary.lazyLibraries = dict(sorted(masterLibrary.lazyLibraries.items()))
        for name, lib in masterLibrary.lazyLibraries.items():
            # Sort solns by the lib logic file they were generated from
            lib.solutions = {
                k: lib.solutions[k]
                for k in sorted(lib.solutions, key=lambda idx: lib.solutions[idx].srcName)
            }
            for _, sol in lib.solutions.items():
                sol.index = solnReIndex
                solnReIndex += 1

    fallbackAdded = "fallback" in masterLibraries.keys()
    if fallbackAdded:
        for key, value in masterLibraries.items():
            if key != "fallback":
                value.merge(masterLibraries["fallback"])
        masterLibraries.pop("fallback")
    if fallbackAdded:
        # Must run AFTER merge (so per-arch masters carry their own fallback
        # entries) and BEFORE the codeObjectFile-assignment loop below (which
        # snapshots the dict key as the on-disk filename for each solution).
        renameFallbacksPerArch(masterLibraries)
    solIndex = []
    for _, masterLibrary in masterLibraries.items():
        for _, sol in masterLibrary.solutions.items():
            solutions.append(sol.originalSolution)
            solIndex.append(sol.index)
        for name, lib in masterLibrary.lazyLibraries.items():
            for _, sol in lib.solutions.items():
                _setSolutionState(sol.originalSolution, "codeObjectFile", name)
                solutions.append(sol.originalSolution)
                solIndex.append(sol.index)

    # Get the solution index and it's codeObjectFile name
    codeObjectFilesIndex = {}
    for solution, index in zip(solutions, solIndex):
        coFile = solution.get("codeObjectFile")
        if coFile is not None:
            if coFile in codeObjectFilesIndex:
                codeObjectFilesIndex[coFile] = min(index, codeObjectFilesIndex[coFile])
            else:
                codeObjectFilesIndex[coFile] = index

    # Reorder to int: name format
    codeObjectFilesIndex = {v: k for k, v in codeObjectFilesIndex.items()}
    # Reorder to maintain ascending order by index
    codeObjectFilesIndex = dict(sorted(codeObjectFilesIndex.items()))

    # remove duplicates while preserving order
    numSoln = len(solutions)
    solutions = dict.fromkeys(solutions).keys()

    print1(f"Number of solutions parsed: {numSoln}")
    print1(f"Number of unique solutions: {len(solutions)}")

    return solutions, masterLibraries, codeObjectFilesIndex


################################################################################
# Tensile Create Library
################################################################################
def _cpuCount() -> int:
    """The pool budget CPUThreadCount gives one process: the groups build in place of it."""
    return poolSizeBudget()


def _jobsPerGroup(requested: int, groups: List[List[str]]) -> List[int]:
    """This run's requested parallelism, shared out among the groups.

    The groups build concurrently, so passing the count through unchanged would
    spend it per group rather than across them.

    Shared in proportion to each group's architecture count, not evenly: a second
    group exists because one stepping collided, leaving it holding one
    architecture and the other holding the rest. An even split would run the
    large group at half speed and idle half the machine once the small one ends.

    ``requested`` is the parsed ``CpuThreads``, not a re-scan of argv, which
    would have to enumerate the spellings argparse accepts (``-j=8``, any
    unambiguous abbreviation of ``--jobs``) to avoid silently dropping them.
    """
    # 0 disables threading and has to survive the split intact; -1 is the
    # documented "use the whole budget" default.
    if requested == 0:
        return [0] * len(groups)
    total = _cpuCount() if requested < 0 else min(_cpuCount(), requested)
    archCount = sum(len(g) for g in groups) or 1
    return [max(1, total * len(g) // archCount) for g in groups]


def _argvForArchitectures(argv: List[str], specs: List[str], jobs: int) -> List[str]:
    """This invocation's arguments, retargeted at specs.

    Everything else is passed through untouched, so a group is built exactly as
    the caller asked, only narrower.

    The canonical spellings are dropped rather than left for the appended ones
    to override, so the child's command line does not read as asking for two
    architectures. argparse also accepts abbreviations (``--arch``) and ``-j=8``,
    which this does not catch; those survive and are settled by last-wins, which
    is correct because both options are plain ``store``.
    """
    kept = []
    dropValue = False
    for token in argv:
        if dropValue:
            dropValue = False
        elif token in ("--architecture", "--jobs", "-j"):
            dropValue = True
        elif token.startswith("--architecture=") or token.startswith("--jobs="):
            continue
        elif token.startswith("-j") and token[2:].lstrip("-").isdigit():
            continue
        else:
            kept.append(token)
    kept.append("--architecture=" + ";".join(specs))
    kept.append(f"--jobs={jobs}")
    return kept


def _childEnvironment() -> Dict[str, str]:
    """This process's environment, with Tensile importable by the children.

    Tensile/bin/TensileCreateLibrary puts the source root on sys.path when the
    package is not installed. A child launched with -m inherits the environment
    but not that sys.path edit, so it has to be passed as PYTHONPATH.
    """
    packageRoot = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        packageRoot + os.pathsep + existing if existing else packageRoot
    )
    env[_GROUP_BUILD_ENV] = "1"
    return env


def _buildGroupsSeparately(
    groups: List[List[str]], requestedJobs: int, argv=None, matchTableParts: Optional[str] = None
) -> None:
    """Builds each group in its own process, concurrently.

    A run names its target by the ISA it parses out of the gfx name, so a
    stepping and the architecture it steps from cannot share one; see
    archNamesByIsa. Separate processes rather than a loop here because a run
    settles arch-dependent state process-wide -- the capability map is keyed by
    ISA and patched in place, and StinkyTofu's cost table is named by a global.

    The output directory is shared: each run keeps its scratch to itself
    (buildTmpDir) and their per-architecture outputs are named apart.

    ``argv`` is this run's own arguments, the ones main parsed. Not sys.argv:
    behind the ``tensilelite`` dispatcher that still starts with the command
    name, which a child would take for its LogicPath.

    ``matchTableParts`` is the directory the children write their MatchTable
    parts to, or None when the build writes no MatchTable.
    """
    print1(
        f"# Architectures requested need {len(groups)} builds to cover: "
        + ", ".join("[" + ";".join(g) + "]" for g in groups)
    )
    argv = sys.argv[1:] if argv is None else list(argv)
    jobs = _jobsPerGroup(requestedJobs, groups)
    env = _childEnvironment()
    if matchTableParts is not None:
        env[_MATCH_TABLE_PARTS_ENV] = matchTableParts
    # Spawned inside the try so that a failure to start the second one still
    # reaches the cleanup below: the first is already running, and a spawn can
    # fail for reasons that have nothing to do with the build (fork under
    # memory pressure).
    procs = []
    try:
        for group, groupJobs in zip(groups, jobs):
            procs.append((
                group,
                subprocess.Popen(
                    [sys.executable, "-m", "tensilelite.create_library"]
                    + _argvForArchitectures(argv, group, groupJobs),
                    env=env,
                ),
            ))
        failed = [group for group, proc in procs if proc.wait() != 0]
    finally:
        # An interrupted parent would otherwise leave these writing into the
        # output directory after whatever killed it has given up on the build.
        for _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
            # Reaped rather than just signalled, or the parent exits with the
            # children still occupying process table entries.
            proc.wait()
    if failed:
        printExit(
            "Failed to build architectures: "
            + ", ".join(";".join(g) for g in failed)
        )


@profile
def buildSolutionUidMappings(
    masterLibraries: Dict[str, MasterSolutionLibrary],
) -> Dict[str, Dict[int, int]]:
    """Map each architecture's SolutionUIDs to library indices, lazy libraries included.

    UIDs stored in the logic files must be non-zero and name one solution
    index per architecture. A UID drawn for this build, because the logic file
    stores none, is drawn again when another solution index already holds it,
    and the solution takes the new UID so the written library matches the
    map. A solution with no ``solutionUidStored`` flag counts as stored.

    Args:
        masterLibraries: Assembled master library of each architecture.

    Returns:
        For each architecture with any solution, the map from UID to index.

    Raises:
        ValueError: If a stored UID is zero or names two solution indices.
        RuntimeError: If a replacement UID cannot be drawn.
    """
    uidMappingPerArch = {}
    for archName, masterLibrary in masterLibraries.items():
        archUidMapping: Dict[int, int] = {}
        uidSources: Dict[int, str] = {}
        drawn = []
        for library in (masterLibrary, *masterLibrary.lazyLibraries.values()):
            for solution in library.solutions.values():
                if not getattr(solution, "solutionUidStored", True):
                    drawn.append(solution)
                    continue
                uid = solution.solutionUid
                if uid == 0:
                    raise ValueError(
                        f"{solution.srcName}: zero SolutionUID "
                        f"({archName} library index {solution.index})"
                    )
                if uid in archUidMapping and archUidMapping[uid] != solution.index:
                    raise ValueError(
                        f"{archName}: duplicate SolutionUID {encode_solution_uid(uid)} in "
                        f"{uidSources[uid]} and {solution.srcName} "
                        f"(library indices {archUidMapping[uid]} and {solution.index})"
                    )
                archUidMapping[uid] = solution.index
                uidSources[uid] = solution.srcName
        # Keyed by (old UID, index) so copies of one solution keep sharing a UID.
        redrawn: Dict[tuple, int] = {}
        for solution in drawn:
            uid = solution.solutionUid
            if uid in archUidMapping and archUidMapping[uid] != solution.index:
                key = (uid, solution.index)
                if key not in redrawn:
                    redrawn[key] = draw_unused_solution_id(archUidMapping)
                uid = redrawn[key]
                solution.solutionUid = uid
            archUidMapping[uid] = solution.index
        if archUidMapping:
            uidMappingPerArch[archName] = archUidMapping
    return uidMappingPerArch


def collectMatchTableLocations(
    masterLibraries: Dict[str, MasterSolutionLibrary],
) -> Dict[str, List[list]]:
    """Map each SolutionUID to every logic location that defines it.

    Must run after :func:`buildSolutionUidMappings`, so a UID drawn for this
    build is the one the library carries.

    Args:
        masterLibraries: Assembled master library of each architecture.

    Returns:
        Mapping from canonical ``0u`` base62 SolutionUID text to its distinct
        ``[logic file path, SolutionIndex in that file, architecture]``
        locations, the first architecture that has each.

    Raises:
        None.
    """
    locations: Dict[str, List[list]] = {}
    for archName, masterLibrary in masterLibraries.items():
        for library in (masterLibrary, *masterLibrary.lazyLibraries.values()):
            for solution in library.solutions.values():
                uid = encode_solution_uid(solution.solutionUid)
                known = locations.setdefault(uid, [])
                location = [solution.srcName, solution.libraryLogicIndex]
                if all(entry[:2] != location for entry in known):
                    known.append(location + [archName])
    return locations


def mergeMatchTableLocations(parts: List[Dict[str, List[list]]]) -> Dict[str, List[list]]:
    """Merge the locations that several runs collected, keeping each once.

    Args:
        parts: Outputs of :func:`collectMatchTableLocations`.

    Returns:
        The locations of every UID across all parts.

    Raises:
        None.
    """
    merged: Dict[str, List[list]] = {}
    for part in parts:
        for uid, entries in part.items():
            known = merged.setdefault(uid, [])
            for entry in entries:
                if all(k[:2] != entry[:2] for k in known):
                    known.append(list(entry))
    return merged


def resolveMatchTable(locations: Dict[str, List[list]]) -> Dict[str, list]:
    """The MatchTable: each SolutionUID that names one logic location.

    The runtime UID maps are per architecture, so two architectures can each
    accept a UID for a different solution. Such a UID is left out with a
    warning, so a tool that selects it by UID fails by name rather than read
    the other architecture's logic file.

    Args:
        locations: Output of :func:`collectMatchTableLocations` or
            :func:`mergeMatchTableLocations`.

    Returns:
        Mapping from SolutionUID text to ``[logic file path, SolutionIndex]``.

    Raises:
        None.
    """
    matchTable: Dict[str, list] = {}
    for uid, entries in locations.items():
        if len(entries) == 1:
            matchTable[uid] = list(entries[0][:2])
            continue
        named = "; ".join(f"{e[0]} index {e[1]} ({e[2]})" for e in entries)
        printWarning(
            f"MatchTable: SolutionUID {uid} names {len(entries)} logic locations: {named}. "
            "It is left out of the table, so selecting it by UID fails."
        )
    return matchTable


def buildMatchTable(masterLibraries: Dict[str, MasterSolutionLibrary]) -> Dict[str, list]:
    """Map each SolutionUID to the logic file and local index that define it.

    Args:
        masterLibraries: Assembled master library of each architecture.

    Returns:
        Mapping from canonical ``0u`` base62 SolutionUID text to
        ``[logic file path, SolutionIndex in that file]``, without the UIDs
        that name more than one location (see :func:`resolveMatchTable`).

    Raises:
        None.
    """
    return resolveMatchTable(collectMatchTableLocations(masterLibraries))


_MATCH_TABLE = "MatchTable"


def matchTablePartName(architecture: str) -> str:
    """The file, without extension, a fan-out child writes its UID locations to.

    Args:
        architecture: The child's ``--architecture`` text, the group's specs
            joined with ``;``.

    Returns:
        A name distinct for each group of one fan-out.

    Raises:
        None.
    """
    safe = "".join(c if c.isalnum() or c in "-" else "_" for c in architecture)
    return f"{_MATCH_TABLE}.{safe}.part"


def publishMatchTable(matchTable: Dict[str, list]) -> None:
    """Write MatchTable.yaml in the working directory by renaming a complete file.

    The table is written to a file of this run's own and then renamed, so a run
    started in the same directory reads either table whole, never a part of one.
    The file is a plain mapping, with no YAML document start or end marker.
    It keeps the mode of the table it replaces; a first table gets the mode the
    process's umask gives a new file.

    Args:
        matchTable: Output of :func:`resolveMatchTable`.

    Returns:
        None.

    Raises:
        OSError: If the file cannot be written or renamed.
    """
    target = _MATCH_TABLE + ".yaml"
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, staged = tempfile.mkstemp(prefix=_MATCH_TABLE + ".", suffix=".tmp", dir=".")
    os.close(fd)
    try:
        LibraryIO.writeYAML(staged, matchTable, explicit_start=False, explicit_end=False)
        # mkstemp creates the file 0600, and the rename keeps that mode.
        os.chmod(staged, mode)
        os.replace(staged, target)
    except BaseException:
        Path(staged).unlink(missing_ok=True)
        raise


def _writeMatchTableOutput(
    arguments: Dict, masterLibraries: Dict[str, MasterSolutionLibrary]
) -> None:
    """Write this run's MatchTable, or its part of a fan-out's.

    Args:
        arguments: The parsed arguments; ``Architecture`` names a child's group.
        masterLibraries: The run's master libraries, with UIDs settled.

    Returns:
        None.

    Raises:
        SystemExit: If a fan-out child was given no parts directory.
    """
    if not os.environ.get(_GROUP_BUILD_ENV):
        publishMatchTable(buildMatchTable(masterLibraries))
        return
    partsDir = os.environ.get(_MATCH_TABLE_PARTS_ENV)
    if not partsDir:
        printExit(
            f"{_GROUP_BUILD_ENV} is set without {_MATCH_TABLE_PARTS_ENV}, so this "
            "build has nowhere to write its MatchTable part"
        )
    LibraryIO.write(
        os.path.join(partsDir, matchTablePartName(arguments["Architecture"])),
        collectMatchTableLocations(masterLibraries),
    )


def writeMergedMatchTable(groups: List[List[str]], partsDir: str) -> None:
    """Write MatchTable.yaml from the parts every group of a fan-out wrote.

    Each child writes its own part, since the children run concurrently and the
    last writer of one shared file would win. The parts are in a directory made
    for this fan-out alone, so another build started in the same directory for
    the same groups neither reads nor removes them.

    Args:
        groups: The architecture groups the fan-out built, all successfully.
        partsDir: The directory the fan-out's children wrote their parts to.

    Returns:
        None.

    Raises:
        FileNotFoundError: If a group wrote no part.
    """
    paths = [
        Path(partsDir) / (matchTablePartName(";".join(group)) + ".yaml") for group in groups
    ]
    parts = [LibraryIO.readYAML(str(path)) or {} for path in paths]
    publishMatchTable(resolveMatchTable(mergeMatchTableLocations(parts)))


def main(argv: Optional[List[str]] = None) -> Optional[int]:
    """Run TensileCreateLibrary.

    Args:
        argv: Command-line arguments; ``sys.argv`` when None.

    Returns:
        0 after a single-group build, None after building groups separately.

    Raises:
        ValueError: If a stored SolutionUID is zero or names two solution
            indices of one architecture, or if an ExternalUID stub is left
            unresolved.
    """
    start = timer()
    print1("")
    print1(HR)
    print1("# TensileLite Create Library")
    print2(HR)
    print2("")

    arguments = parseArguments() if argv is None else parseArguments(argv)
    setVerbosity(arguments["PrintLevel"])
    outputPath = Path(ensurePath(os.path.abspath(arguments["OutputPath"])))
    cxxCompiler, _, offloadBundler, _ = validateToolchain(
        arguments["CxxCompiler"],
        arguments["CCompiler"],
        arguments["OffloadBundler"],
        arguments["Assembler"],
    )

    if ";" in arguments["Architecture"]:
        archs = arguments["Architecture"].split(";")
    else:
        archs = arguments["Architecture"].split("_")

    # More than one group only when a stepping was asked for beside the
    # architecture it steps from, which no single run can name. Everything else
    # takes the one path below, unchanged.
    groups = isaCollisionFreeGroups(archs)
    if len(groups) > 1:
        partsDir = (
            tempfile.mkdtemp(prefix=_MATCH_TABLE + ".parts.", dir=".")
            if arguments["GenSolTable"]
            else None
        )
        try:
            _buildGroupsSeparately(groups, arguments["CpuThreads"], argv, partsDir)
            if partsDir is not None:
                writeMergedMatchTable(groups, partsDir)
        finally:
            if partsDir is not None:
                shutil.rmtree(partsDir, ignore_errors=True)
        return

    archs = expandAllArchitectures(archs)
    archs, requestedPredicateMap = splitArchsFromPredicates(archs)

    targetIsas = [gfxToIsa(a) for a in archs]
    isaInfoMap = makeIsaInfoMap(targetIsas, cxxCompiler)
    applyArchCapOverrides(isaInfoMap, archs)

    assignGlobalParameters(arguments, isaInfoMap)

    # StinkyTofu selects its cost table by name, and two steppings share one ISA,
    # so the ISA-derived name would land on the base arch's table. Hand it the
    # requested name instead; "" means this build asked for none.
    #
    # One name, because the global is single-valued -- not because grouping says
    # so. Collision-free grouping only keeps two architectures sharing an ISA
    # apart, so steppings of two different base architectures would share a
    # group. gfx1250-strict is the only stepping registered today, so that pair
    # cannot arise; a second one has to revisit this.
    steppings = [baseArchName(a) for a in archs if steppingArchOf(a)]
    globalParameters["StinkyTofuArchName"] = steppings[0] if steppings else ""

    asmToolchain = makeAssemblyToolchain(
        cxxCompiler,
        offloadBundler,
        arguments["CodeObjectVersion"],
        arguments["BuildIdKind"],
        arguments["AsmDebug"],
    )
    srcToolchain = makeSourceToolchain(
        cxxCompiler,
        offloadBundler,
        arguments["AsanBuild"],
        arguments["BuildIdKind"],
        save_temps=False
    )

    print1(asmToolchain.assembler)
    print1(asmToolchain.bundler)

    if not os.path.exists(arguments["LogicPath"]):
        printExit(f"LogicPath {arguments['LogicPath']} doesn't exist")

    logicExtFormat = ".yaml"
    if arguments["LogicFormat"] == "yaml":
        pass
    elif arguments["LogicFormat"] == "json":
        logicExtFormat = ".json"
    else:
        printExit(f"Unrecognized LogicFormat: {arguments['LogicFormat']}")

    def validLogicFile(p: Path):
        if p.suffix != logicExtFormat:
            return False
        # archs came through expandAllArchitectures, which replaces "all" with
        # the architectures it covers, so there is no keyword left to honour.
        return archMatch(load_logic_gfx_arch(p), archs)

    globPattern = os.path.join(
        arguments["LogicPath"], f"**/{arguments['LogicFilter']}{logicExtFormat}"
    )
    print1(f"# LogicFilter:       {globPattern}")
    # Sorted: glob yields readdir order, which differs between checkouts and
    # machines, and this order sets the solution indices written to the library.
    logicFiles = sorted(glob.iglob(globPattern, recursive=True))

    logicFiles = [file for file in logicFiles if validLogicFile(Path(file))]

    print1(f"# Experimental:      {arguments['Experimental']}")
    if not arguments["Experimental"]:
        logicFiles = [
            file for file in logicFiles if "experimental" not in map(str.lower, Path(file).parts)
        ]

    print1("# Archs: " + ', '.join(archs))
    if requestedPredicateMap:
        print1("# Predicates:\n" + "\n".join(f"#   {arch}: {', '.join(v) if v else 'all variants'}" for arch, v in requestedPredicateMap.items()))
        numPrior = len(logicFiles)
        kept = filterLogicFilesByPredicates(logicFiles, requestedPredicateMap)
        print1(f"# Filtered {numPrior - len(kept)} logic files not matching requested predicates")
        keptSet = set(kept)
        externalTargetsOnly = findExternalTargetFiles(
            kept, [file for file in logicFiles if file not in keptSet])
        if externalTargetsOnly:
            print1(f"# Kept {len(externalTargetsOnly)} of them for the solutions ExternalUID stubs name, "
                   "without their rows")
        logicFiles = kept + sorted(externalTargetsOnly)
    else:
        externalTargetsOnly = {}

    print1(f"# LibraryLogicFiles: {len(logicFiles)}")

    if not logicFiles:
        # Still exits 0 and still writes the subtree: a build that legitimately
        # filters down to nothing is not this function's to reject. What this
        # buys is a named cause, because the failure otherwise surfaces much
        # later as the runtime failing to read TensileLibrary_lazy_<arch>.dat,
        # and the only trace here is a zero that looks like every other zero.
        printWarning(
            f"No logic files matched {', '.join(archs)} under {arguments['LogicPath']}; "
            "the library will have no master and no Mapping, and every matmul will "
            "fail at runtime."
        )

    for logicFile in logicFiles:
        print2("#   %s" % logicFile)

    start_glds = timer()
    solutions, masterLibraries, libraryMapping = generateLogicDataAndSolutions(
        logicFiles, arguments, asmToolchain.assembler, isaInfoMap, externalTargetsOnly
    )
    uidMappingPerArch = buildSolutionUidMappings(masterLibraries)
    externalCount = resolveExternalSolutionRefs(
        masterLibraries, uidMappingPerArch,
        requireTargetInStubFile=arguments["LazyLibraryLoading"] and arguments["LibraryFormat"] == "yaml")
    if externalCount:
        print1(f"# Resolved {externalCount} ExternalUID stubs")
    stop_glds = timer()
    print(f"Time to load yaml files (s): {(stop_glds-start_glds):3.2f}")
    # Codegen gets fresh workers rather than ones still holding the heap they
    # grew parsing YAML.
    shutdownWorkerPool()


    kernels = generateKernelObjectsFromSolutions(solutions)
    kernelHelperObjs = generateKernelHelperObjects(kernels, str(asmToolchain.assembler.path), isaInfoMap)
    kernelWriterAssembly = KernelWriterAssembly(asmToolchain.assembler, DebugConfig())

    # Resolved before the writer runs: archs is narrowed to the supported subset
    # below, and dropping the stepping there would rename this run's scratch
    # directory, leaving what the writer actually filled behind.
    buildTmpPath = buildTmpDir(outputPath, archs)

    start_wsk = timer()
    numKernels, uniqueKernels, kernelInfo = writeSolutionsAndKernelsTCL(
        outputPath,
        asmToolchain,
        srcToolchain,
        solutions,
        kernels,
        kernelHelperObjs,
        kernelWriterAssembly,
        archs,
        arguments["DisableAsmComments"],
        compress=arguments["UseCompression"],
        removeTemporaries=not arguments["KeepBuildTmp"],
    )
    stop_wsk = timer()
    print(f"Time to generate kernels (s): {(stop_wsk-start_wsk):3.2f}")

    # The names that were requested, not names rebuilt from their ISAs: a
    # stepping shares its base architecture's ISA, so rebuilding would hand back
    # the base's name and every per-arch write below would address the wrong
    # architecture. Qualifiers are dropped because the writes name directories
    # and files, which carry the bare architecture; deduplicated for the same
    # reason, so gfx942:xnack+ and gfx942:xnack- do not write gfx942 twice.
    archs = list(
        dict.fromkeys(
            baseArchName(a)
            for a in archs
            if isaInfoMap[gfxToIsa(a)].asmCaps["SupportedISA"]
        )
    )
    splitGSU = False

    start_pki = timer()
    passPostKernelInfoToLibrary(kernelInfo, uniqueKernels, masterLibraries, splitGSU)
    stop_pki = timer()
    print(f"Time to pass kernel info to library (s): {(stop_pki-start_pki):3.2f}")

    # The per-arch subdirectories these loops write into were created by
    # writeSolutionsAndKernelsTCL above, from the same requested names; LibraryIO.write
    # does not create them.
    #
    # Split libraryMapping per arch and write one mapping file per arch into
    # that arch's per-base subdirectory. Every value ends in "_<arch>" because
    # tuned entries carry the arch natively and renameFallbacksPerArch
    # arch-suffixed every fallback entry before this point. Filtering on that
    # suffix keeps each arch's Mapping complete while letting builds produce
    # non-colliding mapping artifacts that survive overlay-style installs.
    #
    # Files are named by the library name and written under the requested one,
    # which differ only where the compiler refuses a requested xnack qualifier
    # (gfx1250:xnack- is written as library/gfx1250/*_gfx1250*).
    outDirs = {compilerTargetOf(a, asmToolchain.assembler.path): a for a in archs}
    for archName, outDir in outDirs.items():
        archMapping = archLibraryMapping(libraryMapping, archName)
        if archMapping:
            archDir = libraryDir(outputPath, outDir)
            archMappingFile = os.path.join(
                archDir, "TensileLiteLibrary_lazy_" + archName + "_Mapping"
            )
            LibraryIO.write(archMappingFile, archMapping, "msgpack")

        archUidMapping = uidMappingPerArch.get(archName, {})
        if archUidMapping:
            archDir = libraryDir(outputPath, outDir)
            archUidMappingFile = os.path.join(
                archDir, "TensileLiteLibrary_lazy_" + archName + "_UidMapping"
            )
            LibraryIO.write(archUidMappingFile, archUidMapping, "msgpack")

    start_msl = timer()
    for archName, newMasterLibrary in masterLibraries.items():
        if archName in outDirs:
            archDir = libraryDir(outputPath, outDirs[archName])
            def writeMsl(name, lib, archDir=archDir):
                filename = os.path.join(archDir, name)
                lib.applyNaming(splitGSU)
                LibraryIO.write(filename, state(lib), arguments["LibraryFormat"])

            if arguments["LazyLibraryLoading"]:
                masterFile = os.path.join(archDir, "TensileLibrary_lazy_" + archName)
            else:
                masterFile = os.path.join(archDir, "TensileLibrary_" + archName)
            newMasterLibrary.applyNaming(splitGSU)
            LibraryIO.write(masterFile, state(newMasterLibrary), arguments["LibraryFormat"])

            ParallelMap2(writeMsl,
                         newMasterLibrary.lazyLibraries.items(),
                         "Writing master solution libraries",
                         return_as="list")
    stop_msl = timer()
    print(f"Time to write master solution libraries (s): {(stop_msl-start_msl):3.2f}")

    # Last, so a build that fails before its library and UID maps are written
    # leaves the previous MatchTable, which names the previous library's UIDs.
    if arguments["GenSolTable"]:
        _writeMatchTableOutput(arguments, masterLibraries)

    if not arguments["KeepBuildTmp"]:
        # Left over from an older layout. With an OutputPath ending in "library"
        # it resolves onto the shared parent of this run's scratch, where a
        # concurrent group build may still be assembling into its own
        # subdirectory, so it is skipped rather than emptied.
        legacyBuildTmp = Path(arguments["OutputPath"]).parent / "library" / "build_tmp"
        if (
            legacyBuildTmp.is_dir()
            and legacyBuildTmp.resolve() != buildTmpRoot(outputPath).resolve()
        ):
            shutil.rmtree(legacyBuildTmp)
        if not removeScratch(outputPath, buildTmpPath):
            printWarning(f"Cannot remove build_tmp")

    print("# TensileLite Library Writer DONE")
    print(HR)
    print("")

    stop = timer()

    print(f"Total time (s): {(stop-start):3.2f}")
    print(f"Total kernels processed: {numKernels}")
    print1(f"CompactSolution fallback reads in parent: {_compact.fallbackReads}")
    print(f"Kernels processed per second: {(numKernels/(stop-start)):3.2f}")
    print(f"KernelHelperObjs: {len(kernelHelperObjs)}")
    return 0
