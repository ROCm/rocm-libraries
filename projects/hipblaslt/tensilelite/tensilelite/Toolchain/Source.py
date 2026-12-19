################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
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

import re
import shutil

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import shorten
from timeit import default_timer as timer
from typing import List, NamedTuple, Sequence, Union

from ..Common import print1, printWarning, ensurePath
from ..Common.Architectures import gfxToIsa, isaToGfx
from ..Common.TimingInstrumentation import timing_context

from .Component import Compiler, Bundler
from .HelperKernelCache import HELPER_ASM_DIR, HelperKernelCache, helperAsmSources
from .HelperKernelChunks import compileHelperChunks, supportsChunkedCompile
from .HelperKernelPch import HelperKernelPch

# Whether this process has warned that a chunked helper compile failed where the one-piece
# compile of the same source succeeded (see _warnChunkedCompileFallback).
_chunkedCompileFallbackWarned = False

class SourceToolchain(NamedTuple):
   compiler: Compiler
   bundler: Bundler


def makeSourceToolchain(compiler_path, bundler_path, asan_build=False, build_id_kind="sha1", save_temps=False):
   compiler = Compiler(compiler_path, build_id_kind, asan_build, save_temps)
   bundler = Bundler(bundler_path)
   return SourceToolchain(compiler, bundler)


def _archNamesFromBundlerTarget(rawArch: str):
    """Split a bundler arch token into (filenameArch, baseArch).

    The bundler emits gcn arch tokens of the form ``gfx942:sramecc+:xnack+``.
    Per-base layout requires:

      * The directory uses only the base arch (`gfx942`) so every target-feature
        variant co-locates in one subdir. Splitting at the first ':' is the
        single source of truth — callers that strip with `split("-xnack")[0]`
        AFTER ':' -> '-' conversion leave `gfx942-sramecc+` as the directory
        and silently place files in the wrong subdir.
      * The filename keeps only the base arch and the xnack feature
        (`gfx942`, `gfx942-xnack+`, `gfx942-xnack-`). The runtime helper-kernel
        loader (HipSolutionAdapter / tensile_host) probes only
        ``{"", "-xnack-", "-xnack+"}`` appended to ``<base>``; sramecc and any
        other feature are never part of the loaded name, so keeping them here
        produces a file the runtime can never find. xnack+/xnack- still get
        distinct filenames, so they do not collide.

    Returns ``(filenameArch, baseArch)`` — both extracted from the same source
    token so they cannot drift apart.
    """
    baseArch     = rawArch.split(":", 1)[0]
    xnack        = next((f for f in rawArch.split(":")[1:] if f.startswith("xnack")), None)
    filenameArch = baseArch + ("-" + xnack if xnack else "")
    return filenameArch, baseArch


def _computeSourceCodeObjectFilename(target: str, base: str, buildPath: Union[Path, str], arch: str) -> Union[Path, None]:
    """Generates a code object file path using the target, base, and build path.

    Args:
        target: The target triple.
        base: The base name for the output file (name without extension).
        buildPath: The build directory path.

    Returns:
        Path to the code object file.
    """
    coPath = None
    buildPath = Path(buildPath)
    if "TensileLibrary" in base and "fallback" in base:
        coPath = buildPath / "{0}_{1}.hsaco.raw".format(base, arch)
    elif "TensileLibrary" in base:
        variant = [t for t in ["", "xnack-", "xnack+"] if t in target][-1]
        baseVariant = base + "-" + variant if variant else base
        if arch in baseVariant:
            coPath = buildPath / (baseVariant + ".hsaco.raw")
    else:
        coPath= buildPath / "{0}.so-000-{1}.hsaco.raw".format(base, arch)

    return coPath


def _compileHelperSource(
        compiler: Compiler,
        pch: HelperKernelPch,
        pchPath: Union[Path, None],
        includeDir: str,
        cmdlineArchs: List[str],
        kernelPath: str,
        objPath: str,
        deviceLinkInputs: Sequence[str] = (),
    ):
    """Compiles the helper-kernel source, with pchPath (from pch.get) unless it is None,
    linking deviceLinkInputs into the code object of every arch in cmdlineArchs.

    If the compile with the PCH fails, compiles without it: a PCH the compiler rejects (e.g. a
    damaged cache entry) must never fail a build. If that compile succeeds, the PCH
    was the problem and is discarded, so the next compile builds a new one (once: a second
    rejection turns the PCH off for the rest of the process, see HelperKernelPch.discard); if it
    fails too, its error is raised.
    """
    link = {"deviceLinkInputs": deviceLinkInputs} if deviceLinkInputs else {}
    if pchPath is not None:
        try:
            compiler(includeDir, cmdlineArchs, kernelPath, objPath, pch_path=str(pchPath), **link)
            return
        except RuntimeError as err:
            print1(f"# Helper kernel compile with the PCH failed, retrying without it: {err}")
    compiler(includeDir, cmdlineArchs, kernelPath, objPath, **link)
    if pchPath is not None:
        pch.discard(pchPath)


def _compileHelperChunks(
        compiler: Compiler,
        pchPath: Union[Path, None],
        includeDir: str,
        cmdlineArchs: List[str],
        chunkPaths: Sequence[Union[Path, str]],
        objPath: str,
    ) -> Union[Exception, None]:
    """Compiles the chunks of the helper-kernel source (see HelperKernelChunks) into objPath.

    Returns the error if that fails in any way (a compile error, a stale PCH, a driver whose
    jobs are not the expected ones), else None: the caller then compiles the whole source in one
    piece, which reports a real error in it as before.
    """
    try:
        compileHelperChunks(
            compiler, includeDir, cmdlineArchs[0], chunkPaths, objPath,
            None if pchPath is None else str(pchPath)
        )
        return None
    except Exception as err:
        print1(f"# Helper kernel chunked compile failed, compiling in one piece: {err}")
        return err


def _warnChunkedCompileFallback(err: Exception):
    """Warn, once per process, that the chunked compile failed where the one-piece compile of
    the same source succeeded: the chunked path itself is broken (e.g. a driver whose `-###`
    jobs changed shape), and every helper compile now runs in one piece. A real error in the
    source fails both compiles, and the one-piece compile reports it."""
    global _chunkedCompileFallbackWarned
    if _chunkedCompileFallbackWarned:
        return
    _chunkedCompileFallbackWarned = True
    reason = shorten(str(err).partition("\n")[0], width=160, placeholder="...")
    printWarning(
        "Helper kernels compiled in one piece: the chunked compile failed where the one-piece"
        f" compile succeeded ({reason}). Later fallbacks in this process are not reported."
    )


def buildSourceCodeObjectFiles(
        compiler: Compiler,
        bundler: Bundler,
        destRoot: Union[Path, str],
        tmpObjDir: Union[Path, str],
        includeDir: Union[Path, str],
        kernelPath: Union[Path, str],
        cmdlineArchs: List[str],
        chunkPaths: Sequence[Union[Path, str]] = (),
    ) -> List[str]:
    """Compiles a HIP source code file into a code object file.

    Args:
        toolchain: The source toolchain.
        destRoot: The library/ root directory. Per-arch outputs are written to
            destRoot/<arch>/, named for the target the bundler reports back;
            target features (xnack+/xnack-) are stripped from the directory path
            and survive only in the filename suffix.
        tmpObjDir: The directory where HIP source object files are created.
        includeDir: The include directory path.
        kernelPath: The path to the kernel source file.
        chunkPaths: The same kernels split into chunks (writeHelpers), compiled in parallel
            instead of kernelPath when there are two or more; kernelPath is compiled if that
            fails. Only for a single target (HelperKernelChunks.supportsChunkedCompile).

    Returns:
        List of paths to the created code objects.
    """
    start = timer()
    cache = HelperKernelCache()

    with timing_context("python_kernel_build_src_co.setup"):
        tmpObjDir = Path(ensurePath(tmpObjDir))
        destRoot = Path(ensurePath(destRoot))
        kernelPath = Path(kernelPath)

        objFilename = kernelPath.stem + '.o'
        coPathsRaw = []
        coPaths= []

    def restore(*, chunked):
        with timing_context("python_kernel_build_src_co.cache_check"):
            hit, paths = cache.restore(
                kernelPath, includeDir, cmdlineArchs, compiler, destRoot, chunked=chunked
            )
        if hit:
            print1(f"buildSourceCodeObjectFile time (s): {(timer()-start):3.2f}  [cache hit]")
        return hit, paths

    # Architectures with helper kernels generated in assembly (helper_asm/<gfx>/) are
    # compiled on their own, linking those kernels' objects into their device code
    # object, and in one piece; the others are compiled together as before.
    asmSources = helperAsmSources(includeDir)
    asmGfx = lambda arch: isaToGfx(gfxToIsa(arch)) if gfxToIsa(arch) else None
    asmArchs = [arch for arch in cmdlineArchs if asmGfx(arch) in asmSources]

    chunked = (not asmArchs and len(chunkPaths) >= 2
               and supportsChunkedCompile(compiler, cmdlineArchs))
    hit, coPaths = restore(chunked=chunked)
    if hit:
        return coPaths

    pch = HelperKernelPch()
    if asmArchs:
        objPaths = _compileWithAsmHelpers(compiler, pch, Path(includeDir), cmdlineArchs, asmArchs,
                                          asmSources, asmGfx, kernelPath, tmpObjDir, objFilename)
    else:
        objPath = str(tmpObjDir / objFilename)
        objPaths = [objPath]
        with timing_context("python_kernel_build_src_co.pch"):
            pchPath = pch.get(compiler, cmdlineArchs, includeDir)
        with timing_context("python_kernel_build_src_co.compile"):
            chunkError = None
            if chunked:
                chunkError = _compileHelperChunks(
                    compiler, pchPath, str(includeDir), cmdlineArchs, chunkPaths, objPath
                )
                if chunkError is not None:
                    # Retry under the one-piece key, both for this lookup and the store on a miss.
                    hit, coPaths = restore(chunked=False)
                    if hit:
                        _warnChunkedCompileFallback(chunkError)
                        return coPaths
            if not chunked or chunkError is not None:
                _compileHelperSource(
                    compiler, pch, pchPath, str(includeDir), cmdlineArchs, str(kernelPath), objPath
                )
            if chunkError is not None:
                _warnChunkedCompileFallback(chunkError)

    with timing_context("python_kernel_build_src_co.unbundle"):
        for objPath in objPaths:
          for target in bundler.targets(objPath):
            match = re.search("gfx.*$", target)
            if match:
              arch, baseArch = _archNamesFromBundlerTarget(match.group())
              coPathRaw = _computeSourceCodeObjectFilename(target, kernelPath.stem, tmpObjDir, arch)
              if not coPathRaw: continue
              bundler(target, objPath, str(coPathRaw))

              destDir = Path(ensurePath(destRoot / baseArch))
              coPath = str(destDir / coPathRaw.stem)
              coPathsRaw.append(coPathRaw)
              coPaths.append(coPath)

    with timing_context("python_kernel_build_src_co.move"):
        for src, dst in zip(coPathsRaw, coPaths):
            shutil.move(src, dst)

    # Save the freshly built code objects into the cache so subsequent
    # builds with the same inputs can skip recompilation.
    with timing_context("python_kernel_build_src_co.cache_populate"):
        cache.store(coPaths)

    stop = timer()
    print1(f"buildSourceCodeObjectFile time (s): {(stop-start):3.2f}")

    return coPaths


def _compileWithAsmHelpers(compiler, pch, includeDir, cmdlineArchs, asmArchs, asmSources, asmGfx,
                           kernelPath, tmpObjDir, objFilename):
    """Compiles the helper-kernel source once for the archs without assembly helpers and
    once per arch with them, assembling those and linking them into its code object.
    Returns the object paths."""
    jobs = []  # (archs, object path, device link inputs)
    plainArchs = [arch for arch in cmdlineArchs if arch not in asmArchs]
    if plainArchs:
        jobs.append((plainArchs, str(tmpObjDir / objFilename), []))
    with timing_context("python_kernel_build_src_co.assemble"):
        for arch in asmArchs:
            tag = re.sub(r"[^A-Za-z0-9_+-]", "_", arch)
            asmObjDir = Path(ensurePath(tmpObjDir / HELPER_ASM_DIR / tag))
            linkInputs = []
            for src in asmSources[asmGfx(arch)]:
                obj = str(asmObjDir / (src.stem + ".o"))
                compiler.assemble(arch, str(src), obj)
                linkInputs.append(obj)
            jobs.append(([arch], str(tmpObjDir / f"{kernelPath.stem}-{tag}.o"), linkInputs))
    with timing_context("python_kernel_build_src_co.pch"):
        pchPaths = [pch.get(compiler, archs, includeDir) for archs, _, _ in jobs]
    with timing_context("python_kernel_build_src_co.compile"):
        with ThreadPoolExecutor(max_workers=len(jobs)) as executor:
            futures = [executor.submit(_compileHelperSource, compiler, pch, pchPath, str(includeDir),
                                       archs, str(kernelPath), objPath, linkInputs)
                       for (archs, objPath, linkInputs), pchPath in zip(jobs, pchPaths)]
            for future in futures:
                future.result()
    return [objPath for _, objPath, _ in jobs]
