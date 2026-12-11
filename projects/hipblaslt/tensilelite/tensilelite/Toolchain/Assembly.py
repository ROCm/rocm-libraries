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

import collections
import functools
import math
import shutil
import subprocess

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Union, NamedTuple

from ..Common import ensurePath, print1, print2, printWarning
from ..Common.GlobalParameters import globalParameters
from ..Common.Parallel import CPUThreadCount
from ..Common.Architectures import compilerTargetOf, isaToGfx
from ..Common.Types import IsaVersion
from ..CustomKernels import validateCustomKernelMetadata
from ..SolutionStructs import Solution

from .Component import Assembler, Linker, Bundler

class AssemblyToolchain(NamedTuple):
   assembler: Assembler
   linker: Linker
   bundler: Bundler


def makeAssemblyToolchain(assembler_path, bundler_path, co_version, build_id_kind="sha1", debug=False):
   compiler = Assembler(assembler_path, co_version, debug)
   linker = Linker(assembler_path, build_id_kind)
   bundler = Bundler(bundler_path)
   return AssemblyToolchain(compiler, linker, bundler)


def validateCustomKernelMetadataAtBuild(kernels, directory=None):
    """Validates embedded metadata for all custom kernels in the build.

    Logs warnings for kernels with missing or invalid custom.config and a
    single summary line at the end.

    Returns the number of validation issues found.
    """
    issues = 0
    validated = set()

    for k in kernels:
        ck = k.get("CustomKernel", None)
        if not ck or not ck.get("name"):
            continue

        name = ck["name"]
        if name in validated:
            continue
        validated.add(name)

        valid, msg = validateCustomKernelMetadata(name, directory)
        if not valid:
            printWarning(f"Metadata validation: {msg}")
            issues += 1

    if validated:
        print1(f"Metadata: validated {len(validated)} custom kernel(s), {issues} issue(s)")

    return issues


class AssemblyLink(NamedTuple):
    """Sorted object inputs, intermediate link path, final code object path and bundler target."""

    objects: List[str]
    rawPath: Path
    output: Path
    target: str


def linkAndBundle(linker, bundler, compress, linkThreads, job):
    """Links one code object, then bundles it or moves it into place."""
    objFiles, coFileRaw, coFile, gfx = job
    linker(objFiles, str(coFileRaw), threads=linkThreads)
    if compress:
        bundler.compress(str(coFileRaw), str(coFile), gfx)
    else:
        shutil.move(coFileRaw, coFile)


def planAssemblyLinks(
      linker: Linker,
      kernels: List[Solution],
      destRoot: Union[Path, str],
      asmDir: Union[Path, str],
      archNames: Optional[Dict[IsaVersion, str]]=None,
    ):
    """Plan one link per destination code object using the object files in asmDir.

    kernels may contain individual kernels or compile groups. Each group's aliases
    can place its representative object in several outputs. Within an output the
    object paths are unique and sorted to keep the link reproducible.

    archNames maps an ISA to the requested architecture. Architectures can share
    an ISA, so use that name for the compiler target, default code object name and
    output directory under destRoot. Absent a mapping, use the ISA's gfx name.
    """

    def representative(entry):
      return getattr(entry, "representative", entry)

    if globalParameters["ValidateMetadata"]:
        validateCustomKernelMetadataAtBuild([
            alias for entry in kernels for alias in getattr(entry, "aliases", (entry,))
        ])

    extObj = ".o"
    extCo = ".co"
    extCoRaw = ".co.raw"

    archNames = archNames or {}
    destRoot = Path(destRoot)
    archKernelMap = collections.defaultdict(list)
    for entry in kernels:
      archKernelMap[tuple(representative(entry)['ISA'])].append(entry)

    jobs = []
    for arch, archEntries in archKernelMap.items():
      if len(archEntries) == 0:
        continue

      name = archNames.get(arch) or isaToGfx(arch)
      destDir = Path(ensurePath(destRoot / name))

      coFileMap = collections.defaultdict(set)
      for entry in archEntries:
        kernel = representative(entry)
        baseName = getattr(entry, "baseName", kernel["BaseName"])
        objectFile = str(asmDir / (baseName + extObj))
        aliases = getattr(entry, "aliases", (kernel,))
        for alias in aliases:
          if "codeObjectFile" not in alias:
            destination = asmDir / ("TensileLibrary_" + compilerTargetOf(name, linker.path) + extCoRaw)
          else:
            coName = alias.get("codeObjectFile", None)
            destination = asmDir / (coName + extCoRaw) if coName else None
          if destination is not None:
            coFileMap[destination].add(objectFile)

      for coFileRaw, objFiles in coFileMap.items():
        coFile = destDir / coFileRaw.name.replace(extCoRaw, extCo)
        # Keep link order independent of record and alias ordering.
        jobs.append(AssemblyLink(sorted(objFiles), coFileRaw, coFile, compilerTargetOf(name, linker.path)))
    return jobs


def buildAssemblyCodeObjectFiles(
    linker: Linker, bundler: Bundler, kernels: List[Solution], destRoot: Union[Path, str],
    asmDir: Union[Path, str], compress: bool = True, archNames: Optional[Dict[IsaVersion, str]] = None,
):
    """Link a standalone library's kernel objects and return the final code object paths.

    Read the objects for kernels from asmDir and write each output under
    destRoot/<architecture>/. archNames maps each ISA to the architecture being
    built, including when two architectures share an ISA. planAssemblyLinks uses
    this mapping for the target, default output name and directory.

    Independent linker invocations share the CPU budget. With compress=True the
    bundler compresses each linked object. Otherwise the raw link output is moved
    into place. The returned paths follow the plan's order.
    """
    jobs = planAssemblyLinks(linker, kernels, destRoot, asmDir, archNames)
    coFiles = [job.output for job in jobs]

    # Each code object is an independent ld.lld + bundler subprocess pair, so
    # run them concurrently; threads suffice since the work is in the children.
    # ld.lld uses every hardware thread by default, so split the CPUs between
    # the concurrent links instead, and start the largest links first so one
    # of them doesn't finish last on its own.
    cpus = CPUThreadCount()
    workers = max(1, min(cpus, len(jobs)))
    linkThreads = max(1, cpus // workers)
    jobs.sort(key=lambda job: len(job.objects), reverse=True)

    runLink = functools.partial(linkAndBundle, linker, bundler, compress, linkThreads)
    with ThreadPoolExecutor(max_workers=workers) as executor:
      for _ in executor.map(runLink, jobs):
        pass

    return coFiles
