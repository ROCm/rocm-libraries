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

import os
import re
from argparse import ArgumentParser
from typing import Any, Dict, List, Optional

from ..Common import coVersionMap, printExit
from ..Common.Architectures import architectureMap
from ..Toolchain.Validators import ToolchainDefaults


def parseArguments(input: Optional[List[str]] = None) -> Dict[str, Any]:
    """Parse command line arguments for TensileCreateLibrary.

    Args:
        input: List of strings representing command line arguments used when
               calling parseArguments prgrammatically e.g. in testing.

    Returns:
        A dictionary containing the keys representing options and their values.
    """

    argParser = ArgumentParser(
        prog="tensilelite create-library",
        description="TensileCreateLibrary generates libraries and code object files "
        "for a set of supplied logic files.",
    )

    argParser.add_argument("LogicPath", help="Path to LibraryLogic.yaml files.")
    argParser.add_argument("OutputPath", help="Where to write library files?")
    argParser.add_argument(
        "RuntimeLanguage", help="Which runtime language?", choices=["HIP", "HSA"]
    )
    argParser.add_argument(
        "--cxx-compiler",
        dest="CxxCompiler",
        action="store",
        default=ToolchainDefaults.CXX_COMPILER,
        help=f"Default: {ToolchainDefaults.CXX_COMPILER}",
    )
    argParser.add_argument(
        "--c-compiler", dest="CCompiler", action="store", default=ToolchainDefaults.C_COMPILER
    )
    argParser.add_argument("--cmake-cxx-compiler", dest="CmakeCxxCompiler", action="store")
    argParser.add_argument(
        "--offload-bundler",
        dest="OffloadBundler",
        action="store",
        default=ToolchainDefaults.OFFLOAD_BUNDLER,
    )
    argParser.add_argument(
        "--assembler", dest="Assembler", action="store", default=ToolchainDefaults.ASSEMBLER
    )
    argParser.add_argument(
        "--code-object-version",
        dest="CodeObjectVersion",
        choices=["4", "5", "V4", "V5", "6", "V6", "default"],
        default="4",
        action="store",
    )
    argParser.add_argument(
        "--architecture",
        dest="Architecture",
        type=str,
        action="store",
        default="all",
        help="Supported archs: " + " ".join(architectureMap.keys()),
    )
    argParser.add_argument(
        "--no-compress",
        dest="NoCompress",
        action="store_true",
        help="Don't compress assembly code objects.",
    )
    argParser.add_argument(
        "--experimental",
        dest="Experimental",
        action="store_true",
        help="Include logic files in directories named 'Experimental'.",
    )
    argParser.add_argument(
        "--no-enumerate", action="store_true", help="Do not run rocm_agent_enumerator."
    )
    argParser.add_argument("--version", help="Version string to embed into library file.")
    argParser.add_argument(
        "--logic-format",
        dest="LogicFormat",
        choices=["yaml", "json"],
        action="store",
        default="yaml",
        help="select which logic format to use",
    )
    argParser.add_argument(
        "--library-format",
        dest="LibraryFormat",
        choices=["yaml", "msgpack", "msgpack-indexed"],
        action="store",
        default="msgpack",
        help="select which library format to use; msgpack-indexed defers "
             "per-solution deserialization to query time",
    )
    argParser.add_argument(
        "--jobs",
        "-j",
        dest="CpuThreads",
        type=int,
        default=-1,
        help="Number of parallel jobs to launch.",
    )
    argParser.add_argument(
        "--verbose",
        "-v",
        dest="PrintLevel",
        type=int,
        default=1,
        help="Set printout verbosity level.",
    )
    argParser.add_argument(
        "--no-lazy-library-loading",
        dest="LazyLibraryLoading",
        action="store_false",
        default=True,
        help="Disable building for lazy library loading.",
    )
    argParser.add_argument(
        "--enable-marker",
        dest="EnableMarker",
        action="store_true",
        default=False,
        help="Enable marker in tensilelite.",
    )
    argParser.add_argument(
        "--no-generate-solution-table",
        dest="GenSolTable",
        action="store_false",
        default=True,
        help="Skip generating solution-yaml matching table",
    )
    argParser.add_argument(
        "--asm-debug",
        dest="AsmDebug",
        action="store_true",
        default=False,
        help="Keep debug information for built code objects",
    )
    argParser.add_argument("--build-id", dest="BuildIdKind", action="store", default="sha1")
    argParser.add_argument(
        "--address-sanitizer",
        dest="AsanBuild",
        action="store_true",
        default=False,
        help="Enable ASAN build.",
    )
    argParser.add_argument(
        "--keep-build-tmp",
        dest="KeepBuildTmp",
        action="store_true",
        default=False,
        help="Do not remove the temporary build directory (may required hundreds of GBs of space)",
    )
    argParser.add_argument(
        "--output-loop-ir",
        dest="OutputLoopIR",
        action="store_true",
        default=False,
        help="Also dump the LoopModel theta-IR for each kernel to a sibling ir/ directory",
    )
    scheduleGroup = argParser.add_mutually_exclusive_group()
    scheduleGroup.add_argument(
        "--dump-gir-schedule",
        dest="GIRScheduleDumpPath",
        metavar="DIR",
        default="",
        help="Write one compact, editable GIR schedule YAML per true-SIA0 kernel",
    )
    scheduleGroup.add_argument(
        "--load-gir-schedule",
        dest="GIRScheduleLoadPath",
        metavar="DIR",
        default="",
        help="Apply edited GIR schedule YAML files from DIR to true-SIA0 kernels",
    )
    argParser.add_argument(
        "--loopmodel-ir-verify",
        dest="LoopModelIRVerify",
        action="store_true",
        default=None,   # unpassed leaves the globalParameters default alone
        help="Verify LoopIR/GIR for each LoopModel kernel",
    )
    argParser.add_argument(
        "--logic-filter",
        dest="LogicFilter",
        action="store",
        default="*",
        type=str,
        help="Cutomsized logic filter, default is *, i.e. all logics."
        " Example: gfx942/Equality/* for building equality of gfx942 only",
    )
    argParser.add_argument(
        "--disable-asm-comments",
        dest="DisableAsmComments",
        action="store_true",
        default=False,
        help="Disable assembly comments in generated assembly code"
    )
    argParser.add_argument(
        "--emit-mainloop-trace-marker",
        dest="EmitMainloopTraceMarker",
        action="store_true",
        default=False,
        help="Emit s_ttracedata mainloop iteration markers for SQTT/trace decoders "
        "(subtile kernels only; adds 2 instructions per iteration)"
    )
    argParser.add_argument(
        "--emit-occupancy-probe",
        dest="EmitOccupancyProbe",
        action="store_true",
        default=False,
        help="Emit the CU-occupancy probe (ProbeAddr/ProbeEpoch/ProbeGrid kernel args) "
        "in StreamK hybrid-assignment kernels"
    )
    argParser.add_argument(
        "--no-fast-accum-variants",
        dest="FastAccumVariants",
        action="store_false",
        default=True,
        help="Build only the Default (FAST_ACCUM 1) library for gfx1250 8-bit float GEMM. "
        "By default the WmmaHiPrec FlipNegate and DoubleStep libraries that serve FAST_ACCUM 0 are built too"
    )

    shards = argParser.add_mutually_exclusive_group()
    shards.add_argument(
        "--generate-gfx1250-shard",
        nargs=3,
        metavar=("INDEX", "COUNT", "BUILD_ID"),
        help="Build the zero-based shard of regular gfx1250 assembly code objects only. "
        "Use the same source and toolchain build ID on every runner.",
    )
    shards.add_argument(
        "--merge-gfx1250-shards",
        nargs=3,
        metavar=("DIRECTORY", "COUNT", "BUILD_ID"),
        help="Use the assembly outputs from DIRECTORY/shard-0 through shard-(COUNT-1) "
        "to finish the regular gfx1250 library.",
    )
    args = argParser.parse_args(input)

    arguments = {}
    if args.generate_gfx1250_shard or args.merge_gfx1250_shards:
        source, count, buildId = args.generate_gfx1250_shard or args.merge_gfx1250_shards
        if not count.isdecimal() or int(count) < 2 or not buildId.strip():
            argParser.error("sharding requires COUNT >= 2 and a nonempty BUILD_ID")
        if args.generate_gfx1250_shard:
            if not source.isdecimal() or int(source) >= int(count):
                argParser.error("shard INDEX must be in [0, COUNT)")
            arguments["GenerateGfx1250Shard"] = int(source), int(count), buildId
        else:
            arguments["MergeGfx1250Shards"] = source, int(count), buildId
    arguments["RuntimeLanguage"] = args.RuntimeLanguage
    arguments["CodeObjectVersion"] = coVersionMap[args.CodeObjectVersion]
    arguments["Architecture"] = args.Architecture
    arguments["LazyLibraryLoading"] = args.LazyLibraryLoading
    arguments["EnableMarker"] = args.EnableMarker
    arguments["DisableAsmComments"] = args.DisableAsmComments
    arguments["EmitMainloopTraceMarker"] = args.EmitMainloopTraceMarker
    arguments["EmitOccupancyProbe"] = args.EmitOccupancyProbe
    arguments["FastAccumVariants"] = args.FastAccumVariants
    if args.CmakeCxxCompiler:
        os.environ["CMAKE_CXX_COMPILER"] = args.CmakeCxxCompiler
    arguments["LogicFormat"] = args.LogicFormat
    arguments["LibraryFormat"] = args.LibraryFormat
    arguments["CpuThreads"] = args.CpuThreads
    arguments["PrintLevel"] = args.PrintLevel
    arguments["AsmDebug"] = args.AsmDebug
    arguments["BuildIdKind"] = args.BuildIdKind
    arguments["KeepBuildTmp"] = args.KeepBuildTmp
    arguments["OutputLoopIR"] = args.OutputLoopIR
    if args.LoopModelIRVerify is not None:
        arguments["LoopModelIRVerify"] = args.LoopModelIRVerify
    arguments["GIRScheduleDumpPath"] = args.GIRScheduleDumpPath
    arguments["GIRScheduleLoadPath"] = args.GIRScheduleLoadPath
    arguments["AsanBuild"] = args.AsanBuild
    arguments["UseCompression"] = not args.NoCompress
    arguments["CxxCompiler"] = args.CxxCompiler
    arguments["CCompiler"] = args.CCompiler
    arguments["OffloadBundler"] = args.OffloadBundler
    arguments["Assembler"] = args.Assembler
    arguments["LogicPath"] = args.LogicPath
    arguments["LogicFilter"] = args.LogicFilter
    arguments["OutputPath"] = args.OutputPath
    arguments["Experimental"] = args.Experimental
    arguments["GenSolTable"] = args.GenSolTable

    return arguments
