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

import os
import signal
import subprocess
import shutil
import sys
import time

from pathlib import Path
from enum import Enum
from glob import glob
from typing import Any, List

from .SolutionStructs.Problem import ProblemType, ProblemSizesMock, ProblemSizesMockDummy
from .SolutionStructs import ActivationArgs, BiasTypeArgs, FactorDimArgs, GateTypeArgs, \
    ScaleAlphaVecTypeArgs
from .Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar
from .Common.PureGemmCall import PureGemmCallModes
from .Toolchain.Component import Assembler

from . import LibraryIO
from .Common import ensurePath, print1, printExit, printWarning, ClientExecutionLock,\
                           LIBRARY_LOGIC_DIR, LIBRARY_CLIENT_DIR
from .Common.Architectures import (ARCH_CAP_OVERRIDES, archNamesByIsa, baseArchName,
                                   capOverrideKeyOf, isaToGfx)
from .Common.GlobalParameters import globalParameters, preserveGlobalParameters
from .Common.TimingInstrumentation import record_timing, timing_context
from .create_library import copyStaticFiles, libraryDir, main as createLibrary
from .ParallelExecution import detectAvailableGpus, runClientParallel
from .Contractions import FreeIndex, BatchIndex
from .Contractions import ProblemType as ContractionsProblemType

class DataInitName(Enum):
  Zero = 0
  One = 1
  Two = 2
  Random = 3
  NaN = 4
  Inf = 5
  BadInput = 6
  BadOutput = 7
  SerialIdx = 8
  SerialDim0 = 9
  SerialDim1 = 10
  Identity = 11
  TrigSin = 12
  TrigCos = 13
  TrigAbsSin = 14
  TrigAbsCos = 15
  RandomNarrow = 16
  NegOne = 17
  Max = 18
  DenormMin = 19
  DenormMax = 20
  RandomNegPosLimited = 21
  TrigIndSin = 23
  TrigIndCos = 24
  TrigIndAbsSin = 25
  TrigIndAbsCos = 26
  UniformLowPrecision = 27
  Maf1_0 = 28
  Maf2_0 = 29
  Maf2_0UnitScale = 30

class ClientLogLevel(Enum):
  Error = 0
  Terse = 1
  Verbose = 2
  Debug = 3


################################################################################
# Main
################################################################################
def clientLibraryFiles(clientLibraryPath, archs):
  """Return the code objects and master library files built for `archs`.

  Kernels fan out into one per-base subdir per arch, so the lists are unioned
  across them. A stepping such as gfx1250-strict is named for itself in both
  places: its subdir is `library/gfx1250-strict/` and its master carries the
  same suffix. The master is matched by its exact name because lazy-loading
  shards share the `TensileLibrary_` prefix. Msgpack is written to disk as
  `<name>.dat.zlib`, but the client must be given the logical `.dat` name; it
  probes for the `.zlib` variant itself.
  """
  libraryExt = ".yaml" if globalParameters["LibraryFormat"] == "yaml" else ".dat"
  masterPrefix = "TensileLibrary_lazy_" if globalParameters["LazyLibraryLoading"] else "TensileLibrary_"
  coList = []
  libraryList = []
  for arch in archs:
    archDir = libraryDir(clientLibraryPath, arch)
    coList.extend(glob(os.path.join(archDir, "*.co")))
    master = os.path.join(archDir, masterPrefix + arch + libraryExt)
    if os.path.exists(master) or os.path.exists(master + ".zlib"):
      libraryList.append(master)
  return coList, libraryList


def main(config, assembler: Assembler, cCompiler: str, isaInfoMap, outputPath: Path, deviceId: int, gfxName: str, archNames=None):

  libraryClientStartNs = time.perf_counter_ns()
  libraryLogicPath = ensurePath(outputPath / LIBRARY_LOGIC_DIR)
  clientLibraryPath = ensurePath(outputPath / LIBRARY_CLIENT_DIR)
  sourcePath = ensurePath(clientLibraryPath / "source")
  copyStaticFiles(sourcePath)

  ##############################################################################
  # Read Logic Files
  ##############################################################################
  logicFiles = [os.path.join(libraryLogicPath, f) for f \
      in os.listdir(libraryLogicPath) \
      if (os.path.isfile(os.path.join(libraryLogicPath, f)) \
      and os.path.splitext(f)[1]==".yaml")]
  print1("LogicFiles: %s" % logicFiles)
  functions = []
  functionNames = []

  record_timing("python_library_client_setup", (time.perf_counter_ns() - libraryClientStartNs) / 1e6)
  createLibraryArgs = getBuildClientLibraryArguments(
      clientLibraryPath, libraryLogicPath, str(assembler.path),
      rebuildTargetGfx(gfxName, archNames))
  with preserveGlobalParameters():
    with timing_context("python_library_client_create_library"):
      createLibrary(createLibraryArgs)
  # The rebuild wrote its code objects into the subtree named for the
  # architecture it was asked for -- the same name just passed to it -- so they
  # have to be read back under that name. An ISA-derived name would look in
  # library/gfx1250/ for a build that filled library/gfx1250-strict/ and come
  # back with nothing, leaving the client with no code objects at all.
  buildArchNames = archNamesByIsa(archNames or [])
  archs = [buildArchNames.get(isa) or isaToGfx(isa) for isa in isaInfoMap.keys()]
  coList, libraryList = clientLibraryFiles(clientLibraryPath, archs)

  writeConfigsStartNs = time.perf_counter_ns()
  clientParametersPaths = []
  splitGSU = False
  printSolutionRejectionReason = True
  printIndexAssignmentInfo = False
  for logicFileName in logicFiles:
    logic = LibraryIO.parseLibraryLogicFile(logicFileName,
                                            assembler,
                                            splitGSU,
                                            printSolutionRejectionReason,
                                            printIndexAssignmentInfo,
                                            isaInfoMap,
                                            globalParameters["LazyLibraryLoading"])
    scheduleName, problemType, exactLogic, newLibrary = \
        logic.schedule, logic.problemType, logic.exactLogic, logic.library
    functions.append((scheduleName, problemType))
    functionNames.append("tensile_%s" % (problemType))
    problemSizes = ProblemSizesMock(exactLogic, problemType) if exactLogic else ProblemSizesMockDummy()
    if len(problemType["BiasDataTypeList"]) > 0:
      biasTypeArgs = BiasTypeArgs(problemType, [problemType["BiasDataTypeList"][0]])
    else:
      biasTypeArgs = ""
    if len(problemType["GateResidualDataTypeList"]) > 0:
      gateTypeArgs = GateTypeArgs(problemType, [problemType["GateResidualDataTypeList"][0]])
    else:
      gateTypeArgs = ""
    scaleAlphaVecTypeArgs = ""
    activationEnums = [[{'Enum': 'relu'}]]
    factorDimEnums = [0]
    # Reading the activation args from the LibraryClient section in the config YAML.
    # Example: enable relu and gelu activation and using none to run without activation
    #    LibraryClient:
    #      - ActivationArgs:
    #        - [Enum: none]
    #        - [Enum: gelu]
    #        - [Enum: relu]
    icacheFlushArgs = [False,]
    if len(config) > 0:
      for lc in config[0:]:
        if "ActivationArgs" in lc:
          activationEnums = lc["ActivationArgs"]
        if "FactorDimArgs" in lc:
          factorDimEnums = lc["FactorDimArgs"]
        if "ICacheFlush" in lc:
          icacheFlushArgs = lc["ICacheFlush"]
        if "BiasTypeArgs" in lc and biasTypeArgs:
          biasTypeArgs = BiasTypeArgs(problemType, lc["BiasTypeArgs"])
        if "ScaleAlphaVecTypeArgs" in lc:
          scaleAlphaVecTypeArgs = ScaleAlphaVecTypeArgs(problemType, lc["ScaleAlphaVecTypeArgs"])
        if "GateTypeArgs" in lc and gateTypeArgs:
          gateTypeArgs = GateTypeArgs(problemType, lc["GateTypeArgs"])
    isForAll = True if problemType["ActivationType"] in ['all', 'hipblaslt_all'] else False
    activationArgs = ActivationArgs(problemType, activationEnums) if isForAll else ""
    factorDimArgs = FactorDimArgs(problemType, factorDimEnums)

    clientParametersPaths.append(writeClientConfig(
                                  forBenchmark=False,
                                  solutions=None,
                                  problemSizes=problemSizes,
                                  biasTypeArgs=biasTypeArgs,
                                  scaleAlphaVecTypeArgs=scaleAlphaVecTypeArgs,
                                  factorDimArgs=factorDimArgs,
                                  activationArgs=activationArgs,
                                  icacheFlushArgs=icacheFlushArgs,
                                  stepName=str(ProblemType(problemType, False)),
                                  stepBaseDir=str(clientLibraryPath),
                                  newLibrary=newLibrary,
                                  configBase="ClientParameters_%s"%str(ProblemType(problemType, False)),
                                  codeObjectFiles=coList,
                                  deviceId=deviceId,
                                  gfxName=gfxName,
                                  tileAwareSelection=False,
                                  libraryFile=libraryList[0],
                                  gateTypeArgs=gateTypeArgs,
                                  sourceProblemType=problemType))

  record_timing("python_library_client_write_configs", (time.perf_counter_ns() - writeConfigsStartNs) / 1e6)
  forBenchmark = False
  problemSizes = None

  ##############################################################################
  # Run Build Script
  ##############################################################################
  # if redo=true, clobber the build directory

  if globalParameters["ForceRedoLibraryClient"]:
    shutil.rmtree(os.path.join(clientLibraryPath, "build"), \
        ignore_errors=True)

  forBenchmark = False
  enableTileSelection = False
  returncode = runClient(libraryLogicPath, forBenchmark, enableTileSelection, str(assembler.path), cCompiler, clientLibraryPath, clientParametersPaths)

  return returncode

################################################################################
# Write Run Script
################################################################################
def runNewClient(scriptPath, clientParametersPath, cxxCompiler: str, cCompiler: str, clientBuildDir=None):

  clientExe = getClientExecutablePath()
  iniFile = "--config-file={}".format(clientParametersPath)
  args = [clientExe, iniFile]

  # Add MX scale format if set
  if globalParameters["MXScaleFormat"]:
    args.extend(["--mx-scale-format", str(globalParameters["MXScaleFormat"])])

  try:
    subprocess.run(args, check=True)
  except (subprocess.CalledProcessError, OSError) as e:
    printWarning("ClientWriter Benchmark Process exited with error: {}".format(e))


def _deviceScalarAlphaConfig(configPath, scalar, primary):
  """Reuse the library/code objects, keeping alternate-mode results separate."""
  path = Path(configPath)
  suffix = "_DeviceScalarAlpha" + str(scalar)
  modePath = path.with_name(path.stem + suffix + path.suffix)
  lines = []
  for line in path.read_text().splitlines(keepends=True):
    if line.startswith("device-scalar-alpha="):
      line = f"device-scalar-alpha={scalar}\n"
    elif not primary and line.startswith("results-file="):
      results = Path(line.split("=", 1)[1].strip())
      results = results.with_name(results.stem + suffix + results.suffix)
      line = f"results-file={results}\n"
    lines.append(line)
  modePath.write_text("".join(lines))
  return str(modePath)


def _killClientProcessGroup(process):
  """Kill ``process`` (run.sh or run.bat) and everything it started.

  On POSIX, ``process`` must have been started as a session leader.
  """
  if os.name == "nt":
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
  else:
    try:
      os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
      pass
  process.wait()


def _pureGemmCallConfig(configPath, mode, primary):
  """Same kernels and problems, called as PureGemmCallModes[mode]; alternate-mode results kept separate."""
  path = Path(configPath)
  suffix = "_PureGemmCall" + mode
  modePath = path.with_name(path.stem + suffix + path.suffix)
  overrides = PureGemmCallModes[mode]
  lines = []
  for line in path.read_text().splitlines(keepends=True):
    key = line.split("=", 1)[0]
    if key in overrides:
      line = f"{key}={overrides[key]}\n"
    elif not primary and key == "results-file":
      results = Path(line.split("=", 1)[1].strip())
      results = results.with_name(results.stem + suffix + results.suffix)
      line = f"results-file={results}\n"
    lines.append(line)
  modePath.write_text("".join(lines))
  return str(modePath)


def runClient(libraryLogicPath, forBenchmark, enableTileSelection, cxxCompiler: str, cCompiler: str, outputPath, configPaths=None, deviceScalarAlphaModes=None, pureGemmCallModes=None):
  buildPath = ensurePath(outputPath / "build")
  timingEnabled = globalParameters.get("TimingInstrumentation", False)
  parallelGpus = globalParameters.get("ParallelGpuExecution", 1)

  # Compute default configPaths if not provided (same logic as writeRunScript)
  if configPaths is None:
    configPaths = []
    configPaths.append(os.path.join(buildPath, "../source/ClientParameters.ini"))
    if enableTileSelection:
      configPaths.append(os.path.join(buildPath, "../source/ClientParameters_Granularity.ini"))

  if pureGemmCallModes is not None:
    # Same kernels per mode; only the first mode feeds LibraryLogic (as DeviceScalarAlpha below).
    returncode = 0
    for index, mode in enumerate(pureGemmCallModes):
      print1(f"# Running client with PureGemmCall={mode}")
      for modePath in [_pureGemmCallConfig(path, mode, index == 0) for path in configPaths]:
        modeExit = runClient(libraryLogicPath, forBenchmark, enableTileSelection, cxxCompiler, cCompiler,
                             outputPath, configPaths=[modePath], deviceScalarAlphaModes=deviceScalarAlphaModes)
        returncode = returncode or modeExit
    return returncode

  if deviceScalarAlphaModes is not None:
    # Each mode launches the same kernels. Only the first mode feeds LibraryLogic;
    # the other result files are correctness evidence, not additional tuning rows.
    returncode = 0
    for index, scalar in enumerate(deviceScalarAlphaModes):
      print1(f"# Running client with DeviceScalarAlpha={scalar}")
      modePaths = [_deviceScalarAlphaConfig(path, scalar, index == 0) for path in configPaths]
      # Run configs separately so a passing run cannot hide an earlier failure.
      for modePath in modePaths:
        modeExit = runClient(libraryLogicPath, forBenchmark, enableTileSelection,
                             cxxCompiler, cCompiler, outputPath, configPaths=[modePath])
        returncode = returncode or modeExit
    return returncode

  # Determine number of GPUs to use
  if parallelGpus == 0:
    numGpus = detectAvailableGpus()
    print1(f"# Auto-detected {numGpus} GPUs for parallel execution")
  else:
    numGpus = parallelGpus

  # The library-client launch (forBenchmark=False) is a different phase from the benchmark
  # launches and runs without --timing-instrumentation, so it gets its own timer names instead of
  # being counted as benchmark client execution with no C++ timers.
  timerPrefix = "python_client" if forBenchmark else "python_library_client"
  with timing_context(f"{timerPrefix}_execution"):
    # Use parallel execution only for benchmarking with multiple GPUs
    if numGpus > 1 and forBenchmark:
      return runClientParallel(buildPath, configPaths, numGpus, timingEnabled, getClientExecutablePath)

    # --cpu-only plumbing: short-circuit the device boundary. The client-config writing
    # (writeClientConfigIni / writeClientConfig) ran upstream in the benchmark flow and is
    # real coverage we keep. The remaining steps -- writeRunScript (which embeds the
    # device-bound client executable path via getClientExecutablePath, raising GPU-less
    # when PrebuiltClient is absent) and the subprocess.Popen launch -- both require a GPU,
    # so we skip them and return a 0 returncode. The synthetic results CSV is written by
    # the call site (BenchmarkProblems.py) under the same flag.
    if globalParameters["CpuOnly"]:
      print1("# CpuOnly: skipping device-bound client launch; returning returncode 0.")
      return 0

    # Original single-GPU path
    with timing_context(f"{timerPrefix}_write_run_script"):
      runScriptName = writeRunScript(buildPath, forBenchmark, enableTileSelection, cxxCompiler, cCompiler, buildPath, configPaths)

    clientTimeout = globalParameters["ClientTimeout"]
    clientTimeout = clientTimeout if clientTimeout > 0 else None
    with ClientExecutionLock(globalParameters["ClientExecutionLockPath"]):
      with timing_context(f"{timerPrefix}_subprocess"):
        if timingEnabled and forBenchmark:
          # Wall-clock stamps (ns since epoch) so analyze_timing.py can split the
          # subprocess time into process startup / client main() / teardown.
          print(f"TIMING_TS:py_popen_start:{time.time_ns()}", file=sys.stderr, flush=True)
        # The client runs under run.sh. Under a timeout, run.sh leads its own process group
        # so that killing the group also kills the client, which would otherwise keep the GPU.
        process = subprocess.Popen(runScriptName, cwd=buildPath,
                                   start_new_session=clientTimeout is not None)
        timedOut = False
        try:
          process.communicate(timeout=clientTimeout)
        except subprocess.TimeoutExpired:
          timedOut = True
          printWarning(f"Client did not finish within ClientTimeout={clientTimeout} s; killing it")
          _killClientProcessGroup(process)
        except BaseException:
          # In its own session the client no longer sees a terminal Ctrl-C.
          if clientTimeout is not None:
            _killClientProcessGroup(process)
          raise
        if timingEnabled and forBenchmark:
          print(f"TIMING_TS:py_communicate_end:{time.time_ns()}", file=sys.stderr, flush=True)

  returncode = process.returncode
  if timedOut and not returncode:
    # run.sh can exit 0 after the timeout fires but before the kill reaches it.
    returncode = 1
  if returncode:
    printWarning("ClientWriter Benchmark Process exited with code %u" % returncode)

  return returncode


def rebuildTargetGfx(gfxName, archNames):
  """What to put after ``--architecture=`` when rebuilding the client library.

  That rebuild's only statement of what to build is this string, so it must
  carry every distinction the ISA cannot express. ``gfxName`` carries one of
  them, the stepping, but it is a bare name and the xnack mode is
  the other: a qualifier reaches a build only by selecting ARCH_CAP_OVERRIDES,
  which the rebuild does from this string alone. Handed the bare name, it
  benchmarks xnack--tuned kernels and then rebuilds the shipped library with
  replay on -- with the drains the benchmarked kernels did not have.

  So the qualifier is restored from the request that produced ``gfxName`` in the
  first place -- but only where it selects an override, which is the whole
  reason to send it. One that selects nothing is pure cost: `gfx942:xnack+` has
  no entry, so forwarding it changes no capability, while it does reach
  `--offload-arch` and pins the source kernels to xnack+, where the bare name
  leaves them loadable under either mode. The directory and the .co filter both
  still resolve, so that surfaces when a device loads the library rather than at
  build time.

  The predicate is dropped for a different reason: it selects hardware, says
  nothing about what goes into a code object, and is not this process's to
  forward.

  Falls back to ``gfxName``, which is every unqualified build and now also every
  qualified one whose qualifier the capability table does not speak to.
  """
  return next(
      (key for a in (archNames or [])
       if baseArchName(a) == gfxName and (key := capOverrideKeyOf(a)) in ARCH_CAP_OVERRIDES),
      gfxName,
  )


def getBuildClientLibraryArguments(buildPath, libraryLogicPath, cxxCompiler, targetGfx):
  args = []

  if not globalParameters["LazyLibraryLoading"]:
    args.append("--no-lazy-library-loading")

  if globalParameters.get("AsmDebug", False):
    args.append("--asm-debug")

  if globalParameters["KeepBuildTmp"]:
    args.append("--keep-build-tmp")

  if globalParameters.get("OutputLoopIR", False):
    args.append("--output-loop-ir")

  if globalParameters.get("GIRScheduleDumpPath"):
    args.append("--dump-gir-schedule=" + globalParameters["GIRScheduleDumpPath"])

  if globalParameters.get("GIRScheduleLoadPath"):
    args.append("--load-gir-schedule=" + globalParameters["GIRScheduleLoadPath"])

  if globalParameters["DisableAsmComments"]:
    args.append("--disable-asm-comments")

  args.extend([
      "--architecture=" + targetGfx,
      "--code-object-version=" + globalParameters["CodeObjectVersion"],
      "--cxx-compiler=" + cxxCompiler,
      "--library-format=" + globalParameters["LibraryFormat"],
      os.path.abspath(os.fspath(libraryLogicPath)),
      os.path.abspath(os.fspath(buildPath)),
      globalParameters["RuntimeLanguage"],
  ])
  return args


def writeRunScript(path, forBenchmark, enableTileSelection, cxxCompiler: str, cCompiler: str, buildDir, configPaths=None):
  if configPaths is None:
    configPaths = []

    configPaths.append(os.path.join(buildDir, "../source/ClientParameters.ini"))
    if enableTileSelection is True:
      configPaths.append(os.path.join(buildDir, "../source/ClientParameters_Granularity.ini"))

  # create run.bat or run.sh which builds and runs
  runScriptName = os.path.join(buildDir, \
    "run.%s" % ("bat" if os.name == "nt" else "sh") )
  runScriptFile = open(runScriptName, "w")
  if os.name != "nt":
    runScriptFile.write("#!/bin/bash\n\n")

  runScriptFile.write("set -ex\n")


  if forBenchmark:
    if os.name == "nt":
      runScriptFile.write(os.path.join(globalParameters["CMakeBuildType"], \
          "client.exe") )
    else:
      if globalParameters["PinClocks"] and globalParameters["AMDSMIPath"]:
        # amd-smi set/reset require elevated privileges. Pin to max
        # performance and run the fan at full speed for the benchmark.
        runScriptFile.write("sudo %s set -g 0 --fan 255\n" % globalParameters["AMDSMIPath"])
        runScriptFile.write("sudo %s set -g 0 --perf-level HIGH\n" % globalParameters["AMDSMIPath"])
        runScriptFile.write("sleep 1\n")
        runScriptFile.write("%s metric -g 0 --clock\n" % globalParameters["AMDSMIPath"])

      runScriptFile.write("set +e\n")


    if globalParameters["DataInitTypeA"] == -1 :
        globalParameters["DataInitTypeA"] = globalParameters["DataInitTypeAB"]
    if globalParameters["DataInitTypeB"] == -1 :
        globalParameters["DataInitTypeB"] = globalParameters["DataInitTypeAB"]

    runScriptFile.write("ERR1=0\n")

    clientExe = getClientExecutablePath()
    timingFlag = " --timing-instrumentation" if globalParameters["TimingInstrumentation"] else ""
    mxScaleFormatFlag = " --mx-scale-format {}".format(globalParameters["MXScaleFormat"]) if globalParameters["MXScaleFormat"] else ""
    for configFile in configPaths:
      runScriptFile.write("{} --config-file {}{}{}\n".format(clientExe, configFile, timingFlag, mxScaleFormatFlag))
    runScriptFile.write("ERR2=$?\n\n")

    runScriptFile.write("""
ERR=0
if [[ $ERR1 -ne 0 ]]
then
    echo one
    ERR=$ERR1
fi
if [[ $ERR2 -ne 0 ]]
then
    echo two
    ERR=$ERR2
fi
""")

    if os.name != "nt":
      if globalParameters["PinClocks"] and globalParameters["AMDSMIPath"]:
        # Reset clocks/overdrive to default and return fans to automatic
        # (driver) control once the benchmark is done.
        runScriptFile.write("sudo %s reset -g 0 --clocks --fans\n" % globalParameters["AMDSMIPath"])
  else:
    mxScaleFormatFlag = " --mx-scale-format {}".format(globalParameters["MXScaleFormat"]) if globalParameters["MXScaleFormat"] else ""
    # LibraryClient run: a problem the library selects no solution for must fail the run, not
    # silently run library solution 0 (the client's default --best-solution fallback).
    for configFile in configPaths:
      runScriptFile.write("{} --config-file {} --best-solution --require-selected-solution{}\n".format(getClientExecutablePath(), configFile, mxScaleFormatFlag))

  if os.name != "nt":
    runScriptFile.write("exit $ERR\n")
  runScriptFile.close()
  if os.name != "nt":
    os.chmod(runScriptName, 0o777)
  return runScriptName


def toCppBool(yamlBool):
  return "true" if yamlBool else "false"

def getMaxSolutionSizes(solutions, solutionSummationSizes):

  maxK = max(solutionSummationSizes)
  maxMT0 = 0
  maxMT1 = 0
  for solution in solutions:

    wg = solution["WorkGroup"]
    tt = solution["ThreadTile"]
    mt0 = wg[0] * tt[0]
    mt1 = wg[1] * tt[1]

    if (mt0 > maxMT0):
      maxMT0 = mt0

    if (mt1 > maxMT1):
      maxMT1 = mt1

  return [maxMT0, maxMT1, maxK]

def checkConstStride(constStrideMap, keyIdx):
  finalVal = None
  for (mapIdx, val) in constStrideMap:
    if keyIdx == mapIdx:
      finalVal = val
  #print ("idx=", keyIdx, "=", finalVal)
  return finalVal


def problemSizeParams(problemType, problem, factorDim):

    numIndices = len(problemType.indices)
    rv = []

    if problem.stridesA:
        astrides = list(problem.stridesA)
    else:
        astrides = [-1] * problemType.aDims
    for sc in problemType.setConstStrideA:
        index = problemType.indices[sc[0]]
        if type(index) == FreeIndex:
            assert(index.isA)
            astrides[index.i] = sc[1]
        else:
            astrides[index.a] = sc[1]

    if problem.stridesB:
      bstrides = list(problem.stridesB)
    else:
      bstrides = [-1] * problemType.bDims
    for sc in problemType.setConstStrideB:
        index = problemType.indices[sc[0]]
        if type(index) == FreeIndex:
            assert(not index.isA)
            bstrides[index.i] = sc[1]
        else:
            bstrides[index.b] = sc[1]

    if problem.stridesC:
      cstrides = list(problem.stridesC)
    else:
      cstrides = [-1] * problemType.cDims

    if problem.stridesD:
      dstrides = list(problem.stridesD)
    else:
      dstrides = [-1] * problemType.dDims

    if len(problem.sizes) == numIndices:
        None
    elif len(problem.sizes) == numIndices + 4:
        # FIXME-problem, this is Exact format with strides tacked onto sizes as 4 extra pams
        # should just set problem.stride* appropriately when reading the Yaml and not deal with extra fields here
        if astrides[1] == -1:
          astrides[1] = problem.sizes[numIndices+2]
        elif astrides[1] != problem.sizes[numIndices+2]:
          raise RuntimeError("problem-specified lda(%u) conflicts with setConstStrideA(%u)" % \
              (astrides[1], problem.sizes[numIndices+2]))

        if bstrides[1] == -1:
          bstrides[1] = problem.sizes[numIndices+3]
        elif bstrides[1] != problem.sizes[numIndices+3]:
          raise RuntimeError("problem-specified ldb(%u) conflicts with setConstStrideB(%u)" % \
              (bstrides[1], problem.sizes[numIndices+3]))

        if cstrides[1] == -1:
          cstrides[1] = problem.sizes[numIndices+1]

        if dstrides[1] == -1:
          dstrides[1] = problem.sizes[numIndices+0]

    else:
        raise RuntimeError(
            "Invalid number of problem type indices: {0} - Indices: {1}, problemSize: {2}".format(len(problem.sizes), numIndices,
            ', '.join(map(str, problem.sizes))))

    sizes = list(problem.sizes[:numIndices])
    problemSizeArg = ('problem-size', ','.join(map(str, sizes)))
    rv.insert(0, problemSizeArg)

    rv.append(('a-strides', ",".join(map(str, astrides))))
    rv.append(('b-strides', ",".join(map(str, bstrides))))
    if cstrides:
      rv.append(('c-strides', ",".join(map(str, cstrides))))
    if dstrides:
      rv.append(('d-strides', ",".join(map(str, dstrides))))
      if problemType.useE:
          rv.append(('e-strides', ",".join(map(str, dstrides))))
    if problemType.useBias:
      length = problem.sizes[0]
      err_str = "M"
      if problemType.sparse:
        if len(factorDim) > 1:
          length = max(problem.sizes[0], problem.sizes[1])
          err_str = "max(M,N)"
        elif 1 in factorDim:
          length = problem.sizes[1]
          err_str = "N"
      biasstrides = [1, length, 0]
      for sc in problemType.setConstStrideBias:
        index = problemType.indices[sc[0]]
        if type(index) == BatchIndex:
            biasstrides[2] = sc[1]
      if biasstrides[2] == -1:
        biasstrides[2] = length
      elif biasstrides[2] != 0 and biasstrides[2] < length:
        raise RuntimeError("problem-specified bias stride(%u) must >= %s (%u)" % \
              (biasstrides[2], err_str, length))
      rv.append(('bias-strides', ",".join(map(str, biasstrides))))

    if problemType.useGateResidual:
      if problem.stridesGate:
        gatestrides = list(problem.stridesGate)
      else:
        gatestrides = [-1] * problemType.dDims
      for sc in problemType.setConstStrideGate:
        index = problemType.indices[sc[0]]
        gatestrides[index.d] = sc[1]
      rv.append(('gate-strides', ",".join(map(str, gatestrides))))

    if problemType.fusedA2A != 'Disabled':
      rv.append(('world', problem.world))
      rv.append(('fused-a2a-extent', problem.a2aExtent))

    return rv

def dataInitParams(problemType):
    initA = globalParameters['DataInitTypeA']
    initB = globalParameters['DataInitTypeB']
    initC = globalParameters['DataInitTypeC']
    initD = globalParameters['DataInitTypeD']
    initE = globalParameters['DataInitTypeE']
    initAlpha = globalParameters['DataInitTypeAlpha']
    initBeta  = globalParameters['DataInitTypeBeta']
    initBias  = globalParameters['DataInitTypeBias']
    initGate  = globalParameters['DataInitTypeGate']
    initScaleA  = globalParameters['DataInitTypeScaleA']
    initScaleB  = globalParameters['DataInitTypeScaleB']
    initScaleC  = globalParameters['DataInitTypeScaleC']
    initScaleD  = globalParameters['DataInitTypeScaleD']
    initScaleAlphaVec  = globalParameters['DataInitTypeScaleAlphaVec']
    initMXScaleA = globalParameters["DataInitTypeMXSA"]
    initMXScaleB = globalParameters["DataInitTypeMXSB"]

    if not problemType.useBeta:
        initBeta = 0

    if initA == -1: initA = globalParameters['DataInitTypeAB']
    if initB == -1: initB = globalParameters['DataInitTypeAB']
    # MAF1.0 scales A and B by 0.5 each; an unset scale follows its operand, otherwise Two.
    maf1_0 = DataInitName.Maf1_0.value
    if initScaleA == -1: initScaleA = maf1_0 if initA == maf1_0 else DataInitName.Two.value
    if initScaleB == -1: initScaleB = maf1_0 if initB == maf1_0 else DataInitName.Two.value
    # MAF data prescribes its own block scales: an unset MX scale follows a MAF operand, else One.
    mafModes = (maf1_0, DataInitName.Maf2_0.value, DataInitName.Maf2_0UnitScale.value)
    if initMXScaleA == -1: initMXScaleA = initA if initA in mafModes else DataInitName.One.value
    if initMXScaleB == -1: initMXScaleB = initB if initB in mafModes else DataInitName.One.value

    return [('init-a',             DataInitName(initA).name),
            ('init-b',             DataInitName(initB).name),
            ('init-c',             DataInitName(initC).name),
            ('init-d',             DataInitName(initD).name),
            ('init-e',             DataInitName(initE).name),
            ('init-alpha',         DataInitName(initAlpha).name),
            ('init-beta',          DataInitName(initBeta).name),
            ('init-bias',          DataInitName(initBias).name),
            ('init-gate',          DataInitName(initGate).name),
            ('init-scaleA',        DataInitName(initScaleA).name),
            ('init-scaleB',        DataInitName(initScaleB).name),
            ('init-scaleC',        DataInitName(initScaleC).name),
            ('init-scaleD',        DataInitName(initScaleD).name),
            ('init-scaleAlphaVec', DataInitName(initScaleAlphaVec).name),
            ('init-mx-a',      DataInitName(initMXScaleA).name),
            ('init-mx-b',      DataInitName(initMXScaleB).name)]

def boundsCheckName(mode):
    if mode == 0: return 'Disable'
    if mode == 1: return 'NaN'
    if mode == 2: return 'GuardPageFront'
    if mode == 3: return 'GuardPageBack'
    if mode == 4: return 'GuardPageAll'

def pruneModeName(mode):
    if mode == 0: return 'PruneRandom'
    if mode == 1: return 'PruneXX00'
    if mode == 2: return 'PruneX0X0'
    if mode == 3: return 'Prune0XX0'
    if mode == 4: return 'PruneX00X'
    if mode == 5: return 'Prune0X0X'
    if mode == 6: return 'Prune00XX'

def writeClientConfigIni(forBenchmark, problemSizes, biasTypeArgs, scaleAlphaVecTypeArgs, factorDimArgs, activationArgs, icacheFlushArgs, problemType, sourceDir, codeObjectFiles, resultsFileName, parametersFilePath, deviceId: int, gfxName: str, libraryFile, gateTypeArgs="", probSolMap={}):

    assert os.path.exists(sourceDir), f"sourceDir={sourceDir} does not exist"
    # libraryFile must point at the per-base TensileLibrary{,.yaml,.dat}; the
    # previous flat default `<sourceDir>/library/TensileLibrary.{dat,yaml}`
    # silently masked the per-base layout when callers forgot to compute it.
    assert libraryFile, "libraryFile is required; pass the per-base TensileLibrary path"

    with open(parametersFilePath, "w") as f:
        def param(key, value):
            f.write("{}={}\n".format(key, value))

        param("library-file", libraryFile)

        for coFile in codeObjectFiles:
            if 'gfx' not in coFile or gfxName in coFile:
                param("code-object", os.path.join(sourceDir,coFile))

        # resultsFileName None: the client writes no results CSV (nothing reads it).
        if resultsFileName is None:
            param('no-results-file', True)
        else:
            param('results-file', resultsFileName)
        param('performance-metric', globalParameters["PerformanceMetric"])
        param('problem-identifier', problemType.operationIdentifier)
        param('compute-input-type-A', problemType.computeInputTypeA.toName())
        param('compute-input-type-B', problemType.computeInputTypeB.toName())
        param('a-type',     problemType.aType.toName())
        param('b-type',     problemType.bType.toName())
        param('c-type',     problemType.cType.toName())
        param('d-type',     problemType.dType.toName())
        if problemType.useE:
            param('e-type',     problemType.eType.toName())
        if problemType.outputAmaxD:
            param('amaxD-type',     problemType.amaxDType.toName())
        param('alpha-type', problemType.alphaType.toName())
        param('beta-type',  problemType.betaType.toName())
        param('f32-xdl-math-op', problemType.f32XdlMathOp.toName())
        param('activation-compute-type', problemType.activationComputeDataType.toName())
        param('use-gradient', problemType.useGradient)
        param('use-bias',   problemType.useBias)
        param('bias-source',   problemType.biasSrcWhiteList[0])
        param('use-e', problemType.useE)
        param('use-gate-residual', problemType.useGateResidual)
        param('output-amaxD', problemType.outputAmaxD)
        if problemType.outputPeerD: # only when on, so the config text of other problems is unchanged
            param('output-peerD', problemType.outputPeerD)
        param('use-scaleAB',   problemType.useScaleAB)
        param('use-scaleCD',   problemType.useScaleCD)
        param('use-scaleAlphaVec',   problemType.useScaleAlphaVec)
        # An optional BenchmarkFinalParameters sweep overrides this default
        # without generating a second set of kernels.
        param('device-scalar-alpha', scaleAlphaSupportsDeviceScalar(problemType.useScaleAlphaVec))
        param('swizzle-tensor-a', problemType.swizzleTensorA)
        param('swizzle-tensor-b', problemType.swizzleTensorB)
        param('fused-a2a', problemType.fusedA2A)
        if problemType.mxBlockA:
            param('mx-a-block', problemType.mxBlockA)
            param('mx-a-free-block', problemType.mxBlockFreeA)
            param('mx-a-type', problemType.mxTypeA.toName())
        if problemType.mxBlockB:
            param('mx-b-block', problemType.mxBlockB)
            param('mx-b-free-block', problemType.mxBlockFreeB)
            param('mx-b-type', problemType.mxTypeB.toName())

        if biasTypeArgs:
          for btype in biasTypeArgs.biasTypes:
            param('bias-type-args',  btype.toName())
        if scaleAlphaVecTypeArgs:
          for stype in scaleAlphaVecTypeArgs.scaleAlphaVecTypes:
            param('scaleAlphaVec-type-args', stype.toName())
        if factorDimArgs:
          for fdim in factorDimArgs.factorDims:
            param('factor-dim-args', fdim)
        if gateTypeArgs:
          for gtype in gateTypeArgs.gateTypes:
            param('gate-type-args',  gtype.toName())

        if icacheFlushArgs:
          for opt in icacheFlushArgs:
            param('icache-flush-args', opt)

        param('sparse',   problemType.sparse)
        param('metadata-layout', problemType.metadataLayout)
        param('high-precision-accumulate', problemType.highPrecisionAccumulate)
        param('strided-batched', problemType.stridedBatched)
        if globalParameters["BatchMode"] != 0:
          param('batch-mode', globalParameters["BatchMode"])
        param('grouped-gemm', problemType.groupedGemm)

        probIdx = 0
        for problem in problemSizes.problems:
            for key,value in problemSizeParams(problemType, problem, factorDimArgs.factorDims):
                param(key,value)
            if probIdx in probSolMap:
                solutionIdx = probSolMap[probIdx]
                param('prob-sol-map', str(f'{probIdx},{solutionIdx}'),)
            probIdx += 1

        if activationArgs:
          for setting in activationArgs.settingList:
            param('activation-enum-args', setting.activationEnum.toEnum())
        param('activation-type', problemType.activationType.toEnum())
        param('activation-no-guard', problemType.activationNoGuard)
        if globalParameters["DataInitValueActivationArgs"]:
          param('activation-additional-args', ','.join(map(str, globalParameters["DataInitValueActivationArgs"])))
        # Global-parameter ingestion resolves the legacy alias before emission.
        # Omitting Default preserves the client's existing runtime policy.
        if globalParameters["HybridAssignmentPolicy"] not in (["Default"], ("Default",)):
          for policy in globalParameters["HybridAssignmentPolicy"]:
            param('hybrid-assignment-policy', policy)

        if globalParameters["UniformSummationOrder"] != -1:
          param('uniform-summation-order', globalParameters["UniformSummationOrder"])

        param("device-idx",               deviceId)

        param("init-seed",                globalParameters["DataInitSeed"])

        for key,value in dataInitParams(problemType):
            param(key, value)
        if globalParameters["MXDataGenerator"] is not None:
            param("mx-data-generator", int(globalParameters["MXDataGenerator"]))

        param("c-equal-d",                globalParameters["CEqualD"])

        if globalParameters["PrintTensorA"]:
          param("print-tensor-a",         1)
        if globalParameters["PrintTensorB"]:
          param("print-tensor-b",         1)
        if globalParameters["PrintTensorC"]:
          param("print-tensor-c",         1)
        if globalParameters["PrintTensorD"]:
          param("print-tensor-d",         1)
        if globalParameters["PrintTensorRef"]:
          param("print-tensor-ref",       1)
        if globalParameters["PrintTensorBias"]:
          param("print-tensor-bias",      1)
        if globalParameters["PrintTensorScaleAlphaVec"]:
          param("print-tensor-scale-alpha-vec",      1)
        if globalParameters["PrintTensorAmaxD"]:
          param("print-tensor-amaxd",      1)
        if globalParameters["DumpTensors"]:
          param("dump-tensors",           1)
        if globalParameters["ExitOnFails"] > 1:
          param("exit-on-error", 1)
        if globalParameters["PrintTensorGate"]:
          param("print-tensor-gate",      1)          

        param('prune-mode',               pruneModeName(int(globalParameters["PruneSparseMode"])))
        param("bounds-check",             boundsCheckName(int(globalParameters["BoundsCheck"])))
        param("print-valids",             globalParameters["ValidationPrintValids"])
        param("print-max",                globalParameters["ValidationMaxToPrint"])
        param("num-benchmarks",           globalParameters["NumBenchmarks"])

        numElementsToValidate = globalParameters["NumElementsToValidate"]
        if not forBenchmark:
         if globalParameters["NumElementsToValidateWinner"] == -1 or numElementsToValidate == -1:
           numElementsToValidate = -1
         else:
           numElementsToValidate = max(globalParameters["NumElementsToValidateWinner"], globalParameters["NumElementsToValidate"])
        param("num-elements-to-validate", numElementsToValidate)
        param("check-synchronizer",       globalParameters["CheckSynchronizer"])
        param("validate-after-enqueues",  globalParameters["ValidateAfterEnqueues"])
        param("num-enqueues-per-sync",    globalParameters["EnqueuesPerSync"])
        param("max-enqueues-per-sync",    globalParameters["MaxEnqueuesPerSync"])
        param("num-syncs-per-benchmark",  globalParameters["SyncsPerBenchmark"])
        param("skip-slow-solution-ratio", globalParameters["SkipSlowSolutionRatio"])
        param("use-gpu-timer",            globalParameters["KernelTime"])
        param("hardware-monitor",         globalParameters["HardwareMonitor"])
        param("num-warmups",              globalParameters["NumWarmups"])
        param("min-flops-per-sync",       globalParameters["MinFlopsPerSync"])
        param("sleep-percent",            globalParameters["SleepPercent"])
        param("perf-l2-read-hits",        globalParameters["PerfModelL2ReadHits"])
        param("perf-l2-write-hits",       globalParameters["PerfModelL2WriteHits"])
        param("perf-l2-read-bw-mul",      globalParameters["PerfModelL2ReadBwMul"])
        param("perf-read-efficiency",     globalParameters["PerfModelReadEfficiency"])
        param("csv-export-extra-cols",    globalParameters["CSVExportWinner"])
        param("csv-merge-same-problems",  globalParameters["CSVMergeSameProblemID"])
        param("log-level",                ClientLogLevel(globalParameters["ClientLogLevel"]).name)
        param("max-workspace-size",       globalParameters["MaxWorkspaceSize"])
        param("PrintWinnersOnly",         globalParameters["PrintWinnersOnly"])
        if globalParameters["PrintRejectedPredicates"]:
          param("print-rejected-predicates", True)
        param("granularity-threshold",    globalParameters["GranularityThreshold"])
        param("prediction-threshold",     globalParameters["PredictionThreshold"])
        param("pristine-on-gpu",          globalParameters["PristineOnGPU"])

        param("library-update-file",      globalParameters["LibraryUpdateFile"])
        param("library-update-comment",   globalParameters["LibraryUpdateComment"])

        param("use-user-args",            globalParameters["UseUserArgs"])
        if globalParameters["SplitDevices"] > 1:
            param("split-devices",        globalParameters["SplitDevices"])
            splitDim = globalParameters["SplitDim"]
            if splitDim not in ("M", "N"):
                printExit("SplitDim must be M or N, got %r" % (splitDim,))
            param("split-dim",            splitDim)
            if globalParameters["SplitFreeRun"]:
                param("split-free-run",   True)
            # Only the operand the split does not cut (B for M, A for N) and D can be shared; the
            # client applies the same rule (client/include/SplitPlacement.hpp).
            uncut = "B" if splitDim == "M" else "A"
            placement = ""
            for tensor in "ABCD":
                value = globalParameters["SplitPlacement" + tensor]
                if value not in ("Replicated", "Shared"):
                    printExit("SplitPlacement%s must be Replicated or Shared, got %r" % (tensor, value))
                if value == "Shared" and tensor not in (uncut, "D"):
                    printExit("SplitPlacement%s cannot be Shared with SplitDim %s: only %s and D can be"
                              " shared" % (tensor, splitDim, uncut))
                placement += value[0]
            param("split-placement",      placement)
        param("rotating-buffer-size",     globalParameters["RotatingBufferSize"])
        param("rotating-buffer-mode",     globalParameters["RotatingMode"])
        param("icache-rotate-copies",     globalParameters["IcacheRotateCopies"])
        param("icache-rotate-size",       globalParameters["IcacheRotateSize"])
        if problemType.fusedA2A != 'Disabled':
            for world in globalParameters["WorldFilter"]:
                param("world-filter", world)
        if problemType.fusedA2A == 'A2AGemm' and globalParameters["A2AStagingKeep"]:
            param("a2a-staging-keep", True)
        if globalParameters["RocProfCounter"]:
            for counter in globalParameters["RocProfCounter"]:
                param("rocprof-counter", counter)

def writeClientConfig(
      forBenchmark,
      solutions,
      problemSizes,
      biasTypeArgs,
      scaleAlphaVecTypeArgs,
      factorDimArgs,
      activationArgs,
      icacheFlushArgs,
      stepName,
      stepBaseDir,
      newLibrary,
      codeObjectFiles,
      tileAwareSelection,
      deviceId: int,
      gfxName: str,
      configBase = "ClientParameters",
      *,
      libraryFile,
      gateTypeArgs = "",
      probSolMap = {},
      sourceDir = None,
      writeResultsFile = True,
      sourceProblemType = None
    ):

    if sourceDir is None:
        sourceDir = os.path.join(stepBaseDir, "source")

    if tileAwareSelection:
      filename = os.path.join(sourceDir, "%s_Granularity.ini"%configBase)
    else:
      filename = os.path.join(sourceDir, "%s.ini"%configBase)

    problemType = clientProblemType(newLibrary, sourceProblemType)

    resultsFileName = None
    if writeResultsFile:
      if tileAwareSelection:
        resultsFileName = os.path.join(stepBaseDir, "../Data", stepName+"_Granularity.csv")
      else:
        resultsFileName = os.path.join(stepBaseDir, "../Data", stepName+".csv")

    writeClientConfigIni(forBenchmark, problemSizes, biasTypeArgs, scaleAlphaVecTypeArgs, factorDimArgs, activationArgs, icacheFlushArgs, problemType, sourceDir, codeObjectFiles, resultsFileName, filename, deviceId, gfxName, libraryFile, gateTypeArgs, probSolMap)

    return filename

def clientProblemType(library, sourceProblemType=None) -> Any:
  """The problem type to write a client config of one logic file for.

  That of the file's first solution. A file of only ExternalUID stubs holds no
  solution: the client runs its stubs' targets through the assembled library,
  so it uses the file's own ProblemType, which every target shares.

  Args:
    library: The file's MasterSolutionLibrary.
    sourceProblemType: The file's ProblemType, or None.

  Returns:
    A Contractions.ProblemType.

  Raises:
    RuntimeError: If the file has no solution, and no stub or no
      sourceProblemType.
  """
  solutions = librarySolutions(library)
  if solutions:
    return solutions[0].problemType
  libraries = [library, *getattr(library, "lazyLibraries", {}).values()]
  if sourceProblemType is not None and any(getattr(lib, "externals", None) for lib in libraries):
    return ContractionsProblemType.FromOriginalState(sourceProblemType)
  raise RuntimeError ("No valid solutions found")

def librarySolutions(library) -> List[Any]:
  """The solutions of a master library, including those of its lazy shards.

  A lazy master holds none itself: each placeholder's shard holds its own.

  Args:
    library: A MasterSolutionLibrary.

  Returns:
    Its solutions, then those of each shard.

  Raises:
    None.
  """
  rv = list(library.solutions.values())
  for shard in getattr(library, "lazyLibraries", {}).values():
    rv.extend(shard.solutions.values())
  return rv

def CreateBenchmarkClientParametersForSizes(libraryRootPath, problemSizes, dataFilePath, configFile, deviceId, gfxName, problemTypeDict=None, archs=None):

    # Benchmarking operates on a single arch at a time. Resolve the per-base
    # dir from the arch the caller already holds (archs, else gfxName) via the
    # same prescription used to write it; an unknown arch is a hard error, not
    # a filesystem guess.
    if archs:
        libraryPath = libraryDir(libraryRootPath, archs[0])
    elif gfxName:
        libraryPath = libraryDir(libraryRootPath, gfxName)
    else:
        raise RuntimeError(
            "CreateBenchmarkClientParametersForSizes: arch is required; "
            "pass archs=[...] or a non-empty gfxName"
        )
    libraryFiles = [os.path.join(str(libraryPath), f) for f in os.listdir(libraryPath)]
    codeObjectFiles = [f for f in libraryFiles if f.endswith("co")]

    if problemTypeDict:
      problemType = ContractionsProblemType.FromOriginalState(problemTypeDict)
    else:
      # if the we can library contains meta data then we can get the problem type this data
      metaDataFilePath = os.path.join(libraryPath, "metadata.yaml")
      if not os.path.exists(metaDataFilePath):
        printExit ("meta data file %s does not exist" % metaDataFilePath)
      metaData = LibraryIO.read(metaDataFilePath)
      problemTypeDict = metaData["ProblemType"]
      problemType = ContractionsProblemType.FromOriginalState(problemTypeDict)

    libraryExt = ".yaml" if globalParameters["LibraryFormat"] == "yaml" else ".dat"
    libraryFile = str(libraryPath / ("TensileLibrary" + libraryExt))
    writeClientConfigIni(True, problemSizes, "", "", "", "", "", problemType, libraryRootPath, codeObjectFiles, dataFilePath, configFile, deviceId, gfxName, libraryFile=libraryFile)

def getClientExecutablePath():
  clientExe = globalParameters.get("PrebuiltClient")

  if not os.path.isfile(clientExe):
    raise FileNotFoundError(
        f"TensileLite client executable not found at '{clientExe}'.\n"
        "Please ensure the client is built or provide a valid path using the --prebuilt-client flag.\n"
        "To build, run: `invoke build-client` (you may need to `pip3 install invoke` first).\n"
        "For custom cmake build instructions, please refer to the README in next-cmake."
    )
  return clientExe
