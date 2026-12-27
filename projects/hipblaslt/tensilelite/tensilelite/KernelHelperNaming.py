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

from .ExecutionPolicy import isStreamK

from copy import deepcopy
from enum import IntEnum

from .Common.GlobalParameters import internalParameters
from .KernelWriterBetaOnly import KernelWriterBetaOnly
from .KernelWriterConversion import KernelWriterConversion
from .KernelWriterActivationEnumHeader import KernelWriterActivationEnumHeader
from .KernelWriterActivationFunction import KernelWriterActivationFunction
from .KernelWriterReduction import KernelWriterReduction
from .KernelWriterCommWait import KernelWriterCommWait
from .Activation import ActivationType


class KernelHelperEnum(IntEnum):
    BetaOnly = 0
    Conversion = 1
    ActivationEnumHeader = 2
    ActivationFunction = 3
    Reduction = 4
    All = 5
    CommWait = 6


def conversionKernelNames(solution):
  # need to check that the fields mutated in the the init function aren't used in the naming function
  # e.g. usebias got set to zero if gradient which changes behavior of name function.
  conversionKernelNames = []
  if solution["ProblemType"]["DataType"].isLowPrecisionComplex():
    # CH/CBF support only GSU=1 and never launch an output reduction helper.
    return conversionKernelNames
  loadVectorWidth = [1, 2] if solution["ProblemType"]["DataType"].isDouble() else [1, 2, 4]
  gsuList = [internalParameters["GlobalSplitUPGR"]]
  if solution["GlobalSplitUAlgorithm"] == "AtomicDest":
    # The GSU slices already produced the final D in place.
    return conversionKernelNames
  if solution["GlobalSplitUAlgorithm"] == "SingleBuffer":
    gsuList = [1]
  elif solution["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel":
    return
  gateList = solution["ProblemType"]["GateResidualDataTypeList"] if solution["ProblemType"]["UseGateResidual"] else [None]
  for vw in loadVectorWidth:
    # for _ in gsuList: I don't think this does anything
    if solution["ProblemType"]["UseBias"]:
      typeList = solution["ProblemType"]["BiasDataTypeList"]
      if solution["ProblemType"]["Gradient"]:
      #  # If gradient + bias D, generates a normal GSU kernel for bias D = nullptr case
        for gtype in gateList:
          conversionKernelNames.append(KernelWriterConversion.kernelName(solution, vw, gateType=gtype))
      for btype in typeList:
        for gtype in gateList:
          conversionKernelNames.append(KernelWriterConversion.kernelName(solution, vw, btype, gateType=gtype))
    else:
      for gtype in gateList:
        conversionKernelNames.append(KernelWriterConversion.kernelName(solution, vw, gateType=gtype))
  return conversionKernelNames if conversionKernelNames else []


def activationEnumHeaderNames(solution):
  activationEnumHeaderNames = []
  if solution["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
    activationEnumHeaderNames.append(KernelWriterActivationEnumHeader.kernelName(solution))
  return activationEnumHeaderNames


def activationFunctionNames(solution):
  activationFunctionNames = []
  if solution["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all'] or \
     ActivationType(solution["ProblemType"]["ActivationType"]).isSingleActivation():
    activationFunctionNames.append(KernelWriterActivationFunction.kernelName(solution))
  return activationFunctionNames


def reductionKernelNames(solution):
  reductionKernelNames = []
  if solution["ProblemType"]["Gradient"] and solution["ProblemType"]["UseBias"]:
    for btype in solution["ProblemType"]["BiasDataTypeList"]:
      reductionKernelNames.append(KernelWriterReduction.kernelName(solution, btype))
  return reductionKernelNames


def betaOnlyKernelNames(solution):
  betaOnlyKernelNames = []
  if (solution["GlobalSplitU"] > 1 or solution["GlobalSplitU"] == -1) or (isStreamK(solution) and solution["StreamKAtomic"] == 1):
    if solution["ProblemType"]["UseBias"]:
      for btype in solution["ProblemType"]["BiasDataTypeList"]:
        betaOnlyKernelNames.append(KernelWriterBetaOnly.kernelName(solution, btype))
    else:
      betaOnlyKernelNames.append(KernelWriterBetaOnly.kernelName(solution))
  return betaOnlyKernelNames


def commWaitKernelNames(solution):
  if solution["ProblemType"]["FusedA2A"] == "GemmA2A":
    return [KernelWriterCommWait.kernelName()]
  return []


def kernelObjectNameCallables():
    return [(KernelHelperEnum.Conversion, conversionKernelNames),
            (KernelHelperEnum.ActivationEnumHeader, activationEnumHeaderNames),
            (KernelHelperEnum.ActivationFunction, activationFunctionNames),
            (KernelHelperEnum.Reduction, reductionKernelNames),
            (KernelHelperEnum.BetaOnly, betaOnlyKernelNames),
            (KernelHelperEnum.CommWait, commWaitKernelNames)]


def initHelperKernelObjects(solution, kernelHelperType, cxxCompiler, isaInfoMap):
    if kernelHelperType not in KernelHelperEnum:
        raise Exception("Failed to find kernel helper type.")
    result = []
    if kernelHelperType == KernelHelperEnum.BetaOnly or kernelHelperType == KernelHelperEnum.All:
        result.extend(initBetaOnlyKernelObjects(solution))
    if kernelHelperType == KernelHelperEnum.Conversion or kernelHelperType == KernelHelperEnum.All:
        result.extend(initConversionKernelObjects(solution, isaInfoMap))
    if kernelHelperType == KernelHelperEnum.ActivationEnumHeader or kernelHelperType == KernelHelperEnum.All:
        result.extend(initActivationEnumHeaderObjects(solution))
    if kernelHelperType == KernelHelperEnum.ActivationFunction or kernelHelperType == KernelHelperEnum.All:
        result.extend(initActivationFunctionObjects(solution, cxxCompiler, isaInfoMap))
    if kernelHelperType == KernelHelperEnum.Reduction or kernelHelperType == KernelHelperEnum.All:
        result.extend(initReductionKernelObjects(solution))
    if kernelHelperType == KernelHelperEnum.CommWait or kernelHelperType == KernelHelperEnum.All:
        result.extend(initCommWaitKernelObjects(solution))
    sortByEnum = lambda x: ("Enum" in x.getKernelName(), result.index(x))
    return sorted(result, key=sortByEnum, reverse=True) # Ensure that we write Enum kernel helpers are first in list


# Every solution field initHelperKernelObjects reads, directly or through isStreamK
# (TileProcessingStrategy ... StreamKForceDPOnly). HelperKernelObjectsMemo keys on them, so a
# field read by the init* functions below must be listed here (test_KernelHelperNaming_memo.py
# checks it).
HELPER_KERNEL_SOLUTION_FIELDS = ("ProblemType", "GlobalSplitU", "GlobalSplitUAlgorithm",
                                 "StreamKAtomic", "_GlobalAccumulation", "AdaptiveGemmGSUA",
                                 "ActivationFused", "BespokeNarrowing", "WavefrontSize", "ISA",
                                 "TileProcessingStrategy", "WorkAssignment", "_PersistentLoop",
                                 "StreamK", "StreamKForceDPOnly")


class HelperKernelObjectsMemo:
    """initHelperKernelObjects for a fixed kernelHelperType, cxxCompiler and isaInfoMap, run
    once per distinct helper input.

    Solutions that agree on HELPER_KERNEL_SOLUTION_FIELDS (and on the global
    internalParameters["GlobalSplitUPGR"]) get the same helper objects, so the objects are
    built for the first such solution and the same list is returned for the others. Scope an
    instance to one set of solutions (e.g. one benchmark step): it keeps every distinct
    ProblemType and helper list it has built.

    Keep each ProblemType, the fixed compiler/capability context, and the returned helper
    lists and objects unchanged while querying the memo. It retains live ProblemType
    references and shares cached helpers; in-place mutation can leave stale cache entries
    or change the helpers returned by later lookups.
    """

    _absent = object()

    def __init__(self, kernelHelperType, cxxCompiler, isaInfoMap):
        self.kernelHelperType = kernelHelperType
        self.cxxCompiler = cxxCompiler
        self.isaInfoMap = isaInfoMap
        self._problemTypes = []
        self._objects = {}

    def _problemTypeIndex(self, problemType):
        # ProblemType is not cheaply hashable: key on its index in a list of distinct ones
        # (a step normally has one).
        for index, seen in enumerate(self._problemTypes):
            if seen is problemType or seen == problemType:
                return index
        self._problemTypes.append(problemType)
        return len(self._problemTypes) - 1

    def _key(self, solution):
        key = [internalParameters["GlobalSplitUPGR"]]
        for field in HELPER_KERNEL_SOLUTION_FIELDS:
            value = solution[field] if field in solution else self._absent
            if field == "ProblemType":
                value = self._problemTypeIndex(value)
            elif isinstance(value, list):
                value = tuple(value)
            key.append(value)
        return tuple(key)

    def __call__(self, solution):
        key = self._key(solution)
        objects = self._objects.get(key)
        if objects is None:
            objects = initHelperKernelObjects(solution, self.kernelHelperType, self.cxxCompiler,
                                              self.isaInfoMap)
            self._objects[key] = objects
        return objects


def initBetaOnlyKernelObjects(solution):
  betaOnlyKernelObjects = []
  if (solution["GlobalSplitU"] > 1 or solution["GlobalSplitU"] == -1) or (isStreamK(solution) and solution["StreamKAtomic"] == 1):
    if solution["ProblemType"]["UseBias"]:
      for btype in solution["ProblemType"]["BiasDataTypeList"]:
        state = {}
        state["ProblemType"] = deepcopy(solution["ProblemType"])
        state["ProblemType"]["GroupedGemm"] = False
        state["ProblemType"]["BiasDataTypeList"] = []
        state["ProblemType"]["BiasDataType"] = deepcopy(btype)
        state["KernelLanguage"] = "Source"
        state["_GlobalAccumulation"] = solution["_GlobalAccumulation"]
        betaOnlyKernelObjects.append(KernelWriterBetaOnly(state))
    else:
      state = {}
      state["ProblemType"] = deepcopy(solution["ProblemType"])
      state["ProblemType"]["GroupedGemm"] = False
      state["KernelLanguage"] = "Source"
      state["_GlobalAccumulation"] = solution["_GlobalAccumulation"]
      betaOnlyKernelObjects.append(KernelWriterBetaOnly(state))
  return betaOnlyKernelObjects


def initConversionKernelObjects(solution, isaInfoMap):
  conversionKernelObjects = []
  if solution["ProblemType"]["DataType"].isLowPrecisionComplex():
    return conversionKernelObjects
  loadVectorWidth = [1] if solution["ProblemType"]["DataType"].numBytes() > 8 else \
    [1, 2] if solution["ProblemType"]["DataType"].numBytes() > 4 else [1, 2, 4]
  genPGRPostKernels = True
  gsuList = [internalParameters["GlobalSplitUPGR"]]
  if solution["GlobalSplitUAlgorithm"] == "AtomicDest":
    # The GSU slices already produced the final D in place.
    return conversionKernelObjects
  if solution["GlobalSplitUAlgorithm"] == "SingleBuffer":
    genPGRPostKernels = False
    gsuList = [1]
  elif solution["GlobalSplitUAlgorithm"] == "MultipleBufferSingleKernel" and solution["AdaptiveGemmGSUA"] == 0:
    return conversionKernelObjects
  gateList = solution["ProblemType"]["GateResidualDataTypeList"] if solution["ProblemType"]["UseGateResidual"] else [None]
  def appendConversionKernel(state, vw):
    # The beta-free conversion body is selected only for BespokeNarrowing solutions.
    state["BespokeNarrowing"] = solution.get("BespokeNarrowing", False)
    for gtype in gateList:
      if len(gateList) > 1:
        gstate = deepcopy(state)
        gstate["ProblemType"]["GateResidualDataTypeList"] = [gtype]
      else:
        gstate = state
      conversionKernelObjects.append(KernelWriterConversion(gstate, vw, isaInfoMap))
  for vw in loadVectorWidth:
    for globalSplitU in gsuList:
      unrollOnly = False if globalSplitU == internalParameters["GlobalSplitUPGR"] else True
      if solution["ProblemType"]["UseBias"]:
        typeList = solution["ProblemType"]["BiasDataTypeList"]
        if solution["ProblemType"]["Gradient"]:
          # If gradient + bias D, generates a normal GSU kernel for bias D = nullptr case
          state = {}
          state["ProblemType"] = deepcopy(solution["ProblemType"])
          state["ProblemType"]["GroupedGemm"] = False
          state["ProblemType"]["UseBias"] = 0
          state["GenPGRPostKernels"] = genPGRPostKernels
          state["KernelLanguage"] = "Source"
          state["GlobalSplitU"] = globalSplitU
          state["UnrollOnly"] = unrollOnly
          state["_GlobalAccumulation"] = solution["_GlobalAccumulation"]
          state["ActivationFused"] = solution["ActivationFused"]
          appendConversionKernel(state, vw)
        for btype in typeList:
          state = {}
          state["ProblemType"] = deepcopy(solution["ProblemType"])
          state["ProblemType"]["GroupedGemm"] = False
          state["ProblemType"]["BiasDataTypeList"] = []
          state["ProblemType"]["BiasDataType"] = deepcopy(btype)
          state["GenPGRPostKernels"] = genPGRPostKernels
          state["KernelLanguage"] = "Source"
          state["GlobalSplitU"] = globalSplitU
          state["UnrollOnly"] = unrollOnly
          state["_GlobalAccumulation"] = solution["_GlobalAccumulation"]
          state["ActivationFused"] = solution["ActivationFused"]
          appendConversionKernel(state, vw)
      else:
        state = {}
        state["ProblemType"] = deepcopy(solution["ProblemType"])
        state["ProblemType"]["GroupedGemm"] = False
        state["GenPGRPostKernels"] = genPGRPostKernels
        state["KernelLanguage"] = "Source"
        state["GlobalSplitU"] = globalSplitU
        state["UnrollOnly"] = unrollOnly
        state["_GlobalAccumulation"] = solution["_GlobalAccumulation"]
        state["ActivationFused"] = solution["ActivationFused"]
        appendConversionKernel(state, vw)
  return conversionKernelObjects


def initActivationEnumHeaderObjects(solution):
  activationEnumHeaderObjects = []
  if solution["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
    state = {}
    state["ProblemType"] = deepcopy(solution["ProblemType"])
    state["ProblemType"]["GroupedGemm"] = False
    state["KernelLanguage"] = "Source"
    activationEnumHeaderObjects.append(KernelWriterActivationEnumHeader(state))
  return activationEnumHeaderObjects


def initActivationFunctionObjects(solution, cxxCompiler, isaInfoMap):
  activationFunctionObjects = []
  # The conversion (GSU / Stream-K reduction) kernel calls this function, so a single
  # activation needs it too.
  if solution["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all'] or \
     ActivationType(solution["ProblemType"]["ActivationType"]).isSingleActivation():
    state = {}
    state["ProblemType"] = deepcopy(solution["ProblemType"])
    state["ProblemType"]["GroupedGemm"] = False
    state["KernelLanguage"] = "Source"
    state["Kernel"] = {"WavefrontSize": solution["WavefrontSize"], "ISA": tuple(solution["ISA"])}
    activationFunctionObjects.append(KernelWriterActivationFunction(state, cxxCompiler, list(isaInfoMap.keys())))
  return activationFunctionObjects


def initReductionKernelObjects(solution):
  reductionKernelObjects = []
  if solution["ProblemType"]["Gradient"] and solution["ProblemType"]["UseBias"]:
    for btype in solution["ProblemType"]["BiasDataTypeList"]:
      state = {}
      state["ProblemType"] = deepcopy(solution["ProblemType"])
      state["ProblemType"]["GroupedGemm"] = False
      state["ProblemType"]["BiasDataTypeList"] = []
      state["ProblemType"]["BiasDataType"] = deepcopy(btype)
      reductionKernelObjects.append(KernelWriterReduction(state))
  return reductionKernelObjects


def initCommWaitKernelObjects(solution):
  if solution["ProblemType"]["FusedA2A"] != "GemmA2A":
    return []
  return [KernelWriterCommWait()]
