################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

from copy import deepcopy
from typing import List

from rocisa import rocIsa

from .Activation import ActivationInline, ActivationType
from .Common.Architectures import archMacroNames, IsaVersion
from .KernelWriterBase import KernelWriterBase

class KernelWriterActivationFunction(KernelWriterBase):

  # The activation device functions, called by the conversion kernels.
  sharedHeader = True

  def __init__(self, state, cxxCompiler: str, supportedISA: List[IsaVersion]):
    super().__init__()
    self.cxxCompiler = cxxCompiler
    self.state["ProblemType"] = deepcopy(state["ProblemType"])
    self.state["Kernel"] = state["Kernel"]

    self.actGradientPrefix = ""
    self.actExportType =  ActivationType.Export.NORMAL
    if self.state["ProblemType"]["Gradient"]:
      self.actGradientPrefix = "Gradient"
      self.actExportType = ActivationType.Export.GRADONLY

    self.enumName = "Tensile::%sActivationType_%s"%(self.actGradientPrefix, \
                                                    self.state["ProblemType"]["ActivationComputeDataType"])

    self.supportedArchs = supportedISA

    # derive parameter
    self.language = "HIP"
    self.kernelName = self.getKernelName()

  def keys(self):
    return self.getKernelName()

  @staticmethod
  def kernelName(solution):
    state = solution._state if hasattr(solution, "_state") else solution.state
    actGradientPrefix = "Gradient" if state["ProblemType"]["Gradient"] else ""
    gaurdStr = "NG" if state["ProblemType"]["ActivationNoGuard"] else ""
    return "Tensile%sActivation%s_%s_%s"%(actGradientPrefix, \
                                          gaurdStr, \
                                          state["ProblemType"]["ActivationComputeDataType"].toChar(), \
                                          state["ProblemType"]["ActivationType"])

  def getKernelName(self):
    return KernelWriterActivationFunction.kernelName(self)

  @staticmethod
  def functionName(problemType):
    # 'all' and 'hipblaslt_all' share one overloaded name. A single activation gets its own
    # name, so two single-activation headers with the same signature do not clash in Kernels.h.
    gaurdStr = "NG" if problemType["ActivationNoGuard"] else ""
    if problemType["ActivationType"] in ['all', 'hipblaslt_all']:
      return "activation%s"%gaurdStr
    return "activation%s_%s"%(gaurdStr, str(problemType["ActivationType"]))

  def getSourceFileString(self):
    fileString = "// This is a dummy file."
    return (0, fileString)

  def functionSignature(self):
    kStr = ""

    ptrStr = self.state["ProblemType"]["ActivationComputeDataType"].toDevice("HIP")
    names = ""
    if self.state["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
      names += ",\n"
      names += "  %s const activationType"%self.enumName
    for name in self.state["ProblemType"]["ActivationType"].getAdditionalArgStringList(False):
      names += ",\n"
      names += "  %s const %s"%(ptrStr, name)
    changeLine = "\n  " if names else ""
    kStr += "__device__ inline %s %s(%s%s value%s)\n{\n"%(ptrStr, KernelWriterActivationFunction.functionName(self.state["ProblemType"]), changeLine, ptrStr, names)
    return kStr

  def getInlineAsm(self, activation: ActivationInline, spaces: int, activationType: str):
    activationStrList = []

    isa = tuple(self.state["Kernel"]["ISA"])
    tf  = rocIsa.getInstance()
    if not tf.isInit():
      tf.init(isa, self.cxxCompiler)
    tf.setKernel(isa, self.state["Kernel"]["WavefrontSize"])

    for arch in self.supportedArchs:
      tf.init(arch, self.cxxCompiler)
      tf.setKernel(arch, self.state["Kernel"]["WavefrontSize"])
      activationStrList.append(activation.generateInlineAssemblyBody(spaces, activationType))

    # fromkeys, not set: this order becomes the order of the #if/#elif arch
    # guards emitted into Kernels.h, and set order is a salted string hash.
    activationStrSetList = list(dict.fromkeys(activationStrList))
    # Return if all codes are the same.
    if len(activationStrSetList) == 1:
      return activationStrList[0]

    # Categorize them.
    cateArch = [[] for _ in range(len(activationStrSetList))]
    for idx, actStr in enumerate(activationStrList):
      for i, actSetStr in enumerate(activationStrSetList):
        if actStr == actSetStr:
          cateArch[i].append(tuple(self.supportedArchs[idx]))
          break

    # create marcos
    defineStr = []
    macroStr = "#if"
    for archList in cateArch:
      macros = [m for arch in archList for m in archMacroNames(arch)]
      cond = "|| ".join("defined(%s)"%m for m in macros)
      defStr = "%s %s\n"%(macroStr, cond)
      defineStr.append(defStr)
      macroStr = "#elif"

    kStr = ""
    # Insert activation inline codes to fileString
    for i, defStr in enumerate(defineStr):
      kStr += defStr
      kStr += activationStrSetList[i]
    kStr += "#endif\n"
    return kStr

  def getHeaderFileString(self):
    if self.state["ProblemType"]["ActivationType"] == 'none':
      return fileString

    isa = tuple(self.state["Kernel"]["ISA"])
    tf  = rocIsa.getInstance()
    tf.init(isa, self.cxxCompiler)
    tf.setKernel(isa, self.state["Kernel"]["WavefrontSize"])

    activationCDataType = self.state["ProblemType"]["ActivationComputeDataType"]
    activationType = self.state["ProblemType"]["ActivationType"]
    tf.setKernel(tuple(self.state["Kernel"]["ISA"]), self.state["Kernel"]["WavefrontSize"])
    activation = ActivationInline(activationCDataType, not self.state["ProblemType"]["ActivationNoGuard"])

    fileString = "" # CHeader
    fileString += "#pragma clang diagnostic push\n"
    fileString += "#pragma clang diagnostic ignored \"-Winline-asm\"\n"
    fileString += self.functionSignature()
    if activationType in ['all', 'hipblaslt_all']:
      supportedBy = ActivationType.SupportedBy.ALL if activationType == 'all' else ActivationType.SupportedBy.HIPBLASLT
      for index, enumStr in enumerate(ActivationType.getEnumStrList(activationCDataType, \
                                                                    supportedBy, \
                                                                    includeNone=False, \
                                                                    exportType=self.actExportType)):
        if index == 0:
          fileString += "  if (activationType == %s::%s) {\n"%(self.enumName, ActivationType(enumStr).toEnum())
        else:
          fileString += "  else if (activationType == %s::%s) {\n"%(self.enumName, ActivationType(enumStr).toEnum())
        fileString += self.getInlineAsm(activation, 4, enumStr)
        fileString += "  }"
      fileString += "\n"
    else:
      fileString += self.getInlineAsm(activation, 2, self.state["ProblemType"]["ActivationType"])
    fileString += "  return value;\n"
    fileString += "}\n"
    fileString += "#pragma clang diagnostic pop\n"

    return fileString
