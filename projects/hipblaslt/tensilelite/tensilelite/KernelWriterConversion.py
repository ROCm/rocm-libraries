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

from typing import Dict
from copy import deepcopy

from .KernelWriterBase import KernelWriterBase

from .Common.Architectures import archMacroNames
from .Common import INDEX_CHARS, IsaInfo
from .Common.DataType import DataType
from .Common.ScaleAlphaVec import scaleAlphaSupportsDeviceScalar, scaleAlphaVectorMode

# ContractionSolution::outputConversionKernelName appends the same suffix when sizeMapping.tdmStoreInst is set.
TDM_STORE_INST_SUFFIX = "_TDMStoreInst"
# Words of the TDM descriptor the PostGSU kernel builds, as written into its HIP source: the mask of the global address
# bits 32-56 in group0 word 3, and its type field, bits 30-31, set to 2 (image).
TDM_ADDRESS_HI_MASK = "0x1FFFFFFu"
TDM_TYPE_IMAGE = "(2u << 30)"


def tdmStoreInstOn(state):
  """Whether a solution state sets TDMStoreInst; a state without it has the switch off."""
  return state.get("TDMStoreInst", False)


def tdmDataUnits(bpe):
  """The TDM data_size units of an element of bpe bytes: data_size is at most 8 bytes, so a 16-byte element is two."""
  return bpe // min(bpe, 8)


def tdmDataSizeCode(bpe):
  """The data_size field of a TDM descriptor for elements of bpe bytes: log2 of the bytes of one data_size unit."""
  return {1: 0, 2: 1, 4: 2, 8: 3}[min(bpe, 8)]


# generateOutputConversionCall and calculateConversionCallWorkGroupItems launch 256 threads per workgroup.
POSTGSU_WORKGROUP_SIZE = 256

class KernelWriterConversion(KernelWriterBase):

  def __init__(self, state, load_vw, isaInfoMap: Dict[str, IsaInfo]):
    super().__init__()

    self.state["ProblemType"] = deepcopy(state["ProblemType"])
    self.state["GenPGRPostKernels"] = state["GenPGRPostKernels"]
    self.state["_GlobalAccumulation"] = state["_GlobalAccumulation"]
    self.state["ActivationFused"] = state["ActivationFused"]
    self.state["GlobalSplitU"] = state["GlobalSplitU"]

    self.state["UnrollOnly"] = state["UnrollOnly"]
    self.state["TDMStoreInst"] = tdmStoreInstOn(state)

    self.actGradientPrefix = ""
    if self.state["ProblemType"]["Gradient"]:
      self.actGradientPrefix = "Gradient"
    self.gaurdStr = "NG" if self.state["ProblemType"]["ActivationNoGuard"] else ""

    # setup load vector width
    self.num_elements_load = load_vw

    # derive parameter
    self.language = "HIP"
    self.kernelName = self.getKernelName()
    self.isaInfoMap = isaInfoMap
    self.datatype = self.state["ProblemType"]["ComputeDataType"].toDevice(self.language)
    self.int32Str = DataType('int32').toDevice(self.language)
    if self.state["ProblemType"]["DataType"].isInt8() and self.state["ProblemType"]["ComputeDataType"].isSingle() and self.state["ProblemType"]["HighPrecisionAccumulate"]:
      self.datatype = self.int32Str

    # determine chars for fast access
    self.indexChars = []
    for i in range(0, len(INDEX_CHARS)):
      self.indexChars.append(INDEX_CHARS[i])
    self.indexChars[self.state["ProblemType"]["Index0"]] = "0" + self.indexChars[self.state["ProblemType"]["Index0"]]
    self.indexChars[self.state["ProblemType"]["Index1"]] = "1" + self.indexChars[self.state["ProblemType"]["Index1"]]
    self.tileChar0 = self.indexChars[self.state["ProblemType"]["Index0"]]
    self.tileChar1 = self.indexChars[self.state["ProblemType"]["Index1"]]

    self.gsuKernels = [self.state["GlobalSplitU"]]
    if self.state["GenPGRPostKernels"]:
      pgrgsu = int(self.state["GlobalSplitU"] / 2)
      while pgrgsu > 1:
        self.gsuKernels.append(pgrgsu)
        pgrgsu = int(pgrgsu / 2)

  def deviceScalarAlphaEnabled(self):
    return scaleAlphaSupportsDeviceScalar(self.state["ProblemType"]["UseScaleAlphaVec"])

  def groupedGemmModes(self):
    """Both variants use a distinct DSA ABI when scalar support is enabled."""
    return [True, False]

  @staticmethod
  def _f8MacroFor(dataType):
    """HIP_FP8_TYPE_* macro required for dataType's device-side conversions, or None."""
    if dataType is None:
      return None
    if dataType.isFloat8() or dataType.isBFloat8():
      return "HIP_FP8_TYPE_OCP"
    if dataType.isFloat8_fnuz() or dataType.isBFloat8_fnuz():
      return "HIP_FP8_TYPE_FNUZ"
    return None

  def f8MacroGuard(self, gateDataType=None):
    """(start, end) guards covering both the dest type and the gate-residual type."""
    macros = {self._f8MacroFor(self.state["ProblemType"]["DestDataType"]),
              self._f8MacroFor(gateDataType)} - {None}
    if not macros:
      return "", ""
    return "\n#if " + " && ".join(sorted(macros)) + "\n", "\n#endif // F8 macro guard\n"

  def functionArgument(self):
    kStr = ""

    # argument structure start
    kStr += self.endLine
    kStr += "struct __attribute__((__packed__)) argument_%s" % ( self.kernelName )
    kStr += "{" + self.endLine

    # pointers
    ptrStr = self.state["ProblemType"]["DestDataType"].toDevice(self.language)
    ptrStr += '' if self.state["ProblemType"]["StridedBatched"] else '*'
    bStr = '' if self.state["ProblemType"]["StridedBatched"] else 'Batch'

    if self.state["ProblemType"]["UseE"]:
      ptrCStr = self.state["ProblemType"]["DataTypeE"].toDevice(self.language)
      ptrCStr += '' if self.state["ProblemType"]["StridedBatched"] else '*'
      kStr += "  " + ptrCStr + " * " + bStr + "E;" + self.endLine
    kStr += "  " + ptrStr + " * " + bStr + "D;" + self.endLine
    kStr += "  " + self.datatype + " * W;" + self.endLine
    kStr += "  " + ptrStr + " * " + bStr + "C;" + self.endLine

    # bias
    if self.state["ProblemType"]["UseBias"]:
      if (not self.state["ProblemType"]["Gradient"]):
        biasPtrStr = self.state["ProblemType"]["BiasDataType"].toDevice(self.language)
        kStr += "  " + biasPtrStr + " * " + "Bias;" + self.endLine
      elif self.state["ProblemType"]["Gradient"] and (self.state["ProblemType"]["BiasSrc"] == "A" or self.state["ProblemType"]["BiasSrc"] == "B"):
        biasPtrStr = self.state["ProblemType"]["BiasDataType"].toDevice(self.language)
        kStr += "  " + biasPtrStr + "* " + "Bias;" + self.endLine

    # ScaleAB
    if self.state["ProblemType"]["UseScaleAB"]:
      scalePtrStr = self.state["ProblemType"]["ComputeDataType"].toDevice(self.language)
      kStr += "  " + scalePtrStr + " * " + "ScaleA;" + self.endLine
      kStr += "  " + scalePtrStr + " * " + "ScaleB;" + self.endLine

    # ScaleCD
    if self.state["ProblemType"]["UseScaleCD"]:
      scalePtrStr = self.state["ProblemType"]["ComputeDataType"].toDevice(self.language)
      kStr += "  " + scalePtrStr + " * " + "ScaleC;" + self.endLine
      kStr += "  " + scalePtrStr + " * " + "ScaleD;" + self.endLine

    enableFactorDim = False
    # interface: ScaleAlphaVec GSU>1 GSUA "MUL"
    if self.state["ProblemType"]["UseScaleAlphaVec"]:
      scaleAlphaVecPtrStr = self.state["ProblemType"]["ComputeDataType"].toDevice(self.language)
      kStr += "  " + scaleAlphaVecPtrStr + " * " + "ScaleAlphaVec;" + self.endLine
      if scaleAlphaVectorMode(self.state["ProblemType"]["UseScaleAlphaVec"]) == 3:
        enableFactorDim = True

    if self.state["ProblemType"]["UseGateResidual"]:
      gatePtrStr = self.state["ProblemType"]["GateResidualDataTypeList"][0].toDevice(self.language)
      kStr += "  " + gatePtrStr + " * " + "Gate;" + self.endLine

    # alpha & beta
    kStr += "  %s alpha;%s" % (self.state["ProblemType"]["ComputeDataType"].toDevice(self.language), self.endLine)
    kStr += "  %s beta;%s" % (self.state["ProblemType"]["ComputeDataType"].toDevice(self.language), self.endLine)
    if self.state["ProblemType"]["UseScaleAlphaVec"] and self.deviceScalarAlphaEnabled():
      kStr += "  unsigned int deviceScalarAlpha;%s" % (self.endLine)

    # activation
    activationCDataType = self.state["ProblemType"]["ActivationComputeDataType"]
    enumName = "Tensile::%sActivationType_%s"%(self.actGradientPrefix, activationCDataType.toChar())
    if ((self.state["ProblemType"]["ActivationType"] != 'none') and self.state["ActivationFused"]):
      for name in self.state["ProblemType"]["ActivationType"].getAdditionalArgStringList():
        kStr += "  %s %s;%s" % (self.state["ProblemType"]["ActivationComputeDataType"].toDevice(self.language), name, self.endLine)
      if self.state["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
        kStr += "  %s activationType;%s" % (enumName, self.endLine)

    # strides
    firstStrideCD = 1
    if self.state["ProblemType"]["UseInitialStridesCD"]:
      firstStrideCD = 0
    lastStrideC = self.state["ProblemType"]["NumIndicesC"]
    if self.state["ProblemType"]["UseE"]:
      for i in range(firstStrideCD, lastStrideC):
        kStr += "  unsigned int strideE%s;%s" % (self.indexChars[i], self.endLine)
    for i in range(firstStrideCD, lastStrideC):
      kStr += "  unsigned int strideD%s;%s" % (self.indexChars[i], self.endLine)
    for i in range(firstStrideCD, lastStrideC):
      kStr += "  unsigned int strideW%s;%s" % (self.indexChars[i], self.endLine)
    for i in range(firstStrideCD, lastStrideC):
      kStr += "  unsigned int strideC%s;%s" % (self.indexChars[i], self.endLine)
    if self.state["ProblemType"]["UseGateResidual"]:
      for i in range(firstStrideCD, lastStrideC):
        kStr += "  unsigned int strideGate%s;%s" % (self.indexChars[i], self.endLine)

    if self.state["ProblemType"]["UseBias"] and \
        (not self.state["ProblemType"]["Gradient"] or \
          (self.state["ProblemType"]["Gradient"] and (self.state["ProblemType"]["BiasSrc"] == "A" or self.state["ProblemType"]["BiasSrc"] == "B"))):
      kStr += "  unsigned int strideBias;%s" % (self.endLine)
      if self.state["ProblemType"]["UseBias"] == 3:
        enableFactorDim = True

    # sizes
    for i in range(0, self.state["ProblemType"]["NumIndicesC"]):
      if i < (self.state["ProblemType"]["NumIndicesC"] - 1):
        kStr += "  unsigned int size%s;%s" % (self.indexChars[i], self.endLine)
      else:
        kStr += "  unsigned int size%s;%s" % (self.indexChars[i], self.endLine)
    kStr += "  unsigned int gsu;%s" % (self.endLine)

    if enableFactorDim:
      kStr += "  unsigned int factorDim;%s" % (self.endLine)

    # argument structure end
    kStr += "};" + self.endLine

    return kStr

  def functionSignature(self):
    kStr = ""

    # kernel name
    kStr += self.endLine
    kStr += "extern \"C\"\n"
    kStr += "__global__ "
    kStr += "void %s" % ( self.kernelName )
    kStr += "(" + self.endLine

    # kernel argument
    if self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  uint32_t* wiTablePtr, void* deviceUserArgsPtr, argument_%s* argsPtr, uint32_t gemm_count)" % ( self.kernelName ) + self.endLine
    else:
      # Additional argument batch_mode is added to distinguish between Strided Batch and General Batched GEMM
      # batch_mode will dictate how the GLOBAL_C and GLOBAL_D macros are defined and used in the kernel body
      # since the index calculation for Strided Batch and General Batch GEMM are different.
      # Also, batchOffsetD and batchOffsetC arguments added at the end.
      kStr += "  argument_%s arg, uint32_t batch_mode, uint32_t additionalPaddingPerBatch, int64_t batchOffsetD, int64_t batchOffsetC)" % ( self.kernelName ) + self.endLine

    return kStr


  def kernelBody(self):
    kStr = ""
    kStr += "{%s" % self.endLine
    problemType = self.state["ProblemType"]

    ########################################
    # defined initial strides
    firstStride = 0
    if problemType["UseInitialStridesCD"]:
      # no strides #defined
      lastStrideC = 0
      assert 0  # need to fix beta-clear routine to pass initial stride parms
    else:
      # #define initial stride
      kStr += "/* hard-coded initial strides */%s" % self.endLine
      lastStrideC = 1
    if self.state["ProblemType"]["UseE"]:
      for i in range(firstStride, lastStrideC):
        kStr += "#define strideE" + self.indexChars[i] + " 1" + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#define strideD" + self.indexChars[i] + " 1" + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#define strideW" + self.indexChars[i] + " 1" + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#define strideC" + self.indexChars[i] + " 1" + self.endLine
    if self.state["ProblemType"]["UseGateResidual"]:
      for i in range(firstStride, lastStrideC):
        kStr += "#define strideGate" + self.indexChars[i] + " 1" + self.endLine

    ########################################
    # GLOBAL_E()
    if self.state["ProblemType"]["UseE"]:
      kStr += "#define GLOBAL_E(IDX%s" % self.indexChars[0]
      for i in range(1, problemType["NumIndicesC"]):
        kStr += ", IDX%s" % self.indexChars[i]
      indexChar = self.indexChars[0]
      kStr += ") (( (IDX%s)*strideE%s" % (indexChar, indexChar)
      for i in range(1, problemType["NumIndicesC"]):
        indexChar = self.indexChars[i]
        kStr += " + (IDX%s)*arg.strideE%s" % (indexChar, indexChar)
      kStr += " ))" + self.endLine

    # GLOBAL_D()
    kStr += "#define GLOBAL_D(IDX%s" % self.indexChars[0]
    for i in range(1, problemType["NumIndicesC"]):
      kStr += ", IDX%s" % self.indexChars[i]
    indexChar = self.indexChars[0]
    kStr += ") (( (IDX%s)*strideD%s" % (indexChar, indexChar)
    for i in range(1, problemType["NumIndicesC"]):
      indexChar = self.indexChars[i]
      kStr += " + (IDX%s)*arg.strideD%s" % (indexChar, indexChar)
    kStr += " ))" + self.endLine

    # GLOBAL_W()
    kStr += "#define GLOBAL_W(IDX%s" % self.indexChars[0]
    for i in range(1, problemType["NumIndicesC"]):
      kStr += ", IDX%s" % self.indexChars[i]
    indexChar = self.indexChars[0]
    kStr += ") (( (IDX%s)*strideW%s" % (indexChar, indexChar)
    for i in range(1, problemType["NumIndicesC"]):
      indexChar = self.indexChars[i]
      kStr += " + (IDX%s)*arg.strideW%s" % (indexChar, indexChar)
    kStr += " ))" + self.endLine

    # GLOBAL_C()
    kStr += "#define GLOBAL_C(IDX%s" % self.indexChars[0]
    for i in range(1, problemType["NumIndicesC"]):
      kStr += ", IDX%s" % self.indexChars[i]
    indexChar = self.indexChars[0]
    kStr += ") (( (IDX%s)*strideC%s" % (indexChar, indexChar)
    for i in range(1, problemType["NumIndicesC"]):
      indexChar = self.indexChars[i]
      kStr += " + (IDX%s)*arg.strideC%s" % (indexChar, indexChar)
    kStr += " ))" + self.endLine

    # GLOBAL_GATE()
    if self.state["ProblemType"]["UseGateResidual"]:
      kStr += "#define GLOBAL_GATE(IDX%s" % self.indexChars[0]
      for i in range(1, problemType["NumIndicesC"]):
        kStr += ", IDX%s" % self.indexChars[i]
      indexChar = self.indexChars[0]
      kStr += ") (( (IDX%s)*strideGate%s" % (indexChar, indexChar)
      for i in range(1, problemType["NumIndicesC"]):
        indexChar = self.indexChars[i]
        kStr += " + (IDX%s)*arg.strideGate%s" % (indexChar, indexChar)
      kStr += " ))" + self.endLine

    # GLOBAL_BIAS()
    if self.state["ProblemType"]["UseBias"] and \
       (not self.state["ProblemType"]["Gradient"] or \
            (self.state["ProblemType"]["Gradient"] and (self.state["ProblemType"]["BiasSrc"] == "A" or self.state["ProblemType"]["BiasSrc"] == "B"))) \
       and self.state["ProblemType"]["NumIndicesC"] > 2:
      kStr += "#define GLOBAL_BIAS(IDX%s" % self.indexChars[0]
      kStr += ", IDX%s" % self.indexChars[2]
      indexChar = self.indexChars[0]
      kStr += ") (( (IDX%s)" % (indexChar)
      indexChar = self.indexChars[2]
      kStr += " + (IDX%s)*arg.strideBias" % (indexChar)
      kStr += " ))" + self.endLine

    self.num_dword_load = int(self.num_elements_load * self.state["ProblemType"]["ComputeDataType"].numBytes() / 4)
    self.num_dword_store = int(self.num_elements_load * self.state["ProblemType"]["DestDataType"].numBytes() / 4)
    if self.num_dword_store == 0:
      self.num_dword_store = self.num_elements_load * self.state["ProblemType"]["DestDataType"].numBytes() / 4
    if self.state["ProblemType"]["DataType"].numBytes() > 4:
      self.num_dword_load  = self.num_elements_load
    if self.state["ProblemType"]["DestDataType"].numBytes() > 4:
      self.num_dword_store = self.num_elements_load
    kStr += "#define NUM_ELEMENT_LOAD %d%s" % ( self.num_elements_load, self.endLine)
    kStr += "#define NUM_GSU %d%s" % (self.state["GlobalSplitU"], self.endLine)

    ########################################
    # multi buffers GSU: Accumulate all GSU buffer
    indexChar = self.indexChars[0]
    kStr += "  uint64_t id = %s(0);%s" % (self.getGlobalIdStr, self.endLine)

    ########################################
    # Grouped gemm: find index of gemm
    if self.state["ProblemType"]["GroupedGemm"]:
      kStr += self.endLine
      kStr += "  uint32_t left = 0;" + self.endLine
      kStr += "  uint32_t middle;" + self.endLine
      kStr += "  uint32_t right = gemm_count;" + self.endLine
      kStr += "  uint32_t wiMiddle, wiLeft;" + self.endLine
      kStr += "  uint32_t targetP1 = id + 1;" + self.endLine
      kStr += "  while(left < right)" + self.endLine
      kStr += "  {" + self.endLine
      kStr += "    middle = (left + right) / 2;" + self.endLine
      kStr += "    wiMiddle = wiTablePtr[middle];" + self.endLine
      kStr += "    if(wiMiddle < targetP1)" + self.endLine
      kStr += "    {" + self.endLine
      kStr += "      left = middle + 1;" + self.endLine
      kStr += "      wiLeft = wiMiddle;" + self.endLine
      kStr += "    }" + self.endLine
      kStr += "    else" + self.endLine
      kStr += "      right = middle;" + self.endLine
      kStr += "  }" + self.endLine
      kStr += "  id = id - wiLeft;"  + self.endLine

      # kStr += "  argument_%s arg = argsPtr[left-1];" % ( self.kernelName ) + self.endLine
      kStr += "  argument_%s arg;" % ( self.kernelName ) + self.endLine
      kStr += "  int loadsInBytes = 0;" + self.endLine
      kStr += "  for(; loadsInBytes + 16 <= sizeof(argument_%s); loadsInBytes += 16)" % ( self.kernelName ) + self.endLine
      kStr += "    s_buffer_load<float4, sizeof(float4)>(*((float4*) &arg + loadsInBytes/16), argsPtr+left-1, loadsInBytes);" + self.endLine
      kStr += "  for(; loadsInBytes + 8 <= sizeof(argument_%s); loadsInBytes += 8)" % ( self.kernelName ) + self.endLine
      kStr += "    s_buffer_load<float2, sizeof(float2)>(*((float2*) &arg + loadsInBytes/8), argsPtr+left-1, loadsInBytes);" + self.endLine
      kStr += "  for(; loadsInBytes + 4 <= sizeof(argument_%s); loadsInBytes += 4)" % ( self.kernelName ) + self.endLine
      kStr += "    s_buffer_load<float1, sizeof(float1)>(*((float1*) &arg + loadsInBytes/4), argsPtr+left-1, loadsInBytes);" + self.endLine

    ########################################
    # kernel start
    kStr += self.endLine
    # Declare batchIdx for indexing pointer arrays in general batched mode
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  uint64_t batchIdx = 0;%s" % self.endLine

    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0)" + self.endLine
      kStr += "  {" + self.endLine
    kStr += "  if (id*NUM_ELEMENT_LOAD >= (arg.size%s" % self.indexChars[0]
    for i in range(1, problemType["NumIndicesC"]):
      kStr += " * arg.size%s" % self.indexChars[i]
    kStr += "))%s" % self.endLine
    kStr += "    return;%s" % self.endLine
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  }" + self.endLine
      kStr += "  else" + self.endLine
      kStr += "  {" + self.endLine
      kStr += "    batchIdx = ((id*NUM_ELEMENT_LOAD) / (arg.size%s" % self.indexChars[0]
      for i in range(1, problemType["NumIndicesC"]-1):
        kStr += " * arg.size%s" % self.indexChars[i]
      kStr += " + additionalPaddingPerBatch));%s" % self.endLine
      kStr += "    if (id*NUM_ELEMENT_LOAD >= ((batchIdx+1) * (arg.size%s * arg.size%s)) + batchIdx * additionalPaddingPerBatch)%s" % (self.indexChars[0], self.indexChars[1], self.endLine)
      kStr += "      return;%s" % self.endLine
      kStr += "    if(batchIdx > 0)%s" % self.endLine
      kStr += "      id = id - (batchIdx * additionalPaddingPerBatch) / NUM_ELEMENT_LOAD;%s" % self.endLine
      kStr += "  }" + self.endLine

    kStr += self.endLine
    kStr += "  uint64_t id0"
    for i in range(1, problemType["NumIndicesC"]):
      kStr += ", id%d" % i
    kStr += ";%s" % self.endLine

    for i in range(0, problemType["NumIndicesC"]):
      if i == 0:
        kStr += "  id%d = (id %% (arg.size%s/NUM_ELEMENT_LOAD)) * NUM_ELEMENT_LOAD;%s" % (i, self.indexChars[i], self.endLine)
        kStr += "  id  = id / (arg.size%s/NUM_ELEMENT_LOAD);%s" % (self.indexChars[i], self.endLine)
      else:
        kStr += "  id%d = id %% arg.size%s;%s" % (i, self.indexChars[i], self.endLine)
        kStr += "  id  = id / arg.size%s;%s" % (self.indexChars[i], self.endLine)

    # Set batchIdx = id2 for strided batched mode (batch_mode == 0)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0) batchIdx = id2;%s" % self.endLine

    nonTileFreeIndices = []

    ########################################
    # apply batch
    if not self.state["ProblemType"]["StridedBatched"]:
      nonTileFreeIndices = list(range(0, self.state["ProblemType"]["NumIndicesC"]))
      nonTileFreeIndices.remove(self.state["ProblemType"]["Index0"])
      nonTileFreeIndices.remove(self.state["ProblemType"]["Index1"])

      kStr += self.endLine
      kStr += "  uint64_t wg = 0"
      batchStride = "1"
      for i in nonTileFreeIndices:
        kStr += " + id%d * %s " % (i, batchStride)
        batchStride += " * arg.size%s" % self.indexChars[i]
      kStr += ";" + self.endLine

      if self.state["ProblemType"]["UseE"]:
        ptrStr = self.state["ProblemType"]["DataTypeE"].toDevice(self.language)
        kStr += "  " + ptrStr + " * arg.E = arg.BatchE[wg];" + self.endLine
      ptrStr = self.state["ProblemType"]["DestDataType"].toDevice(self.language)
      kStr += "  " + ptrStr + " * arg.D = arg.BatchD[wg];" + self.endLine
      ptrStr = self.state["ProblemType"]["DestDataType"].toDevice(self.language)
      zeroStr = self.state["ProblemType"]["ComputeDataType"].zeroString(self.language, 1)
      kStr += "  " + ptrStr + f" const* arg.C = (arg.beta == {zeroStr}) ? nullptr : arg.BatchC[wg];" + self.endLine

    ########################################
    # D index
    kStr += self.endLine
    kStr += "%s idxD, idxC;" % self.uint64Str
    if self.state["ProblemType"]["UseGateResidual"]:
      kStr += "%s idxGate;" % self.uint64Str
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0)" + self.endLine
      kStr += "  {" + self.endLine
    kStr += "  idxD = GLOBAL_D( (%s)" % self.uint64Str
    for i in range(problemType["NumIndicesC"]):
      kStr += ', ' if i else ''
      kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
    kStr += ");%s" % (self.endLine)
    if self.state["ProblemType"]["UseGateResidual"]:
      kStr += "  idxGate = GLOBAL_GATE( (%s)" % self.uint64Str
      for i in range(problemType["NumIndicesC"]):
        kStr += ', ' if i else ''
        kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
      kStr += ");%s" % (self.endLine)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  }" + self.endLine
      kStr += "  else" + self.endLine
      kStr += "  {" + self.endLine
      kStr += "  idxD = GLOBAL_D( (%s)" % self.uint64Str
      for i in range(problemType["NumIndicesC"]-1):
        kStr += ', ' if i else ''
        kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
      kStr += ", 0);%s" % (self.endLine)
      if self.state["ProblemType"]["UseGateResidual"]:
        kStr += "  idxGate = GLOBAL_GATE( (%s)" % self.uint64Str
        for i in range(problemType["NumIndicesC"]-1):
          kStr += ', ' if i else ''
          kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
        kStr += ", 0);%s" % (self.endLine)
      kStr += "}" + self.endLine

    # W index
    kStr += "  %s idxW = GLOBAL_W( (%s)" % (self.uint64Str, self.uint64Str)
    for i in range(problemType["NumIndicesC"]):
      kStr += ', ' if i else ''
      kStr += 'id%d' % i
    kStr += ");%s" % (self.endLine)

    # C index
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0)" + self.endLine
      kStr += "  {" + self.endLine    
    kStr += "     idxC = GLOBAL_C( (%s)" % self.uint64Str
    for i in range(problemType["NumIndicesC"]):
      kStr += ', ' if i else ''
      kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
    kStr += ");%s" % (self.endLine)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  }" + self.endLine
      kStr += "  else" + self.endLine
      kStr += "  {" + self.endLine
      kStr += "     idxC = GLOBAL_C( (%s)" % self.uint64Str
      for i in range(problemType["NumIndicesC"]-1):
        kStr += ', ' if i else ''
        kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
      kStr += ", 0);%s" % (self.endLine)
      kStr += "  }" + self.endLine

    if self.state["ProblemType"]["UseBias"] and \
       (not self.state["ProblemType"]["Gradient"] or \
         (self.state["ProblemType"]["Gradient"] and (self.state["ProblemType"]["BiasSrc"] == "A" or self.state["ProblemType"]["BiasSrc"] == "B"))):

      id_str = "id0"
      if self.state["ProblemType"]["UseBias"] == 3:
        id_str = "idb"
        kStr += "  %s idb = ( arg.factorDim == 0 ? (%s)id0 : id1);%s" % (self.uint64Str, self.uint64Str, self.endLine)
      elif self.state["ProblemType"]["UseBias"] == 2:
        id_str = "id1"
      if problemType["NumIndicesC"] > 2:
        kStr += "  %s idxBias = GLOBAL_BIAS((%s)%s, id2);%s" % (self.uint64Str, self.uint64Str, id_str, self.endLine)
      else:
        kStr += "  %s idxBias = %s;%s" % (self.uint64Str, id_str, self.endLine)


    ########################################
    # multi buffers GSU: Accumulate all GSU buffer
    intermediateDataType = self.datatype
    if self.state["ProblemType"]["DataType"].isInt8() and self.state["ProblemType"]["ComputeDataType"].isSingle() and self.state["ProblemType"]["HighPrecisionAccumulate"]:
      intermediateDataType = self.state["ProblemType"]["ComputeDataType"].toDevice(self.language)

    destTypeStr = self.state["ProblemType"]["DestDataType"].toDevice(self.language)

    indexChar = self.indexChars[0]
    kStr += "  %s strideW = 1 + (arg.size%s - 1) * strideW%s" % (self.uint64Str, indexChar, indexChar)
    for i in range(1, problemType["NumIndicesC"]):
      indexChar = self.indexChars[i]
      kStr += " + (arg.size%s - 1) * arg.strideW%s" % (indexChar, indexChar)
    kStr += ";" + self.endLine
    kStr += "  %s strideWLimit = strideW * arg.gsu * sizeof(%s);"%(self.uint64Str, self.datatype) + self.endLine

    kStr += "  " + intermediateDataType + " accum[NUM_ELEMENT_LOAD] = {0};" + self.endLine
    kStr += "  " + destTypeStr + " result[NUM_ELEMENT_LOAD];" + self.endLine

    #Load scaleAB
    if self.state["ProblemType"]["UseScaleAB"] == "Scalar":
      kStr += "  " + intermediateDataType + " scaleA_data, scaleB_data;" + self.endLine
      kStr += "  " + "scaleA_data = arg.ScaleA == nullptr ? 1 : *(arg.ScaleA);" + self.endLine
      kStr += "  " + "scaleB_data = arg.ScaleB == nullptr ? 1 : *(arg.ScaleB);" + self.endLine

    #Load scaleCD
    if self.state["ProblemType"]["UseScaleCD"]:
      kStr += "  " + intermediateDataType + " scaleC_data, scaleD_data;" + self.endLine
      kStr += "  " + "scaleC_data = arg.ScaleC == nullptr ? 1 : *(arg.ScaleC);" + self.endLine
      kStr += "  " + "scaleD_data = arg.ScaleD == nullptr ? 1 : *(arg.ScaleD);" + self.endLine

    #TODO: workspace type is half precision
    if self.state["ProblemType"]["UseBias"] and self.state["ProblemType"]["Gradient"] and self.state["ProblemType"]["BiasSrc"] == "D":
      kStr += "  auto idxW_ori = idxW;%s"%self.endLine

    typeStr = "int" if self.state["ProblemType"]["DataType"].isInt8() or self.state["ProblemType"]["DataType"].isInt32() else ("double" if self.state["ProblemType"]["DataType"].isDouble() else "float")
    typeStr2 = "int16_t" if self.state["ProblemType"]["DestDataType"].isInt8() else ("tensile_half" if self.state["ProblemType"]["DestDataType"].isAnyFloat8() else "tensile_bfloat16")
    if self.state["ProblemType"]["DataType"].isComplex():
      loadTypeStr = "%s%s" % (self.datatype, "" if self.num_dword_load == 1 else self.num_dword_load)
      storeTypeStr = "%s%s" % (self.datatype, "" if self.num_dword_store == 1 else self.num_dword_store)
    else:
      loadTypeStr = "%s%s" % (typeStr, "" if self.num_dword_load == 1 else self.num_dword_load)
      storeTypeStr = "%s%s" % (typeStr, self.num_dword_store) if self.num_dword_store >= 1 else typeStr2 if self.num_dword_store == 0.5 else destTypeStr

    #Bias A/B
    if self.state["ProblemType"]["UseBias"] and self.state["ProblemType"]["Gradient"] and (self.state["ProblemType"]["BiasSrc"] == "A" or self.state["ProblemType"]["BiasSrc"] == "B"):
      size          = "arg.size0I" if self.state["ProblemType"]["BiasSrc"] == "A" else "arg.size1J"
      barrier       = "id1" if self.state["ProblemType"]["BiasSrc"] == "A" else "id0"
      biasIdxStr    = "id0" if self.state["ProblemType"]["BiasSrc"] == "A" else "id1"
      biasIdxGsuStr = biasIdxStr + "Gsu"
      biasPtrStr    = self.state["ProblemType"]["BiasDataType"].toDevice(self.language)
      kStr += "  if(%s == 0 && id2 == 0)%s"%(barrier, self.endLine)
      kStr += "  {%s" % self.endLine
      kStr += "    auto offset = strideW * arg.gsu;%s"% self.endLine
      kStr += "    auto strideBias = %s;%s"%(size, self.endLine)
      kStr += "    auto %s = %s + offset;%s"%(biasIdxGsuStr, biasIdxStr, self.endLine)
      biasLoadCount = 1
      if self.num_dword_load != 1 and self.state["ProblemType"]["BiasSrc"] == "A":
        biasLoadCount = self.num_dword_load
      kStr += "    " + intermediateDataType + " biasAccum[%d] = {0};%s" % (biasLoadCount ,self.endLine)
      kStr += "    for (int i = 0; i < arg.gsu; i++) {%s" % self.endLine
      for vIdx in range(biasLoadCount):
        kStr += "      biasAccum[%d] += arg.W[%s+%d];%s" % (vIdx, biasIdxGsuStr, vIdx, self.endLine)
      kStr += "      %s  += strideBias;%s" % (biasIdxGsuStr, self.endLine)
      kStr += "    }%s" % self.endLine
      for vIdx in range(biasLoadCount):
        kStr += "    arg.Bias[%s+%d] = (%s)biasAccum[%d];%s"%(biasIdxStr, vIdx, biasPtrStr, vIdx, self.endLine)
      kStr += "  }%s" % self.endLine
    kStr += self.endLine

    #Load GSU D buffer
    if self.state["UnrollOnly"]:
      kStr += "  %s temp[NUM_GSU];" % loadTypeStr + self.endLine
      for gsuIdx in range(self.state["GlobalSplitU"]):
        # kStr += "  temp[%d] = *((%s*)(arg.W+idxW));%s" % (gsuIdx, loadTypeStr, self.endLine)
        kStr += "  buffer_load<%s, sizeof(%s), CacheOperation::Kind::Always>(temp[%d], arg.W, idxW * sizeof(%s), 0, strideWLimit);%s" % (loadTypeStr, loadTypeStr, gsuIdx, self.datatype, self.endLine)
        kStr += "  idxW  += strideW;" + self.endLine
      kStr += self.endLine
      castToIntermidate = ("(%s)" % intermediateDataType) if intermediateDataType != self.datatype else ""
      #Accumlate all D buffer
      for gsuIdx in range(self.state["GlobalSplitU"]):
        if self.num_dword_load == 1:
          kStr += "  accum[0] += %stemp[%d];" % (castToIntermidate, gsuIdx) + self.endLine
        elif self.num_dword_load >= 2:
          kStr += "  accum[0] += %stemp[%d].x;" % (castToIntermidate, gsuIdx) + self.endLine
          kStr += "  accum[1] += %stemp[%d].y;" % (castToIntermidate, gsuIdx) + self.endLine
        if self.num_dword_load == 4:
          kStr += "  accum[2] += %stemp[%d].z;" % (castToIntermidate, gsuIdx) + self.endLine
          kStr += "  accum[3] += %stemp[%d].w;" % (castToIntermidate, gsuIdx) + self.endLine
      kStr += self.endLine
    else:
      if self.state["ProblemType"]["ComputeDataType"].isSingle():
        if self.num_dword_load > 1:
          kStr += "  float2 accumVec(accum[0], accum[1]);" + self.endLine
          if self.num_dword_load > 2:
            kStr += "  float2 accumVec2(accum[2], accum[3]);" + self.endLine
      canPKF32Arch = []
      for isa in self.isaInfoMap.keys():
        if self.isaInfoMap[isa].asmCaps['v_pk_add_f32']:
          canPKF32Arch.append(isa)
      macros = [m for arch in canPKF32Arch for m in archMacroNames(arch)]
      if macros:
        defineStr = "#if " + "|| ".join("defined(%s)"%m for m in macros)
      else:
        defineStr = "#if 0"
      # PGR=2
      kStr += "  %s temp[NUM_GSU];" % loadTypeStr + self.endLine
      for gsuIdx in range(self.state["GlobalSplitU"]):
        kStr += "  buffer_load<%s, sizeof(%s), CacheOperation::Kind::Always>(temp[%d], arg.W, idxW * sizeof(%s), 0, strideWLimit);%s" % (loadTypeStr, loadTypeStr, gsuIdx, self.datatype, self.endLine)
        kStr += "  idxW  += strideW;" + self.endLine
      kStr += self.endLine
      kStr += "  int gsuRemain = (int)arg.gsu - NUM_GSU;" + self.endLine
      kStr += "  while(gsuRemain >= NUM_GSU)" + self.endLine
      kStr += "  {" + self.endLine
      kStr += "    gsuRemain -= NUM_GSU;" + self.endLine
      for gsuIdx in range(self.state["GlobalSplitU"]):
        castToIntermidate = ("(%s)" % intermediateDataType) if intermediateDataType != self.datatype else ""
        if self.state["ProblemType"]["ComputeDataType"].isSingle():
          kStr += self.getAsm(defineStr, castToIntermidate, gsuIdx, space="    ")
        else:
          if self.num_dword_load == 1:
            kStr += "  accum[0] += %stemp[%d];" % (castToIntermidate, gsuIdx) + self.endLine
          elif self.num_dword_load >= 2:
            kStr += "  accum[0] += %stemp[%d].x;" % (castToIntermidate, gsuIdx) + self.endLine
            kStr += "  accum[1] += %stemp[%d].y;" % (castToIntermidate, gsuIdx) + self.endLine
          if self.num_dword_load == 4:
            kStr += "  accum[2] += %stemp[%d].z;" % (castToIntermidate, gsuIdx) + self.endLine
            kStr += "  accum[3] += %stemp[%d].w;" % (castToIntermidate, gsuIdx) + self.endLine
        kStr += "    __builtin_amdgcn_sched_barrier(0);" + self.endLine
        kStr += "    buffer_load<%s, sizeof(%s), CacheOperation::Kind::Always>(temp[%d], arg.W, idxW * sizeof(%s), 0, strideWLimit);%s" % (loadTypeStr, loadTypeStr, gsuIdx, self.datatype, self.endLine)
        kStr += "    __builtin_amdgcn_sched_barrier(0);" + self.endLine
        kStr += "    idxW  += strideW;" + self.endLine
      kStr += "  }" + self.endLine
      # Switch method
      kStr += "  switch(gsuRemain)" + self.endLine
      kStr += "  {" + self.endLine
      for gsuIdx in reversed(range(self.state["GlobalSplitU"])):
        kStr += ("    case %d:"%gsuIdx if gsuIdx > 0 else "    default:") + self.endLine
        kStr += "    {" + self.endLine
        castToIntermidate = ("(%s)" % intermediateDataType) if intermediateDataType != self.datatype else ""
        caseRemain = min(gsuIdx, self.state["GlobalSplitU"])
        for gsuIdx2 in range(self.state["GlobalSplitU"]):
          castToIntermidate = ("(%s)" % intermediateDataType) if intermediateDataType != self.datatype else ""
          if self.state["ProblemType"]["ComputeDataType"].isSingle():
            kStr += self.getAsm(defineStr, castToIntermidate, gsuIdx2, space="      ")
          else:
            if self.num_dword_load == 1:
              kStr += "  accum[0] += %stemp[%d];" % (castToIntermidate, gsuIdx2) + self.endLine
            elif self.num_dword_load >= 2:
              kStr += "  accum[0] += %stemp[%d].x;" % (castToIntermidate, gsuIdx2) + self.endLine
              kStr += "  accum[1] += %stemp[%d].y;" % (castToIntermidate, gsuIdx2) + self.endLine
            if self.num_dword_load == 4:
              kStr += "  accum[2] += %stemp[%d].z;" % (castToIntermidate, gsuIdx2) + self.endLine
              kStr += "  accum[3] += %stemp[%d].w;" % (castToIntermidate, gsuIdx2) + self.endLine
          if caseRemain > gsuIdx2:
            kStr += "      __builtin_amdgcn_sched_barrier(0);" + self.endLine
            kStr += "      buffer_load<%s, sizeof(%s), CacheOperation::Kind::Always>(temp[%d], arg.W, idxW * sizeof(%s), 0, strideWLimit);%s" % (loadTypeStr, loadTypeStr, gsuIdx2, self.datatype, self.endLine)
            kStr += "      __builtin_amdgcn_sched_barrier(0);" + self.endLine
            kStr += "      idxW  += strideW;" + self.endLine
        for gsuIdx2 in range(caseRemain):
          castToIntermidate = ("(%s)" % intermediateDataType) if intermediateDataType != self.datatype else ""
          if self.state["ProblemType"]["ComputeDataType"].isSingle():
            kStr += self.getAsm(defineStr, castToIntermidate, gsuIdx2, space="      ")
          else:
            if self.num_dword_load == 1:
              kStr += "  accum[0] += %stemp[%d];" % (castToIntermidate, gsuIdx2) + self.endLine
            elif self.num_dword_load >= 2:
              kStr += "  accum[0] += %stemp[%d].x;" % (castToIntermidate, gsuIdx2) + self.endLine
              kStr += "  accum[1] += %stemp[%d].y;" % (castToIntermidate, gsuIdx2) + self.endLine
            if self.num_dword_load == 4:
              kStr += "  accum[2] += %stemp[%d].z;" % (castToIntermidate, gsuIdx2) + self.endLine
              kStr += "  accum[3] += %stemp[%d].w;" % (castToIntermidate, gsuIdx2) + self.endLine
        kStr += "    } break;" + self.endLine
      kStr += "  }" + self.endLine

      kStr += defineStr + self.endLine
      if self.state["ProblemType"]["ComputeDataType"].isSingle():
        if self.num_dword_load > 1:
          kStr += "  accum[0] = accumVec.x;" + self.endLine
          kStr += "  accum[1] = accumVec.y;" + self.endLine
          if self.num_dword_load > 2:
            kStr += "  accum[2] = accumVec2.x;" + self.endLine
            kStr += "  accum[3] = accumVec2.y;" + self.endLine
      kStr += "#endif" + self.endLine

    accumStr = "accum"
    resultStr = "result"

    # A device scalar replaces inline alpha. Do this before ScaleAB so the
    # independent A/B scales still apply to the selected alpha value.
    # SingleBuffer already applies alpha in the main kernel and beta in the
    # beta-only kernel. Preserve the conversion's alpha=1 for that workspace.
    if (self.state["ProblemType"]["UseScaleAlphaVec"] and self.deviceScalarAlphaEnabled()
        and self.state["_GlobalAccumulation"] != "SingleBuffer"):
      kStr += "  if(arg.deviceScalarAlpha){" + self.endLine
      kStr += "    arg.alpha = arg.ScaleAlphaVec[0];" + self.endLine
      kStr += "  }" + self.endLine
      kStr += self.endLine

    #scaleAB
    if self.state["ProblemType"]["UseScaleAB"] == "Scalar":
      kStr += "  arg.alpha = arg.alpha*scaleA_data*scaleB_data;%s" % (self.endLine)
      kStr += self.endLine
    elif self.state["ProblemType"]["UseScaleAB"] == "Vector":
      kStr += "  if(arg.ScaleA != nullptr) {" + self.endLine
      for vIdx in range(self.num_dword_load):
        kStr += "    %s[%d] *= (%s)arg.ScaleA[id0+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
      kStr += "  }" + self.endLine
      kStr += "  if(arg.ScaleB != nullptr) {" + self.endLine
      for vIdx in range(self.num_dword_load):
        kStr += "      %s[%d] *= (%s)arg.ScaleB[id1];%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
      kStr += "  }" + self.endLine
      kStr += self.endLine

    #alpha
    for vIdx in range(self.num_dword_load):
      kStr += "  %s[%d] *= (%s)arg.alpha;%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
    kStr += self.endLine

    if self.state["ProblemType"]["UseScaleAlphaVec"]:
      scaleAlphaGuard = "arg.ScaleAlphaVec != nullptr"
      if self.deviceScalarAlphaEnabled():
        scaleAlphaGuard += " && !arg.deviceScalarAlpha"
      kStr += "  if(%s){%s" % (scaleAlphaGuard, self.endLine)

      if scaleAlphaVectorMode(self.state["ProblemType"]["UseScaleAlphaVec"]) == 3:
        kStr += "    if(arg.factorDim == 0){" + self.endLine
        for vIdx in range(self.num_dword_load):
          kStr += "      %s[%d] *= (%s)arg.ScaleAlphaVec[id0+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
        kStr += "    }else{" + self.endLine
        for vIdx in range(self.num_dword_load):
          kStr += "      %s[%d] *= (%s)arg.ScaleAlphaVec[id1];%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
        kStr += "    }" + self.endLine
        kStr += "  }" + self.endLine
      elif scaleAlphaVectorMode(self.state["ProblemType"]["UseScaleAlphaVec"]) == 2:
        for vIdx in range(self.num_dword_load):
          kStr += "    %s[%d] *= (%s)arg.ScaleAlphaVec[id1];%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
        kStr += "  }" + self.endLine
      else:
        for vIdx in range(self.num_dword_load):
          kStr += "    %s[%d] *= (%s)arg.ScaleAlphaVec[id0+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
        kStr += "  }" + self.endLine

      kStr += self.endLine

    #scaleC
    if self.state["ProblemType"]["UseScaleCD"]:
      kStr += "  arg.beta = arg.beta*scaleC_data;%s" % (self.endLine)
    kStr += self.endLine

    #Beta
    kStr += "  if(arg.beta != (%s)0){%s" % (self.state["ProblemType"]["ComputeDataType"].toDevice(self.language), self.endLine)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0)" + self.endLine
      kStr += "  {" + self.endLine
    for vIdx in range(self.num_dword_load):
      kStr += "    %s[%d] += arg.beta * (%s)arg.C[idxC+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  }" + self.endLine
      kStr += "  else" + self.endLine
      kStr += "  {" + self.endLine
      # Dereference C pointer array and apply the batch offset (in bytes).
      kStr += "    %s *ptr = *(reinterpret_cast<%s **>(((char *)arg.C) + (8*batchIdx))) + batchOffsetC/sizeof(%s);" % (destTypeStr, destTypeStr, destTypeStr) + self.endLine
      for vIdx in range(self.num_dword_load):
        kStr += "    %s[%d] += arg.beta * (%s)ptr[idxC+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
      kStr += "  }" + self.endLine
    kStr += "  }" + self.endLine
    kStr += self.endLine

    #Bias
    if self.state["ProblemType"]["UseBias"] and (not self.state["ProblemType"]["Gradient"]):
      kStr += "  if(arg.Bias != 0){" + self.endLine
      if self.state["ProblemType"]["UseBias"] == 3:
        kStr += "    if(arg.factorDim == 0){" + self.endLine
        for vIdx in range(self.num_dword_load):
          kStr += "      %s[%d] += (%s)arg.Bias[idxBias+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
        kStr += "    }else{" + self.endLine
        for vIdx in range(self.num_dword_load):
          kStr += "      %s[%d] += (%s)arg.Bias[idxBias];%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
        kStr += "    }" + self.endLine
        kStr += "  }" + self.endLine
      elif self.state["ProblemType"]["UseBias"] == 2:
        for vIdx in range(self.num_dword_load):
          kStr += "    %s[%d] += (%s)arg.Bias[idxBias];%s" % (accumStr, vIdx, intermediateDataType, self.endLine)
        kStr += "  }" + self.endLine
      else:
        for vIdx in range(self.num_dword_load):
          kStr += "    %s[%d] += (%s)arg.Bias[idxBias+%d];%s" % (accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
        kStr += "  }" + self.endLine

      kStr += self.endLine

    #Handle E
    if self.state["ProblemType"]["UseE"]:
      dataTypeE = self.state["ProblemType"]["DataTypeE"].toDevice(self.language)
      if self.state["ProblemType"]["Gradient"]:
        kStr += "  %s idxE = GLOBAL_E( (%s)" % (self.uint64Str, self.uint64Str)
        for i in range(problemType["NumIndicesC"]):
          kStr += ', ' if i else ''
          kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
        kStr += ");%s" % (self.endLine)
        kStr += "  %s dataE[%d];%s" % (intermediateDataType, self.num_dword_load, self.endLine)
        for vIdx in range(self.num_dword_load):
          kStr += "  dataE[%d] = (%s)arg.E[idxE+%d];%s" % ( vIdx, intermediateDataType, vIdx, self.endLine)
      else:
        # E index
        kStr += "  if( arg.E != nullptr)%s" % (self.endLine)
        kStr += "  {%s" % (self.endLine)
        kStr += "    %s idxE = GLOBAL_E( (%s)" % (self.uint64Str, self.uint64Str)
        for i in range(problemType["NumIndicesC"]):
          kStr += ', ' if i else ''
          kStr += '0'  if i in nonTileFreeIndices else ('id%d' % i)
        kStr += ");%s" % (self.endLine)
        for vIdx in range(self.num_dword_load):
          kStr += "    arg.E[idxE+%d] = (%s)(accum[%d]);%s" % (vIdx, dataTypeE, vIdx, self.endLine)
        kStr += "  }%s" % (self.endLine)

    #Activation
    if ((self.state["ProblemType"]["ActivationType"] != 'none') and self.state["ActivationFused"]):
      typeActivationStr = self.state["ProblemType"]["ActivationComputeDataType"].toDevice(self.language)
      actArgs = ""
      if self.state["ProblemType"]["ActivationType"] in ['all', 'hipblaslt_all']:
        actArgs += ", arg.activationType"
      for args in self.state["ProblemType"]["ActivationType"].getAdditionalArgStringList():
        actArgs += (", " + "arg." + args)
      for vIdx in range(self.num_dword_load):
        if self.state["ProblemType"]["Gradient"]:
          kStr += "  %s[%d] *= activation%s((%s)dataE[%d]%s);%s" % (accumStr, vIdx, self.gaurdStr, typeActivationStr, vIdx, actArgs, self.endLine)
        else:
          kStr += "  %s[%d] = activation%s((%s)%s[%d]%s);%s" % (accumStr, vIdx, self.gaurdStr, typeActivationStr, accumStr, vIdx, actArgs, self.endLine)
      kStr += self.endLine

    #scaleD
    if self.state["ProblemType"]["UseScaleCD"]:
      for vIdx in range(self.num_dword_load):
        kStr += "  %s[%d] *= scaleD_data;%s" % (accumStr, vIdx, self.endLine)
    kStr += self.endLine

    #Gate Residual: D = gate * acc + gate
    if self.state["ProblemType"]["UseGateResidual"]:
      kStr += "  if(arg.Gate != 0){%s" % self.endLine
      for vIdx in range(self.num_dword_load):
        kStr += "    %s[%d] = (%s)arg.Gate[idxGate+%d] * %s[%d] + (%s)arg.Gate[idxGate+%d];%s" \
                % (accumStr, vIdx, intermediateDataType, vIdx, accumStr, vIdx, intermediateDataType, vIdx, self.endLine)
      kStr += "  }%s" % self.endLine
      kStr += self.endLine

    #Output high precision D to WS
    if self.state["ProblemType"]["UseBias"] and self.state["ProblemType"]["Gradient"] and self.state["ProblemType"]["BiasSrc"] == "D":
      for vIdx in range(self.num_dword_load):
        kStr += "  arg.W[idxW_ori+%d] = accum[%d];%s" % (vIdx, vIdx, self.endLine)

    #Saturation
    if self.state["ProblemType"]["DestDataType"].isInt8() and self.state["ProblemType"]["HighPrecisionAccumulate"]:
      for vIdx in range(self.num_dword_load):
        kStr += "  %s[%d] = min(127, max(-128, (int32_t)std::nearbyint(%s[%d])));%s" % (accumStr, vIdx, accumStr, vIdx, self.endLine)
      kStr += self.endLine

    #covert to output
    for vIdx in range(self.num_dword_load):
      kStr += "  %s[%d] = (%s)%s[%d];%s" % (resultStr, vIdx, destTypeStr, accumStr, vIdx, self.endLine)

    storeD = self.bufferStoreD(storeTypeStr, destTypeStr, resultStr)
    if self.state["TDMStoreInst"]:
      kStr += self.tdmStoreD(storeTypeStr, destTypeStr, resultStr, storeD)
    else:
      kStr += storeD
    ########################################
    # end
    kStr += "}%s" % self.endLine
    kStr += "#undef NUM_GSU" + self.endLine
    kStr += "#undef NUM_ELEMENT_LOAD" + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#undef strideD" + self.indexChars[i] + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#undef strideW" + self.indexChars[i] + self.endLine
    for i in range(firstStride, lastStrideC):
      kStr += "#undef strideC" + self.indexChars[i] + self.endLine
    if self.state["ProblemType"]["UseGateResidual"]:
      for i in range(firstStride, lastStrideC):
        kStr += "#undef strideGate" + self.indexChars[i] + self.endLine
    kStr += "#undef GLOBAL_D%s" % (self.endLine)
    kStr += "#undef GLOBAL_W%s" % (self.endLine)
    kStr += "#undef GLOBAL_C%s" % (self.endLine)
    if self.state["ProblemType"]["UseGateResidual"]:
      kStr += "#undef GLOBAL_GATE%s" % (self.endLine)
    if self.state["ProblemType"]["UseBias"]:
      kStr += "#undef GLOBAL_BIAS%s" % (self.endLine)
    if self.state["ProblemType"]["UseE"]:
      kStr += "#undef GLOBAL_E%s" % (self.endLine)

    return kStr


  def bufferStoreD(self, storeTypeStr, destTypeStr, resultStr):
    """The buffer_store of this thread's D vector."""
    kStr = ""
    # kStr += "  *(%s *)(arg.D+idxD) = *(%s *)%s;%s" % (storeTypeStr, storeTypeStr, resultStr, self.endLine)
    kStr += "  %s byteOffsetD = idxD * sizeof(%s);%s" % (self.uint64Str, destTypeStr, self.endLine)
    if not self.state["ProblemType"]["GroupedGemm"]:
      kStr += "  if(batch_mode == 0) {" + self.endLine
      kStr += "    buffer_store<%s, sizeof(%s), CacheOperation::Kind::Always>(*(%s *)%s, arg.D, byteOffsetD, 0);%s" % (storeTypeStr, storeTypeStr, storeTypeStr, resultStr, self.endLine)
      kStr += "  } else {" + self.endLine
      # Dereference D pointer array and apply the batch offset (in bytes).
      kStr += "    %s *ptr = *(reinterpret_cast<%s **>(((char *)arg.D) + (8*batchIdx))) + batchOffsetD/sizeof(%s);" % (destTypeStr, destTypeStr, destTypeStr) + self.endLine
      kStr += "    buffer_store<%s, sizeof(%s), CacheOperation::Kind::Always>(*(%s *)%s, ptr, byteOffsetD, 0);%s" % (storeTypeStr, storeTypeStr, storeTypeStr, resultStr, self.endLine)
      kStr += "  }" + self.endLine
    else:
      kStr += "    buffer_store<%s, sizeof(%s), CacheOperation::Kind::Always>(*(%s *)%s, arg.D, byteOffsetD, 0);%s" % (storeTypeStr, storeTypeStr, storeTypeStr, resultStr, self.endLine)
    return kStr


  def ldsFlushGuard(self):
    """The #if of the architectures that take the LDS flush (ldsFlush): those with TDM of ISA 12.5, the gfx125x targets;
    None when the kernel is built for none of them."""
    macros = [m for isa in self.isaInfoMap if self.isaInfoMap[isa].asmCaps.get("HasTDM", False)
              and tuple(isa)[:2] == (12, 5) for m in archMacroNames(isa)]
    return ("#if " + " || ".join("defined(%s)" % m for m in macros)) if macros else None

  def ldsFlush(self, indent):
    """The LDS flush of a wave: a gfx125x target can report a DS store complete while it is still buffered, so a
    tensor instruction after s_wait_dscnt 0 could read stale LDS bytes. Six lanes OR 0 into one LDS dword, and the
    s_wait_dscnt 0 for that atomic returns only once the stores before it reached LDS. The zero is set inside the asm,
    after EXEC is switched, so no lane outside the original EXEC uses a stale address or value; the kernel's LDS starts
    at the staged tile, so address 0 lies in it, and OR 0 leaves its bytes as they are. These targets run wave32, so
    exec_lo is the whole EXEC."""
    el = self.endLine
    kStr = indent + "{" + el
    kStr += indent + "  uint32_t tdmExec, tdmZero;" + el
    kStr += indent + '  asm volatile("s_mov_b32 %0, exec_lo\\n\\ts_mov_b32 exec_lo, 0x3f\\n\\tv_mov_b32 %1, 0\\n\\t"' + el
    kStr += indent + '               "ds_or_b32 %1, %1\\n\\ts_mov_b32 exec_lo, %0\\n\\ts_wait_dscnt 0x0"' + el
    kStr += indent + '               : "=&s"(tdmExec), "=&v"(tdmZero) :: "memory");' + el
    kStr += indent + "}" + el
    return kStr


  def tdmStoreD(self, storeTypeStr, destTypeStr, resultStr, storeD):
    """The D store with TDMStoreInst on. On an architecture with TDM each wave stages the D vectors of its lanes in LDS,
    in thread order, and stores the elements of each column they reach with one tensor_store_from_lds of one row, the
    bytes storeD writes; storeD stays the store of the other architectures.

    The descriptor is the two-group one of TensorDataMoverStore, with tile_dim0 = tensor_dim0 = the elements of the
    column in data_size units and tile_dim1 = tensor_dim1 = 1, so the transfer writes no byte outside them. A tensor
    instruction ignores EXEC and is unordered with the LDS stores, so before its first transfer the wave waits for its
    staging stores, on a gfx125x target (ldsFlushGuard) with the LDS flush (ldsFlush), whose wait covers them. After its
    transfers it waits for them, since a DS write before that could change bytes they have not read yet, and a gfx125x
    target flushes again, so that no store of the wave is still buffered when the next workgroup on the CU reads that
    LDS with a tensor instruction. A wave reads only the
    vectors of its own lanes, so no barrier is needed. With a general batch the wave ends with its batch, whose D the
    pointer array holds; the descriptors take the first lane's values, read with readfirstlane."""
    pt = self.state["ProblemType"]
    el = self.endLine
    bpe = int(pt["DestDataType"].numBytes())
    assert bpe in (1, 2, 4, 8, 16), "TDM moves elements of 1, 2, 4 or 8 bytes, and a 16-byte element as two"
    units = tdmDataUnits(bpe)
    dataSize = tdmDataSizeCode(bpe)
    numIndices = pt["NumIndicesC"]
    last = numIndices - 1
    sizes = ["tdmSize%d" % i for i in range(numIndices)]
    macros = [m for isa in self.isaInfoMap if self.isaInfoMap[isa].asmCaps.get("HasTDM", False)
              for m in archMacroNames(isa)]
    guard = ("#if " + " || ".join("defined(%s)" % m for m in macros)) if macros else "#if 0"

    def nextColumn(i, indent):
      if i == last:
        return "%s++tdmC%d;%s" % (indent, i, el)
      s = "%sif(++tdmC%d == tdmSize%d)%s" % (indent, i, i, el)
      s += indent + "{" + el
      s += "%s  tdmC%d = 0;%s" % (indent, i, el)
      s += nextColumn(i + 1, indent + "  ")
      s += indent + "}" + el
      return s

    first = "tdmC%d" % last
    for i in range(last - 1, 0, -1):
      first = "tdmC%d + (uint64_t)tdmSize%d * (%s)" % (i, i, first)
    offset = "tdmX" + "".join(" + (uint64_t)tdmC%d * tdmStride%d" % (i, i) for i in range(1, numIndices))

    kStr = guard + " // TDMStoreInst: store D with tensor_store_from_lds" + el
    kStr += "  {" + el
    kStr += "    typedef uint32_t tdmV4 __attribute__((ext_vector_type(4)));" + el
    kStr += "    typedef uint32_t tdmV8 __attribute__((ext_vector_type(8)));" + el
    kStr += "    __shared__ __attribute__((aligned(16))) unsigned char tdmStageD[%d * sizeof(%s)];%s" \
            % (POSTGSU_WORKGROUP_SIZE, storeTypeStr, el)
    kStr += "    *(%s *)(tdmStageD + threadIdx.x * sizeof(%s)) = *(%s *)%s;%s" \
            % (storeTypeStr, storeTypeStr, storeTypeStr, resultStr, el)
    kStr += "    // The lanes past the end of D returned and are the last lanes of their wave, so the first lane holds" + el
    kStr += "    // the first element of the wave." + el
    kStr += "    uint32_t tdmT0 = (uint32_t)__builtin_amdgcn_readfirstlane(threadIdx.x);" + el
    kStr += "    uint32_t tdmX = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)id0);" + el
    for i in range(1, numIndices):
      kStr += "    uint32_t tdmC%d = (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)id%d);%s" % (i, i, el)
    for i in range(numIndices):
      kStr += "    uint32_t tdmSize%d = (uint32_t)__builtin_amdgcn_readfirstlane(arg.size%s);%s" % (i, self.indexChars[i], el)
    for i in range(1, numIndices):
      kStr += "    uint32_t tdmStride%d = (uint32_t)__builtin_amdgcn_readfirstlane(arg.strideD%s);%s" \
              % (i, self.indexChars[i], el)
    kStr += "    %s *tdmD = arg.D;%s" % (destTypeStr, el)
    kStr += "    uint64_t tdmEnd = (uint64_t)%s;%s" % (" * ".join(sizes), el)
    if not pt["GroupedGemm"]:
      kStr += "    if(batch_mode != 0) {" + el
      kStr += "      tdmD = *(reinterpret_cast<%s **>(((char *)arg.D) + (8*batchIdx))) + batchOffsetD/sizeof(%s);%s" \
              % (destTypeStr, destTypeStr, el)
      kStr += "      tdmStride%d = 0;%s" % (last, el)
      kStr += "      tdmEnd = (uint64_t)%s * (tdmC%d + 1);%s" % (" * ".join(sizes[:last]), last, el)
      kStr += "    }" + el
    kStr += "    uint64_t tdmBase = ((uint64_t)(uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)((uint64_t)tdmD >> 32)) << 32)" + el
    kStr += "                     | (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)(uint64_t)tdmD);" + el
    kStr += "    uint64_t tdmFirst = tdmX + (uint64_t)tdmSize0 * (%s);%s" % (first, el)
    kStr += "    uint64_t tdmLeft = tdmEnd - tdmFirst;" + el
    kStr += "    uint64_t tdmWave = (uint64_t)__builtin_amdgcn_wavefrontsize() * NUM_ELEMENT_LOAD;" + el
    kStr += "    if(tdmLeft > tdmWave) tdmLeft = tdmWave;" + el
    kStr += "    uint32_t tdmLds = (uint32_t)(size_t)((__attribute__((address_space(3))) unsigned char *)(tdmStageD + tdmT0 * sizeof(%s)));%s" \
            % (storeTypeStr, el)
    flushGuard = self.ldsFlushGuard()
    if flushGuard:
      kStr += flushGuard + " // the LDS flush" + el
      kStr += self.ldsFlush("    ")
      kStr += "#else" + el
    kStr += '    asm volatile("s_wait_dscnt 0x0" ::: "memory");' + el
    if flushGuard:
      kStr += "#endif" + el
    kStr += "    while(tdmLeft > 0)" + el
    kStr += "    {" + el
    kStr += "      uint32_t tdmLen = (uint64_t)(tdmSize0 - tdmX) < tdmLeft ? tdmSize0 - tdmX : (uint32_t)tdmLeft;" + el
    kStr += "      uint64_t tdmAddr = tdmBase + (%s) * sizeof(%s);%s" % (offset, destTypeStr, el)
    kStr += "      uint32_t tdmUnits = tdmLen%s;%s" % ((" * %d" % units) if units > 1 else "", el)
    kStr += "      // The asm reads the descriptor from SGPRs, and the compiler leaves a uniform value in a VGPR when it computes" + el
    kStr += "      // it with VALU, so every word that is not a constant goes through readfirstlane. tile_dim0 = tensor_dim0" + el
    kStr += "      // holds at most a wave's elements, so the upper half of tensor_dim0 is 0." + el
    kStr += "      tdmV4 tdmG0 = {1u, (uint32_t)__builtin_amdgcn_readfirstlane(tdmLds), (uint32_t)__builtin_amdgcn_readfirstlane((uint32_t)tdmAddr)," + el
    kStr += "                     (uint32_t)__builtin_amdgcn_readfirstlane(((uint32_t)(tdmAddr >> 32) & %s) | %s)};%s" \
            % (TDM_ADDRESS_HI_MASK, TDM_TYPE_IMAGE, el)
    kStr += "      uint32_t tdmDim = (uint32_t)__builtin_amdgcn_readfirstlane(tdmUnits);" + el
    kStr += "      uint32_t tdmDimHi = (uint32_t)__builtin_amdgcn_readfirstlane(tdmUnits << 16);" + el
    kStr += "      tdmV8 tdmG1 = {%du << 16, tdmDimHi, 1u << 16, tdmDimHi, 1u, tdmDim, 0u, 0u};%s" % (dataSize, el)
    kStr += '      asm volatile("tensor_store_from_lds %0, %1" :: "s"(tdmG0), "s"(tdmG1) : "memory");' + el
    kStr += "      tdmLeft -= tdmLen;" + el
    kStr += "      tdmLds += tdmLen * sizeof(%s);%s" % (destTypeStr, el)
    kStr += "      tdmX = 0;" + el
    kStr += nextColumn(1, "      ")
    kStr += "    }" + el
    kStr += '    asm volatile("s_wait_tensorcnt 0x0" ::: "memory");' + el
    if flushGuard:
      kStr += flushGuard + " // the LDS flush" + el
      kStr += self.ldsFlush("    ")
      kStr += "#endif" + el
    kStr += "  }" + el
    kStr += "#else // TDMStoreInst" + el
    kStr += storeD
    kStr += "#endif // TDMStoreInst" + el
    return kStr


  @staticmethod
  def kernelName(solution, num_elements_load, btype=None, gateType=None):
    state = solution._state if hasattr(solution, "_state") else solution.state
    indexChars = INDEX_CHARS
    # C dimensions
    name = "C"
    for i in range(0, state["ProblemType"]["NumIndicesC"]):
      name += indexChars[i].lower()
    name += "_"

    # add input datatype into kernel name (the datatype of workspace)
    inputTypeStr = DataType("I").toChar() if state["ProblemType"]["DataType"].isInt8() or state["ProblemType"]["DataType"].isInt32() else \
                                  (DataType("D").toChar() if state["ProblemType"]["DataType"].isDouble() else DataType("S").toChar())

    name += (inputTypeStr + state["ProblemType"]["DestDataType"].toChar())

    if state["ProblemType"]["GroupedGemm"]:
      name += "_GG"
    else:
      name += "" if state["ProblemType"]["StridedBatched"] else "_GB"
    if btype:
      if state["ProblemType"]["Gradient"]:
        name += "_DBias%s"%(btype.toChar())
        name += "_BiasSrc%s"%(state["ProblemType"]["BiasSrc"])
      else:
        name += "_Bias%s"%btype.toChar()

    factorDim =  0 if state["ProblemType"]["Gradient"] else state["ProblemType"]["UseBias"]
    factorDim =  max(factorDim, scaleAlphaVectorMode(state["ProblemType"]["UseScaleAlphaVec"]))
    if factorDim > 1:
        name += "_FD%s"%("N" if factorDim == 2 else "MN")

    if state["ProblemType"]["UseE"]:
      if state["ProblemType"]["Gradient"]:
        name += "_Grad%s"%state["ProblemType"]["DataTypeE"].toChar()
      else:
        name += "_Aux%s"%state["ProblemType"]["DataTypeE"].toChar()

    if state["ProblemType"]["UseGateResidual"]:
      gt = gateType if gateType is not None else state["ProblemType"]["GateResidualDataTypeList"][0]
      name += "_Gate%s"%gt.toChar()

    if ((state["ProblemType"]["ActivationType"] != 'none') and state["ActivationFused"]):
      if state["ProblemType"]["ActivationType"] == 'all':
        name += "_A"
      elif state["ProblemType"]["ActivationType"] == 'hipblaslt_all':
        name += "_HA"
      else:
        name += "_%s"%str(state["ProblemType"]["ActivationType"]).upper()
      name += state["ProblemType"]["ActivationComputeDataType"].toChar()
      name += ("ng" if state["ProblemType"]["ActivationNoGuard"] else "")
    if state["ProblemType"]["UseScaleAB"] == "Scalar":
      name += "_ScaleAB"
    elif state["ProblemType"]["UseScaleAB"] == "Vector":
      name += "_ScaleABVec"
    name += "_ScaleCD" if state["ProblemType"]["UseScaleCD"] else ""
    name += "_ScaleAlphaVec" if state["ProblemType"]["UseScaleAlphaVec"] else ""
    if scaleAlphaSupportsDeviceScalar(state["ProblemType"]["UseScaleAlphaVec"]):
      name += "_DSA"
    name += "_PostGSU" + str(state["GlobalSplitU"])
    if num_elements_load != None:
      name += "_VW" + str(num_elements_load)
    if state["ProblemType"]["UseGateResidual"]:
      name += "_GateR"
    if tdmStoreInstOn(state):
      name += TDM_STORE_INST_SUFFIX
    return name


  def getKernelName(self):
    btype = self.state["ProblemType"]["BiasDataType"] if self.state["ProblemType"]["UseBias"] else None
    return KernelWriterConversion.kernelName(self, self.num_elements_load, btype)


  def getHeaderFileString(self):
    fileString = "" # CHeader
    backupGSU    = self.state["GlobalSplitU"]
    backupUnroll = self.state["UnrollOnly"]
    backupGateList = self.state["ProblemType"]["GateResidualDataTypeList"]
    gateList = backupGateList if self.state["ProblemType"]["UseGateResidual"] else [None]
    for gsu in self.gsuKernels:
      for toggle in self.groupedGemmModes():
        for gd in gateList:
          if self.state["ProblemType"]["UseGateResidual"]:
            self.state["ProblemType"]["GateResidualDataTypeList"] = [gd]
          self.state["GlobalSplitU"] = gsu
          self.state["ProblemType"]["GroupedGemm"] = toggle
          self.kernelName = self.getKernelName()
          guardStart, guardEnd = self.f8MacroGuard(gd)
          fileString += guardStart
          fileString += self.functionArgument()
          fileString += self.functionSignature()
          fileString += ";\n"
          fileString += guardEnd
      if not self.state["UnrollOnly"]:
        self.state["UnrollOnly"] = True
    self.state["ProblemType"]["GateResidualDataTypeList"] = backupGateList
    self.state["GlobalSplitU"] = backupGSU
    self.state["UnrollOnly"] = backupUnroll


    return fileString


  def getSourceFileString(self):
    fileString = ""
    backupGSU    = self.state["GlobalSplitU"]
    backupUnroll = self.state["UnrollOnly"]
    backupGateList = self.state["ProblemType"]["GateResidualDataTypeList"]
    gateList = backupGateList if self.state["ProblemType"]["UseGateResidual"] else [None]
    for gsu in self.gsuKernels:
      for toggle in self.groupedGemmModes():
        for gd in gateList:
          if self.state["ProblemType"]["UseGateResidual"]:
            self.state["ProblemType"]["GateResidualDataTypeList"] = [gd]
          self.state["GlobalSplitU"] = gsu
          self.state["ProblemType"]["GroupedGemm"] = toggle
          self.kernelName = self.getKernelName()
          guardStart, guardEnd = self.f8MacroGuard(gd)
          fileString += guardStart
          fileString += self.functionSignature()
          fileString += self.kernelBody()
          fileString += guardEnd
      if not self.state["UnrollOnly"]:
        self.state["UnrollOnly"] = True
    self.state["ProblemType"]["GateResidualDataTypeList"] = backupGateList
    self.state["GlobalSplitU"] = backupGSU
    self.state["UnrollOnly"] = backupUnroll

    return (0, fileString)

  def getAsm(self, defineStr, castToIntermidate, gsuIdx, space=""):
    kStr = ""
    kStr += space + "asm __volatile__(" + self.endLine
    if self.num_dword_load == 1:
      if self.datatype == self.int32Str:
        kStr += space + "    \"v_cvt_f32_i32 v0, %1 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %0, v0, %0 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]): \"v\"(temp[%d])"% (gsuIdx) + self.endLine
      else:
        kStr += space + "    \"v_add_f32 %0, %1, %0 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]): \"v\"(%stemp[%d])"% (castToIntermidate, gsuIdx) + self.endLine
    elif self.num_dword_load == 2:
      if self.datatype == self.int32Str:
        kStr += defineStr + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v0, %1 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v1, %2 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_pk_add_f32 %0, v[0:1], %0 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accumVec): \"v\"(temp[%d].x), \"v\"(temp[%d].y)"% (gsuIdx, gsuIdx) + self.endLine
        kStr += "#else" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v0, %2 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v1, %3 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %0, v0, %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %1, v1, %1 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]), \"+v\"(accum[1]): \"v\"(temp[%d].x), \"v\"(temp[%d].y)"% (gsuIdx, gsuIdx) + self.endLine
        kStr += "#endif" + self.endLine
      else:
        kStr += defineStr + self.endLine
        kStr += space + "    \"v_pk_add_f32 %0, %1, %0 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accumVec): \"v\"(%stemp[%d])"% (castToIntermidate, gsuIdx) + self.endLine
        kStr += "#else" + self.endLine
        kStr += space + "    \"v_add_f32 %0, %2, %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %1, %3, %1 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]), \"+v\"(accum[1]): \"v\"(%stemp[%d].x), \"v\"(%stemp[%d].y)"% (castToIntermidate, gsuIdx, castToIntermidate, gsuIdx) + self.endLine
        kStr += "#endif" + self.endLine
    elif self.num_dword_load == 4:
      if self.datatype == self.int32Str:
        kStr += defineStr + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v0, %2 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v1, %3 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v2, %4 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v3, %5 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_pk_add_f32 %0, v[0:1], %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_pk_add_f32 %1, v[2:3], %1 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accumVec), \"+v\"(accumVec2): \"v\"(temp[%d].x), \"v\"(temp[%d].y), \"v\"(temp[%d].z), \"v\"(temp[%d].w)"% (gsuIdx, gsuIdx, gsuIdx, gsuIdx) + self.endLine
        kStr += "#else" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v0, %4 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v1, %5 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v2, %6 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_cvt_f32_i32 v3, %7 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %0, v0, %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %1, v1, %1 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %2, v2, %2 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %3, v3, %3 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]), \"+v\"(accum[1]), \"+v\"(accum[2]), \"+v\"(accum[3]): \"v\"(temp[%d].x), \"v\"(temp[%d].y), \"v\"(temp[%d].z), \"v\"(temp[%d].w)"% (gsuIdx, gsuIdx, gsuIdx, gsuIdx) + self.endLine
        kStr += "#endif" + self.endLine
      else:
        kStr += defineStr + self.endLine
        kStr += space + "    \"v_pk_add_f32 %0, %2, %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_pk_add_f32 %1, %3, %1 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accumVec), \"+v\"(accumVec2): \"v\"(%smake_float2(temp[%d].x,temp[%d].y)), \"v\"(%smake_float2(temp[%d].z,temp[%d].w))"% (castToIntermidate, gsuIdx, gsuIdx, castToIntermidate, gsuIdx, gsuIdx) + self.endLine
        kStr += "#else" + self.endLine
        kStr += space + "    \"v_add_f32 %0, %4, %0 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %1, %5, %1 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %2, %6, %2 \\n\\t\"" + self.endLine
        kStr += space + "    \"v_add_f32 %3, %7, %3 \\n\\t\"" + self.endLine
        kStr += space + "    : \"+v\"(accum[0]), \"+v\"(accum[1]), \"+v\"(accum[2]), \"+v\"(accum[3]): \"v\"(%stemp[%d].x), \"v\"(%stemp[%d].y), \"v\"(%stemp[%d].z), \"v\"(%stemp[%d].w)"% (castToIntermidate, gsuIdx, castToIntermidate, gsuIdx, castToIntermidate, gsuIdx, castToIntermidate, gsuIdx) + self.endLine
        kStr += "#endif" + self.endLine
    else:
      assert 0 and "Does not support this dword load"
    vgprStr = ""
    if castToIntermidate:
      for i in range(self.num_dword_load):
        if i != 0:
          vgprStr += ","
        vgprStr += "\"v%d\""%i
    kStr += space + "    :%s);"%vgprStr + self.endLine
    return kStr
