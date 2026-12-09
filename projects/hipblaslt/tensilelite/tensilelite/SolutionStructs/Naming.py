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
import hashlib
import base64
from functools import lru_cache

from ..Common.Constants import MAX_FILENAME_LENGTH
from ..Common.RequiredParameters import getRequiredParametersMin, getRequiredParametersFull
from ..Common.Utilities import isMxf4SubtilePath, printWarning, storeCachelineAlignEnabled
from ..Common.ValidParameters import parseStinkyTofuRegisterAllocation

from .Problem import ProblemType


def getKernelCompileKey(state, splitGSU: bool) -> str:
  """Use the emitted symbol as the identity for codegen and metadata lookup.

  The full solution name also encodes selection constraints and legacy tuning
  inputs (such as ThreadTile on matrix-instruction kernels). Those can differ
  while the emitted symbol and assembly are identical. Keep the code-changing
  parameter rules in getKernelNameMin so grouping and artifact naming agree.
  """
  s = state._state if hasattr(state, '_state') else state
  return getKernelNameMin(s, splitGSU)


class RegisterAllocationMerges:
  """Kernels that took the name of an earlier kernel with another register allocation.

  The name records only the StinkyTofuRegisterAllocation mode, so two configs
  with one mode are one kernel, built with the first. Spellings of one config
  are not merges. warn() reports each pair of configs once.
  """

  def __init__(self):
    self._merged = {}

  def add(self, built, merged, name: str) -> None:
    pair = (_registerAllocationConfig(built), _registerAllocationConfig(merged))
    if pair[0] != pair[1]:
      self._merged.setdefault(pair, [name, 0])[1] += 1

  def warn(self, consequence: str) -> None:
    for (built, merged), (name, count) in self._merged.items():
      printWarning(
          f"StinkyTofuRegisterAllocation {merged!r} is not built for {count} kernel(s): "
          f"each has the name of an earlier kernel with {built!r}, and a kernel name "
          f"records only the mode. {consequence} First: {name}")


def _registerAllocationConfig(kernel):
  state = kernel._state if hasattr(kernel, '_state') else kernel
  key = "StinkyTofuRegisterAllocation"
  # Not .get(): tests pass MagicMock kernels, whose .get() ignores the default.
  return parseStinkyTofuRegisterAllocation(state[key] if key in state else 0)[0]


# Parameters that are "internal args" — runtime dispatch parameters that don't
# affect the generated kernel assembly. Two kernels differing only in these
# fields compile to identical code objects.
_INTERNAL_ARGS = (
    "WorkGroupMapping",
    # "WorkGroupMappingXCC", # WGMXCC affects asm code gen
    "WorkGroupMappingXCCGroup",
    "StaggerU",
    "StaggerUStride",
    "StaggerUMapping",
    "GlobalSplitUCoalesced",
    "GlobalSplitUWorkGroupMappingRoundRobin",
    "SFCWGM",
)
_SOLUTION_EXTRA_PARAMS = (
    "WorkGroupMapping",
    "WorkGroupMappingXCCGroup",
    "StaggerU",
    "StaggerUStride",
    "StaggerUMapping",
    "GlobalSplitUCoalesced",
    "GlobalSplitUWorkGroupMappingRoundRobin",
)
_CONDITIONAL_EXTRA_PARAMS = frozenset((
    "MIWaveTile",
    "ThreadTile",
    "DebugStreamK",
    "StreamKAtomic",
    "MbskPrefetchMethod",
    "DebugPersistentKernelLoopForever",
    "DebugDisableInstrMask",
    "TDMFuse",
    "StoreCachelineAlign",
    "StinkyTofuRegisterAllocation",
    "A2ASubRounds",
    "A2APeerGroups",
    "LDSSegmentBRotate",
    "ClusterAIDMapping",
))
_MISSING = object()
_SMALL_INT_STR = {i: (str(i) if i >= 0 else f"n{-i}") for i in range(-16, 4097)}
_COMPOSITE_TYPES = (dict, list, tuple)

def getKeyNoInternalArgs(state, splitGSU: bool) -> str:
  """Identify solution records, including tuning inputs and library placement.

  This key preserves distinct records during library collection. Code generation
  uses getKernelCompileKey after collection to group their emitted symbols.
  """
  # Work on the raw dict to avoid Solution.__setitem__ invalidating _name cache
  s = state._state if hasattr(state, '_state') else state
  pt = s["ProblemType"]

  # Save originals
  backups = {k: s[k] for k in _INTERNAL_ARGS}
  gsu_backup = s["GlobalSplitU"]
  gg_backup = pt["GroupedGemm"]

  # Mask internal args. GroupedGemm normally does not change the generated
  # assembly, so it is masked to dedup grouped/non-grouped kernels. But when
  # SupportUserArgs is set, the batch-offset codegen (KernelWriterAssembly /
  # Signature) is gated on GroupedGemm, so grouped and non-grouped kernels
  # differ and must keep distinct keys -- preserve the real value in that case.
  if "SupportUserArgs" not in pt or not pt["SupportUserArgs"]:
    pt["GroupedGemm"] = False
  if splitGSU:
    s["GlobalSplitU"] = "M" if (gsu_backup > 1 or gsu_backup == -1) else gsu_backup
  elif gsu_backup != 0:
    s["GlobalSplitU"] = "M"
  for k in _INTERNAL_ARGS:
    s[k] = "M"

  try:
    key = _getName(s, getRequiredParametersFull(), splitGSU, False)
  finally:
    pt["GroupedGemm"] = gg_backup
    s["GlobalSplitU"] = gsu_backup
    for k in _INTERNAL_ARGS:
      s[k] = backups[k]

  # Include codeObjectFile and DeviceNames in the key to prevent
  # over-deduplication across different code object files / devices.
  # The old code returned a Solution object whose __hash__ included these
  # fields, so kernels targeting different .co files were kept separate.
  cof = s.get("codeObjectFile", "")
  dn = str(s.get("DeviceNames", ""))
  return key + cof + dn


@lru_cache(maxsize=None)
def getParameterNameAbbreviation( name: str ):
  return ''.join(c for c in name if c.isupper())


@ lru_cache(maxsize=None)
def getPrimitiveParameterValueAbbreviation(key, value):
  if isinstance(value, str):
    return getParameterNameAbbreviation(value)
  elif isinstance(value, bool):
    return "1" if value else "0"
  elif isinstance(value, int):
    if value >= 0:
      return "%u" % value
    else: # -1 -> n1
      return "n%01u" % abs(value)
  elif isinstance(value, ProblemType): # will need to deal with this
    return str(value)
  elif isinstance(value, float):
    val1 = int(value)
    val2 = int(round(value*100)) - int(value)*100
    if val2 > 0:
      s =  "%dp%s" % (val1,str(val2).zfill(2))
    else:
      s = "%d" % (val1)
    return s


_DEFAULT_GET_PRIMITIVE_ABBREV = getPrimitiveParameterValueAbbreviation


def _registerAllocationAbbreviation(value) -> str:
  """STRA's value: the mode alone. The rest of the config stays in the solution
  and is not part of the kernel name; RegisterAllocationMerges reports configs
  that a shared name merges."""
  return "%u" % parseStinkyTofuRegisterAllocation(value)[1]


def getParameterValueAbbreviation(key, value):
  if key == "ISA":
    return f"{value[0]}{value[1]}{value[2]:x}"
  if key == "StinkyTofuRegisterAllocation":
    return _registerAllocationAbbreviation(value)
  t = type(value)
  if getPrimitiveParameterValueAbbreviation is _DEFAULT_GET_PRIMITIVE_ABBREV:
    if t is int:
      s = _SMALL_INT_STR.get(value)
      if s is not None:
        return s
      return str(value) if value >= 0 else f"n{-value}"
    if t is bool:
      return "1" if value else "0"
    if t is str:
      return getParameterNameAbbreviation(value)
  if not isinstance(value, _COMPOSITE_TYPES):
    return getPrimitiveParameterValueAbbreviation(key, value)
  elif t is tuple or isinstance(value, tuple):
    return ''.join(str(v) for v in value)
  elif t is list or isinstance(value, list):
    return '_'.join(getParameterValueAbbreviation(key, v) for v in value)
  elif isinstance(value, dict):
    return "_".join(f"{pos:d}{k:d}" for pos,k in value.items())


@lru_cache(maxsize=None)
def _sortedParamEntries(requiredParameters: frozenset, ignoreInternalArgs: bool):
  """Pre-sort all potentially emitted parameter (key, abbrev) pairs once."""
  allKeys = set(requiredParameters)
  allKeys.add("GlobalSplitU")
  if not ignoreInternalArgs:
    allKeys.update(_SOLUTION_EXTRA_PARAMS)
  allKeys.update(_CONDITIONAL_EXTRA_PARAMS)
  allKeys.discard("CustomKernel")
  return tuple((k, getParameterNameAbbreviation(k)) for k in sorted(allKeys))


def _nameSafe(value) -> str:
  """Filename-safe text for a tuning value ('-' -> 'n', '.' -> 'p'; other symbols dropped)."""
  return re.sub(r"[^A-Za-z0-9]", "", str(value).replace("-", "n").replace(".", "p"))


def _getName(state, requiredParameters: frozenset, splitGSU: bool, ignoreInternalArgs, _ptStrCache=None):
  if hasattr(state, "_state"):
    state = state._state

  ck = state.get("CustomKernel")
  # CustomKernel.name on a generated kernel is the assembly identity.
  # Solution names (ignoreInternalArgs=False) still append the runtime
  # dispatch tokens below: WGM, WGMXCCG, SU, SUM, SUS, GSUC, GSUWGMRR.
  # Handwritten kernels have no parameter encoding, so the stamped name
  # is the whole name for both callers.
  generated = isinstance(ck, dict) and bool(ck.get("generated", False))
  if isinstance(ck, dict) and ck.get("name") and (not generated or ignoreInternalArgs):
    return ck["name"]
  if state.get("CustomKernelName", ""):
    return state["CustomKernelName"]

  gsuBackup = state["GlobalSplitU"]
  pt = state["ProblemType"]
  ptState = pt.state if isinstance(pt, ProblemType) else pt
  ggBackup = ptState["GroupedGemm"]
  wgmxccBackup = state["WorkGroupMappingXCC"]
  gsuChanged = False
  ggChanged = False
  wgmxccChanged = False

  try:
    # Fixed XCC mappings share code except when dynamic/hybrid work queues
    # need to preserve the raw launch rank for a multi-XCC mapping.
    if wgmxccBackup != -1:
      newWgmXcc = (
          2 if state.get("WorkAssignment") in ("DynamicWorkQueue", "Hybrid")
          and state.get("PersistentXCCMapping", 0) != 0
          and wgmxccBackup > 1 else 1
      )
      if newWgmXcc != wgmxccBackup:
        state["WorkGroupMappingXCC"] = newWgmXcc
        wgmxccChanged = True

    if ignoreInternalArgs:
      # GroupedGemm is masked so kernels differing only in GroupedGemm dedup to
      # one key. When SupportUserArgs is set the batch-offset codegen depends on
      # GroupedGemm, so grouped and non-grouped kernels are not identical and must
      # keep distinct keys -- preserve the real value in that case.
      if ggBackup and not ptState.get("SupportUserArgs"):
        ptState["GroupedGemm"] = False
        ggChanged = True
      if splitGSU:
        if gsuBackup > 1 or gsuBackup == -1:
          state["GlobalSplitU"] = "M"
          gsuChanged = True

    skip = set()
    tps = state.get("TileProcessingStrategy", "None")
    if tps != "StreamK":
      skip.add("StreamKFixupTreeReduction")
      if state.get("StreamKAtomic", 0) == 0:
        skip.add("StreamKAtomic")
      if state.get("DebugStreamK", 0) == 0:
        skip.add("DebugStreamK")
    else:
      if "StreamKAtomic" not in requiredParameters and state.get("StreamKAtomic", 0) == 0:
        skip.add("StreamKAtomic")
      if "DebugStreamK" not in requiredParameters and state.get("DebugStreamK", 0) == 0:
        skip.add("DebugStreamK")
    if tps == "None":
      skip.add("WorkAssignment")
      skip.add("PersistentXCCMapping")
      skip.add("WorkQueueStealing")
    for dbgKey in ("MbskPrefetchMethod", "DebugPersistentKernelLoopForever", "DebugDisableInstrMask"):
      if dbgKey not in requiredParameters and state.get(dbgKey, 0) == 0:
        skip.add(dbgKey)

    # LDSTrStoreShuffle 0 emits byte-identical assembly to a kernel generated before the parameter
    # existed, so encoding AS0 would rename every kernel in the library without changing one
    # instruction. Omit it at 0 and let 1/2 carry the tag; absence therefore means 0, and the
    # three values still map to three distinct names.
    if not state.get("LDSTrStoreShuffle", 0):
      skip.add("LDSTrStoreShuffle")

    # PostLoopStoreInNll changes codegen only when it is ON, and
    # assignPostLoopStoreInNll resolves it independently of isMxf4SubtilePath -- an
    # NT/NN/TT fp4 subtile kernel can carry it ON while isMxf4SubtilePath is False, and
    # dropping it there gave the ON and OFF variants one name and one .s file. Naming it
    # unconditionally would append PLSIN0 to every kernel in the library and change its
    # name hash, so keep it only where the fused store can exist.
    #
    # The flag alone is not a safe test: Solution.__init__ pre-fills it from
    # defaultSolution (True) before derivation, so a solution rejected ahead of
    # assignPostLoopStoreInNll keeps a stale True it never earned.
    #
    # What separates a resolved flag from that default is
    # AssignedDerivedParameters: the gate runs inside derivation and the flag is
    # set at the end of it, so an underived solution cannot pass this test and a
    # derived one needs no datatype test -- assignPostLoopStoreInNll has already
    # applied one, and anything that failed it reads False here.
    #
    # Asking the types as well is not a stronger test, it is a different one,
    # and they disagree: the datatype predicates answer "not in scope" on a
    # state whose ProblemType still holds raw values (see
    # test_partially_built_state_is_out_of_scope), which is the conservative
    # answer for a scope gate and the wrong one for a name. It gave one MXFP8
    # solution a kernel named PLSIN1 and a benchmark column without it, because
    # the two names were taken either side of that representation change.
    plsinReachable = (bool(state.get("AssignedDerivedParameters", False))
                      and bool(state.get("PostLoopStoreInNll", False))
                      and bool(state.get("UseSubtileImpl", False)))
    mxf4Subtile = None
    if not plsinReachable:
      mxf4Subtile = isMxf4SubtilePath(state)
      if not mxf4Subtile:
        skip.add("PostLoopStoreInNll")

    if ignoreInternalArgs:
      # In split mode, GSU>1 and auto GSU use the distinct GSUM kernel name.
      # Decide from the numeric value saved before GlobalSplitU was masked to "M".
      if gsuBackup == 1 or (not splitGSU and (gsuBackup > 0 or gsuBackup == -1)):
        skip.add("GlobalSplitU")

    if isinstance(pt, ProblemType):
      if _ptStrCache is not None:
        ptKey = (id(pt), bool(ptState["GroupedGemm"]))
        ptStr = _ptStrCache.get(ptKey)
        if ptStr is None:
          ptStr = str(pt)
          _ptStrCache[ptKey] = ptStr
      else:
        ptStr = str(pt)
    else:
      ptStr = str(ProblemType(pt, printIndexAssignmentInfo=False))
    components = [ptStr]

    if "MacroTile0" in state \
        and "MacroTile1" in state \
        and "DepthU" in state:
      components.append(f'{getParameterNameAbbreviation("MacroTile")}{state["MacroTile0"]}x{state["MacroTile1"]}x{state["DepthU"]}')

    if "MatrixInstM" in state:
      # Use the physical opcode dims (MIBlock) for the name, not the possibly-swapped
      # effective MatrixInstM/N, so the kernel identity matches the user-specified MI.
      _miName = state.get("MIBlock", [state["MatrixInstM"], state["MatrixInstN"]])
      components.append(f'{getParameterNameAbbreviation("MatrixInstruction")}{_miName[0]}x{_miName[1]}x{state["MatrixInstB"]}')
      if "ThreadTile" not in requiredParameters:
        skip.add("ThreadTile")
    else:
      if "MIWaveTile" not in requiredParameters:
        skip.add("MIWaveTile")

    if state["UseCustomMainLoopSchedule"]:
      components.append('CMS')

    components.append('SN')
    isp = state.get("InternalSupportParams")
    plav = isp.get("PersistentLoopArgsVersion", 0) if isp else 0
    if tps == "DataParallel" or plav == 2:
      components.append(f'PLAV{plav}')

    # Skip SFA tag if using default wgm algo
    if "SpaceFillingAlgo" in requiredParameters and len(state["SpaceFillingAlgo"]) == 0:
      skip.add("SpaceFillingAlgo")

    # TDMFuse=0 is the arrangement every shipped kernel already has, so naming it
    # would rename all of them.
    if not state.get("TDMFuse", 0):
      skip.add("TDMFuse")

    # StoreCachelineAlign only changes codegen on the gfx950 MXF4 subtile path, and there
    # only on kernels whose waves hold both halves of a line. Name it only where it acts,
    # so every other kernel keeps its existing name.
    isa = state.get("ISA")
    if not (
        isa is not None
        and len(isa) >= 2
        and isa[0] == 9
        and isa[1] == 5
        and storeCachelineAlignEnabled(state)
        and (mxf4Subtile if mxf4Subtile is not None else isMxf4SubtilePath(state))
    ):
      skip.add("StoreCachelineAlign")

    # TDMStoreInst off keeps the buffer_store epilogue, so naming it would rename every kernel.
    if not state.get("TDMStoreInst", False):
      skip.add("TDMStoreInst")

    # StinkyTofuRegisterAllocation=0 leaves Tensile's colouring, so naming it
    # would rename every kernel that does not opt in. Any other value changes
    # the colouring (and mode 3 changes which kernels are accepted), so it
    # stays in the name. Mode off is 0 whatever else the string says.
    stra = state.get("StinkyTofuRegisterAllocation", 0)
    if not stra or parseStinkyTofuRegisterAllocation(stra)[1] == 0:
      skip.add("StinkyTofuRegisterAllocation")

    if ptState.get("FusedA2A") != "A2AGemm":
      skip.add("A2ASubRounds")

    if not state.get("A2APeerGroups", 0):
      skip.add("A2APeerGroups")

    # LDSSegmentBRotate=0 is the default layout; naming it would rename every kernel.
    if not state.get("LDSSegmentBRotate", 0):
      skip.add("LDSSegmentBRotate")

    # ClusterAIDMapping=-1 (disabled) is the default; naming it would rename every kernel.
    if state.get("ClusterAIDMapping", -1) == -1:
      skip.add("ClusterAIDMapping")

    # PrefetchGL2Inc64Bit=False (32-bit increment) is the default; naming it would rename every kernel.
    if not state.get("PrefetchGL2Inc64Bit", False):
      skip.add("PrefetchGL2Inc64Bit")
    # PrefetchGL2SAddr=False (vgpr-pair address) is the default; naming it would rename every kernel.
    if not state.get("PrefetchGL2SAddr", False):
      skip.add("PrefetchGL2SAddr")
    # MXScaleVgprInterleaveExtraVgpr=False (interleave within the default VGPR span) is the default;
    # naming it would rename every kernel.
    if not state.get("MXScaleVgprInterleaveExtraVgpr", False):
      skip.add("MXScaleVgprInterleaveExtraVgpr")

    append = components.append
    stateGet = state.get
    smallInts = _SMALL_INT_STR
    for key, abbrev in _sortedParamEntries(requiredParameters, ignoreInternalArgs):
      if key in skip:
        continue
      val = stateGet(key, _MISSING)
      if val is _MISSING:
        continue
      t = type(val)
      if key == "ISA":
        valStr = f"{val[0]}{val[1]}{val[2]:x}"
      elif key == "StinkyTofuRegisterAllocation":
        valStr = _registerAllocationAbbreviation(val)
      elif t is int:
        valStr = smallInts.get(val)
        if valStr is None:
          valStr = str(val) if val >= 0 else f"n{-val}"
      elif t is bool:
        valStr = "1" if val else "0"
      elif t is str:
        valStr = getParameterNameAbbreviation(val)
      else:
        valStr = getParameterValueAbbreviation(key, val)
      append(f"{abbrev}{valStr}")

    # Tuning-only StinkyTofu overrides change the asm, so tag the name; absent when unused.
    stinkyTune = state.get("_StinkyTofuParameters")
    if stinkyTune:
      append("STP")
      components.extend(f"{k}{_nameSafe(v)}" for k, v in sorted(stinkyTune.items()))

    return '_'.join(components)
  finally:
    if gsuChanged:
      state["GlobalSplitU"] = gsuBackup
    if ggChanged:
      ptState["GroupedGemm"] = ggBackup
    if wgmxccChanged:
      state["WorkGroupMappingXCC"] = wgmxccBackup


def shortenFileBaseName(base: str) -> str:
  if len(base) <= MAX_FILENAME_LENGTH:
    return base
  pivot = MAX_FILENAME_LENGTH * 3 // 4
  firstPart = base[:pivot]
  secondPart = base[pivot:]
  secondHash = hashlib.sha256(secondPart.encode()).digest()
  secondPart = base64.b64encode(secondHash, b'_-').decode()
  return firstPart + secondPart


def shortenFileBase(splitGSU, kernel):
  return shortenFileBaseName(getKernelNameMin(kernel, splitGSU))


def getKernelFileBase(splitGSU: bool, kernel, kernelName=None):
  ck = kernel.get("CustomKernel")
  if isinstance(ck, dict) and ck.get("name") and not ck.get("generated", False):
    fileBase = ck["name"]
  elif kernel.get("CustomKernelName", ""):
    fileBase = kernel["CustomKernelName"]
  else:
    fileBase = (
        shortenFileBaseName(kernelName)
        if kernelName is not None
        else shortenFileBase(splitGSU, kernel)
    )
  return fileBase


def getKernelNameMin(kernel, splitGSU: bool, *, _ptStrCache=None):
  if _ptStrCache is None:
    return _getName(kernel, getRequiredParametersMin(), splitGSU, True)
  return _getName(kernel, getRequiredParametersMin(), splitGSU, True, _ptStrCache=_ptStrCache)


def getSolutionNameMin(solution, splitGSU: bool, *, _ptStrCache=None):
  if _ptStrCache is None:
    return _getName(solution, getRequiredParametersMin(), splitGSU, False)
  return _getName(solution, getRequiredParametersMin(), splitGSU, False, _ptStrCache=_ptStrCache)


def getSolutionNameFull(state, splitGSU: bool, *, _ptStrCache=None):
  if _ptStrCache is None:
    return _getName(state, getRequiredParametersFull(), splitGSU, False)
  return _getName(state, getRequiredParametersFull(), splitGSU, False, _ptStrCache=_ptStrCache)
