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
from functools import lru_cache

from ..Common.Constants import MAX_FILENAME_LENGTH
from ..Common.RequiredParameters import getRequiredParametersMin, getRequiredParametersFull
from ..Common.Utilities import isMxf4SubtilePath, printWarning, storeCachelineAlignEnabled
from ..Common.ValidParameters import parseStinkyTofuRegisterAllocation
from ..Components.LoopModel.Order import FACTOR_PARAM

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
  compositieTypes = (dict, list, tuple,)
  if not isinstance(value, compositieTypes):
    return getPrimitiveParameterValueAbbreviation(key, value)
  elif isinstance(value, tuple):
    return ''.join(str(v) for v in value)
  elif isinstance(value, list):
    return '_'.join(getParameterValueAbbreviation(key, v) for v in value)
  elif isinstance(value, dict):
    return "_".join(f"{pos:d}{k:d}" for pos,k in value.items())


def _nameSafe(value) -> str:
  """Filename-safe text for a tuning value ('-' -> 'n', '.' -> 'p'; other symbols dropped)."""
  return re.sub(r"[^A-Za-z0-9]", "", str(value).replace("-", "n").replace(".", "p"))


def _resolvePrefetchGL2Entry(state):
  """Resolves an input -1 of a state that holds what the auto rule reads; returns False for one that does not."""
  from ..Components import GL2EntryPrefetch  # not at the top: Components import SolutionStructs
  if not GL2EntryPrefetch.resolvable(state):
    return False
  # rocisa's GlobalPrefetchSize, 256 on every ISA: merge_library and geko run without rocisa.
  GL2EntryPrefetch.resolve(state, (12, 5, 0), 256)
  return True


def _resolvePrefetchGL2Write(state):
  """As _resolvePrefetchGL2Entry. The library build knows the target's MTypeNC (auto is off where it holds); a logic
  file's solution has its file's ArchitectureName (gfx1250 and gfx1250-strict share an ISA), when the caller adds it."""
  from ..Common.Capabilities import archCapOverrides
  from ..Components import GL2WritePrefetch
  if not GL2WritePrefetch.resolvable(state):
    return False
  # A cache hint key without a tensor is every tensor's, D's too (Solution.assignDerivedParameters).
  state.update({key + "D": state[key] for key in ("TemporalHint", "NonTemporal") if state.get(key, -1) != -1})
  # False is rocisa's MTypeNC on this ISA, which only an architecture's override changes.
  caps = archCapOverrides(state.get("ArchitectureName") or "gfx1250").get("archCaps", {})
  GL2WritePrefetch.resolve(state, (12, 5, 0), caps.get("MTypeNC", False))
  return True


# The switches of gfx1250 kernels that an input -1 (auto) turns on or off per kernel, each with what resolves that -1 in
# a state: a gfx1250 kernel name carries a switch that is on (_gfx1250Switches).
GFX1250_SWITCHES = {"PrefetchGL2Entry": _resolvePrefetchGL2Entry, "PrefetchGL2Write": _resolvePrefetchGL2Write}


def _gfx1250Switches(state):
  """{switch: 1} of the GFX1250_SWITCHES that are on in a gfx1250 state, else {}: a kernel without the code keeps its
  name. A logic file's solution (its raw ProblemType, as merge_library and geko name it) that holds the input -1, or no
  key (the default -1), takes the value the library build resolves it to (Solution), resolved on a copy; a Solution's
  state is named with what it holds."""
  if tuple(state.get("ISA", ())) != (12, 5, 0):
    return {}
  values = {key: state[key] for key in GFX1250_SWITCHES if key in state}
  unresolved = [key for key in GFX1250_SWITCHES if values.get(key, -1) == -1]
  if unresolved and not isinstance(state["ProblemType"], ProblemType):
    view = dict(state, ProblemType=ProblemType(state["ProblemType"], printIndexAssignmentInfo=False))
    for key in unresolved:
      view[key] = -1
      if GFX1250_SWITCHES[key](view):
        values[key] = view[key]
  return {key: value for key, value in values.items() if value == 1}


def _getName(state, requiredParameters: frozenset, splitGSU: bool, ignoreInternalArgs):

  ck = state.get("CustomKernel")
  # Handwritten kernels have no parameter encoding, so the stamped name is the
  # whole name for both callers.
  #
  # A generated kernel's CustomKernel.name only records the symbol codegen
  # emitted (CustomKernel.FromOriginalState requires the key). It is not read
  # back here: the name is derived from the live state below, so a parameter that
  # changes after a stamp is written (a new default, or an override such as the
  # CompactLoopStore -> False ones in Solution.py) is in the name by
  # construction. Solution names (ignoreInternalArgs=False) append the runtime
  # dispatch tokens: WGM, WGMXCCG, SU, SUM, SUS, GSUC, GSUWGMRR.
  if isinstance(ck, dict) and ck.get("name") and not ck.get("generated", False):
    return ck["name"]
  if state.get("CustomKernelName", ""):
    return state["CustomKernelName"]

  # Ahead of the masks below, which the resolution must not see.
  switches = _gfx1250Switches(state)
  gsuBackup = state["GlobalSplitU"]
  ggBackup = state["ProblemType"]["GroupedGemm"]
  wgmxccBackup = state["WorkGroupMappingXCC"]

  try:
    # Fixed XCC mappings share code except when dynamic/hybrid work queues
    # need to preserve the raw launch rank for a multi-XCC mapping.
    if state["WorkGroupMappingXCC"] != -1:
      state["WorkGroupMappingXCC"] = (
          2 if state.get("WorkAssignment") in ("DynamicWorkQueue", "Hybrid")
          and state.get("PersistentXCCMapping", 0) != 0
          and state["WorkGroupMappingXCC"] > 1 else 1
      )

    if ignoreInternalArgs:
      # GroupedGemm is masked so kernels differing only in GroupedGemm dedup to
      # one key. When SupportUserArgs is set the batch-offset codegen depends on
      # GroupedGemm, so grouped and non-grouped kernels are not identical and must
      # keep distinct keys -- preserve the real value in that case.
      if "SupportUserArgs" not in state["ProblemType"] or not state["ProblemType"]["SupportUserArgs"]:
        state["ProblemType"]["GroupedGemm"] = False
      if splitGSU:
        state["GlobalSplitU"] = "M" if (state["GlobalSplitU"] > 1 or state["GlobalSplitU"] == -1) else state["GlobalSplitU"]

    requiredParametersTemp = set(requiredParameters.union(["GlobalSplitU"]))
    if state.get("TileProcessingStrategy", "None") != "StreamK":
      requiredParametersTemp.difference_update({"StreamKAtomic", "StreamKFixupTreeReduction", "DebugStreamK"})
    if state.get("TileProcessingStrategy", "None") == "None":
      requiredParametersTemp.difference_update({"WorkAssignment", "PersistentXCCMapping", "WorkQueueStealing"})

    # LDSTrStoreShuffle 0 emits byte-identical assembly to a kernel generated before the parameter
    # existed, so encoding AS0 would rename every kernel in the library without changing one
    # instruction. Omit it at 0 and let 1/2 carry the tag; absence therefore means 0, and the
    # three values still map to three distinct names.
    if not state.get("LDSTrStoreShuffle", 0):
      requiredParametersTemp.discard("LDSTrStoreShuffle")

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
    if not isMxf4SubtilePath(state) and not plsinReachable:
      requiredParametersTemp.discard("PostLoopStoreInNll")

    if ignoreInternalArgs:
      # In split mode, GSU>1 and auto GSU use the distinct GSUM kernel name.
      # Decide from the numeric value saved before GlobalSplitU was masked to "M".
      if gsuBackup == 1 or (not splitGSU and (gsuBackup > 0 or gsuBackup == -1)):
        requiredParametersTemp.discard("GlobalSplitU")
    else:
      requiredParametersTemp = requiredParametersTemp.union(["WorkGroupMapping",
                                                            #  "WorkGroupMappingXCC", # WGMXCC affects asm code gen
                                                             "WorkGroupMappingXCCGroup",
                                                             "StaggerU",
                                                             "StaggerUStride",
                                                             "StaggerUMapping",
                                                             "GlobalSplitUCoalesced",
                                                             "GlobalSplitUWorkGroupMappingRoundRobin"])
    pt = state["ProblemType"]
    if isinstance(pt, ProblemType):
      components = [str(pt)]
    else:
      components = [str(ProblemType(pt, printIndexAssignmentInfo=False))]

    if "MacroTile0" in state \
        and "MacroTile1" in state \
        and "DepthU" in state:
      components.append(f'{getParameterNameAbbreviation("MacroTile")}{state["MacroTile0"]}x{state["MacroTile1"]}x{state["DepthU"]}')

    if "MatrixInstM" in state:
      # Use the physical opcode dims (MIBlock) for the name, not the possibly-swapped
      # effective MatrixInstM/N, so the kernel identity matches the user-specified MI.
      _miName = state.get("MIBlock", [state["MatrixInstM"], state["MatrixInstN"]])
      components.append(f'{getParameterNameAbbreviation("MatrixInstruction")}{_miName[0]}x{_miName[1]}x{state["MatrixInstB"]}')
      requiredParametersTemp.add("MIWaveTile")
    else:
      requiredParametersTemp.add("ThreadTile")

    if state["UseCustomMainLoopSchedule"]:
      components.append('CMS')

    components.append('SN')
    if (state.get("TileProcessingStrategy") == "DataParallel"
        or state.get("InternalSupportParams", {}).get("PersistentLoopArgsVersion", 0) == 2):
      components.append(f'PLAV{state.get("InternalSupportParams", {}).get("PersistentLoopArgsVersion", 0)}')

    # Skip SFA tag if using default wgm algo
    if "SpaceFillingAlgo" in requiredParametersTemp and len(state["SpaceFillingAlgo"]) == 0:
      requiredParametersTemp.discard("SpaceFillingAlgo")

    # Non-default debug modes replace or remove generated control flow.
    for key in ("DebugStreamK", "StreamKAtomic", "MbskPrefetchMethod", "DebugPersistentKernelLoopForever",
                "DebugDisableInstrMask"):
      if state.get(key, 0) != 0:
        requiredParametersTemp.add(key)

    # TDMFuse=0 is the arrangement every shipped kernel already has, so naming it
    # would rename all of them.
    if state.get("TDMFuse", 0):
      requiredParametersTemp.add("TDMFuse")
    else:
      requiredParametersTemp.discard("TDMFuse")

    # StoreCachelineAlign only changes codegen on the gfx950 MXF4 subtile path, and there
    # only on kernels whose waves hold both halves of a line. Name it only where it acts,
    # so every other kernel keeps its existing name.
    if storeCachelineAlignEnabled(state) \
        and tuple(state.get("ISA", ())[:2]) == (9, 5) and isMxf4SubtilePath(state):
      requiredParametersTemp.add("StoreCachelineAlign")
    else:
      requiredParametersTemp.discard("StoreCachelineAlign")

    # TDMStoreInst off keeps the buffer_store epilogue, so naming it would rename every kernel.
    if not state.get("TDMStoreInst", False):
      requiredParametersTemp.discard("TDMStoreInst")

    # StinkyTofuRegisterAllocation=0 leaves Tensile's colouring, so naming it
    # would rename every kernel that does not opt in. Any other value changes
    # the colouring (and mode 3 changes which kernels are accepted), so it
    # stays in the name. Mode off is 0 whatever else the string says.
    if parseStinkyTofuRegisterAllocation(state.get("StinkyTofuRegisterAllocation", 0))[1] != 0:
      requiredParametersTemp.add("StinkyTofuRegisterAllocation")
    else:
      requiredParametersTemp.discard("StinkyTofuRegisterAllocation")

    if pt.get("FusedA2A") == "A2AGemm":
      requiredParametersTemp.add("A2ASubRounds")
    else:
      requiredParametersTemp.discard("A2ASubRounds")

    if state.get("A2APeerGroups", 0):
      requiredParametersTemp.add("A2APeerGroups")
    else:
      requiredParametersTemp.discard("A2APeerGroups")

    # LDSSegmentBRotate=0 is the default layout; naming it would rename every kernel.
    for _rotateKey in ("LDSSegmentARotate", "LDSSegmentBRotate"):
      if state.get(_rotateKey, 0):
        requiredParametersTemp.add(_rotateKey)
      else:
        requiredParametersTemp.discard(_rotateKey)

    # ClusterAIDMapping=-1 (disabled) is the default; naming it would rename every kernel.
    if state.get("ClusterAIDMapping", -1) != -1:
      requiredParametersTemp.add("ClusterAIDMapping")
    else:
      requiredParametersTemp.discard("ClusterAIDMapping")

    # PrefetchGL2Inc64Bit=False (32-bit increment) is the default; naming it would rename every kernel.
    if not state.get("PrefetchGL2Inc64Bit", False):
      requiredParametersTemp.discard("PrefetchGL2Inc64Bit")
    # PrefetchGL2SAddr=False (vgpr-pair address) is the default; naming it would rename every kernel.
    if not state.get("PrefetchGL2SAddr", False):
      requiredParametersTemp.discard("PrefetchGL2SAddr")
    # The GFX1250_SWITCHES are named on gfx1250 when on (1, auto mode's decision included), and left out when off like
    # the parameters here at their default: a kernel without the code keeps its name. Other architectures never
    # generate the code.
    requiredParametersTemp.difference_update(GFX1250_SWITCHES)
    requiredParametersTemp.update(switches)
    # MXScaleVgprInterleaveExtraVgpr=False (interleave within the default VGPR span) is the default;
    # naming it would rename every kernel.
    if not state.get("MXScaleVgprInterleaveExtraVgpr", False):
      requiredParametersTemp.discard("MXScaleVgprInterleaveExtraVgpr")

    # An equal pair says nothing the scalar does not, so it collapses onto it; a differing pair
    # REPLACES the scalar, which could not have said it. Either way the name states it once.
    for _scalar in ("PrefetchLocalRead", "ClusterLocalRead"):
      _a, _b = state.get(_scalar + "A", -1), state.get(_scalar + "B", -1)
      if _a == _b:
        requiredParametersTemp.discard(_scalar + "A")
        requiredParametersTemp.discard(_scalar + "B")
      else:
        requiredParametersTemp.update((_scalar + "A", _scalar + "B"))
        requiredParametersTemp.discard(_scalar)

    # Same rule for the split, whose scalar is the BOOL that only an equal 0/1 pair can spell;
    # an equal pair of any other factor has no scalar spelling and keeps the pair.  An unresolved
    # -1 (the LoopModelAutoSelect default) splits nothing, so it spells like 0.
    _sa = max(0, int(state.get("TDMSplitA", 0) or 0))
    _sb = max(0, int(state.get("TDMSplitB", 0) or 0))
    if _sa == _sb and _sa in (0, 1):
      requiredParametersTemp.add("TDMSplit")
      requiredParametersTemp.discard("TDMSplitA")
      requiredParametersTemp.discard("TDMSplitB")
    else:
      requiredParametersTemp.update(("TDMSplitA", "TDMSplitB"))
      requiredParametersTemp.discard("TDMSplit")

    # Registers calculates every value; names describe the final schedule.
    for _registerParam in ("VgprGroupA", "VgprGroupB", "VgprAllocA", "VgprAllocB"):
      if state.get("UseLoopModel", False):
        requiredParametersTemp.add(_registerParam)
      else:
        requiredParametersTemp.discard(_registerParam)

    # The search writes what it picked into the solution, so the switch names nothing.
    requiredParametersTemp.discard("LoopModelAutoSelect")

    # Same rule for the LoopModel knobs: UseLoopModel=False is every shipped kernel, and the
    # traversal order only exists on that path, so neither is named off it.
    if state.get("UseLoopModel", False):
      requiredParametersTemp.update(("UseLoopModel", "WmmaInnerOrder", "WmmaOuterOrder"))
    else:
      requiredParametersTemp.difference_update(
          ("UseLoopModel", "WmmaInnerOrder", "WmmaOuterOrder"))

    # The factor IS the nest, so it is named whenever it makes an axis -- including where
    # TDMSplit pins it, which the name would otherwise only imply.  A factor of 1 adds no
    # axis and naming it would rename every kernel that has none.
    for _factorParam in FACTOR_PARAM.values():
      if state.get("UseLoopModel", False) and int(state.get(_factorParam, 1) or 1) > 1:
        requiredParametersTemp.add(_factorParam)
      else:
        requiredParametersTemp.discard(_factorParam)

    for key in sorted(requiredParametersTemp):
      if key in switches:
        value = switches[key]
      elif key not in state or key == "CustomKernel":
        continue
      else:
        value = state[key]
      components.append(f'{getParameterNameAbbreviation(key)}{getParameterValueAbbreviation(key, value)}')

    # Tuning-only StinkyTofu overrides change the asm, so tag the name; absent when unused.
    stinkyTune = state.get("_StinkyTofuParameters")
    if stinkyTune:
      components.append("STP")
      components.extend(f"{k}{_nameSafe(v)}" for k, v in sorted(stinkyTune.items()))

    return '_'.join(components)
  finally:
    state["GlobalSplitU"] = gsuBackup
    state["ProblemType"]["GroupedGemm"] = ggBackup
    state["WorkGroupMappingXCC"] = wgmxccBackup


def shortenFileBase(splitGSU, kernel):
  base = getKernelNameMin(kernel, splitGSU)
  if len(base) <= MAX_FILENAME_LENGTH:
    return base
  import hashlib
  import base64
  pivot = MAX_FILENAME_LENGTH * 3 // 4
  firstPart = base[:pivot]
  secondPart = base[pivot:]
  secondHash = hashlib.sha256(secondPart.encode()).digest()
  secondPart = base64.b64encode(secondHash, b'_-').decode()
  return firstPart + secondPart


def getKernelFileBase(splitGSU: bool, kernel):
  ck = kernel.get("CustomKernel")
  if isinstance(ck, dict) and ck.get("name") and not ck.get("generated", False):
    fileBase = ck["name"]
  elif kernel.get("CustomKernelName", ""):
    fileBase = kernel["CustomKernelName"]
  else:
    fileBase = shortenFileBase(splitGSU, kernel)
  return fileBase


def getKernelNameMin(kernel, splitGSU: bool):
  return _getName(kernel, getRequiredParametersMin(), splitGSU, True)


def getSolutionNameMin(solution, splitGSU: bool):
  return _getName(solution, getRequiredParametersMin(), splitGSU, False)


def getSolutionNameFull(state, splitGSU: bool):
  return _getName(state, getRequiredParametersFull(), splitGSU, False)
