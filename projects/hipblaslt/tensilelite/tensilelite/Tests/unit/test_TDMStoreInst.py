# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Unit tests for TDMStoreInst: the store paths the switch picks, the one TDM block a final-D store becomes and the
cascade kernels with per-element outputs keep, solution validation, the kernel-name token, the LDS layout, the store modifiers and the emitted TDM block: its C load and the cache
hints of C, its fp16 and narrow store vectors, and the waits around it after StinkyTofu."""

import re
from collections import Counter, defaultdict
from copy import deepcopy

import pytest
from rocisa.enum import CacheScope, NonVolatile, TemporalHint

from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.ValidParameters import checkParametersAreValid, validParameters
from tensilelite.Components.GlobalWriteBatch import GlobalWriteBatchWriter
from tensilelite.Components.TDMStoreInst import DS_OFFSET_MAX, hasEpilogueSideEffects, \
  TDM_TILE_DIM_MAX, storesFinalD, tdmStoreBlocks, tdmStoreSinglePath, tdmStoreLdsBytes, tdmStoreLdsPads, tdmStoreLdsSplit, \
  tdmStoreModifiers, tdmStorePitch, tdmStoreRejectReason, tdmStoreVectorRejectReason
from tensilelite.SolutionStructs.Naming import getKernelNameMin

from emit_test_helpers import assert_every_vector_preload_barriers, emit_asm
from toolchain_test_helpers import copy_isa_info_map

pytestmark = pytest.mark.unit

# The ProblemType keys an override of _state may name; every other override goes to the solution.
_PROBLEM_TYPE_KEYS = {
  "DestDataType", "ComputeDataType", "HighPrecisionAccumulate", "FusedA2A", "UseE", "Gradient",
  "UseGateResidual", "GroupedGemm", "UseBias", "UseScaleAlphaVec", "UseScaleAB", "UseScaleCD",
  "ActivationType", "OutputAmaxD", "OutputPeerD",
}


def _state(**overrides):
  """The keys tdmStoreRejectReason, tdmStoreVectorRejectReason and the ExecutionPolicy helpers they call read, for a
  TDMStoreInst=True solution inside the supported configurations, with `overrides` applied."""
  problemType = {
    "DestDataType": DataType("b"),
    "ComputeDataType": DataType("s"),
    "HighPrecisionAccumulate": True,
    "FusedA2A": "Disabled",
    "UseE": False,
    "Gradient": False,
    "UseGateResidual": False,
    "UseScaleCD": False,
    "OutputAmaxD": False,
    "GroupedGemm": False,
    "UseBias": 0,
    "UseScaleAlphaVec": 0,
  }
  state = {
    "TDMStoreInst": True,
    "ISA": (12, 5, 0),
    "TileProcessingStrategy": "None",
    "WorkAssignment": "StaticGrid",
    "StreamKAtomic": 0,
    "PrefetchAcrossPersistent": 0,
    "ReuseAcrossPersistent": 0,
    "SuppressNoLoadLoop": False,
    "TDMInst": 3,
    "ScheduleIterAlg": 4,
    "HalfPLR": 0,
    "_HalfPLR": 0,
    "GlobalSplitU": 1,
    "GlobalSplitUAlgorithm": "MultipleBuffer",
    "AdaptiveGemmGSUA": 0,
    "UseSubtileImpl": False,
    "StoreRemapVectorWidth": 0,
    "CompactLoopStore": False,
    "MacroTile0": 256,
    "MacroTile1": 256,
    "NumThreads": 128,
    "WavefrontSize": 32,
    "EnableMatrixInstruction": True,
    "_VectorStore": 1,
    "StoreVectorWidth": 8,
    "VectorWidthA": 1,
    "VectorWidthB": 8,
    "AdaptiveGemm": 0,
    "LocalSplitU": 1,
    "PackedC0IndicesX": [0],
    "PackedC1IndicesX": [1],
    "ProblemType": problemType,
  }
  for key, value in overrides.items():
    (problemType if key in _PROBLEM_TYPE_KEYS else state)[key] = value
  # Off UseLoopModel the derived value is the request; `tdmStoreRejectReason` reads the former.
  state["_HalfPLR"] = state["HalfPLR"]
  return state


@pytest.mark.parametrize("dest, hpa", [("b", True), ("h", True), ("f8", True), ("b8", True), ("s", True), ("s", False)])
def test_accepts_output_types(dest, hpa):
  """fp32 D, with or without HighPrecisionAccumulate, and bf16, fp16, fp8 and bf8 D converted from fp32 accumulators."""
  assert tdmStoreRejectReason(_state(DestDataType=DataType(dest), HighPrecisionAccumulate=hpa)) is None


@pytest.mark.parametrize("dest", ["d", "c"])
def test_accepts_eight_byte_d_from_accumulators_of_its_type(dest):
  """fp64 D from fp64 and complex float D from complex float accumulators, which the block stages as 8-byte elements
  from their register pairs."""
  assert tdmStoreRejectReason(_state(DestDataType=DataType(dest), ComputeDataType=DataType(dest),
                                    HighPrecisionAccumulate=False)) is None


def test_accepts_int8_d_from_int32_accumulators():
  """int8 D from int32 accumulators, which the block stages as 1-byte elements."""
  assert tdmStoreRejectReason(_state(DestDataType=DataType("i8"), ComputeDataType=DataType("i"))) is None


def test_accepts_int32_d_from_int32_accumulators():
  """int32 D from int32 accumulators, which the block stages as 4-byte elements like fp32 D."""
  assert tdmStoreRejectReason(_state(DestDataType=DataType("i"), ComputeDataType=DataType("i"))) is None


def test_accepts_streamk3():
  assert tdmStoreRejectReason(_state(TileProcessingStrategy="StreamK", GlobalSplitU=0)) is None


_GSU_ALGORITHMS = [("MultipleBuffer", 0), ("SingleBuffer", 0), ("MultipleBufferSingleKernel", 0), ("AtomicDest", 0),
                   ("MultipleBufferSingleKernel", 1)]


@pytest.mark.parametrize("aga", [0, 1])
def test_accepts_static_gsu_with_mbsk(aga):
  """GlobalSplitU>1 with MultipleBufferSingleKernel: the last workgroup of a tile stores the reduced tile to D."""
  assert tdmStoreRejectReason(_state(GlobalSplitU=2, GlobalSplitUAlgorithm="MultipleBufferSingleKernel",
                                     AdaptiveGemmGSUA=aga)) is None


@pytest.mark.parametrize("algorithm, aga", _GSU_ALGORITHMS)
def test_accepts_dynamic_gsu(algorithm, aga):
  """GlobalSplitU=-1 with every algorithm and AdaptiveGemmGSUA: its GSU == 1 branch stores D directly."""
  assert tdmStoreRejectReason(_state(GlobalSplitU=-1, GlobalSplitUAlgorithm=algorithm, AdaptiveGemmGSUA=aga,
                                     UseBias=1, UseScaleAlphaVec=1)) is None


@pytest.mark.parametrize("overrides", [
  {"StoreRemapVectorWidth": -1},
  {"StoreRemapVectorWidth": 4},
  {"StoreRemapVectorWidth": 8},
  {"UseBias": 1},
  {"UseScaleAlphaVec": 1},
  {"UseScaleAlphaVec": 5},
  {"UseBias": 2},
  {"UseBias": 3},
  {"UseScaleAlphaVec": 2},
  {"UseScaleAlphaVec": 3},
  {"UseScaleAlphaVec": 6},
  {"UseScaleAlphaVec": 7},
  {"UseScaleAB": "Scalar"},
  {"UseScaleAB": "Vector"},
  {"UseScaleCD": True},
  {"GroupedGemm": True},
  {"ActivationType": "relu"},
  {"ActivationType": "hipblaslt_all"},
  {"UseBias": 1, "UseScaleAlphaVec": 1, "ActivationType": "hipblaslt_all",
   "TileProcessingStrategy": "StreamK", "GlobalSplitU": 0},
])
def test_accepts_supported_options(overrides):
  """StoreRemapVectorWidth (-1, which Solution resolves, 4 and 8), the
  epilogue vectors along M, N or either, also with the device-scalar bit of UseScaleAlphaVec, ScaleAB,
  ScaleCD, GroupedGemm and the activations."""
  assert tdmStoreRejectReason(_state(**overrides)) is None


def test_disabled_is_not_validated():
  assert tdmStoreRejectReason(_state(TDMStoreInst=False, ISA=(9, 5, 0), GlobalSplitU=4)) is None


_OUTPUT = "TDMStoreInst supports fp32 D, fp64, complex float and complex double D from accumulators of their type, " \
  "int32 and int8 D from int32 accumulators, and bf16, fp16, fp8 and bf8 D converted from fp32 accumulators"
_STREAMK = {"TileProcessingStrategy": "StreamK", "GlobalSplitU": 0}
_TILE = "TDMStoreInst requires the staged tile's tile_dim0 (data_size units) and tile_dim1 (columns per wave) to fit 16 bits"
_ADAPTIVE = "TDMStoreInst does not support AdaptiveGemm=1 without per-element outputs beyond C and D: such a kernel " \
  "stores each beta through one TDM block, with no store-width cascade for AdaptiveGemm=1 to extend"
_SNLL_REASON = "TDMStoreInst does not support SuppressNoLoadLoop with TDM loads outside HalfPLR and " \
  "ReuseAcrossPersistent: the last PrefetchGlobalRead iterations then zero only the buffer SRD limits, so their " \
  "tensor_load_to_lds still read past K"
_ZGEMM_STATE = {"DestDataType": DataType("z"), "ComputeDataType": DataType("z"), "HighPrecisionAccumulate": False}


@pytest.mark.parametrize("overrides, reason", [
  ({"DestDataType": DataType("d")}, _OUTPUT),
  ({"HighPrecisionAccumulate": False}, _OUTPUT),
  ({"ComputeDataType": DataType("h")}, _OUTPUT),
  ({"DestDataType": DataType("i")}, _OUTPUT),
  ({"DestDataType": DataType("i8")}, _OUTPUT),
  ({"DestDataType": DataType("d")}, _OUTPUT),
  ({"DestDataType": DataType("c")}, _OUTPUT),
  ({"DestDataType": DataType("z")}, _OUTPUT),
  ({"GlobalSplitU": 2}, "TDMStoreInst requires GlobalSplitU=1 or -1, or MultipleBufferSingleKernel"),
  ({"UseSubtileImpl": True}, "TDMStoreInst does not support UseSubtileImpl"),
  ({"FusedA2A": "GemmA2A"}, "TDMStoreInst does not support FusedA2A"),
  ({"OutputPeerD": True}, "TDMStoreInst does not support OutputPeerD"),
  (dict(_STREAMK, StreamKAtomic=1),
   "TDMStoreInst does not support StreamKAtomic: the kernel adds its tiles to D atomically instead of storing them"),
  ({"PackedC0IndicesX": [0, 2]}, "TDMStoreInst requires one free index per operand, not packed free indices"),
  ({"PackedC1IndicesX": [1, 3]}, "TDMStoreInst requires one free index per operand, not packed free indices"),
  ({"MacroTile0": TDM_TILE_DIM_MAX + 1}, _TILE),
  (dict(_ZGEMM_STATE, MacroTile0=TDM_TILE_DIM_MAX // 2 + 1), _TILE),
  ({"MacroTile1": 4 * TDM_TILE_DIM_MAX + 1}, _TILE),
  ({"_TDMStoreLdsPad": 2, "MacroTile0": TDM_TILE_DIM_MAX - 1}, _TILE),
  (dict(_ZGEMM_STATE, _TDMStoreLdsPad=1, MacroTile0=TDM_TILE_DIM_MAX // 2), _TILE),
])
def test_rejects_unsupported(overrides, reason):
  assert tdmStoreRejectReason(_state(**overrides)) == reason


def test_adaptive_gemm_1_needs_per_element_outputs():
  """Without per-element outputs beyond C and D each beta stores through one TDM block, with no store-width cascade
  for AdaptiveGemm=1 to extend, so the solution is rejected. With one of them, AmaxD here, the kernel keeps the
  cascade, its edge blocks keep their own code and AdaptiveGemm=1 is accepted."""
  assert tdmStoreRejectReason(_state(AdaptiveGemm=1)) == _ADAPTIVE
  assert tdmStoreRejectReason(_state(AdaptiveGemm=1, OutputAmaxD=True)) is None


def test_suppress_no_load_loop_is_rejected_only_with_tdm_loads_it_does_not_disarm():
  """A SuppressNoLoadLoop set without HalfPLR or ReuseAcrossPersistent zeroes only the buffer SRD limits in the last
  PrefetchGlobalRead iterations, so with TDM loads their tensor_load_to_lds still read past K: TDMStoreInst is
  rejected there. With buffer loads (TDMInst 0) the SRD limit disarms them, and HalfPLR and ReuseAcrossPersistent
  zero the enable words of their TDM descriptors, so those stay accepted."""
  assert tdmStoreRejectReason(_state(SuppressNoLoadLoop=True)) == _SNLL_REASON
  assert tdmStoreRejectReason(_state(SuppressNoLoadLoop=True, TDMInst=0)) is None
  assert tdmStoreRejectReason(_state(SuppressNoLoadLoop=True, HalfPLR=1)) is None
  assert tdmStoreRejectReason(_state(SuppressNoLoadLoop=True, TileProcessingStrategy="DataParallel", GlobalSplitU=0,
                                     ReuseAcrossPersistent=1)) is None
  assert tdmStoreRejectReason(_state()) is None


@pytest.mark.parametrize("overrides", [
  {"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0},
  dict(_STREAMK, WorkAssignment="DynamicWorkQueue"),
  dict(_STREAMK, WorkAssignment="Hybrid"),
  {"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0, "ReuseAcrossPersistent": 1},
  dict(_STREAMK, PrefetchAcrossPersistent=1),
  {"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0, "PrefetchAcrossPersistent": 1},
  {"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0, "PrefetchAcrossPersistent": 1, "TDMInst": 0},
  {"TileProcessingStrategy": "DataParallel", "GlobalSplitU": 0, "ReuseAcrossPersistent": 1,
   "PrefetchAcrossPersistent": 1},
], ids=["dp", "sk4", "sk5", "dp_rap", "sk3_pap", "dp_pap", "dp_pap_buffer_loads", "dp_rap_pap"])
def test_accepts_persistent_policies(overrides):
  """Every persistent policy stores the tiles it completes directly to D: DataParallel, and
  StreamK with the dynamic work queue (StreamK 4) or the hybrid assignment (StreamK 5) as with the static grid,
  also with ReuseAcrossPersistent and with PrefetchAcrossPersistent, whichever instructions load A and B."""
  assert tdmStoreRejectReason(_state(**overrides)) is None


@pytest.mark.parametrize("overrides", [
  {"MacroTile0": TDM_TILE_DIM_MAX},
  dict(_ZGEMM_STATE, MacroTile0=TDM_TILE_DIM_MAX // 2),
  {"MacroTile1": 4 * TDM_TILE_DIM_MAX},
], ids=["mt0", "mt0_complex_double", "columns"])
def test_accepts_the_largest_tile_the_descriptor_holds(overrides):
  """tile_dim0 holds MacroTile0 in data_size units, two per complex double element, and tile_dim1 the columns of a
  wave, MacroTile1 over the four waves rounded up: up to 0xFFFF each."""
  assert tdmStoreRejectReason(_state(**overrides)) is None


@pytest.mark.parametrize("overrides", [
  {"_TDMStoreLdsPad": 16, "MacroTile0": TDM_TILE_DIM_MAX - 16},
  dict(_ZGEMM_STATE, _TDMStoreLdsPad=1, MacroTile0=TDM_TILE_DIM_MAX // 2 - 1),
], ids=["largest_tile", "largest_tile_complex_double"])
def test_accepts_the_largest_padded_tile_the_descriptor_holds(overrides):
  """The pad Solution derives adds its elements to tile_dim0, which still fits 16 bits at the largest padded tile, in
  data_size units, two per complex double element."""
  assert tdmStoreRejectReason(_state(**overrides)) is None


@pytest.mark.parametrize("dest, pads", [
  ("b", [4, 2, 0]), ("h", [4, 2, 0]), ("s", [2, 1, 0]), ("i", [2, 1, 0]), ("f8", [8, 4, 0]), ("i8", [8, 4, 0]),
  ("d", [1, 0]), ("c", [1, 0]), ("z", [1, 0]),
])
def test_pad_is_8_bytes_per_column_without_source_swap(dest, pads):
  """Without SourceSwap the staged tile's columns get 8 bytes, or one element of 8 bytes or more, then 4 bytes and 0
  while the padded tile does not fit the LDS; every pad is a whole number of DWORDs."""
  bpe = int(DataType(dest).numBytes())
  assert tdmStoreLdsPads(_state(DestDataType=DataType(dest), SourceSwap=False)) == pads
  assert pads[0] * bpe == max(8, bpe) and all(pad * bpe % 4 == 0 for pad in pads)


def test_pad_is_0_with_source_swap_or_without_the_switch():
  """With SourceSwap at a VectorWidthB of 8 a half-wave stages 32 contiguous bytes of one column, which no pitch moves
  to other banks, and without TDMStoreInst there is no staged tile: neither gets a pad."""
  assert tdmStoreLdsPads(_state(SourceSwap=True)) == [0]
  assert tdmStoreLdsPads(_state(TDMStoreInst=False, SourceSwap=False)) == [0]
  assert tdmStoreLdsPads(_state(TDMStoreInst=False, SourceSwap=True, StoreVectorWidth=1, VectorWidthB=1)) == [0]
  assert tdmStoreRejectReason(_state(TDMStoreInst=False)) is None


@pytest.mark.parametrize("vwb", [1, 3])
@pytest.mark.parametrize("dest, svw, pads", [
  ("b", 8, [8, 4, 2, 0]), ("h", 8, [8, 4, 2, 0]), ("s", 4, [4, 2, 1, 0]), ("i", 4, [4, 2, 1, 0]),
  ("f8", 16, [16, 8, 4, 0]), ("i8", 16, [16, 8, 4, 0]), ("d", 2, [2, 1, 0]), ("c", 2, [2, 1, 0]), ("z", 1, [1, 0]),
  ("b", 16, [8, 4, 2, 0]), ("s", 8, [4, 2, 1, 0]), ("d", 4, [2, 1, 0]),
])
def test_pad_is_16_bytes_per_column_at_an_odd_vector_width_b(dest, svw, pads, vwb):
  """At an odd VectorWidthB neighbouring lanes of a staging store are an odd number of columns apart, so with 16-byte
  stores per lane, one or, for a wider vector, several at the same lane spacing, 16 bytes per column, or whole elements
  of 8 bytes or more, put them an odd multiple of 16 bytes apart; then 8 and 4 bytes and 0 while the padded tile does
  not fit the LDS. Every pad is a whole number of DWORDs."""
  bpe = int(DataType(dest).numBytes())
  state = _state(DestDataType=DataType(dest), SourceSwap=False, StoreVectorWidth=svw, VectorWidthB=vwb)
  assert svw * bpe >= 16 and tdmStoreLdsPads(state) == pads
  assert pads[0] * bpe == max(16, bpe) and all(pad * bpe % 4 == 0 for pad in pads)


@pytest.mark.parametrize("vwb", [1, 3])
@pytest.mark.parametrize("dest, svw, pads", [
  ("b", 1, [4, 2, 0]), ("b", 2, [4, 2, 0]), ("b", 4, [4, 2, 0]), ("s", 1, [2, 1, 0]), ("s", 2, [2, 1, 0]),
  ("f8", 4, [8, 4, 0]), ("f8", 8, [8, 4, 0]), ("d", 1, [1, 0]),
])
def test_odd_vector_width_b_keeps_8_bytes_with_narrower_stores(dest, svw, pads, vwb):
  """The 16 bytes need 16-byte staging stores: a narrower store, such as the 2-byte store of bf16 at StoreVectorWidth
  1, keeps 8 bytes, or one element of 8 bytes or more, at an odd VectorWidthB too."""
  bpe = int(DataType(dest).numBytes())
  state = _state(DestDataType=DataType(dest), SourceSwap=False, StoreVectorWidth=svw, VectorWidthB=vwb)
  assert svw * bpe < 16 and tdmStoreLdsPads(state) == pads
  assert pads[0] * bpe == max(8, bpe)


@pytest.mark.parametrize("vwb", [2, 4, 6, 8])
def test_pad_stays_8_bytes_per_column_at_an_even_vector_width_b(vwb):
  """At an even VectorWidthB the pad stays at 8 bytes per column, which keeps the 16-byte staging stores 8-byte
  aligned; 4 bytes is only the fallback."""
  assert tdmStoreLdsPads(_state(SourceSwap=False, VectorWidthB=vwb)) == [4, 2, 0]


@pytest.mark.parametrize("overrides", [{"MacroTile0": 48, "DestDataType": DataType("f8"), "StoreVectorWidth": 16},
                                       {"EnableMatrixInstruction": False}], ids=["pitch_16_mod_32", "valu"])
def test_odd_vector_width_b_keeps_8_bytes_outside_its_layout(overrides):
  """An odd VectorWidthB with one 16-byte store per lane takes 16 bytes only with the matrix-instruction layout and an
  unpadded pitch of a multiple of 32 bytes, where 16 bytes put neighbouring lanes an odd multiple of 16 bytes apart;
  otherwise the pad stays at 8 bytes."""
  state = _state(SourceSwap=False, VectorWidthB=1, **overrides)
  bpe = int(state["ProblemType"]["DestDataType"].numBytes())
  assert tdmStoreLdsPads(state)[0] * bpe == 8


@pytest.mark.parametrize("dest, svw, vwb", [
  ("b", 1, 1), ("b", 1, 2), ("h", 1, 1), ("f8", 1, 1), ("f8", 2, 2), ("b", 1, 4), ("b", 1, 8), ("b", 2, 1), ("s", 1, 1),
])
def test_source_swap_pad_is_0_at_every_vector_width_b(dest, svw, vwb):
  """With SourceSwap a staging store serializes at most two ways without a pad, so the staged tile gets none at any
  VectorWidthB, also at a VectorWidthB of 1 or 2 with staged elements of at most 2 bytes, where 4 bytes per column
  would move the second half-wave onto other banks."""
  state = _state(DestDataType=DataType(dest), SourceSwap=True, StoreVectorWidth=svw, VectorWidthB=vwb)
  assert tdmStoreLdsPads(state) == [0]


def test_derived_pads_keep_tile_dim0_within_16_bits():
  """A pad that would take tile_dim0 past 0xFFFF data_size units is left out, so the derived pad never makes
  tdmStoreRejectReason reject a tile it accepts unpadded."""
  assert tdmStoreLdsPads(_state(SourceSwap=False, MacroTile0=TDM_TILE_DIM_MAX - 3)) == [2, 0]
  assert tdmStoreLdsPads(_state(SourceSwap=False, MacroTile0=TDM_TILE_DIM_MAX)) == [0]
  assert tdmStoreLdsPads(_state(SourceSwap=False, MacroTile0=TDM_TILE_DIM_MAX // 2, **_ZGEMM_STATE)) == [0]
  for mt0 in (TDM_TILE_DIM_MAX - 4, TDM_TILE_DIM_MAX - 3, TDM_TILE_DIM_MAX):
    state = _state(SourceSwap=False, MacroTile0=mt0)
    state["_TDMStoreLdsPad"] = tdmStoreLdsPads(state)[0]
    assert tdmStoreRejectReason(state) is None, mt0


def test_tdm_descriptor_refuses_a_tile_the_16_bit_field_cannot_hold():
  """tile_dim0 and tile_dim1 are 16-bit and a tile_dim0 of 0 makes the transfer a NOP, so the descriptor builder
  refuses such a tile instead of masking it into another one."""
  from tensilelite.Components.TensorDataMover import TensorDataMoverStore
  tdm = TensorDataMoverStore([0])
  for setter in (tdm.setTensorTile0, tdm.setTensorTile1):
    for tile in (0, TDM_TILE_DIM_MAX + 1):
      with pytest.raises(AssertionError):
        setter(8, tile)


# The store vector widths of validParameters whose D vectors emitTDMStoreStaging would not write whole, by D type: 3
# and 6 for every type but complex double, whose 96 bytes at width 6 are three 32-byte stores.
_UNCOVERED = {"f8": {3, 6}, "b": {3, 6}, "s": {3, 6}, "d": {3, 6}, "z": {3}}


@pytest.mark.parametrize("dest", sorted(_UNCOVERED))
@pytest.mark.parametrize("svw", [w for w in validParameters["StoreVectorWidth"] if w > 0])
def test_rejects_d_vectors_the_staging_does_not_cover(dest, svw):
  """emitTDMStoreStaging writes a vector as stores of min(bytes, 32), so it covers vectors of 1, 2, 4, 8, 16 and
  multiples of 32 bytes only: 3 bytes of fp8 at width 3, 12 of bf16 at width 6, and 48 of fp64 at width 6 or of
  complex double at width 3 are rejected."""
  bps = svw * int(DataType(dest).numBytes())
  reason = tdmStoreVectorRejectReason(_state(DestDataType=DataType(dest), StoreVectorWidth=svw))
  if svw in _UNCOVERED[dest]:
    assert reason == "TDMStoreInst requires D vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u " \
                     "(vector width %u)" % (bps, svw)
  else:
    assert reason is None, (dest, svw)


@pytest.mark.parametrize("overrides, rejected", [
  ({"_VectorStore": 0, "StoreVectorWidth": 6}, False),
  ({"EnableMatrixInstruction": False, "VectorWidthA": 3}, True),
  ({"EnableMatrixInstruction": False, "VectorWidthA": 4, "StoreVectorWidth": 6}, False),
  ({"TDMStoreInst": False, "StoreVectorWidth": 6}, False),
], ids=["no_vector_store", "valu_vwa3", "valu_vwa4", "off"])
def test_the_vector_check_follows_the_first_store_width(overrides, rejected):
  """The cascade starts at 1 without _VectorStore and at VectorWidthA on a VALU kernel, whatever StoreVectorWidth is;
  with TDMStoreInst off nothing is checked."""
  assert (tdmStoreVectorRejectReason(_state(**overrides)) is not None) == rejected


@pytest.mark.parametrize("algorithm", ["SingleBuffer", "AtomicDest"])
@pytest.mark.parametrize("overrides, width", [
  ({"EnableMatrixInstruction": False, "VectorWidthA": 3, "DestDataType": DataType("s")}, 3),
  ({"StoreVectorWidth": 6}, 6),
], ids=["valu_vwa3", "wmma_svw6"])
def test_the_vector_check_does_not_cap_dynamic_gsu(overrides, width, algorithm):
  """GlobalSplitU=-1 caps the store vector width of its GSU>1 pass for the atomics, but not that of the GSU=1 pass
  the TDM blocks replace, so the check reads the first width uncapped: 12 bytes are rejected at GlobalSplitU -1 as
  at GlobalSplitU 1."""
  state = _state(GlobalSplitU=-1, GlobalSplitUAlgorithm=algorithm, **overrides)
  bps = width * int(state["ProblemType"]["DestDataType"].numBytes())
  assert tdmStoreVectorRejectReason(state) == tdmStoreVectorRejectReason(dict(state, GlobalSplitU=1)) == \
    "TDMStoreInst requires D vectors of 1, 2, 4, 8, 16 or a multiple of 32 bytes, not %u (vector width %u)" % (bps, width)


def test_dynamic_gsu_stages_at_the_uncapped_width(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """A GlobalSplitU=-1 SingleBuffer kernel adds the partials of its GSU>1 pass with atomics at a capped vector width,
  and its GSU=1 pass, which the TDM blocks replace, stages bf16 D at store vector width 8 in 16-byte DS stores."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm="SingleBuffer")
  assert sol.get("Valid"), capsys.readouterr().out
  staging = [_code(line).split()[0] for line in asm.splitlines() if "stage D element" in line]
  assert staging and set(staging) == {"ds_store_b128"}, Counter(staging)
  assert "buffer_atomic" in asm


def test_the_switch_matches_the_valid_values_and_on_covers_every_path():
  """TDMStoreInst is False or True only, and True sends every store path of a final-D store through
  the TDM block. Without per-element outputs beyond C and D the epilogue is one store path per beta;
  with them the edge cascade stays."""
  assert validParameters["TDMStoreInst"] == [False, True]
  # bool == int in python, so the list comparison alone passes against [0, 1] too. The validator
  # keys on type() rather than isinstance, so the type is the thing that has to be pinned.
  assert [type(v) for v in validParameters["TDMStoreInst"]] == [bool, bool]
  cascade = [8, 4, 2, 1]
  assert _blocks(False, vectorWidths=cascade) == _blocks(False, edge=False, vectorWidths=cascade) == set()
  assert _blocks(True, vectorWidths=cascade) == set(cascade)
  assert _blocks(True, edge=False, vectorWidths=cascade) == {8}


def _blocks(tdm, edge=True, atomic=False, accumulation=None, vectorWidths=(8, 1), mpm=0):
  return tdmStoreBlocks({"TDMStoreInst": tdm, "_GlobalAccumulation": accumulation, "MbskPrefetchMethod": mpm},
                        edge, atomic, list(vectorWidths))


# The store blocks generateBetaModules gets with StoreVectorWidth 8: AdaptiveGemm=0 keeps the
# widest and the narrowest, AdaptiveGemm=1 every width.
_VECTOR_WIDTHS = {0: (8, 1), 1: (8, 4, 2, 1)}


@pytest.mark.parametrize("svw", [1, 8])
def test_the_switch_picks_blocks_of_the_store_width_cascade(svw):
  """TDMStoreInst on picks every block of the store-width cascade: with edge blocks the masked ones
  narrower than the store vector width, the narrowest one (EdgeM) and the masked block of the store
  vector width (EdgeN) - which together are the whole cascade - and without edge blocks the unmasked
  one (NonEdge). TDMStoreInst off picks none, so every block keeps its buffer_store."""
  cascade = [svw, 1]
  edgeM = {w for w in cascade if w < svw} | {min(cascade)}
  expected = {0: set(), 1: edgeM | {svw}}
  for tdm in (False, True):
    assert _blocks(tdm, vectorWidths=cascade) == expected[tdm], (tdm, cascade)
    assert _blocks(tdm, edge=False, vectorWidths=cascade[:1]) == ({svw} if tdm else set()), tdm
  # With edge blocks the picked set is the whole cascade, at every store vector width.
  assert _blocks(1, vectorWidths=cascade) == set(cascade)


@pytest.mark.parametrize("effect", [None, "UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_single_path_is_a_final_d_store_with_edge_and_no_side_effects(effect):
  """With TDMStoreInst on, a final-D store with edge blocks goes to generateBetaModules as one TDM block, unless the
  kernel has per-element outputs beyond C and D, whose edge blocks keep their masks. A store without edge blocks is
  one block already, and the partial and atomic stores keep their cascade, as every store does with the switch off."""
  pt = {"UseE": False, "Gradient": False, "UseGateResidual": False, "OutputAmaxD": False}
  if effect:
    pt[effect] = True
  kernel = lambda tdm, accumulation=None: {"TDMStoreInst": tdm, "_GlobalAccumulation": accumulation,
                                           "MbskPrefetchMethod": 0, "ProblemType": pt}
  assert tdmStoreSinglePath(kernel(True), True, False) == (effect is None)
  assert tdmStoreSinglePath(kernel(True, "MultipleBufferSingleKernel"), True, False) == (effect is None)
  assert not tdmStoreSinglePath(kernel(True), False, False)
  assert not tdmStoreSinglePath(kernel(False), True, False)
  assert not tdmStoreSinglePath(kernel(True, "MultipleBuffer"), True, False)
  assert not tdmStoreSinglePath(kernel(True), True, True)


@pytest.mark.parametrize("accumulation, atomic", [
  ("MultipleBuffer", False),
  ("SingleBuffer", True),
  (None, True),
])
def test_partial_and_atomic_stores_keep_buffer_store(accumulation, atomic):
  assert _blocks(1, atomic=atomic, accumulation=accumulation) == set()
  assert _blocks(1, edge=False, vectorWidths=(8,), atomic=atomic, accumulation=accumulation) == set()


@pytest.mark.parametrize("accumulation", [None, "PartialsBuffer", "MultipleBuffer", "MultipleBufferSingleKernel",
                                          "SingleBuffer"])
@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("mpm", [0, 1])
def test_stores_final_d_predicate(accumulation, atomic, mpm):
  """A block writes D's final elements unless it is atomic or a GSU workspace store, the reduced tile of
  MultipleBufferSingleKernel with MbskPrefetchMethod 0 only, and tdmStoreBlocks lets such a block store through the
  TDM block."""
  final = not atomic and (accumulation in (None, "PartialsBuffer")
                          or (accumulation == "MultipleBufferSingleKernel" and mpm == 0))
  assert storesFinalD({"_GlobalAccumulation": accumulation, "MbskPrefetchMethod": mpm}, atomic) == final
  assert bool(_blocks(True, atomic=atomic, accumulation=accumulation, mpm=mpm)) == final


def test_streamk_final_store_uses_the_tdm_block():
  assert _blocks(1, accumulation="PartialsBuffer") == {8, 1}


def test_mbsk_reduced_tile_uses_the_tdm_block():
  """MultipleBufferSingleKernel stores the reduced tile to D: the blocks of a final store with MbskPrefetchMethod
  0, where one workgroup reduces the tile at a GSU of at most 2, and none with MbskPrefetchMethod 1."""
  assert _blocks(1, accumulation="MultipleBufferSingleKernel") == {8, 1}
  assert _blocks(1, accumulation="MultipleBufferSingleKernel", mpm=1) == set()


@pytest.mark.parametrize("dest, bpe", [("h", 2), ("s", 4)])
@pytest.mark.parametrize("tdm", (0, 1))
def test_lds_bytes_of_the_staged_tile(tdm, dest, bpe):
  state = {"TDMStoreInst": tdm, "MacroTile0": 256, "MacroTile1": 128, "NumThreads": 128, "WavefrontSize": 32,
           "ProblemType": {"DestDataType": DataType(dest)}}
  assert tdmStoreLdsBytes(state) == (256 * 128 * bpe if tdm else 0)


def test_lds_bytes_cover_the_columns_of_every_wave():
  """With MacroTile1 not a multiple of the waves, the staged tile holds MacroTile1 rounded up to a multiple of a
  wave's columns: 128 columns over three waves of 43 are 129, and 80 columns over 32 waves of 3 are 81, where
  MacroTile1 rounded up to a multiple of the waves would be 96."""
  tdm = 1
  state = {"TDMStoreInst": tdm, "MacroTile0": 256, "MacroTile1": 128, "NumThreads": 96, "WavefrontSize": 32,
           "ProblemType": {"DestDataType": DataType("h")}}
  assert tdmStoreLdsBytes(state) == 256 * 129 * 2
  state.update({"MacroTile0": 128, "MacroTile1": 80, "NumThreads": 1024})
  assert tdmStoreLdsBytes(state) == 128 * 81 * 2


@pytest.mark.parametrize("pad, pitch", [(None, 256), (0, 256), (2, 258), (8, 264)])
def test_pad_widens_the_pitch_and_the_lds_bytes_of_the_staged_tile(pad, pitch):
  """The pad adds its elements to the pitch of the staged tile, so the tile takes pad more elements in each column of
  every wave, the columns past MacroTile1 of the last wave included. A kernel without _TDMStoreLdsPad has none."""
  state = {"TDMStoreInst": True, "MacroTile0": 256, "MacroTile1": 128, "NumThreads": 96,
           "WavefrontSize": 32, "ProblemType": {"DestDataType": DataType("b")}}
  if pad is not None:
    state["_TDMStoreLdsPad"] = pad
  assert tdmStorePitch(state) == pitch
  assert tdmStoreLdsBytes(state) == pitch * 129 * 2


def test_store_modifiers_follow_the_hints_of_d():
  """tensor_store_from_lds takes NonTemporalD, TemporalHintD and NonVolatileD as addStore decodes them.

  TH_WB and TH_LU share one value, so th is compared by value: whether the bound enum makes them
  one Python object depends on the rocisa backend.
  """
  caps = {"HasTHModifier": True}
  kernel = {"NonTemporalD": 2, "TemporalHintD": TemporalHint.TH_WB.value, "NonVolatileD": NonVolatile.NV.value}
  mods = tdmStoreModifiers(caps, kernel)
  assert (mods.scope, mods.th.value, mods.nv, mods.isStore) == \
    (CacheScope.SCOPE_DEV, TemporalHint.TH_WB.value, NonVolatile.NV, True)
  assert tdmStoreModifiers(caps, {"NonTemporalD": 0, "TemporalHintD": 0, "NonVolatileD": 0}) is None
  assert tdmStoreModifiers({"HasTHModifier": False}, kernel) is None


def _kernel(tdmStore):
  """The smallest kernel dict that exercises Naming._getName."""
  kernel = deepcopy(defaultSolution)
  kernel["ProblemType"] = {
    "OperationIdentifier": "Cijk_Alik_Bljk",
    "DataType": 0,
    "DestDataType": 0,
    "ComputeDataType": 0,
    "GroupedGemm": False,
    "UseBeta": False,
    "UseBias": 0,
  }
  kernel["MacroTile0"] = 256
  kernel["MacroTile1"] = 256
  kernel["DepthU"] = 64
  kernel["MatrixInstM"] = 16
  kernel["MatrixInstN"] = 16
  kernel["MatrixInstB"] = 1
  kernel["MatrixInstruction"] = [16, 16, 32, 1]
  kernel["MIWaveTile"] = [8, 8]
  kernel["WorkGroup"] = [32, 4, 1]
  kernel["ISA"] = (12, 5, 0)
  kernel["TDMStoreInst"] = tdmStore
  return kernel


def test_kernel_name_token_only_when_enabled():
  """TDMStoreInst=False keeps every existing kernel name; TDMStoreInst=True adds the TDMSI1 token, which
  stays apart from the TDMS0 or TDMS1 of TDMSplit."""
  tdm = 1
  off = getKernelNameMin(_kernel(0), False)
  on = getKernelNameMin(_kernel(tdm), False)
  assert "TDMSI" not in off
  assert on.replace("_TDMSI%u" % tdm, "", 1) == off
  split, both = _kernel(0), _kernel(tdm)
  split["TDMSplit"] = both["TDMSplit"] = True
  split, both = getKernelNameMin(split, False), getKernelNameMin(both, False)
  assert "_TDMS1_" in split and "TDMSI" not in split
  assert "_TDMS1_" in both and "_TDMSI%u_" % tdm in both


def test_kernel_name_carries_no_pad():
  """_TDMStoreLdsPad follows from parameters the kernel name already holds, as _TailFolding does, so a padded kernel
  keeps the name of the unpadded one and the name has no pad token."""
  plain, padded = _kernel(1), _kernel(1)
  padded["_TDMStoreLdsPad"] = 4
  plain, padded = getKernelNameMin(plain, False), getKernelNameMin(padded, False)
  assert padded == plain and "TDMSLP" not in padded


@pytest.mark.parametrize("name", ["TDMStoreLdsPad", "_TDMStoreLdsPad", "_TailFolding"])
def test_the_pad_is_not_a_parameter(name):
  """The pad is derived, as _TailFolding is: neither its former name nor the internal one is a parameter, so a config
  that sets either is refused with an invalid parameter name."""
  assert name not in validParameters and name not in defaultSolution
  with pytest.raises(Exception, match="Invalid parameter name: %s" % name):
    checkParametersAreValid((name, [4]), validParameters)


def _params(gfx1250_iim, mi=None, **overrides):
  """A bf16 TN gfx1250 kernel with beta: by default MT256x256 over 4 waves, StoreVectorWidth 8."""
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.SolutionStructs.Validators.MatrixInstruction import matrixInstructionToMIParameters

  isa = gfxToIsa("gfx1250")
  mi = mi or [16, 16, 32, 1, 1, 8, 8, 2, 2]
  problemType = {
    "OperationType": "GEMM", "DataType": "B", "MacDataTypeA": "B", "MacDataTypeB": "B",
    "DestDataType": "B", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
    "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True,
    "MXBlockA": 0, "MXBlockB": 0,
  }
  problemType.update(overrides.pop("ProblemType", {}))
  params = {
    "ProblemType": problemType, "ISA": isa, "MatrixInstruction": mi,
    "WorkGroup": [16, 16, 1], "WavefrontSize": 32, "DepthU": 64,
    "KernelLanguage": "Assembly", "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
    "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1, "InnerUnroll": 1,
    "TransposeLDS": -1, "LdsPadA": -1, "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1, "LdsBlockSizePerPadB": -1, "1LDSBuffer": 0,
    "VectorWidthA": -1, "VectorWidthB": -1, "StoreVectorWidth": -1,
    "GlobalReadVectorWidthA": -1, "GlobalReadVectorWidthB": -1,
    "LocalReadVectorWidth": -1, "SourceSwap": False, "ExpandPointerSwap": False,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 3, "LDSTrInst": False,
    "StreamK": 0, "StreamKForceDPOnly": 0, "PrefetchAcrossPersistent": 0,
    "UseSubtileImpl": False, "StoreRemapVectorWidth": 0,
    "DirectToVgprA": False, "DirectToVgprB": False,
    "DirectToVgprSparseMetadata": False, "WorkGroupMapping": 1,
    "TDMFuse": 0, "TDMSplit": False, "InitCIterWmma": 0,
  }
  params.update(overrides)
  params.update(matrixInstructionToMIParameters(
    mi, isa, params["WavefrontSize"], problemType, params["WorkGroup"], gfx1250_iim))
  return params


def _emit_asm(gfx1250_iim, assembler, mi=None, **overrides):
  """(solution, assembly text or None) of the kernel of _params. CPU-only; no GPU is touched."""
  return emit_asm(gfx1250_iim, assembler, _params(gfx1250_iim, mi, **overrides))


# The store blocks of a GlobalSplitU=1 kernel are labelled by write path: GSU1 stores D directly,
# MB copies the GSU>1 partials to the workspace and OptNLL_MB is the store of the optimized NLL.
_LABEL = re.compile(r"^label_GW_B(\d)_FD0_VW(\d+)_(\w+?)_(Then|NonEdge):")
_STORE = re.compile(r"^\s*buffer_store\S* ")
_STORE_D = re.compile(r"^\s*buffer_store\S* [^\n]*s\[sgprSrdD:")


def _stores(asm):
  """{(path, beta): Then vector widths, slots of the TDM stores of the Then blocks, NonEdge label, TDM stores
  and D buffer_stores of the NonEdge block, D buffer_store count, buffer_store count}."""
  paths = defaultdict(lambda: {"then": [], "tdm": [], "nonEdge": False, "nonEdgeTdm": 0, "nonEdgeBuffer": 0,
                               "buffer": 0, "stores": 0})
  block = part = None
  for line in asm.splitlines():
    m = _LABEL.match(line)
    if m:
      block, slot, part = paths[(m.group(3), m.group(1))], int(m.group(2)), m.group(4)
      if part == "Then":
        block["then"].append(slot)
      else:
        block["nonEdge"] = True
    elif block is not None and "tensor_store_from_lds " in line:
      if part == "Then":
        block["tdm"].append(slot)
      else:
        block["nonEdgeTdm"] += 1
    elif block is not None and _STORE.match(line):
      storeD = bool(_STORE_D.match(line))
      block["stores"] += 1
      block["buffer"] += storeD
      block["nonEdgeBuffer"] += storeD and part == "NonEdge"
  return paths


def _tdmBlock(asm, beta, slot, factorDim=0):
  """The GSU1 TDM block of `beta`, the Then block of vector width `slot` in the store tree of `factorDim`, up
  to its tensor_store_from_lds."""
  then = re.search(r"^label_GW_B%s_FD%u_VW%u_GSU1_Then:" % (beta, factorDim, slot), asm, re.M)
  assert then, "no GSU1 Then block of vector width %u for beta %s" % (slot, beta)
  return asm[then.end():asm.index("tensor_store_from_lds ", then.end())]


def _code(line):
  """The instruction of an assembly line, without its comment."""
  return line.partition("//")[0].strip()


# Off has no TDM block, so it is emitted with the default TDMInst only. TDMInst is the load-side
# instruction count -- a different parameter despite the similar name -- and these pairs cross the two.
_TDM_TDMINST = [(False, 3)] + [(True, tdmInst) for tdmInst in (0, 3)]


@pytest.mark.parametrize("sourceSwap", [False, True])
@pytest.mark.parametrize("tdm, tdmInst", _TDM_TDMINST)
def test_emitted_paths_of_the_switch(gp_gfx1250, gfx1250_iim, assembler, capsys, tdm, tdmInst, sourceSwap):
  """With the switch off every block of the store-width cascade keeps its buffer_store. With it on, each beta of the
  direct store is one TDM block of the store vector width in place of the NonEdge, EdgeN and EdgeM blocks, which
  reads C from the staged tile, so no buffer_store of D is left; the GSU>1 copy of the partials keeps its cascade and
  buffer_store. The block drains tensor_load_to_lds before it reuses the main-loop LDS only when A or B is a TDM load."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, TDMInst=tdmInst, SourceSwap=sourceSwap)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 8
  cascade = list(_VECTOR_WIDTHS[0])
  stores = _stores(asm)
  for beta in "01":
    direct = stores[("GSU1", beta)]
    if tdm:
      assert direct["then"] == direct["tdm"] == [8] and not direct["nonEdge"] and not direct["buffer"], (beta, direct)
    else:
      assert sorted(direct["then"], reverse=True) == cascade and not direct["tdm"], (beta, direct)
      assert direct["nonEdge"] and not direct["nonEdgeTdm"] and direct["nonEdgeBuffer"], (beta, direct)
  partials = stores[("MB", "0")]
  assert sorted(partials["then"], reverse=True) == cascade and partials["nonEdge"] and not partials["tdm"]
  assert not partials["nonEdgeTdm"]
  if tdm:
    block = _tdmBlock(asm, "1", 8)
    assert not re.search(r"^\s*buffer_load\S* [^\n]*s\[sgprSrdC:", block, re.M)
    loads = list(re.finditer(r"^\s*tensor_load_to_lds ", block, re.M))
    assert len(loads) == 1 and re.search(r"^\s*ds_load\S* ", block[loads[0].end():], re.M)
    drain = re.search(r"^\s*s_wait_tensorcnt[^\n]*drain tensor_load_to_lds", asm, re.M)
    assert bool(drain) == (tdmInst == 3)


@pytest.mark.parametrize("tdm", (0, 1))
def test_optnll_store_goes_through_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys, tdm):
  """The OptNLL store is an unmasked full-tile store of D, a NonEdge path without edge blocks, so with
  TDMStoreInst on it goes through the TDM block whatever the alignment of the columns, and with it off
  it keeps buffer_store."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm)
  assert sol.get("Valid"), capsys.readouterr().out
  optNLL = _stores(asm)[("OptNLL_MB", "0")]
  assert optNLL["then"] == [8] and not optNLL["nonEdge"]
  assert optNLL["tdm"] == ([8] if tdm else [])
  assert bool(optNLL["buffer"]) == (not tdm), optNLL


def test_optnll_reuses_global_read_sgprs(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Both store paths can reuse GlobalReadIncsB for ActivationType before allocating SrdScaleAlphaVec."""
  sol, asm = _emit_asm(
    gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 4, 4, 2, 2], DepthU=128,
    VectorWidthA=2, VectorWidthB=4, LDSSegmentInterleave=1, ClusterDim=[4, 4],
    TDMStoreInst=True, OptNoLoadLoop=1,
    ProblemType={"UseBias": 1, "UseScaleAlphaVec": 1, "Activation": True,
                 "ActivationType": "hipblaslt_all", "SupportUserArgs": True})
  assert sol.get("Valid") and asm, capsys.readouterr().out
  opt, ordinary = asm.split("label_OptNLL_End:", 1)
  assert "label_Summation_End_OptNLL:" in opt
  # Restoring the SGPR pool after OptNLL must also restore the pending releases for the ordinary path.
  for path in (opt, ordinary):
    assert "tensor_store_from_lds" in path
    release = path.find(".set sgprGlobalReadIncsB, UNDEF")
    assert 0 <= release < path.find(".set sgprActivationType,")


def test_turning_it_on_collapses_only_the_direct_store(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """In a kernel without MultipleBufferSingleKernel, TDMStoreInst replaces the store-width cascade of each beta of the
  direct store with one TDM block: the NonEdge, EdgeN and EdgeM blocks, their labels and the edge checks that branch
  to them go, and the block keeps the Then label of the store vector width, like the OptNLL store, so it never checks
  the alignment of the columns. Every other global-write label, and every branch to one, stays as in the
  switched-off kernel: the GSU>1 partials keep their cascade and the OptNLL store its block."""
  asms = {}
  for tdm in (False, True):
    sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm)
    assert sol.get("Valid"), capsys.readouterr().out
    asms[tdm] = asm
  assert _withoutDirectCascade(asms[True], 8) == _withoutDirectCascade(asms[False], 8)
  labels, refs = _skeleton(asms[True])
  assert [l for l in labels if _DIRECT_LABEL.match(l)] == ["label_GW_B%s_FD0_VW8_GSU1_Then:" % b for b in "01"]
  assert not [n for n in refs if _DIRECT_LABEL.match(n)], refs


# A store label of the direct store, GSU1, by beta, vector width and part.
_DIRECT_LABEL = re.compile(r"label_GW_B(\d)_FD\d_VW(\d+)_GSU1_(\w+?):?$")


def _withoutDirectCascade(asm, svw):
  """_skeleton without the labels of the direct store's cascade that TDMStoreInst drops, every one but the Then label
  of the store vector width, and without the branches to the direct store's labels and to the end of the global
  write, which its edge checks and the ends of its blocks take."""
  labels, refs = _skeleton(asm)
  dropped = lambda label: (lambda m: m and (int(m.group(2)), m.group(3)) != (svw, "Then"))(_DIRECT_LABEL.match(label))
  return ([l for l in labels if not dropped(l)],
          Counter({n: c for n, c in refs.items() if not _DIRECT_LABEL.match(n) and not n.startswith("label_GW_End")}))


@pytest.mark.parametrize("tdm", (0, 1))
def test_sourceswap_store_vector_width_2(gp_gfx1250, gfx1250_iim, assembler, capsys, tdm):
  """With SourceSwap the store vector width is VectorWidthA: MIWaveTile0=2 gives 2, whose only
  narrower path is VW1, and TDMStoreInst stores each beta through one TDM block of width 2 in place of both."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 2, 8, 4, 1], TDMStoreInst=tdm, SourceSwap=True)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 2
  stores = _stores(asm)
  for beta in "01":
    direct = stores[("GSU1", beta)]
    assert sorted(direct["then"], reverse=True) == ([2] if tdm else [2, 1])
    assert direct["tdm"] == ([2] if tdm else [])


_FP16 = {"DataType": "H", "MacDataTypeA": "H", "MacDataTypeB": "H", "DestDataType": "H"}


def test_fp16_c_is_read_back_from_the_staged_tile(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp16 C comes back from the staged tile in 16-byte vectors at StoreVectorWidth 8."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ProblemType=_FP16)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 8
  block = _tdmBlock(asm, "1", 8)
  load = re.search(r"^\s*tensor_load_to_lds ", block, re.M)
  assert load and re.search(r"^\s*ds_load_b128 ", block[load.end():], re.M)


def test_fp16_with_beta_at_store_vector_width_1(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """At StoreVectorWidth 1 the switch stores each beta through one TDM block of width 1, which reads each
  C element back into its own VGPR: an even one with ds_load_u16, an odd one with ds_load_u16_d16_hi
  into the high half, where readInput puts it."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=1, ProblemType=_FP16)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 1
  loads = re.findall(r"^\s*(ds_load_\w+) v\S+, .*// load C element \((\d+), (\d+)\)", _tdmBlock(asm, "1", 1), re.M)
  assert {mnemonic for mnemonic, _, _ in loads} == {"ds_load_u16", "ds_load_u16_d16_hi"}
  for mnemonic, coord0, coord1 in loads:
    assert (mnemonic == "ds_load_u16_d16_hi") == (int(coord0) % 2 == 1), (mnemonic, coord0, coord1)


def test_fp16_d_stages_each_element_from_its_own_register(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp16 D converted from fp32 accumulators at StoreVectorWidth 1: every element, odd or even, is in the low half
  of its own VGPR, where the buffer_store path stores it from, so the TDM block stages each with one ds_store_b16
  of a single register, none with the d16_hi store."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=1, ProblemType=_FP16)
  assert sol.get("Valid"), capsys.readouterr().out
  staged = re.findall(r"^\s*(ds_store_\w+) v\S+, (v\S+) .*// stage D element \((\d+), (\d+)\)", _tdmBlock(asm, "0", 1),
                      re.M)
  assert staged and {mnemonic for mnemonic, _, _, _ in staged} == {"ds_store_b16"}
  assert all(re.fullmatch(r"v\[vgprValuC\+\d+(-\d+)?\]", src) for _, src, _, _ in staged), staged[:2]
  assert {int(coord0) % 2 for _, _, coord0, _ in staged} == {0, 1}


def test_store_vector_width_4(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """At StoreVectorWidth 4 the TDM block stages 8-byte vectors in every block the switch picks."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=4)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 4
  stores = _stores(asm)
  for beta in "01":
    direct = stores[("GSU1", beta)]
    assert sorted(direct["tdm"]) == sorted(_blocks(tdm, vectorWidths=direct["then"]))
    for slot in direct["tdm"]:
      assert re.search(r"^\s*ds_store_b64 ", _tdmBlock(asm, beta, slot), re.M)


def test_store_vector_width_16_splits_32_byte_vectors(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """bf16 at StoreVectorWidth 16 (VectorWidthA 2) puts 32-byte vectors through the TDM block, wider than any
  DS instruction, so it stages each D vector, and with beta != 0 reads each C vector back, with two
  16-byte DS ops."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=16, VectorWidthA=2)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreVectorWidth"] == 16
  for beta, tag, op in (("0", "stage D element", "ds_store_b128"), ("1", "load C element", "ds_load_b128")):
    lines = [line for line in _tdmBlock(asm, beta, 16).splitlines() if tag in line]
    assert lines and {line.split()[0] for line in lines} == {op}, (beta, lines[:2])
    coords = Counter(re.search(r"%s \((\d+), (\d+)\)" % tag, line).groups() for line in lines)
    assert set(coords.values()) == {2}, (beta, lines[:4])


def test_wide_vectors_split_into_16_byte_ds_ops(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp32 D from bf16 inputs at StoreVectorWidth 8 stages 32-byte D vectors, which dsStore writes as two 16-byte
  stores, and with beta != 0 reads each C vector back with two 16-byte DS loads. The staged tile is 4 bytes per
  element."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=8, ProblemType={"DestDataType": "S"})
  assert sol.get("Valid"), capsys.readouterr().out
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * sol["MacroTile1"] * 4
  for beta, tag, op in (("0", "stage D element", "ds_store_b128"), ("1", "load C element", "ds_load_b128")):
    lines = [line for line in _tdmBlock(asm, beta, 8).splitlines() if tag in line]
    assert lines and {line.split()[0] for line in lines} == {op}, (beta, lines[:2])
    coords = Counter(re.search(r"%s \((\d+), (\d+)\)" % tag, line).groups() for line in lines)
    assert set(coords.values()) == {2}, (beta, lines[:4])


def test_32_byte_vectors_take_16_bytes_at_an_odd_vector_width_b(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp32 D at StoreVectorWidth 8 stages each 32-byte vector as two 16-byte stores at the lane spacing of one, so at a
  VectorWidthB of 1 the derived pad is 4 elements, 16 bytes per column, and every staging store is a ds_store_b128."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, SourceSwap=False, VectorWidthA=1, VectorWidthB=1,
                       StoreVectorWidth=8, ProblemType={"DestDataType": "S"})
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["VectorWidthB"] == 1 and sol["StoreVectorWidth"] == 8 and sol["_TDMStoreLdsPad"] == 4
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * sol["MacroTile1"] * 4 and "TDMSLP" not in asm
  lines = [line for line in _tdmBlock(asm, "0", 8).splitlines() if "stage D element" in line]
  assert lines and {line.split()[0] for line in lines} == {"ds_store_b128"}, lines[:2]
  coords = Counter(re.search(r"stage D element \((\d+), (\d+)\)", line).groups() for line in lines)
  assert set(coords.values()) == {2}, lines[:4]


_INT32 = {"DataType": "I8", "MacDataTypeA": "I8", "MacDataTypeB": "I8", "DestDataType": "I",
          "ComputeDataType": "I"}


def test_int32_d_stages_4_byte_elements(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """int32 D from int32 accumulators (i8 inputs) is staged like fp32 D: at store vector width 1 every D element is
  one 4-byte DS store into a staged tile of 4 bytes per element, and with beta != 0 every C element is read back
  with one 4-byte DS load."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 64, 1, 1, 2, 2, 2, 2], TDMStoreInst=tdm,
                       StoreVectorWidth=1, ProblemType=_INT32)
  assert sol.get("Valid"), capsys.readouterr().out
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * sol["MacroTile1"] * 4
  assert "tensor_store_from_lds" in asm
  for tag, op in (("stage D element", "ds_store_b32"), ("load C element", "ds_load_b32")):
    assert {line.split()[0] for line in asm.splitlines() if tag in line} == {op}, tag


def test_one_byte_d_stages_with_ds_store_b8_at_vw1(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp8 D from fp32 accumulators at store vector width 1: every D element is one ds_store_b8 into a staged tile of 1
  byte per element, and with beta != 0 every C element is read back with one ds_load_u8, into the low byte of its
  VGPR, where readInput's byte load puts it. bf8 and int8 D stage and read back their 1-byte elements the same way."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 64, 1, 1, 2, 2, 2, 2], TDMStoreInst=tdm,
                       StoreVectorWidth=1, ProblemType={"DataType": "F8", "MacDataTypeA": "F8", "MacDataTypeB": "F8",
                                                       "DestDataType": "F8", "ComputeDataType": "S"})
  assert sol.get("Valid"), capsys.readouterr().out
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * sol["MacroTile1"]
  assert "tensor_store_from_lds" in asm
  for tag, op in (("stage D element", "ds_store_b8"), ("load C element", "ds_load_u8")):
    assert {line.split()[0] for line in asm.splitlines() if tag in line} == {op}, tag


def _fp64_params(**overrides):
  """An fp64 VALU kernel shaped like those of f64_gfx1250.yaml: ThreadTile 4x4 over one wave."""
  from tensilelite.Common.Architectures import gfxToIsa
  params = {
    "ProblemType": {"OperationType": "GEMM", "DataType": "D", "DestDataType": "D", "ComputeDataType": "D",
                    "HighPrecisionAccumulate": False, "TransposeA": True, "TransposeB": False, "UseBeta": True,
                    "Batched": True},
    "ISA": gfxToIsa("gfx1250"), "KernelLanguage": "Assembly", "WavefrontSize": 32, "MatrixInstruction": [],
    "EnableMatrixInstruction": False, "ThreadTile": [4, 4], "WorkGroup": [8, 4, 1], "DepthU": 16,
    "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1, "ScheduleIterAlg": 4, "StaggerU": 0, "GlobalSplitU": 1,
    "GlobalSplitUAlgorithm": "MultipleBuffer", "TDMInst": 0, "GlobalReadVectorWidthA": 1, "GlobalReadVectorWidthB": 1,
    "StoreVectorWidth": -1, "StoreRemapVectorWidth": 0, "WorkGroupMapping": 1, "TransposeLDS": -1, "LdsPadA": -1,
    "LdsPadB": -1, "1LDSBuffer": 0, "StreamK": 0, "StreamKForceDPOnly": 0,
  }
  params.update(overrides)
  return params


def test_eight_byte_d_stages_two_registers_per_element(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """fp64 D on a VALU kernel at store vector width 1: every D element is one ds_store_b64 of its register pair,
  ValuC + 2*sumIdx as addStore stores it, into a staged tile of 8 bytes per element, and with beta != 0 every C
  element is read back with one ds_load_b64."""
  tdm = 1
  sol, asm = emit_asm(gfx1250_iim, assembler, _fp64_params(TDMStoreInst=tdm, StoreVectorWidth=1))
  assert sol.get("Valid"), capsys.readouterr().out
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * sol["MacroTile1"] * 8
  assert "tensor_store_from_lds" in asm
  for tag, op in (("stage D element", "ds_store_b64"), ("load C element", "ds_load_b64")):
    assert {line.split()[0] for line in asm.splitlines() if tag in line} == {op}, tag
  staged = [line for line in asm.splitlines() if "stage D element" in line]
  pairs = [re.search(r"v\[vgprValuC\+(\d+):vgprValuC\+(\d+)\+1\]", line) for line in staged]
  assert pairs and all(p for p in pairs), staged[:3]
  assert all(p.group(1) == p.group(2) and int(p.group(1)) % 2 == 0 for p in pairs), staged[:3]


_ZGEMM = {"OperationType": "GEMM", "DataType": "Z", "DestDataType": "Z", "ComputeDataType": "Z",
          "HighPrecisionAccumulate": False, "TransposeA": True, "TransposeB": False, "UseBeta": True, "Batched": True}


def test_complex_double_descriptor_uses_8_byte_units(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Complex double D on a VALU kernel: TDM data_size is at most 8 bytes, so every descriptor of D and C counts
  8-byte units, two per element, with data_size 3 and tensor_dim0, tile0 and the stride doubled. At store vector
  width 1 every D element is one ds_store_b128 of its four registers, ValuC + 4*sumIdx as addStore stores it, into a
  staged tile of 16 bytes per element, and with beta != 0 every C element is read back with one ds_load_b128. The
  derived pad of one element makes tile0 twice the padded pitch, and tensor_dim0 is clamped to MacroTile0 elements
  before it is doubled."""
  tdm = 1
  sol, asm = emit_asm(gfx1250_iim, assembler, _fp64_params(TDMStoreInst=tdm, StoreVectorWidth=1, ProblemType=_ZGEMM))
  assert sol.get("Valid"), capsys.readouterr().out
  pad = sol["_TDMStoreLdsPad"]
  assert pad == 1
  assert tdmStoreLdsBytes(sol) == (sol["MacroTile0"] + pad) * sol["MacroTile1"] * 16
  descriptors = asm.count("tensor_dim0 = SizeI - wg0*MT0")
  assert descriptors and set(re.findall(r"Set data_size to (\d+)", asm)) == {"3"}
  assert re.findall(r"set tile0 to (\d+)", asm) == [str(2 * (sol["MacroTile0"] + pad))] * descriptors
  assert asm.count("tensor_dim0 in 8-byte units") == descriptors
  tags = "".join("c" if "pad rows lie outside the tensor" in line else "d" for line in asm.splitlines()
                 if "pad rows lie outside the tensor" in line or "tensor_dim0 in 8-byte units" in line)
  assert tags == ("cd" if pad else "d") * descriptors, tags
  assert asm.count("stride in data_size units") == descriptors
  for tag, op in (("stage D element", "ds_store_b128"), ("load C element", "ds_load_b128")):
    assert {line.split()[0] for line in asm.splitlines() if tag in line} == {op}, tag
  staged = [re.search(r"v\[vgprValuC\+(\d+):vgprValuC\+(\d+)\+3\]", line) for line in asm.splitlines()
            if "stage D element" in line]
  assert staged and all(m and m.group(1) == m.group(2) and int(m.group(1)) % 4 == 0 for m in staged), staged[:3]


def test_complex_double_stride_fills_the_48_bit_field(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """tensor_dim0_stride is 48 bits, group1+5 and the low half of group1+6. A complex double stride counts 8-byte units,
  twice the 32-bit StrideD or StrideC, so it can need bit 32: every descriptor of D and C doubles the stride into
  group1+5, and the next instruction writes its carry to group1+6."""
  tdm = 1
  sol, asm = emit_asm(gfx1250_iim, assembler, _fp64_params(TDMStoreInst=tdm, StoreVectorWidth=1, ProblemType=_ZGEMM))
  assert sol.get("Valid"), capsys.readouterr().out
  lines = asm.splitlines()
  doubles = [i for i, line in enumerate(lines) if "stride in data_size units" in line]
  assert doubles and len(doubles) == asm.count("tensor_dim0 = SizeI - wg0*MT0")
  for i in doubles:
    add = re.match(r"s_add_u32 s\[?(\d+)\]?, (s\[sgprStride[CD]\w*\]), (s\[sgprStride[CD]\w*\])$", _code(lines[i]))
    assert add and add.group(2) == add.group(3), lines[i]
    transfer = next(_code(line) for line in lines[i:]
                    if _code(line).startswith(("tensor_store_from_lds ", "tensor_load_to_lds ")))
    group1 = int(re.findall(r"s\[(\d+):\d+\]", transfer)[1])
    assert int(add.group(1)) == group1 + 5, (lines[i], transfer)
    carry = next(_code(line) for line in lines[i + 1:] if _code(line))
    assert re.match(r"s_addc_u32 s\[?%u\]?, 0, 0$" % (group1 + 6), carry), carry


@pytest.mark.parametrize("algorithm, aga", _GSU_ALGORITHMS)
def test_dynamic_gsu_with_epilogue_vectors(gp_gfx1250, gfx1250_iim, assembler, capsys, algorithm, aga):
  """GlobalSplitU=-1 with bias and ScaleAlphaVec, for every algorithm and AdaptiveGemmGSUA: the GSU == 1 branch,
  the OptNLL store and, with MultipleBufferSingleKernel and MbskPrefetchMethod 0, the TDM copy of the reduced tile
  go through the TDM block, beside the buffer_store copy of the reduced tile; the partials and atomics of the
  GSU > 1 branch keep buffer_store or buffer atomics. AtomicDest runs without the vectors, which develop rejects with it (the
  epilogue would run per GSU slice), and with the even AssertFree0ElementMultiple of packed bf16 atomics."""
  extra = {"AssertFree0ElementMultiple": 2} if algorithm == "AtomicDest" else \
    {"ProblemType": {"UseBias": 1, "UseScaleAlphaVec": 1}}
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=-1, GlobalSplitUAlgorithm=algorithm,
                       AdaptiveGemmGSUA=aga, **extra)
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  for beta in "01":
    direct = stores[("GSU1", beta)]
    assert direct["tdm"] == direct["then"] == [8] and not direct["nonEdge"] and not direct["buffer"], (beta, direct)
  optNLL = [path for path in stores if path[0].startswith("OptNLL")]
  assert optNLL and all(stores[path]["tdm"] == [8] for path in optNLL), optNLL
  reduced = [path for path in stores if path[0] == "MBSK"]
  copies = [path for path in stores if path[0] == "MBSKBuffer"]
  tdmReduced = sol["MbskPrefetchMethod"] == 0
  assert bool(reduced) == (algorithm == "MultipleBufferSingleKernel"), reduced
  assert bool(copies) == (bool(reduced) and tdmReduced), copies
  assert all((stores[path]["tdm"] == stores[path]["then"] == [8] and not stores[path]["nonEdge"])
             == tdmReduced and not stores[path]["buffer"] for path in reduced), reduced
  assert not any(stores[path]["tdm"] or stores[path]["nonEdgeTdm"] for path in copies), copies
  partials = [path for path in stores if not path[0].startswith(("GSU1", "OptNLL", "MBSK"))]
  assert reduced or partials
  assert not any(stores[path]["tdm"] or stores[path]["nonEdgeTdm"] for path in partials), partials
  assert sum(len(stores[path]["tdm"]) + stores[path]["nonEdgeTdm"] for path in stores) == asm.count("tensor_store_from_lds ")
  assert reduced or any(stores[path]["stores"] for path in partials) or re.search(r"^\s*buffer_atomic\S* ", asm, re.M)


def test_mbsk_reduced_tile_with_the_switch_on(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Static GlobalSplitU=2 with MultipleBufferSingleKernel and MbskPrefetchMethod 0: the TDM copy of the reduced
  tile is the one TDM block per beta the GSU == 1 store is, with its descriptor from SrdTD and D staged at the size
  of D; the buffer_store copy, which a GSU above 2 takes, keeps the store-width cascade and stores every block with
  buffer_store to SrdTD, and one GSU check picks the copy. OptNLL_MBSK, which runs at GSU 1 only, without a
  reduction, keeps its store."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, GlobalSplitU=2,
                       GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=0)
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  for beta in "01":
    reduced, direct, copy = stores[("MBSK", beta)], stores[("GSU1", beta)], stores[("MBSKBuffer", beta)]
    assert (reduced["tdm"], reduced["nonEdgeTdm"], reduced["buffer"]) == (direct["tdm"], direct["nonEdgeTdm"], 0)
    assert reduced["then"] == [8] and sorted(copy["then"], reverse=True) == list(_VECTOR_WIDTHS[0])
    assert copy["nonEdge"] and not copy["tdm"] and not copy["nonEdgeTdm"]
    assert copy["stores"] and not copy["buffer"]
  assert stores[("OptNLL_MBSK", "0")]["tdm"] == ([8] if tdm else [])
  assert not any(path[0] == "OptNLL_MBSKBuffer" for path in stores)
  assert asm.count("64-bit byte offset from SrdTD") == sum(len(stores[("MBSK", beta)]["tdm"])
                                                          + stores[("MBSK", beta)]["nonEdgeTdm"] for beta in "01")
  assert re.search(r"^\s*buffer_store\S* .*sgprSrdTD", asm, re.M)
  assert asm.count("GSU > 2: each wave reduces on its own") == 1
  assert {line.split()[0] for line in asm.splitlines() if "stage D element" in line} == {"ds_store_b128"}


def test_mbsk_reduced_tile_keeps_buffer_store_with_prefetch_method_1(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """MbskPrefetchMethod 1: each wave takes the last decrement of its own synchronizer slot and reduces on its own,
  so the reduced tile keeps buffer_store, with no TDM copy and no GSU check; the GSU == 1 store and OptNLL_MBSK,
  which runs at GSU 1 only, keep the block."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=2,
                       GlobalSplitUAlgorithm="MultipleBufferSingleKernel", MbskPrefetchMethod=1)
  assert sol.get("Valid"), capsys.readouterr().out
  stores = _stores(asm)
  assert stores[("MBSK", "0")]["stores"] and not any(path[0] == "MBSKBuffer" for path in stores)
  tdm = [(path, stores[path]["tdm"], stores[path]["nonEdgeTdm"]) for path in stores
         if path[0] == "MBSK" and (stores[path]["tdm"] or stores[path]["nonEdgeTdm"])]
  assert not tdm, tdm
  assert stores[("OptNLL_MBSK", "0")]["tdm"] == [8]
  assert stores[("GSU1", "0")]["tdm"] == [8]
  assert "64-bit byte offset from SrdTD" not in asm and "each wave reduces on its own" not in asm


_AUX_E = {"DataType": "B", "DestDataType": "B", "ComputeDataType": "s", "HighPrecisionAccumulate": True,
          "TransposeA": False, "TransposeB": False, "UseBeta": True, "Batched": True, "UseE": True, "UseBias": 1,
          "BiasDataTypeList": ["s", "B"], "Activation": True, "ActivationType": "hipblaslt_all", "UseScaleAlphaVec": 1,
          "SupportUserArgs": True}
_AUX_E_SOLUTION = dict(mi=[16, 16, 32, 1, 1, 8, 4, 2, 2], DepthU=64, VectorWidthA=1, VectorWidthB=1,
                       GlobalReadVectorWidthA=1, GlobalReadVectorWidthB=1, LocalReadVectorWidth=8, PrefetchGlobalRead=2,
                       PrefetchLocalRead=1, ScheduleIterAlg=4, TransposeLDS=-1, LDSTrInst=True, TDMInst=3,
                       ExpandPointerSwap=False, StoreVectorWidth=8, SourceSwap=False, ActivationFuncCall=True)


def _storeBlocks(asm):
  """{name: lines} of the store blocks, label_GW_*_Then and _NonEdge up to the next label_GW_ label."""
  blocks, cur = {}, None
  for line in asm.splitlines():
    m = re.match(r"label_GW_(\w+_(?:Then|NonEdge)):$", line)
    if line.startswith("label_GW_"):
      cur = blocks.setdefault(m.group(1), []) if m else None
    elif cur is not None:
      cur.append(line.strip())
  return blocks


def _sameRegs(lines):
  return [re.sub(r"\bv\[[^\]]*\]|\bv\d+\b|\bs\[\d+:\d+\]|\bs\d+\b", "R", l.split("//")[0].strip()) for l in lines]


def test_e_kernel_tdm_blocks_keep_the_masked_side_effects(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """The forward E kernel of bbs_bias_gelu_aux_cls_gfx1250.yaml: each TDM block stages D in place of its stores
  and keeps the E stores of the switched-off block; an edge TDM block is that edge block, with its vector width, its masks
  and its C loads, so no element outside D reaches E or the epilogue."""
  tdm = 1
  _, base = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=False, ProblemType=_AUX_E, **_AUX_E_SOLUTION)
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, ProblemType=_AUX_E, **_AUX_E_SOLUTION)
  assert base and sol.get("Valid"), capsys.readouterr().out
  ref, blocks = _storeBlocks(base), _storeBlocks(asm)
  tdm = {k: v for k, v in blocks.items() if any(l.startswith("tensor_store_from_lds ") for l in v)}
  assert tdm and set(tdm) <= set(ref)
  pick = lambda lines, tc, op: _sameRegs([l for l in lines if l.startswith(op) and "s[sgprSrd%s:" % tc in l])
  for k, v in tdm.items():
    assert not pick(v, "D", "buffer_store"), k
    assert pick(v, "E", "buffer_store") == pick(ref[k], "E", "buffer_store") and pick(v, "E", "buffer_store"), k
    if k.endswith("_Then"):
      assert pick(v, "C", "buffer_load") == pick(ref[k], "C", "buffer_load"), k
      assert sum("stage D element" in l for l in v) == len(pick(ref[k], "D", "buffer_store")), k


@pytest.mark.parametrize("problem", ["aux_e", "pure_gemm"])
def test_compact_loop_store_tdm_block_outside_the_loop(gp_gfx1250, gfx1250_iim, assembler, capsys, problem):
  """The CompactLoopStore E kernel of bbs_bias_gelu_aux_cls_gfx1250.yaml, and a pure GEMM kernel with CompactLoopStore
  on: each TDM block runs its stores in the CompactLoopStore loop. It sets up the
  staged tile (and loads C) before the loop label, stages every element inside the loop, steps the staged tile's base
  once an iteration when the loop runs more than once, and stores the tile once, after the loop exits; no D
  buffer_store is left in any TDM block."""
  tdm = 1
  setup = dict(_AUX_E_SOLUTION, ProblemType=_AUX_E) if problem == "aux_e" else {}
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, **dict(setup, CompactLoopStore=True))
  assert sol.get("Valid") and sol["CompactLoopStore"], capsys.readouterr().out
  blocks = _storeBlocks(asm)
  tdm = {k: v for k, v in blocks.items() if any(l.startswith("tensor_store_from_lds ") for l in v)}
  assert tdm
  iterated = []
  for k, v in tdm.items():
    assert not [l for l in v if l.startswith("buffer_store") and "s[sgprSrdD:" in l], k
    label = [n for n, l in enumerate(v) if re.match(r"label_CLS_?\d*:$", l)]
    assert len(label) == 1, k
    name = v[label[0]][:-1]
    count = [int(m.group(1), 0) for l in v for m in [re.match(r"s_mov_b32 s\[sgprCLSLoopCounter\], (\w+)", l)] if m]
    setup = min(n for n, l in enumerate(v) if "tile column = coord1 - wg1*MT1" in l)
    branch = max(n for n, l in enumerate(v) if name in l)
    stage = [n for n, l in enumerate(v) if "stage D element" in l]
    step = [n for n, l in enumerate(v) if "next iteration's rows of the staged tile" in l]
    store = [n for n, l in enumerate(v) if l.startswith("tensor_store_from_lds ")]
    assert len(count) == 1 and setup < label[0] < min(stage) and max(stage) < branch < min(store), k
    assert len(step) == int(count[0] > 1) and all(max(stage) < n < branch for n in step), k
    iterated.append(count[0] > 1)
  assert any(iterated), "no TDM block loops more than once"


def test_automatic_store_remap_vector_width(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """StoreRemapVectorWidth=-1 resolves to 0 with SourceSwap and to a remap width without it; TDMStoreInst
  takes both."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, SourceSwap=True, StoreRemapVectorWidth=-1)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreRemapVectorWidth"] == 0
  assert "tensor_store_from_lds " in asm
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 4, 4, 2, 2], TDMStoreInst=True, SourceSwap=False,
                       StoreRemapVectorWidth=-1, VectorWidthA=1, VectorWidthB=1)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreRemapVectorWidth"] > 0 and "tensor_store_from_lds " in asm


_REMAP = ("storeRemap lw", "storeRemap lr", "shift storeRemap coord1")


@pytest.mark.parametrize("srvw, waveTile", [(4, 4)])
def test_srvw_tdm_blocks_skip_the_remap(gp_gfx1250, gfx1250_iim, assembler, capsys, srvw, waveTile):
  """With StoreRemapVectorWidth 4 (MT128x128) a TDM block stages D itself: it has no remap local write,
  read-back or row shift, while the blocks that keep buffer_store still remap through LDS. An explicit remap
  width needs SourceSwap 0, and one wave's write must cover an M column."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, waveTile, waveTile, 2, 2], TDMStoreInst=tdm,
                       StoreRemapVectorWidth=srvw, SourceSwap=False, VectorWidthA=1, VectorWidthB=1)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["StoreRemapVectorWidth"] == srvw
  stores = _stores(asm)
  for beta in "01":
    slots = sorted(set(stores[("GSU1", beta)]["tdm"]))
    assert slots, beta
    for slot in slots:
      block = _tdmBlock(asm, beta, slot)
      assert not any(tag in block for tag in _REMAP), (beta, slot)
  if not tdm:
    assert all(tag in asm for tag in _REMAP[:2])


def test_sav_device_scalar_bit_is_along_m(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """UseScaleAlphaVec 5 is the vector along M with the device-scalar bit, which only changes how the vector
  preload selects alpha, so a TDMStoreInst kernel stores through the TDM block as with UseScaleAlphaVec 1."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ProblemType={"UseBias": 1, "UseScaleAlphaVec": 5})
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["ProblemType"]["UseScaleAlphaVec"] == 5 and "tensor_store_from_lds " in asm


@pytest.mark.parametrize("useBias, factorDims", [(2, {"1"}), (3, {"0", "1"})], ids=["along_n", "along_m_or_n"])
def test_both_factor_dims_use_the_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys, useBias, factorDims):
  """Bias and ScaleAlphaVec along N (UseBias 2), or along M or N as the kernel argument picks (UseBias 3):
  generateBetaModules builds the store tree of each factor dim, and with the switch on each of them stores through
  the TDM block."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True,
                       ProblemType={"UseBias": useBias, "UseScaleAlphaVec": useBias})
  assert sol.get("Valid"), capsys.readouterr().out
  stored, factorDim = set(), None
  for line in asm.splitlines():
    m = re.match(r"label_GW_B\d_FD(\d)_", line)
    if m:
      factorDim = m.group(1)
    elif factorDim is not None and "tensor_store_from_lds " in line:
      stored.add(factorDim)
  assert factorDims <= stored, stored


def test_mt1_not_a_multiple_of_the_waves(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """MacroTile1 48 over 32 waves (MIWaveGroup [8, 1] with LocalSplitU 4): each wave stores ceil(MacroTile1/32)
  columns, so the columns of the last waves reach past the tile. Every TDM block ends tensor_dim1 at the column bound
  min(SizeJ, (wg1+1)*MT1), against which each wave tests its skip, and the staged tile is reserved for the columns of
  the waves that transfer: MacroTile1 rounded up to a multiple of a wave's columns. With MacroTile1 a multiple of the
  waves there is no column bound. MacroTile1 80, where one wave's columns straddle the end of the tile, runs in the
  tdm_store yamls. The 32 waves are 1024 threads, which get 128 VGPRs each on gfx1250 (two 1024-VGPR SIMDs per CU, two
  CUs per WGP): the store batch of the default NumElementsPerBatchStore grows the register pool past that and codegen
  rejects the workgroup (Occupancy limit), so the batch is capped at 16 elements."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 1, 3, 8, 1], TDMStoreInst=tdm,
                       WorkGroup=[16, 16, 4], DepthU=128, NumElementsPerBatchStore=16)
  assert sol.get("Valid"), capsys.readouterr().out
  waves = sol["NumThreads"] // sol["WavefrontSize"]
  assert sol["MacroTile1"] % waves
  columns = -(-sol["MacroTile1"] // waves)
  assert tdmStoreLdsBytes(sol) == tdmStorePitch(sol) * -(-sol["MacroTile1"] // columns) * columns * 2
  assert sol["LdsNumBytes"] >= sol["_TDMStoreLdsOffset"] + tdmStoreLdsBytes(sol)
  blocks = len(re.findall(r"^label_TDMStore(?:LoadC)?Skip\w*:", asm, re.M))
  bounds = [line for line in asm.splitlines() if _code(line).startswith("s_min_u32") and "column bound" in line]
  skips = [line for line in asm.splitlines() if "at or past the column bound" in line]
  assert re.search(r"^\s*tensor_store_from_lds ", asm, re.M) and len(bounds) == len(skips) == blocks
  assert "tensor_dim1 = SizeJ - first column" not in asm
  if tdm:
    _, even = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm)
    assert "column bound" not in even and "tensor_dim1 = SizeJ - first column" in even


def test_scale_cd_scales_through_registers(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """ScaleC and ScaleD are scalars the kernel loads from its arguments into SGPRs: the TDM block of a TDMStoreInst
  kernel multiplies its elements by ScaleD, as the buffer_store path does."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ProblemType={"UseScaleCD": True})
  assert sol.get("Valid"), capsys.readouterr().out
  assert "AddressScaleC" in asm and "AddressScaleD" in asm
  assert re.search(r"^\s*v_\w*mul\w* [^\n]*sgprScaleD", _tdmBlock(asm, "1", 8), re.M)


def test_grouped_gemm_generates(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """GroupedGemm sets the sizes, strides and addresses of each group in the SGPRs the TDM descriptors read."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, ProblemType={"GroupedGemm": True})
  assert sol.get("Valid"), capsys.readouterr().out
  assert "tensor_store_from_lds " in asm


def _cacheTokens(line):
  """The th: and scope: tokens of an instruction line, as {name: value}."""
  return dict(re.findall(r"\b(th|scope):(\S+)", _code(line)))


def test_c_load_takes_the_hints_of_c(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """The tensor_load_to_lds of C carries the th: and scope: that the buffer_load of C carries with
  TDMStoreInst off. With it on every path stores through the TDM block, so no buffer_load of C
  survives in the same kernel to compare against; the reference comes from the switched-off twin, which
  is what this pins: the cache hints of C are preserved across the change of transport."""
  hints = dict(TemporalHintC=3, NonTemporalC=2)
  solOff, asmOff = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=False, **hints)
  assert solOff.get("Valid"), capsys.readouterr().out
  bufferLoad = re.search(r"^\s*buffer_load\S* [^\n]*s\[sgprSrdC:[^\n]*", asmOff, re.M)
  assert bufferLoad, "TDMStoreInst off must still read C with buffer_load"
  expected = _cacheTokens(bufferLoad.group(0))
  assert "th" in expected

  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, **hints)
  assert sol.get("Valid"), capsys.readouterr().out
  load = re.search(r"^\s*tensor_load_to_lds [^\n]*", _tdmBlock(asm, "1", 8), re.M)
  assert load, "the TDM block must load C with tensor_load_to_lds"
  assert _cacheTokens(load.group(0)) == expected


def test_requires_tdm_in_the_assembler(gp_gfx1250, gfx1250_iim, assembler, capsys):
  from tensilelite.Common.Architectures import gfxToIsa

  noTdm = copy_isa_info_map(gfx1250_iim)
  noTdm[gfxToIsa("gfx1250")].asmCaps["HasTDM"] = False
  sol, asm = _emit_asm(noTdm, assembler, TDMStoreInst=True, TDMInst=0)
  assert not sol.get("Valid") and asm is None
  assert "TDMStoreInst requires asmCaps HasTDM" in capsys.readouterr().out


def _nextLine(lines, start, prefixes):
  """The index of the first line after `start` whose instruction starts with one of `prefixes`, or None."""
  return next((i for i in range(start + 1, len(lines)) if _code(lines[i]).startswith(prefixes)), None)


@pytest.mark.parametrize("pap, token", [(0, 0), (1, 7)], ids=["over_main_loop", "pap"])
def test_staged_tile_token(pap, token):
  """The staged tile's LDS accesses carry the token of the main-loop buffer it lies over or, with
  PrefetchAcrossPersistent, where it lies outside the compute banks, the epilogue's."""
  from types import SimpleNamespace
  from tensilelite.Components.TDMStoreInst import _stagedTileToken
  states = SimpleNamespace(memTokenLdsBuffer0=0, memTokenEpilogue=7)
  gwb = SimpleNamespace(kernel={"PrefetchAcrossPersistent": pap}, parentWriter=SimpleNamespace(states=states))
  assert _stagedTileToken(gwb) == token


_DATA_PARALLEL = {"StreamK": 3, "StreamKForceDPOnly": 1}
_PAP = dict(_DATA_PARALLEL, PrefetchAcrossPersistent=1)
_PAP_VECTORS = {"ProblemType": {"UseBias": 1, "UseScaleAlphaVec": 1}}
# MT128x16 leaves the staged tile room in the tail of compute bank 0, below bank 1's power-of-two stride; the
# staged MT128x128 tile does not fit there.
_PAP_GAP_MI = [16, 16, 32, 1, 1, 2, 1, 4, 1]
_PAP_APPEND_MI = [16, 16, 32, 1, 1, 4, 4, 2, 2]


def _vectorBytes(sol):
  """The LDS bytes of the bias and ScaleAlphaVec vectors along M: NumThreads fp32 values per turn of each."""
  turns = -(-sol["MacroTile0"] // (sol["SubGroup0"] * sol["SubGroup1"]))
  return 2 * sol["NumThreads"] * 4 * turns


@pytest.mark.parametrize("mi, tdmInst, vectors, gap", [
  (_PAP_GAP_MI, 3, False, True),
  (_PAP_GAP_MI, 3, True, True),
  (_PAP_APPEND_MI, 3, False, False),
  (_PAP_APPEND_MI, 3, True, False),
  (_PAP_APPEND_MI, 0, False, False),
], ids=["gap", "gap_after_vectors", "append", "append_after_vectors", "append_buffer_loads"])
def test_pap_staged_tile_lies_outside_the_compute_banks(gp_gfx1250, gfx1250_iim, assembler, capsys, mi, tdmInst,
                                                        vectors, gap):
  """With PrefetchAcrossPersistent the next tile's loads write one of the two compute banks while the epilogue runs,
  so the staged tile misses both, the vectors and the AmaxD region, from a 256-byte boundary, and the setup neither
  drains the tensor loads nor fences the main-loop LDS. MT128x16 stages it in the unused tail of compute bank 0,
  after the vectors there, in the LDS the kernel takes without TDMStoreInst. MT128x128 stages it after compute bank 1
  and the vectors, with TDM loads and with buffer loads (TDMInst 0)."""
  extra = _PAP_VECTORS if vectors else {}
  base, _ = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=False, TDMInst=tdmInst, **_PAP, **deepcopy(extra))
  assert base.get("Valid"), capsys.readouterr().out
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=True, TDMInst=tdmInst, **_PAP, **deepcopy(extra))
  assert sol.get("Valid"), capsys.readouterr().out
  offset, staged = sol["_TDMStoreLdsOffset"], tdmStoreLdsBytes(sol)
  stride, bank = sol["LdsOffsetA_Blk"], sol["LdsOffsetB"] + sol["ldsNumBytesB"]
  live = {"compute bank 0": (0, bank), "compute bank 1": (stride, stride + bank),
          "AmaxD reduction": (sol["LdsBytesNoAmax"], sol["LdsNumBytes"])}
  if vectors:
    assert sol["_SeparateEpilogueLds"]
    live["epilogue vectors"] = (sol["LdsOffsetBias"], sol["LdsOffsetBias"] + _vectorBytes(sol))
  for name, (lo, hi) in live.items():
    assert offset + staged <= lo or hi <= offset, (name, offset, staged, lo, hi)
  assert staged and offset % 256 == 0 and sol["LdsNumBytes"] >= offset + staged
  if gap:
    assert offset + staged <= stride and sol["LdsNumBytes"] == base["LdsNumBytes"], (offset, staged, stride)
  else:
    assert offset >= stride + bank and sol["LdsNumBytes"] == offset + staged, (offset, staged, stride, bank)
  assert "drain tensor_load_to_lds before reusing its LDS" not in asm
  assert "all waves are done with the main-loop LDS" not in asm


@pytest.mark.parametrize("vectors", [False, True], ids=["plain", "vectors"])
def test_pap_staging_does_not_wait_for_the_prefetch(gp_gfx1250, gfx1250_iim, assembler, capsys, vectors):
  """The staged tile's accesses take the epilogue token, which no main-loop buffer shares: the vectors' own token
  with them, and without them one only the staged tile takes (_TDMStoreEpilogueToken). With the setup's drain gone,
  no TENSORcnt wait for the next tile's prefetch comes between the last WMMA of the tile and the first staging
  store."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_PAP_APPEND_MI, TDMStoreInst=True, **_PAP,
                       **(deepcopy(_PAP_VECTORS) if vectors else {}))
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["_SeparateEpilogueLds"] == vectors and sol.get("_TDMStoreEpilogueToken", False) != vectors
  lines = asm.splitlines()
  first = next(i for i, line in enumerate(lines) if "stage D element" in line)
  last = max(i for i in range(first) if _code(lines[i]).startswith("v_wmma"))
  assert not any(_code(line).startswith("s_wait_tensorcnt") for line in lines[last:first]), lines[last:first]


def test_pap_lds_reject_names_the_staged_tile(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """With PrefetchAcrossPersistent the staged tile adds to the main-loop LDS instead of lying over it: at DepthU 128
  the MT256x256 kernel fits without TDMStoreInst, and with it without PrefetchAcrossPersistent, but with both the LDS
  reject says that TDMStoreInst stages the tile after compute bank 1, with its size and offset."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, DepthU=128, **_PAP)
  out = capsys.readouterr().out
  assert not sol.get("Valid") and asm is None, out
  why = ("; TDMStoreInst with PrefetchAcrossPersistent stages a %u-byte D tile from LDS offset %u"
         % (tdmStoreLdsBytes(sol), sol["_TDMStoreLdsOffset"]))
  assert re.search(r"Kernel Uses \d+ > \d+ bytes of LDS" + re.escape(why), out), out
  assert sol["_TDMStoreLdsOffset"] >= sol["LdsOffsetA_Blk"] + sol["LdsOffsetB"] + sol["ldsNumBytesB"]
  for overrides in ({"TDMStoreInst": False}, {"PrefetchAcrossPersistent": 0}):
    sol, _ = _emit_asm(gfx1250_iim, assembler, DepthU=128, **dict(dict(_PAP, TDMStoreInst=True), **overrides))
    assert sol.get("Valid"), (overrides, capsys.readouterr().out)


def test_pap_derivation_rejects_an_overlapping_tile_below_max_lds(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                 monkeypatch):
  """Inject a bad placement, not a failure of the guard: solution derivation must refuse the overlap."""
  from importlib import import_module
  params = dict(_PAP, mi=_PAP_GAP_MI, TDMStoreInst=True)
  control, asm = _emit_asm(gfx1250_iim, assembler, **params)
  assert control.get("Valid") and asm and control["_TDMStoreLdsOffset"] > 0
  capsys.readouterr()
  solution = import_module("tensilelite.SolutionStructs.Solution")
  monkeypatch.setattr(solution, "papBankGapEpilogueOffset", lambda *args, **kwargs: 0)
  sol, asm = _emit_asm(gfx1250_iim, assembler, **params)
  assert not sol.get("Valid") and asm is None and sol["LdsNumBytes"] <= sol["MaxLDS"]
  assert re.search(r"TDMStoreInst staged D tile \[0, \d+\) overlaps compute bank 0", capsys.readouterr().out)


def _papLdsState(**overrides):
  """A two-bank [A|B] layout: A [0, 8192), B written over [8192, 12288) and aligned to 12292, at stride 16384."""
  state = {
    "1LDSBuffer": 0, "NumLdsBlk": 2, "PrefetchGlobalRead": 2, "LocalSplitU": 1,
    "LDSSegmentInterleave": 0, "LDSSegInterleaveOffsets": {}, "TDMSplit": False, "LDSSegmentBRotate": 0,
    "LdsOffsetA_Blk": 16384, "LdsOffsetA": 0, "LdsNumElementsAlignedA": 8192,
    "LdsOffsetMXSA": 8192, "LdsNumElementsAlignedMXSA": 0, "LdsOffsetMXSB": 8192, "LdsNumElementsAlignedMXSB": 0,
    "LdsOffsetMetadata": 8192, "LdsNumElementsAlignedMetadata": 0, "LdsOffsetB": 8192, "LdsNumElementsAlignedB": 4100,
    "ldsNumBytesB": 4096, "LdsOffsetBias": 0, "LdsBytesNoAmax": 32768, "LdsNumBytes": 32768,
  }
  state.update(overrides)
  return state


@pytest.mark.parametrize("size, minStart, expected", [
  (1024, 0, 12544),           # bank 0's data ends at 12292, rounded up to 256 bytes
  (1024, 13000, 13056),       # after vectors that end at 13000
  (16384 - 12304, 0, None),   # fits from a 16-byte boundary, not from a 256-byte one
  (1024, 16000, None),        # the vectors leave no room below bank 1
])
def test_bank_gap_offset_of_the_staged_tile(size, minStart, expected):
  """The staged tile of a PrefetchAcrossPersistent kernel takes the tail of compute bank 0 from a 256-byte boundary
  after the vectors, when it fits below bank 1."""
  from tensilelite.SolutionStructs.Solution import papBankGapEpilogueOffset
  assert papBankGapEpilogueOffset(_papLdsState(), size, minStart=minStart, align=256) == expected


@pytest.mark.parametrize("offset, overrides, region", [
  (12544, {}, None),
  (16384 + 12288, {}, None),   # bank 1's never-written round-up
  (12288 - 256, {}, "compute bank 0 [0, 12288)"),
  (16384 - 256, {}, "compute bank 1 [16384, 28672)"),
  (12544, {"LdsOffsetBias": 12304}, "epilogue vectors [12304, 12816)"),
  (29696, {"LdsBytesNoAmax": 30208, "LdsNumBytes": 30464}, "AmaxD reduction [30208, 30464)"),
])
def test_pap_staged_tile_guard(offset, overrides, region):
  """A PrefetchAcrossPersistent staged tile of 1024 bytes passes the guard when it misses compute banks 0 and 1,
  the 512 bytes of vectors and the AmaxD region, and the guard names the region it overlaps otherwise."""
  from tensilelite.SolutionStructs.Solution import tdmStorePapLdsOverlap
  why = tdmStorePapLdsOverlap(_papLdsState(_TDMStoreLdsOffset=offset, **overrides), 1024, 512)
  if region is None:
    assert why is None, why
  else:
    assert why == "TDMStoreInst staged D tile [%u, %u) overlaps %s" % (offset, offset + 1024, region), why


_RAP = dict(_DATA_PARALLEL, ReuseAcrossPersistent=1, DepthU=256, AssertSummationElementMultiple=256, SourceSwap=True)
_FP8_FP32D = {"DataType": "F8", "MacDataTypeA": "F8", "MacDataTypeB": "F8", "DestDataType": "S"}


def test_rap_with_tdm_store_generates(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """ReuseAcrossPersistent keeps A in VGPRs from one DataParallel tile to the next: the RAP candidate, fp32 D
  from fp8 inputs at MT64x256, generates within the register budget at every tdm. RAP runs with SuppressNoLoadLoop,
  whose last iterations zero the enable words of its TDM descriptors, so the SuppressNoLoadLoop reject leaves it."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 128, 1, 1, 2, 8, 2, 2], TDMStoreInst=tdm,
                       ProblemType=_FP8_FP32D, **_RAP)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["ReuseAcrossPersistent"] and sol["SuppressNoLoadLoop"] and asm and "tensor_store_from_lds " in asm


def test_halfplr_with_tdm_store_generates(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """HalfPLR sets SuppressNoLoadLoop and zeroes the enable words of its TDM descriptors in the last
  PrefetchGlobalRead iterations, so TDMStoreInst takes it: the kernel generates, and its TDM block drains
  tensor_load_to_lds before it stages D."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, HalfPLR=1)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["HalfPLR"] and sol["SuppressNoLoadLoop"] and "tensor_store_from_lds " in asm
  assert re.search(r"^\s*s_cmov_b32 s\[sgprtdm[A-Z]+Group0\+0\], 0\b", asm, re.M), "no TDM enable word is zeroed"
  assert asm.index("drain tensor_load_to_lds before reusing its LDS") < asm.index("stage D element")


def test_solution_rejects_tdm_store_with_suppress_no_load_loop_on_tdm_loads(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """A SuppressNoLoadLoop set without HalfPLR or ReuseAcrossPersistent survives with buffer loads, PrefetchGlobalRead 1
  and GlobalSplitU 1, and its last iteration zeroes only the SRD limits: the kernel generates without TDMStoreInst,
  with its TDM loads, and Solution rejects it with TDMStoreInst, with the reason."""
  overrides = dict(SuppressNoLoadLoop=True, PrefetchGlobalRead=1)
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=False, **overrides)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["SuppressNoLoadLoop"] and sol["TDMInst"] == 3 and not sol["HalfPLR"] and "tensor_load_to_lds " in asm
  assert "Set limit to 0 for last PGR iteration(s)" in asm
  assert not re.search(r"^\s*s_cmov_b32 s\[sgprtdm[A-Z]+Group0\+0\], 0\b", asm, re.M)
  sol, _ = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, **overrides)
  out = capsys.readouterr().out
  assert not sol.get("Valid") and _SNLL_REASON in out, out


def _writesVgpr(code, reg):
  """Whether the VALU instruction `code` writes VGPR `reg` (vN), alone or inside a v[a:b] range."""
  if not code.startswith("v_") or " " not in code:
    return False
  dst = code.split(None, 1)[1].split(",")[0].strip()
  m = re.fullmatch(r"v\[(\d+):(\d+)\]", dst)
  return dst == reg or bool(m and reg[1:].isdigit() and int(m.group(1)) <= int(reg[1:]) <= int(m.group(2)))


# StinkyTofu's hardware model for gfx1250 (HWModel waitHide.vmVsrcLds): this many later LDS instructions prove that an
# earlier one has read its VGPRs, so InsertWaitAlu waits for VM_VSRC only before that.
_VM_VSRC_LDS_FOLLOWERS = 10
_VM_VSRC_OPS = ("ds_", "global_", "buffer_", "flat_", "scratch_")


def _waitCovers(lines, start, end, field, younger):
  """Whether an s_wait_alu between lines[start] and lines[end] waits on `field` with a count no larger than the
  instructions starting with `younger` that issued after lines[start] and before the wait, so that lines[start] is
  no longer outstanding."""
  for n in range(start + 1, end):
    counts = re.findall(field + r"\((\d+)\)", lines[n]) if lines[n].startswith("s_wait_alu") else []
    issued = sum(1 for m in range(start + 1, n) if lines[m].startswith(younger) and not lines[m].startswith("v_nop"))
    if any(int(count) <= issued for count in counts):
      return True
  return False


@pytest.mark.parametrize("stinkytofu,sia", [(True, 3), (False, 3), (True, 4)],
                         ids=["stinkytofu-sia3", "plain-sia3", "stinkytofu-sia4"])
def test_tdm_staging_fold_waited_under_expert_scheduling(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch,
                                                         stinkytofu, sia):
  """Expert scheduling mode 2 turns off the hardware VA_VDST and VM_VSRC checks; ExpertSchedulingMode 2 sets it at
  ScheduleIterAlg 3, and StinkyTofu sets it in every kernel it schedules. So the VALU that folds a staged-tile offset
  above 64 KiB into tmpVgpr must be done before the DS access that reads it, and a C read or staging store that reads
  tmpVgpr as its address must be done before the next write of tmpVgpr, whichever code makes it. Without the
  StinkyTofu backend the TDM block emits both waits. StinkyTofu derives them, with a count that lets the younger
  instructions stay outstanding, and leaves out the VM_VSRC wait once enough later LDS instructions have issued.
  MT256x256 bf16 stages 128 KiB, and with vector widths of 1 a thread's elements span more than 128 of its columns, so
  both the C read-back of beta and the staging fold."""
  import rocisa
  if not stinkytofu:
    monkeypatch.setattr(rocisa, "isSupportedByStinkyTofu", lambda version: False)
  # ExpertSchedulingMode 2 requires _ScheduleIterAlg 3, which ScheduleIterAlg 4 maps to 0: at ScheduleIterAlg 4 only
  # StinkyTofu's own mode 2 is on, and the TDM block emits no wait of its own.
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ScheduleIterAlg=sia, VectorWidthA=1, VectorWidthB=1,
                       StoreVectorWidth=1, ProblemType={"UseBeta": True})
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["ExpertSchedulingMode"] == (2 if sia == 3 else 0)
  assert ("STINKY_TOTAL_INST_BYTES" in asm) == stinkytofu
  raw = asm.splitlines()
  lines = [_code(line) for line in raw]
  assert any(re.fullmatch(r"s_setreg_imm32_b32 hwreg\(26, ?0, ?2\), (0x)?2", line, re.I) for line in lines)
  folds = [i for i, line in enumerate(raw) if "LDS offset above 64 KiB" in line]
  assert folds
  kinds = set()
  for dst in sorted({lines[i].split()[1].rstrip(",") for i in folds}):
    reads = re.compile(r"(?<![\w\[])" + re.escape(dst) + r"(?!\w)")
    for i in (i for i in folds if lines[i].split()[1].rstrip(",") == dst):
      j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("ds_") and reads.search(lines[k]))
      assert _waitCovers(lines, i, j, "va_vdst", ("v_",)), raw[i:j + 1]
    accesses = [i for i, line in enumerate(lines) if line.startswith("ds_") and reads.search(line)
                and ("load C element" in raw[i] or "stage D element" in raw[i])]
    kinds.update(raw[i].rpartition("//")[2].split()[0] for i in accesses)
    writes = {next((k for k in range(i + 1, len(lines)) if _writesVgpr(lines[k], dst)), None) for i in accesses}
    for k in sorted(writes - {None}):
      read = max(i for i in accesses if i < k)
      hidden = stinkytofu and sum(1 for n in range(read + 1, k)
                                  if lines[n].startswith("ds_")) >= _VM_VSRC_LDS_FOLLOWERS
      assert hidden or _waitCovers(lines, read, k, "vm_vsrc", _VM_VSRC_OPS), raw[read:k + 1]
  assert kinds == {"load", "stage"}, kinds


@pytest.mark.parametrize("streamk", [0, 3])
@pytest.mark.parametrize("tdm", [1])
def test_tdm_waits_survive_stinkytofu(gp_gfx1250, gfx1250_iim, assembler, capsys, tdm, streamk):
  """In the emitted assembly the drain of tensor_load_to_lds still comes before the next barrier, every
  tensor_store_from_lds follows an s_wait_dscnt after the last staging ds_store, and only the persistent kernel
  (StreamK 3) waits for the store before its skip label: s_endpgm waits for it in the other."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, TDMInst=3, StreamK=streamk)
  assert sol.get("Valid"), capsys.readouterr().out
  lines = asm.splitlines()
  # Only the StinkyTofu pipeline writes STINKY_TOTAL_INST_BYTES.
  assert "STINKY_TOTAL_INST_BYTES" in asm
  drains = [i for i, line in enumerate(lines)
            if _code(line).startswith("s_wait_tensorcnt") and "drain tensor_load_to_lds" in line]
  assert drains
  for drain in drains:
    barrier = _nextLine(lines, drain, ("s_barrier",))
    assert barrier is not None and any("main-loop LDS" in line for line in lines[barrier:barrier + 3]), lines[drain]
  _checkStoreWaits(lines, persistent=streamk == 3)


def _checkStoreWaits(lines, persistent):
  """Each tensor_store_from_lds follows an s_wait_dscnt after the last staging ds_store, and is waited for before its
  skip label exactly when the kernel is persistent."""
  stores = [i for i, line in enumerate(lines) if _code(line).startswith("tensor_store_from_lds")]
  assert stores
  for store in stores:
    staged = max(i for i in range(store) if _code(lines[i]).startswith("ds_store"))
    assert any(_code(line).startswith("s_wait_dscnt") for line in lines[staged + 1:store]), lines[staged:store + 1]
    skip = _nextLine(lines, store, ("label_TDMStoreSkip",))
    assert skip is not None, lines[store]
    waited = any(_code(line).startswith("s_wait_tensorcnt") for line in lines[store + 1:skip])
    assert waited == persistent, lines[store:skip + 1]


# Kernels whose TDM blocks end the program, and a persistent one, whose next tile reuses the staged tile's LDS.
_STORE_WAIT_PATHS = {
  "regular": ({}, False),
  "CompactLoopStore": ({"CompactLoopStore": True}, False),
  "MultipleBufferSingleKernel": ({"GlobalSplitU": 2, "GlobalSplitUAlgorithm": "MultipleBufferSingleKernel",
                                  "MbskPrefetchMethod": 0}, False),
  "StreamK": ({"StreamK": 3}, True),
}


@pytest.mark.parametrize("path", sorted(_STORE_WAIT_PATHS))
def test_tdm_store_waited_only_where_lds_is_reused(gp_gfx1250, gfx1250_iim, assembler, capsys, path):
  """s_endpgm waits for outstanding tensor stores, so only a persistent kernel waits for its tensor_store_from_lds:
  every other TDM block ends the program, the regular store, OptNLL, the reduced tile of MultipleBufferSingleKernel
  and the store after the CompactLoopStore loop alike."""
  overrides, persistent = _STORE_WAIT_PATHS[path]
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, **overrides)
  assert sol.get("Valid"), capsys.readouterr().out
  assert all(sol[k] == v for k, v in overrides.items() if k == "CompactLoopStore")
  _checkStoreWaits(asm.splitlines(), persistent)


_HANDOFF = ("hand compute LDS back to persistent TDM prefetch", "hand epilogue LDS back to persistent compute",
            "Sync before persistent re-entry")
_FLUSH_BARRIER = "every TDM store is done with the staged tile before the next tile writes LDS"


_MT128 = [16, 16, 32, 1, 1, 4, 4, 2, 2]


@pytest.mark.parametrize("mi, policy", [(None, {"StreamK": 3}), (None, {"StreamK": 3, "StreamKForceDPOnly": 1}),
                                        (None, {"StreamK": 4}), (None, {"StreamK": 3, "ClusterDim": [2, 1]}),
                                        (_MT128, _PAP)],
                         ids=["sk3", "dp", "sk4", "sk3_cluster", "dp_pap"])
def test_flush_has_no_duplicate_persistent_barrier(gp_gfx1250, gfx1250_iim, assembler, capsys, mi, policy):
  """A multi-wave persistent tile handoff ends with a workgroup barrier before the next tile's work, so the TDM flush
  adds none: from the end of every store section with a TDM store to the handoff barrier nothing writes LDS. With
  PrefetchAcrossPersistent the next tile's prefetch is issued before the epilogue and the next write of the staged
  tile comes in the next tile's epilogue, after the same barrier. The control, MT128x128 without TDM loads, has no
  flush barrier either."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=True, TDMInst=3, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  assert _FLUSH_BARRIER not in asm and "tensor_store_from_lds " in asm
  lines = asm.splitlines()
  ends = [i for i, line in enumerate(lines) if re.match(r"label_GW_End\w*:", line)]
  # The GlobalSplitU MultipleBuffer section ends at its own label and stores with buffer_store only.
  ends = [end for start, end in zip([0] + ends, ends) if any("tensor_store_from_lds " in x for x in lines[start:end])]
  assert ends
  for end in ends:
    handoff = next((i for i in range(end, len(lines)) if any(tag in lines[i] for tag in _HANDOFF)), None)
    assert handoff is not None, lines[end]
    writes = [code for code in map(_code, lines[end:handoff]) if code.startswith(("ds_store", "ds_write", "tensor_load_to_lds"))]
    assert not writes, (lines[end], writes[:2])
  csol, control = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=3)
  assert csol.get("Valid") and control, capsys.readouterr().out
  assert _FLUSH_BARRIER not in control


@pytest.mark.parametrize("streamk", [4, 5], ids=["sk4", "sk5"])
def test_queue_handoff_barrier_fences_the_flush(gp_gfx1250, gfx1250_iim, assembler, capsys, streamk):
  """Without TDM loads, epilogue vectors or a cluster the multi-wave tile handoff still ends with a workgroup barrier
  on every arm, including the static arm of a Hybrid kernel. From the end of every store section with a TDM store to
  that barrier nothing writes LDS, so the flush adds no barrier."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=0, StreamK=streamk)
  assert sol.get("Valid"), capsys.readouterr().out
  assert "tensor_store_from_lds " in asm
  lines = asm.splitlines()
  ends = [i for i, line in enumerate(lines) if re.match(r"label_GW_End\w*:", line)]
  ends = [end for start, end in zip([0] + ends, ends) if any("tensor_store_from_lds " in x for x in lines[start:end])]
  assert ends
  for end in ends:
    handoff = next((i for i in range(end, len(lines)) if any(tag in lines[i] for tag in _HANDOFF)), None)
    assert handoff is not None and "Sync before persistent re-entry" in lines[handoff], lines[end]
    writes = [code for code in map(_code, lines[end:handoff]) if code.startswith(("ds_store", "ds_write", "tensor_load_to_lds"))]
    assert not writes, (lines[end], writes[:2])
  assert not any(_FLUSH_BARRIER in line for line in lines)


@pytest.mark.parametrize("policy", [{"StreamK": 3, "StreamKForceDPOnly": 1}, {"StreamK": 4}], ids=["dp", "sk4"])
def test_persistent_kernels_stage_and_fence(gp_gfx1250, gfx1250_iim, assembler, capsys, policy):
  """DataParallel and StreamK 4 kernels store the tiles they complete through the TDM block, and after each
  TDM store's wait a barrier comes before the next tile's first tensor_load_to_lds."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, TDMInst=3, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  lines = asm.splitlines()
  stores = [i for i, line in enumerate(lines) if _code(line).startswith("tensor_store_from_lds")]
  assert stores
  for store in stores:
    wait = _nextLine(lines, store, ("s_wait_tensorcnt",))
    barrier = _nextLine(lines, wait, ("s_barrier",))
    load = _nextLine(lines, wait, ("tensor_load_to_lds",))
    assert barrier is not None and (load is None or barrier < load), lines[store]


@pytest.mark.parametrize("useBias, factorDim", [(1, 0), (2, 1)], ids=["along_m", "along_n"])
@pytest.mark.parametrize("streamk", [0, 3])
def test_staged_tile_goes_after_the_epilogue_vectors(gp_gfx1250, gfx1250_iim, assembler, capsys, streamk,
                                                     useBias, factorDim):
  """The bias and ScaleAlphaVec vectors, along M or N, keep LDS offset 0, as without TDMStoreInst, and the TDM
  block stages the D tile from a 256-byte boundary after them: its setup and the descriptors of the C load and
  the D store add that offset."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, StreamK=streamk,
                       ProblemType={"UseBias": useBias, "UseScaleAlphaVec": useBias})
  assert sol.get("Valid"), capsys.readouterr().out
  staged = tdmStorePitch(sol) * sol["MacroTile1"] * 2
  assert tdmStoreLdsBytes(sol) == staged
  assert sol["LdsOffsetBias"] == sol["LdsOffsetBiasNonGSU"] == sol["LdsOffsetBiasGSU"] == 0
  offset = sol["_TDMStoreLdsOffset"]
  assert offset % 256 == 0 and offset >= 256 * 4 * 2
  assert sol["LdsNumBytes"] >= offset + staged
  assert "add lds offset" not in asm
  # The vectors overlap the main-loop LDS, so every preload barriers before its stores.
  assert_every_vector_preload_barriers(asm)
  for beta, descriptors in (("0", 1), ("1", 2)):
    slot = int(re.search(r"^label_GW_B%s_FD%u_VW(\d+)_GSU1_Then:" % (beta, factorDim), asm, re.M).group(1))
    adds = [_code(line) for line in _tdmBlock(asm, beta, slot, factorDim).splitlines()
            if "LDS offset of the staged tile" in line]
    assert sum(add.startswith("v_add") for add in adds) == 1, adds
    assert sum(add.startswith("s_add_u32") for add in adds) == descriptors, adds
    assert all(str(offset) in add or hex(offset) in add for add in adds), adds


_VECTORS = {"ProblemType": {"UseBias": 1, "UseScaleAlphaVec": 1}}


@pytest.mark.parametrize("overrides", [{}, dict(_VECTORS, GlobalSplitU=-1), dict(_VECTORS, StreamK=3)],
                         ids=["plain", "gsu-1_vectors", "sk3_vectors"])
def test_staged_tile_over_main_loop_property(gp_gfx1250, gfx1250_iim, assembler, capsys, overrides):
  """The staged tile lies over the main-loop buffers:
  it starts at 0, or at the first 256-byte boundary after the epilogue vectors, and the setup fences the
  main-loop LDS. TDMStoreInst off reserves no tile."""
  for tdm in (False, True):
    sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, **deepcopy(overrides))
    assert sol.get("Valid"), capsys.readouterr().out
    offset = sol["_TDMStoreLdsOffset"]
    if not tdm:
      assert offset == 0 and tdmStoreLdsBytes(sol) == 0
      continue
    assert (offset > 0) == bool(overrides) and offset % 256 == 0 and offset >= sol["LdsOffsetBias"], offset
    assert sol["LdsNumBytes"] >= offset + tdmStoreLdsBytes(sol)
    assert "all waves are done with the main-loop LDS" in asm


@pytest.mark.parametrize("storeVectorWidth", [-1, 1])
def test_epilogue_vectors_keep_lds_offset_0(gp_gfx1250, gfx1250_iim, assembler, capsys, storeVectorWidth):
  """Neither setting of the switch adds an LDS offset to the addresses of the bias and ScaleAlphaVec vectors."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=storeVectorWidth,
                       ProblemType={"UseBias": 1, "UseScaleAlphaVec": 1})
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["LdsOffsetBias"] == 0 and sol["_TDMStoreLdsOffset"] > 0 and sol["_TDMStoreLdsOffset"] % 256 == 0
  assert not re.search(r"add (bias )?lds offset", asm)


def _skeleton(asm):
  """The global-write labels of a kernel in order, and how many of its instructions name each of them."""
  lines = [_code(line) for line in asm.splitlines()]
  names = [name for line in lines if line and not line.endswith(":") for name in re.findall(r"\blabel_GW_\w+", line)]
  return [line for line in lines if re.match(r"label_GW_\w+:$", line)], Counter(names)


@pytest.mark.parametrize("vectors", [False, True])
def test_store_vector_width_1_stores_one_tdm_block(gp_gfx1250, gfx1250_iim, assembler, capsys, vectors):
  """At store vector width 1 the store-width cascade of the switched-off kernel has the NonEdge block and one masked
  block, the narrowest and the one of the store vector width at once, which the M-edge, N-edge-only and corner tiles
  all reach. TDMStoreInst stores each beta through one TDM block of width 1 in their place, without the edge checks,
  and keeps the rest of the global write. With bias and ScaleAlphaVec the vectors keep LDS offset 0."""
  kernels = {}
  for tdm in (False, True):
    sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=tdm, StoreVectorWidth=1,
                         **({"ProblemType": {"UseBias": 1, "UseScaleAlphaVec": 1}} if vectors else {}))
    assert sol.get("Valid"), capsys.readouterr().out
    assert sol["StoreVectorWidth"] == 1
    assert "add lds offset" not in asm
    kernels[tdm] = asm
  assert _withoutDirectCascade(kernels[True], 1) == _withoutDirectCascade(kernels[False], 1)
  off, on = _stores(kernels[False]), _stores(kernels[True])
  lines = [code for code in map(_code, kernels[False].splitlines())
           if code and not code.startswith(("s_prefetch_inst_pc_rel", "s_set_vgpr_msb"))]
  for beta in "01":
    direct = off[("GSU1", beta)]
    assert direct["then"] == [1] and direct["nonEdge"] and not direct["tdm"] and direct["nonEdgeBuffer"], (beta, direct)
    end = lines.index("label_GW_B%s_FD0_VW1_GSU1_NonEdgeEnd:" % beta)
    assert lines[end + 1:end + 3] == ["label_GW_B%s_FD0_VW1_GSU1_%s:" % (beta, part) for part in ("Else", "Then")]
    direct = on[("GSU1", beta)]
    assert direct["then"] == direct["tdm"] == [1] and not direct["nonEdge"] and not direct["buffer"], (beta, direct)


def _descriptorTile0(lines):
  """tile0 of each D and C descriptor, in order: the "set tile0 to" that follows its "tensor_dim0 = SizeI - wg0*MT0".
  The A and B descriptors of the TDM loads set their own tile0 without that line."""
  tile0, pending = [], False
  for line in lines:
    if "tensor_dim0 = SizeI - wg0*MT0" in line:
      pending = True
    elif pending and "set tile0 to" in line:
      tile0.append(int(re.search(r"set tile0 to (\d+)", line).group(1)))
      pending = False
  return tile0


@pytest.mark.parametrize("policy", [{}, dict(_DATA_PARALLEL, mi=_MT128)], ids=["gsu1", "sk3"])
def test_pad_lays_out_the_staged_tile_at_the_padded_pitch(gp_gfx1250, gfx1250_iim, assembler, capsys, policy):
  """With the pad it derives a bf16 kernel stages D and reads C back at a pitch of MacroTile0 + pad elements: the
  thread's base and every wave's LDS address at that pitch, every element below 64 KiB at DS offset
  (column * pitch + row) * 2, every descriptor of D and C with tile0 the pitch and tensor_dim0 at most MT0, so that the
  pad rows lie outside the tensor, and the staged tile pitch x MacroTile1 x 2 bytes in LDS, for MT256x256 at
  GlobalSplitU 1 and MT128x128 with data-parallel StreamK 3."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  pad = sol["_TDMStoreLdsPad"]
  assert pad > 0
  pitch, bpe = sol["MacroTile0"] + pad, 2
  assert tdmStoreLdsBytes(sol) == pitch * sol["MacroTile1"] * bpe
  assert sol["LdsNumBytes"] >= sol["_TDMStoreLdsOffset"] + tdmStoreLdsBytes(sol)
  lines = asm.splitlines()
  setups = [_code(line) for line in lines if "* MT0 + pad" in line]
  bases = [_code(line) for line in lines if "its LDS address" in line]
  assert setups and all(int(code.rsplit(",", 1)[1], 0) == pitch for code in setups), setups[:2]
  assert bases and all(int(code.rsplit(",", 1)[1], 0) == pitch * bpe for code in bases), bases[:2]
  descriptors = asm.count("tensor_dim0 = SizeI - wg0*MT0")
  assert descriptors and _descriptorTile0(lines) == [pitch] * descriptors
  clamps = [_code(line) for line in lines if "pad rows lie outside the tensor" in line]
  assert len(clamps) == descriptors, clamps[:2]
  mt0 = sol["MacroTile0"]
  assert all(re.match(r"s_min_u32 (s\[?\d+\]?), \1, (%u|%s)$" % (mt0, hex(mt0)), clamp) for clamp in clamps), clamps[:2]
  checked = Counter()
  for line in lines:
    m = re.search(r"//.*(stage D|load C) element \((\d+), (\d+)\)", line)
    if not m or not _code(line).startswith("ds_"):
      continue
    full = (int(m.group(3)) * pitch + int(m.group(2))) * bpe
    if full + 16 <= DS_OFFSET_MAX:
      offset = re.search(r"offset:(\d+)", _code(line))
      assert (int(offset.group(1)) if offset else 0) == full, line
      checked[m.group(1)] += 1
  assert checked["stage D"] and checked["load C"], checked


def test_pad_steps_the_compact_loop_store_by_the_padded_pitch(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                             monkeypatch):
  """In the CompactLoopStore loop the staged tile's base steps by each iteration's rows at the padded pitch: the same
  kernel with its derived pad replaced by 0 (tdmStoreLdsPads patched to the 0 it ends with) steps by the same rows at
  MT0, so step * MT0 == unpadded step * (MT0 + pad). VAddU32 is v_add_nc_u32 on gfx1250."""
  import importlib
  # The package re-exports the Solution class under the module's name, so the module comes from sys.modules.
  solution = importlib.import_module("tensilelite.SolutionStructs.Solution")
  steps = {}
  for unpadded in (True, False):
    with monkeypatch.context() as patch:
      if unpadded:
        patch.setattr(solution, "tdmStoreLdsPads", lambda state: [0])
      sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ProblemType=_AUX_E,
                           **dict(_AUX_E_SOLUTION, CompactLoopStore=True))
    assert sol.get("Valid") and sol["CompactLoopStore"], capsys.readouterr().out
    code = [_code(line) for line in asm.splitlines() if "next iteration's rows of the staged tile" in line]
    assert code, "no TDM block loops more than once"
    found = [re.match(r"v_add(?:_nc)?_u32 \S+, (\w+), ", step) for step in code]
    assert all(found), code[:2]
    steps[sol["_TDMStoreLdsPad"]] = [int(m.group(1), 0) for m in found]
  pad = max(steps)
  assert sorted(steps) == [0, pad] and pad > 0, steps
  mt0 = sol["MacroTile0"]
  assert len(steps[pad]) == len(steps[0]), steps
  assert all(s0 > 0 and s * mt0 == s0 * (mt0 + pad) for s, s0 in zip(steps[pad], steps[0])), steps
  assert all(s % ((mt0 + pad) * 2) == 0 for s in steps[pad]), steps


@pytest.mark.parametrize("swap", [True, False], ids=["source_swap", "stepped_down_to_0"])
def test_no_pad_keeps_the_unpadded_tile(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, swap):
  """SourceSwap, whose derived pad is 0, and a kernel without SourceSwap whose pad steps down to 0 (tdmStoreLdsPads
  patched to the 0 it ends with) keep the pitch at MacroTile0: tile0 MT0, no clamp of tensor_dim0 and the unpadded LDS
  bytes."""
  import importlib
  solution = importlib.import_module("tensilelite.SolutionStructs.Solution")
  if not swap:
    monkeypatch.setattr(solution, "tdmStoreLdsPads", lambda state: [0])
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, SourceSwap=swap)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["_TDMStoreLdsPad"] == 0
  tile0 = _descriptorTile0(asm.splitlines())
  assert tile0 and set(tile0) == {sol["MacroTile0"]}
  assert "pad rows lie outside the tensor" not in asm and "* MT0 + pad" not in asm and "TDMSLP" not in asm
  assert tdmStoreLdsBytes(sol) == sol["MacroTile0"] * sol["MacroTile1"] * 2


def test_source_swap_0_derives_8_bytes_per_column(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """The bf16 kernel without SourceSwap derives a pad of 4 elements, 8 bytes per column, which the solution keeps:
  every descriptor of D and C has tile0 MacroTile0 + 4 and clamps tensor_dim0 to MacroTile0, and the kernel name
  carries no pad token."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["_TDMStoreLdsPad"] == 4 and tdmStorePitch(sol) == sol["MacroTile0"] + 4
  tile0 = _descriptorTile0(asm.splitlines())
  assert tile0 and set(tile0) == {sol["MacroTile0"] + 4}
  assert asm.count("pad rows lie outside the tensor") == len(tile0)
  assert "TDMSLP" not in asm


@pytest.mark.parametrize("swap, vwb, svw, pad", [(False, 1, 8, 8), (False, 1, 4, 4), (False, 2, 8, 4), (False, 8, 8, 4),
                                                 (True, 1, 1, 0), (True, 2, 1, 0), (True, 8, 1, 0)],
                         ids=["source_swap_0_vwb1", "source_swap_0_vwb1_svw4", "source_swap_0_vwb2",
                              "source_swap_0_vwb8", "source_swap_1_vwb1", "source_swap_1_vwb2", "source_swap_1_vwb8"])
def test_vector_width_b_selects_the_derived_pad(gp_gfx1250, gfx1250_iim, assembler, capsys, swap, vwb, svw, pad):
  """The bf16 kernel derives a pad of 8 elements, 16 bytes per column, without SourceSwap at a VectorWidthB of 1 and
  StoreVectorWidth 8; at StoreVectorWidth 4 its 8-byte stores keep 4 elements, 8 bytes, as an even VectorWidthB does;
  with SourceSwap it derives 0 at every VectorWidthB. Every descriptor of D and C has tile0 MacroTile0 + pad, and the
  kernel name carries no pad token."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, SourceSwap=swap, VectorWidthA=1, VectorWidthB=vwb,
                       StoreVectorWidth=svw)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["VectorWidthB"] == vwb and sol["StoreVectorWidth"] == svw and sol["_TDMStoreLdsPad"] == pad
  tile0 = _descriptorTile0(asm.splitlines())
  assert tile0 and set(tile0) == {sol["MacroTile0"] + pad}
  assert "TDMSLP" not in asm


@pytest.mark.parametrize("maxLds, pad", [(264192, 2), (263168, 1), (262144, 0)])
def test_pad_steps_down_while_the_padded_tile_does_not_fit_the_lds(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                   maxLds, pad):
  """fp32 D at MT256x256 stages (256 + pad) x 256 x 4 bytes over the main-loop buffers, more than they take, and
  derives the pads 2, 1 and 0. With MaxLDS below the tile of a pad the kernel takes the next pad instead of being
  rejected, down to the unpadded tile."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, StoreVectorWidth=8, MaxLDS=maxLds,
                       ProblemType={"DestDataType": "S"})
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["_TDMStoreLdsPad"] == pad
  assert tdmStoreLdsBytes(sol) == (sol["MacroTile0"] + pad) * sol["MacroTile1"] * 4 <= sol["LdsNumBytes"] <= maxLds


def test_solution_checks_the_d_vectors_once_their_widths_are_final(gp_gfx1250, gfx1250_iim, assembler, capsys,
                                                                  monkeypatch):
  """Solution asks tdmStoreVectorRejectReason after it resolves StoreVectorWidth -1 and _VectorStore, and rejects the
  solution with its reason."""
  import importlib
  # The package re-exports the Solution class under the module's name, so the module comes from sys.modules.
  solution = importlib.import_module("tensilelite.SolutionStructs.Solution")
  seen = []
  monkeypatch.setattr(solution, "tdmStoreVectorRejectReason",
                      lambda state: seen.append((state["StoreVectorWidth"], state["_VectorStore"])) or "vector check probe")
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True)
  assert not sol.get("Valid") and asm is None
  assert seen and set(seen) == {(8, 1)}, seen
  assert "vector check probe" in capsys.readouterr().out


def test_solution_rejects_with_the_reason(gp_gfx1250, gfx1250_iim, assembler, capsys):
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, GlobalSplitU=2)
  assert not sol.get("Valid") and asm is None
  assert "TDMStoreInst requires GlobalSplitU=1 or -1, or MultipleBufferSingleKernel" in capsys.readouterr().out


@pytest.mark.parametrize("sourceSwap", [False, True])
def test_local_split_u_stages_each_element_after_the_lsu_offset(gp_gfx1250, gfx1250_iim, assembler, capsys, sourceSwap):
  """With LocalSplitU=2, shaped like the LSU=2 kernels of the gfx1250 bf16 TN logic, each thread stages
  the elements it owns after the LDS reduction where the LSU global write would store them: the LSU
  offset goes into coord0 (coord1 with SourceSwap) after the reduction, the TDM setup reads that VGPR
  with nothing in the block writing it first, and the staging stores address the tile from the setup."""
  tdm = 1
  sol, asm = _emit_asm(gfx1250_iim, assembler, [16, 16, 32, 1, 1, 4, 4, 1, 2], TDMStoreInst=tdm,
                       SourceSwap=sourceSwap, WorkGroup=[16, 4, 2], DepthU=128)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["LocalSplitU"] == 2 and sol["NumThreads"] == 128 and sol["StoreVectorWidth"] == 4
  operands = lambda line: [op.strip() for op in _code(line).partition(" ")[2].split(",")]
  lines = asm.splitlines()
  dim = 1 if sourceSwap else 0
  offsets = [i for i, line in enumerate(lines) if "coord%u += LSU offset%u" % (dim, dim) in line]
  assert len(offsets) == 1 and "valid offset coord%u is zero." % (1 - dim) in asm
  lsuCoord = operands(lines[offsets[0]])[0]
  assert max(i for i, line in enumerate(lines) if "post-lsu local write" in line) < offsets[0]
  slot = 4
  stores = _stores(asm)
  for beta in "01":
    direct = stores[("GSU1", beta)]
    assert slot in direct["tdm"] and sorted(direct["tdm"]) == sorted(_blocks(tdm, vectorWidths=direct["then"]))
    then = re.search(r"^label_GW_B%s_FD0_VW%u_GSU1_Then:" % (beta, slot), asm, re.M)
    assert asm.count("\n", 0, then.start()) > offsets[0]
    block = _tdmBlock(asm, beta, slot).splitlines()
    setup = next(i for i, line in enumerate(block) if "tile column = coord1 - wg1*MT1" in line)
    plus0 = next(i for i in range(setup, len(block)) if block[i].rstrip().endswith("+ coord0"))
    coords = {1: operands(block[setup])[1], 0: operands(block[plus0])[2]}
    assert coords[dim] == lsuCoord, (block[setup], block[plus0])
    assert not [line for line in block[:setup] if operands(line)[0] == lsuCoord
                and not _code(line).startswith(("s_", "v_cmp", "buffer_store", "ds_store", "tensor_"))]
    staging = [line for line in block if "stage D element" in line]
    assert staging and all(operands(line)[0] == operands(block[setup])[0] for line in staging)


# The DS offset field is 16-bit unsigned. An element wider than one DS instruction is staged as
# offset + piece * width, so the piece that has to fit is the LAST one; the assembler rejects offset:65536
# with "expected a 16-bit unsigned offset".

@pytest.mark.parametrize("offset, span", [
  (0, 0), (0, 32), (DS_OFFSET_MAX, 0), (DS_OFFSET_MAX - 32, 32),
  (0xFFE0, 32), (0xFFF0, 16), (0x10000, 0), (0x1FFE0, 32), (0x20000, 32),
  (((128 - 1) * 256 + 255) * 4, 32),   # fp32 D over 128 columns per wave: the element alone passes 64 KiB
  (((128 - 1) * 256 + 255) * 8, 32),   # fp64 D over the same tile
])
def test_lds_split_keeps_every_piece_inside_the_ds_offset_field(offset, span):
  """Every piece the caller addresses fits the 16-bit field, and the fold plus the offset still name the same
  byte of the staged tile."""
  high, low = tdmStoreLdsSplit(offset, span)
  assert high + low == offset, "the split must address the same byte"
  assert low >= 0, "a DS offset is unsigned"
  assert low + span <= DS_OFFSET_MAX, "last piece %u does not fit the 16-bit DS offset field" % (low + span)


def test_lds_split_only_folds_when_it_has_to():
  """An element that fits with its span is addressed straight off the base register, with no extra VALU."""
  assert tdmStoreLdsSplit(0x1234, 32) == (0, 0x1234)
  assert tdmStoreLdsSplit(DS_OFFSET_MAX, 0) == (0, DS_OFFSET_MAX)
  assert tdmStoreLdsSplit(DS_OFFSET_MAX, 1)[0] != 0, "one byte past what fits does fold"


def test_lds_split_folds_whole_pages_while_the_span_still_fits():
  """The fold stays a multiple of 64 KiB where it can, so the DS offsets keep addressing within one page."""
  assert tdmStoreLdsSplit(0x10010, 16) == (0x10000, 0x10)


def test_lds_split_folds_the_whole_offset_when_the_page_remainder_cannot_hold_the_span():
  """At the top of a page the remainder has no room for the span, so the element's whole offset is folded and
  its pieces start at 0. Without a span the same offset still fits inline: it is the span that forces this."""
  assert tdmStoreLdsSplit(0xFFE0, 0) == (0, 0xFFE0)
  assert tdmStoreLdsSplit(0xFFE0, 32) == (0xFFE0, 0)


def test_lds_split_is_not_the_masking_form():
  """Folding `offset & ~0xFFFF` and keeping `offset & 0xFFFF` without the span would put the second 32-byte piece of
  an element at 0x1FFE0 at offset:65536. Pin that case."""
  offset, span = 0x1FFE0, 32
  assert (offset & 0xFFFF) + span > DS_OFFSET_MAX, "premise: the masking form overflows here"
  high, low = tdmStoreLdsSplit(offset, span)
  assert high + low == offset
  assert low + span <= DS_OFFSET_MAX


@pytest.mark.parametrize("policy", [{"StreamK": 0}, {"StreamK": 3}], ids=["sk0", "sk3"])
def test_c_load_wait_is_kept_before_the_barrier(gp_gfx1250, gfx1250_iim, assembler, capsys, policy):
  """In every beta TDM block the tensor_load_to_lds of C is waited for before the
  barrier after which the threads read C from the staged tile."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, TDMInst=3, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  lines, loads, block = asm.splitlines(), [], None
  for i, line in enumerate(lines):
    if line.startswith("label_GW_"):
      block = re.match(r"label_GW_B1_\w+_(?:Then|NonEdge):$", line)
    elif block and _code(line).startswith("tensor_load_to_lds"):
      loads.append(i)
  assert loads, "no tensor_load_to_lds of C in a beta store block"
  for load in loads:
    barrier = _nextLine(lines, load, ("s_barrier",))
    assert barrier is not None, lines[load]
    waits = [line for line in lines[load + 1:barrier] if _code(line).startswith("s_wait_tensorcnt")]
    assert waits, (lines[load], waits)


@pytest.mark.parametrize("term", ["UseE", "Gradient", "UseGateResidual", "OutputAmaxD"])
def test_each_term_has_epilogue_side_effects(term):
  """Each per-element output beyond C and D makes a kernel one whose edge TDM blocks keep the edge block."""
  pt = {"UseE": False, "Gradient": False, "UseGateResidual": False, "OutputAmaxD": False}
  assert not hasEpilogueSideEffects(pt)
  assert hasEpilogueSideEffects(dict(pt, **{term: True}))


# ProblemType additions, over the bf16 kernel of _params, of per-element outputs beyond C and D other than E. AmaxD
# needs fp8 D, which that kernel does not support, so test_each_term_has_epilogue_side_effects covers its term.
_SIDE_EFFECTS = {
  "gate_residual": {"UseGateResidual": True},
  "gradient_bias": {"Gradient": True, "UseBias": 1, "BiasSrc": "D", "BiasDataTypeList": ["s"]},
}


@pytest.mark.parametrize("effect", sorted(_SIDE_EFFECTS))
def test_side_effect_kernels_keep_the_edge_blocks(gp_gfx1250, gfx1250_iim, assembler, capsys, effect):
  """With UseGateResidual or Gradient with UseBias each edge TDM block is the edge block of the kernel with the switch
  off, with its vector width and its C loads, and stages D in place of its D stores."""
  _, base = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=False, ProblemType=_SIDE_EFFECTS[effect])
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, ProblemType=_SIDE_EFFECTS[effect])
  assert base and sol.get("Valid"), capsys.readouterr().out
  ref, blocks = _storeBlocks(base), _storeBlocks(asm)
  tdm = {k: v for k, v in blocks.items() if any(line.startswith("tensor_store_from_lds ") for line in v)}
  edges = [k for k in tdm if k.endswith("_Then")]
  assert edges and set(tdm) <= set(ref), sorted(tdm)
  pick = lambda lines, tc, op: _sameRegs([line for line in lines if line.startswith(op) and "s[sgprSrd%s:" % tc in line])
  for k in edges:
    assert not pick(tdm[k], "D", "buffer_store"), k
    assert sum("stage D element" in line for line in tdm[k]) == len(pick(ref[k], "D", "buffer_store")), k
    if k.startswith("B1_"):
      assert pick(tdm[k], "C", "buffer_load") == pick(ref[k], "C", "buffer_load") != [], k


def test_adaptive_gemm_1_keeps_the_edge_code_of_every_width(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """With per-element outputs beyond C and D, the gate residual here, AdaptiveGemm=1 is accepted and changes the edge
  code: at store vector width 8 the edge TDM blocks are the blocks of every width of the cascade, 8, 4, 2 and 1, each
  the edge block of its width in the kernel with the switch off, with its C loads, staging D in place of its D
  stores. Every width is staged, so complex double with E at store vector width 6 is rejected for the 48 bytes of its
  block of width 3, which neither AdaptiveGemm=0 nor LocalSplitU > 1 builds."""
  problemType = _SIDE_EFFECTS["gate_residual"]
  _, base = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=False, AdaptiveGemm=1, ProblemType=problemType)
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, AdaptiveGemm=1, ProblemType=problemType)
  assert base and sol.get("Valid") and sol["AdaptiveGemm"] and sol["StoreVectorWidth"] == 8, capsys.readouterr().out
  ref, blocks = _storeBlocks(base), _storeBlocks(asm)
  edges = {k: v for k, v in blocks.items()
           if k.endswith("_GSU1_Then") and any(line.startswith("tensor_store_from_lds ") for line in v)}
  for beta in "01":
    widths = {int(re.search(r"_VW(\d+)_", k).group(1)) for k in edges if k.startswith("B%s_" % beta)}
    assert widths == set(_VECTOR_WIDTHS[1]), (beta, sorted(edges))
  pick = lambda lines, tc, op: _sameRegs([line for line in lines if line.startswith(op) and "s[sgprSrd%s:" % tc in line])
  for k, v in edges.items():
    assert k in ref and not pick(v, "D", "buffer_store"), k
    assert sum("stage D element" in line for line in v) == len(pick(ref[k], "D", "buffer_store")), k
    if k.startswith("B1_"):
      assert pick(v, "C", "buffer_load") == pick(ref[k], "C", "buffer_load") != [], k
  state = _state(DestDataType=DataType("z"), StoreVectorWidth=6, UseE=True, AdaptiveGemm=1)
  assert tdmStoreVectorRejectReason(state) is not None
  assert tdmStoreVectorRejectReason(dict(state, AdaptiveGemm=0)) is None
  assert tdmStoreVectorRejectReason(dict(state, LocalSplitU=2)) is None


@pytest.mark.parametrize("tdmInst", [1, 2])
def test_one_sided_tdm_loads_are_rejected(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst):
  """TDMInst 1 and 2 load only A or only B with TDM, and Solution rejects both, so the TDM term of the handoff, which
  _handoffBarriersLds reads as A or B, only ever sees both."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=tdmInst, StreamK=3)
  assert not sol.get("Valid") and asm is None
  assert "Currently TDMA and TDMB must be enabled simultaneously" in capsys.readouterr().out


def test_lds_reject_names_the_staged_tile(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """The fp32 D tile of an MT256x512 kernel, staged over the main-loop buffers, takes more LDS than the kernel has, and
  the LDS reject says that TDMStoreInst stages it, with its size and offset."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 32, 1, 1, 8, 16, 2, 2], TDMStoreInst=True,
                       ProblemType={"DestDataType": "s"})
  out = capsys.readouterr().out
  assert not sol.get("Valid") and asm is None, out
  why = "; TDMStoreInst stages a %u-byte D tile from LDS offset %u" % (tdmStoreLdsBytes(sol), sol["_TDMStoreLdsOffset"])
  assert re.search(r"Kernel Uses \d+ > \d+ bytes of LDS" + re.escape(why), out), out


def _dsBytes(module):
  """The bytes of each DS store and load of an emitted module, from its mnemonics."""
  return [int(m.group(1)) // 8 for line in str(module).splitlines()
          for m in [re.match(r"\s*ds_(?:store|load)_[bu](\d+)", line)] if m]


@pytest.mark.parametrize("beta", [0, 1])
@pytest.mark.parametrize("svw", [3, 6])
@pytest.mark.parametrize("dest", sorted(_UNCOVERED))
def test_store_vector_widths_3_and_6_are_staged_whole_or_rejected(gp_gfx1250, gfx1250_iim, dest, svw, beta):
  """At store vector widths 3 and 6, with beta 0 and 1: a D vector tdmStoreVectorRejectReason accepts is staged by
  emitTDMStoreStaging, and with beta read back by emitTDMStoreLoadCElement, in DS instructions whose bytes add up to
  the vector; a vector it rejects is one the staging does not write whole."""
  from types import SimpleNamespace
  from toolchain_test_helpers import use_isa
  from tensilelite.Components.TDMStoreInst import emitTDMStoreLoadCElement, emitTDMStoreStaging

  use_isa((12, 5, 0), 32)
  bpe = int(DataType(dest).numBytes())
  states = SimpleNamespace(bpeCexternalGSU1=bpe, bpr=4, c=SimpleNamespace(startVgprValu=0),
                           memTokenLdsBuffer0=0, memTokenEpilogue=0)
  gwb = SimpleNamespace(parentWriter=SimpleNamespace(states=states), gwvw=svw, tdmStoreLdsBase=10, tmpVgpr=11,
                        kernel={"MacroTile0": 256,
                                "ProblemType": {"DestDataType": DataType(dest)}})

  def whole(emit):
    try:
      return sum(_dsBytes(emit())) == bpe * svw
    except Exception:  # a width dsStore or dsLoad does not take
      return False

  accepted = tdmStoreVectorRejectReason(_state(DestDataType=DataType(dest), StoreVectorWidth=svw)) is None
  assert accepted == (svw not in _UNCOVERED[dest])
  assert whole(lambda: emitTDMStoreStaging(gwb, [(0, 0, 0)])) == accepted
  if beta and accepted:
    assert whole(lambda: emitTDMStoreLoadCElement(gwb, SimpleNamespace(coordOffset0=0, coordOffset1=0), 20, 0))


_FOLD = "LDS offset above 64 KiB"


def _instructions(module):
  """The instructions of an emitted module, without comments."""
  return [code for code in map(_code, str(module).splitlines()) if re.match(r"[a-z][a-z0-9_]* ", code)]


def _stagedAddresses(module, base, tmp):
  """(the LDS byte each DS store of an emitted module addresses, from its address VGPR, the fold last added to that
  VGPR and its DS offset; the number of folds). The fold carries its literal in src0, the VOP2 form."""
  value, addresses, folds = {base: 0}, [], 0
  for line in str(module).splitlines():
    code = _code(line)
    if _FOLD in line:
      dst, high, src = [operand.strip() for operand in code.split(None, 1)[1].split(",")]
      assert (re.sub(r"\D", "", dst), re.sub(r"\D", "", src)) == (str(tmp), str(base)), line
      value[tmp], folds = int(high, 16), folds + 1
    elif code.startswith("ds_store"):
      addr = int(re.sub(r"\D", "", code.split(None, 1)[1].split(",")[0]))
      offset = re.search(r"offset:(\d+)", code)
      addresses.append(value[addr] + (int(offset.group(1)) if offset else 0))
  return addresses, folds


def test_staging_adds_each_fold_once_per_batch(gp_gfx1250, gfx1250_iim):
  """Only DS stores, which write no VGPR, run between the elements a batch stages, so an element whose offset needs the
  64 KiB fold already in tmpVgpr reuses it: with one batch each fold is added once per run of elements that share
  it, and every DS store addresses the byte it addresses when each element is staged on its own, with every other
  instruction the same. The C read-back is emitted between other code of the element loop, so it adds the fold of
  every element that needs one."""
  from types import SimpleNamespace
  from toolchain_test_helpers import use_isa
  from tensilelite.Components.TDMStoreInst import emitTDMStoreLoadCElement, emitTDMStoreStaging

  use_isa((12, 5, 0), 32)
  bpe, mt0, base, tmp = 4, 256, 10, 11
  states = SimpleNamespace(bpeCexternalGSU1=bpe, bpr=4, c=SimpleNamespace(startVgprValu=0),
                           memTokenLdsBuffer0=0, memTokenEpilogue=0)
  gwb = SimpleNamespace(parentWriter=SimpleNamespace(states=states), gwvw=1, tdmStoreLdsBase=base, tmpVgpr=tmp,
                        kernel={"MacroTile0": mt0,
                                "ProblemType": {"DestDataType": DataType("s")}})
  # Columns 62 and 63 lie below 64 KiB, 64 to 66 in the first fold and 130 in the second; then 63, which needs
  # none and leaves the second fold in tmpVgpr, and 64, which needs the first again.
  elements = [(i, row, column) for i, (row, column) in enumerate(
    [(0, 62), (255, 63), (0, 64), (7, 65), (255, 66), (0, 130), (9, 130), (1, 63), (2, 64)])]
  expected = [(column * mt0 + row) * bpe for _, row, column in elements]
  batch = emitTDMStoreStaging(gwb, elements)
  singles = [emitTDMStoreStaging(gwb, [element]) for element in elements]
  addresses, folds = _stagedAddresses(batch, base, tmp)
  assert addresses == [address for single in singles for address in _stagedAddresses(single, base, tmp)[0]] == expected
  assert (folds, sum(_stagedAddresses(single, base, tmp)[1] for single in singles)) == (3, 6)
  others = lambda module: [code for code in _instructions(module) if not code.startswith("v_add")]
  assert others(batch) == [code for single in singles for code in others(single)]
  loads = [emitTDMStoreLoadCElement(gwb, SimpleNamespace(coordOffset0=row, coordOffset1=column), 20, 0)
           for _, row, column in elements]
  assert [str(load).count(_FOLD) for load in loads] == [int(address > DS_OFFSET_MAX) for address in expected]


def _sgprWrites(module, words):
  """Run the scalar moves, ORs and shifts of an emitted module on `words`, {SGPR index: value}, and return the SGPRs
  it writes; any other instruction fails. Of the two sources of a shift, the literal is the shift amount."""
  index = lambda operand: int(re.fullmatch(r"s\[?(\d+)\]?", operand).group(1))
  value = lambda operand: words[index(operand)] if operand.startswith("s") else int(operand, 0)
  written = set()
  for code in _instructions(module):
    op, operands = code.split(None, 1)
    dst, *srcs = [operand.strip() for operand in operands.split(",")]
    if op == "s_mov_b32":
      result = value(srcs[0])
    elif op == "s_or_b32":
      result = value(srcs[0]) | value(srcs[1])
    elif op in ("s_lshl_b32", "s_lshr_b32"):
      (src,), (amount,) = [s for s in srcs if s.startswith("s")], [s for s in srcs if not s.startswith("s")]
      result = value(src) << int(amount, 0) if op == "s_lshl_b32" else value(src) >> int(amount, 0)
    else:
      raise AssertionError("not a scalar move, OR or shift: %s" % code)
    words[index(dst)] = result & 0xFFFFFFFF
    written.add(index(dst))
  return written


@pytest.mark.parametrize("numBytes, dataSize", [(1, 0), (2, 1), (8, 3)])
def test_store_descriptor_writes_only_its_live_words(gp_gfx1250, gfx1250_iim, numBytes, dataSize):
  """The descriptor of a tile of numBytes-byte elements, built over SGPRs that still hold stale bits: initOperands
  writes group0+0 and clears group1+0..4 and +7, once each, and no other word, since the caller writes group0+1..3 and
  setTensorStride0 writes group1+5..6. Every setter ORs its field, unmasked, into a cleared word, and data_size, log2
  of the element size, is set only when it is not 0, which the cleared word already holds."""
  from toolchain_test_helpers import use_isa
  from tensilelite.Components.TensorDataMover import TensorDataMoverStore

  use_isa((12, 5, 0), 32)
  g0, g1, tmp, sDim0, sDim1, sStride = 4, 8, 20, 21, 22, 23
  # Both dims exceed 16 bits, so each of them lands in two words.
  dim0, dim1, stride, tile0, tile1 = 0x12345, 0x6789A, 0xBCDEF, 256, 64
  words = {i: 0xFFFFFFFF for i in [*range(g0, g0 + 4), *range(g1, g1 + 8), tmp]}
  words.update({sDim0: dim0, sDim1: dim1, sStride: stride})
  tdm = TensorDataMoverStore([0])
  init = tdm.initOperands(g0, g1)
  cleared = {g1 + i for i in (0, 1, 2, 3, 4, 7)}
  assert _sgprWrites(init, words) == {g0} | cleared and len(_instructions(init)) == 1 + len(cleared)
  assert words[g0] == 1 and all(words[i] == 0 for i in cleared)
  setSize = tdm.setDataSize(numBytes, g1)
  assert len(_instructions(setSize)) == int(dataSize > 0)
  for module in (setSize, tdm.setTensorDim0(g1, sDim0, tmp), tdm.setTensorDim1(g1, sDim1, tmp),
                 tdm.setTensorTile0(g1, tile0), tdm.setTensorTile1(g1, tile1), tdm.setTensorStride0(g1, sStride)):
    _sgprWrites(module, words)
  low, high = lambda v: v & 0xFFFF, lambda v: v >> 16
  assert [words[g1 + i] for i in range(8)] == [dataSize << 16, low(dim0) << 16, high(dim0) | low(dim1) << 16,
                                                high(dim1) | tile0 << 16, tile1, stride, 0, 0]


_FP8_D = {"DataType": "F8", "MacDataTypeA": "F8", "MacDataTypeB": "F8", "DestDataType": "F8", "ComputeDataType": "S"}


@pytest.mark.parametrize("dest", ["fp8", "bf16"])
def test_one_byte_d_has_no_size_terms(gp_gfx1250, gfx1250_iim, assembler, capsys, dest):
  """With 1-byte D a byte offset is the element offset and data_size is 0, the value initOperands leaves, so no
  descriptor of D or C sets data_size or shifts its offset from the SRD to bytes, and no thread scales its address in
  the staged tile by bpe. bf16 D, the control, has each of them."""
  if dest == "fp8":
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=[16, 16, 64, 1, 1, 2, 2, 2, 2], TDMStoreInst=True,
                         StoreVectorWidth=1, ProblemType=_FP8_D)
  else:
    sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True)
  assert sol.get("Valid"), capsys.readouterr().out
  lines = asm.splitlines()
  # The TDM loads of A and B set data_size too, so only the lines that open each descriptor of the block are read.
  heads = ["\n".join(lines[max(0, i - 9):i]) for i, line in enumerate(lines) if "first thread id" in line]
  setups = sum("tile column = coord1 - wg1*MT1" in line for line in lines)
  wide = dest == "bf16"
  assert heads and setups, "no TDM block"
  sizes = [re.findall(r"Set data_size to (\d+)", head) for head in heads]
  assert (any(sizes) and all(s in ([], ["1"]) for s in sizes)) if wide else not any(sizes), sizes
  assert ("64-bit byte offset from Srd" in asm) == wide
  assert any(line.partition("//")[2].strip() == "* bpe" for line in lines) == wide


_D_ADDRESS = {
  "pure_gemm": ({}, False),
  "aux_e": (dict(_AUX_E_SOLUTION, ProblemType=_AUX_E), True),
  "gate_residual": ({"ProblemType": _SIDE_EFFECTS["gate_residual"]}, True),
}


@pytest.mark.parametrize("problem", sorted(_D_ADDRESS))
def test_tdm_block_computes_the_d_address_only_with_side_effects(gp_gfx1250, gfx1250_iim, assembler, capsys, problem):
  """A TDM block stages D in LDS and its tensor_store_from_lds takes the address of D from the descriptor, so its
  elements compute the buffer address of D only in a kernel with a per-element output beyond C and D, which may read
  it: no GlobalSplitU 1 edge TDM block of a pure GEMM kernel clips the D address to the out-of-bounds offset, and
  every one of the E and gate residual kernels does."""
  overrides, sideEffects = _D_ADDRESS[problem]
  sol, asm = _emit_asm(gfx1250_iim, assembler, TDMStoreInst=True, **overrides)
  assert sol.get("Valid"), capsys.readouterr().out
  edges = {k: v for k, v in _storeBlocks(asm).items()
           if k.endswith("_GSU1_Then") and any(line.startswith("tensor_store_from_lds ") for line in v)}
  clipped = {k for k, v in edges.items() if any("LDD clip if OOB" in line for line in v)}
  assert edges and clipped == (set(edges) if sideEffects else set()), (sorted(edges), sorted(clipped))


_ONE_WAVE = [16, 16, 32, 1, 1, 4, 4, 1, 1]


@pytest.mark.parametrize("streamk", [3, 5], ids=["sk3", "sk5"])
def test_one_wave_flush_adds_no_barrier(gp_gfx1250, gfx1250_iim, assembler, capsys, streamk):
  """A one-wave kernel without a cluster barrier has no workgroup barrier for syncThreads to emit, so when the tile
  handoff of a one-wave persistent kernel has no barrier, as with DebugPersistentKernelLoopForever or on the static
  arm of a StreamK 5 Hybrid kernel, the TDM flush adds none either, not even a skipped one."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_ONE_WAVE, TDMStoreInst=True, TDMInst=3, StreamK=streamk,
                       DebugPersistentKernelLoopForever=streamk == 3)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["NumThreads"] == sol["WavefrontSize"] and not sol["ClusterBarrier"] and "tensor_store_from_lds " in asm
  assert _FLUSH_BARRIER not in asm and "TDMStoreFlushDynamicArm" not in asm


def test_one_wave_cluster_kernel_keeps_the_flush_barrier(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """A one-wave kernel with a cluster barrier keeps its workgroup barriers, on which the cluster handshake is
  anchored, so when its tile handoff has no barrier, as with DebugPersistentKernelLoopForever, the TDM flush ends
  with one."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_ONE_WAVE, TDMStoreInst=True, TDMInst=3, StreamK=3,
                       ClusterDim=[2, 1], DebugPersistentKernelLoopForever=True)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["NumThreads"] == sol["WavefrontSize"] and sol["ClusterBarrier"]
  flushes = [line for line in asm.splitlines() if _FLUSH_BARRIER in line]
  assert flushes and all(_code(line).startswith("s_barrier") for line in flushes), flushes


# The LDS no-op atomic (AsmMemoryHelpers.ldsNoopAtomic): six lanes OR 0 into LDS dword 0 between DS stores and a tensor
# access of LDS, and s_wait_dscnt 0 then completes it. On ISA 12.5 a TDMStoreInst kernel runs one before every
# tensor_store_from_lds, one before the TDM load of C, one per wave ahead of its first tensor load of A, B or the
# metadata, one at each persistent tile handoff ahead of the next tile's tensor loads, and one at each work-item mailbox
# of a DynamicWorkQueue or Hybrid kernel; nothing else emits one.

_SAVE_EXEC = re.compile(r"^s_mov_b32 (s\d+), exec_lo$")
_DSCNT_0 = re.compile(r"^s_wait_dscnt 0(x0)?$")
_NOOP_MI = [16, 16, 32, 1, 1, 4, 4, 2, 2]


def _noopAtomics(lines):
  """(index of every ds_or_b32, problems). Each must be a whole no-op atomic: exec saved to an SGPR after the last DS
  store or tensor instruction before it, exactly six lanes, an address register and a data register set to 0 in
  between, exec restored from that SGPR before the next DS store or tensor instruction, and s_wait_dscnt 0 before the
  next tensor instruction."""
  atomics, problems = [], []
  for i, line in enumerate(lines):
    if not line.startswith("ds_or_b32 "):
      continue
    atomics.append(i)
    saves = [j for j in range(i) if _SAVE_EXEC.match(lines[j])]
    if not saves:
      problems.append("%u: no exec save" % i)
      continue
    between = lines[saves[-1]:i]
    addr, data = (op.strip() for op in line[len("ds_or_b32 "):].split(",")[:2])
    if any(prior.startswith(("ds_store", "tensor_")) for prior in between):
      problems.append("%u: a DS store or tensor instruction inside the no-op atomic" % i)
    if "s_mov_b32 exec_lo, 0x3f" not in between:
      problems.append("%u: not exactly six lanes" % i)
    if not any(prior.startswith("v_mov_b32 %s, " % addr) for prior in between):
      problems.append("%u: address register not set" % i)
    if not any(re.match(r"^v_mov_b32 %s, 0(x0)?$" % re.escape(data), prior) for prior in between):
      problems.append("%u: data register not 0" % i)
    after = next((j for j in range(i + 1, len(lines)) if lines[j].startswith(("ds_store", "tensor_"))), len(lines))
    if "s_mov_b32 exec_lo, " + _SAVE_EXEC.match(lines[saves[-1]]).group(1) not in lines[i + 1:after]:
      problems.append("%u: exec not restored before the next DS store or tensor instruction" % i)
    tensor = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("tensor_")), len(lines))
    if not any(_DSCNT_0.match(later) for later in lines[i + 1:tensor]):
      problems.append("%u: no s_wait_dscnt 0 before the next tensor instruction" % i)
  return atomics, problems


def _ordersDword0(lines, atomic):
  """Whether the address register of the ds_or_b32 at index atomic was last set to 0 before it."""
  addr = lines[atomic][len("ds_or_b32 "):].split(",")[0].strip()
  sets = [line.split(",", 1)[1].strip() for line in lines[:atomic] if line.startswith("v_mov_b32 %s, " % addr)]
  return bool(sets) and re.fullmatch(r"0x[0-9a-fA-F]+|\d+", sets[-1]) is not None and int(sets[-1], 0) == 0


# Over the kernel's control flow a DS write is pending until a no-op atomic pushes it, and the push is complete only at
# a later s_wait_dscnt 0: a plain wait does not complete a write that no atomic pushed.
_TENSOR_ACCESS = ("tensor_load_to_lds ", "tensor_store_from_lds ")
_DS_READS = ("ds_load", "ds_read", "ds_swizzle", "ds_permute", "ds_bpermute", "ds_nop", "ds_gws", "ds_param_load",
             "ds_direct_load")
_NOOP_OR = re.compile(r"^ds_or_b32 (v\S+), \1$")
_LABEL_ADD = re.compile(r"^s_add_i32 (\S+), (label_\w+), ")
# Lines from a long branch's label-offset s_add_i32 back to its farthest s_setpc_b64: SCLongBranchScc1's positive arm,
# s_getpc_b64 .. s_add_i32 / s_cmp_ge_i32 / s_cbranch_scc1 / s_abs_i32 / s_sub_u32 / s_subb_u32 / s_setpc_b64 / label /
# s_add_u32 / s_addc_u32 / s_setpc_b64, is 10 lines away.
_LONG_BRANCH_WINDOW = 12


def _sgprBase(reg):
  """The first SGPR of an operand: s82 and s[82:83] give 82, s[sgprX:sgprX+1] gives sgprX."""
  return re.sub(r"^s\[?", "", reg.strip()).split(":")[0].rstrip("]")


def _longBranchTarget(lines, labels, i):
  """The label of the long branch ending at the s_setpc_b64 of line i: s_getpc_b64 into the pair, s_add_i32 of the
  label's offset into a temporary, then the temporary added into the pair (forward) or, after s_abs_i32, subtracted
  from it (backward). SCLongBranchScc1 emits both directions back to back, so the s_setpc_b64 of its positive arm is
  _LONG_BRANCH_WINDOW lines after the s_add_i32. None when the pair was not loaded so."""
  pair = _sgprBase(lines[i][len("s_setpc_b64 "):])
  for j in range(i - 1, max(-1, i - 1 - _LONG_BRANCH_WINDOW), -1):
    m = _LABEL_ADD.match(lines[j])
    if m:
      into = re.compile(r"^s_(?:add|sub)_u32 (\S+), \1, %s$" % re.escape(m.group(1)))
      hit = next((into.match(later) for later in lines[j + 1:i] if into.match(later)), None)
      return labels[m.group(2)] if hit and _sgprBase(hit.group(1)) == pair else None
  return None


def _successors(lines):
  """The control flow successors of each code line of a kernel: branches, long branches to their label, and the next
  line otherwise. Any other computed jump fails, so the dataflow below never misses a path."""
  labels = {line[:-1]: i for i, line in enumerate(lines) if line.endswith(":") and " " not in line}

  def succ(i):
    line = lines[i]
    op = line.split()[0] if line else ""
    if op == "s_endpgm":
      return []
    if op == "s_branch":
      return [labels[line.split()[1]]]
    if op.startswith("s_cbranch_"):
      return [labels[line.split()[1]], i + 1]
    if op in ("s_setpc_b64", "s_swappc_b64", "s_rfe_b64"):
      target = _longBranchTarget(lines, labels, i) if op == "s_setpc_b64" else None
      assert target is not None, "line %u: a computed jump that is not a long branch: %s" % (i, line)
      return [target]
    return [i + 1] if i + 1 < len(lines) else []
  return succ


def _dsWritesReachingTensorAccesses(lines):
  """[(index of a tensor access of LDS, indices of the DS writes that reach it)]: the DS writes that reach the access
  over the kernel's control flow (branches, the main loop and the persistent loop back-edges) without an LDS no-op
  atomic and a later s_wait_dscnt 0 in between."""
  succ = _successors(lines)
  state, work, found = {0: (frozenset(), frozenset())}, [0], {}
  while work:
    i = work.pop()
    pending, pushed = state[i]
    line = lines[i]
    if line.startswith(_TENSOR_ACCESS) and (pending or pushed):
      found[i] = pending | pushed
    if _NOOP_OR.match(line):
      pending, pushed = frozenset(), pushed | pending
    elif line.startswith("ds_") and not line.startswith(_DS_READS):
      pending = pending | {i}
    elif _DSCNT_0.match(line):
      pushed = frozenset()
    for nxt in succ(i):
      old = state.get(nxt)
      new = (pending, pushed) if old is None else (old[0] | pending, old[1] | pushed)
      if new != old:
        state[nxt] = new
        work.append(nxt)
  return sorted(found.items())


def _handoffNoopAtomics(lines):
  """The no-op atomics of the persistent tile handoff: inside the persistent loop, and followed by the loop start,
  through the back-edge, before any tensor access of LDS."""
  if "label_PersistentLoopStart:" not in lines:
    return []
  succ = _successors(lines)
  start = lines.index("label_PersistentLoopStart:")
  handoff = []
  for atomic in (i for i, line in enumerate(lines) if i > start and line.startswith("ds_or_b32 ")):
    seen, work, loops, tensor = {atomic}, [atomic], False, False
    while work and not tensor:
      for nxt in succ(work.pop()):
        if nxt == start:
          loops = True
        elif nxt not in seen:
          tensor = tensor or lines[nxt].startswith(_TENSOR_ACCESS)
          seen.add(nxt)
          work.append(nxt)
    if loops and not tensor:
      handoff.append(atomic)
  return handoff


def _storeNoopAtomicProblems(lines):
  """What breaks the rule that each tensor_store_from_lds follows its own no-op atomic on LDS dword 0, with no DS store
  after the no-op atomic and the staging wait and a barrier between it and the store. The staging wait completes the
  no-op atomic too, so no other dscnt wait lies between it and the barrier."""
  atomics, problems = _noopAtomics(lines)
  stores = [i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds ")]
  if not stores:
    return problems + ["no tensor_store_from_lds"]
  guards = []
  for store in stores:
    before = [a for a in atomics if a < store]
    if not before:
      problems.append("%u: no no-op atomic before the TDM store" % store)
      continue
    atomic = before[-1]
    guards.append(atomic)
    if any(line.startswith("ds_store") for line in lines[atomic:store]):
      problems.append("%u: a DS store between the no-op atomic and the TDM store" % store)
    if not _ordersDword0(lines, atomic):
      problems.append("%u: the no-op atomic does not OR LDS dword 0" % store)
    waits = [j for j in range(atomic + 1, store) if lines[j].startswith("s_wait_dscnt")]
    if not waits or not any(line.startswith("s_barrier_wait") for line in lines[waits[0] + 1:store]):
      problems.append("%u: no staging wait and barrier between the no-op atomic and the TDM store" % store)
    barrier = next((j for j in range(atomic + 1, store) if lines[j].startswith("s_barrier_wait")), store)
    if sum(bool(_DSCNT_0.match(line)) for line in lines[atomic + 1:barrier]) > 1:
      problems.append("%u: a dscnt wait of the no-op atomic's own besides the staging wait" % store)
  if len(set(guards)) != len(guards):
    problems.append("TDM stores share a no-op atomic")
  return problems


def _cLoads(lines):
  """The index of each TDM load of C: the tensor_load_to_lds right before a TDMStoreLoadCSkip label."""
  return [i for i, line in enumerate(lines) if line.startswith("tensor_load_to_lds ")
          and any(later.startswith("label_TDMStoreLoadCSkip") for later in lines[i + 1:i + 6])]


def _cLoadNoopAtomicProblems(lines):
  """What breaks the rule that each TDM load of C follows its own no-op atomic on LDS dword 0, with no DS store or
  tensor instruction after it and a dscnt wait and a barrier between it and the load, and no second dscnt wait between
  it and the barrier."""
  atomics, problems = _noopAtomics(lines)
  loads = _cLoads(lines)
  if not loads:
    return problems + ["no TDM load of C"]
  guards = []
  for load in loads:
    before = [a for a in atomics if a < load]
    if not before:
      problems.append("%u: no no-op atomic before the TDM load of C" % load)
      continue
    atomic = before[-1]
    guards.append(atomic)
    if any(line.startswith(("ds_store", "tensor_")) for line in lines[atomic + 1:load]):
      problems.append("%u: a DS store or tensor instruction between the no-op atomic and the TDM load of C" % load)
    if not _ordersDword0(lines, atomic):
      problems.append("%u: the no-op atomic does not OR LDS dword 0" % load)
    waits = [j for j in range(atomic + 1, load) if _DSCNT_0.match(lines[j])]
    if not waits or not any(line.startswith("s_barrier_wait") for line in lines[waits[0] + 1:load]):
      problems.append("%u: no dscnt wait and barrier between the no-op atomic and the TDM load of C" % load)
    barrier = next((j for j in range(atomic + 1, load) if lines[j].startswith("s_barrier_wait")), load)
    if sum(bool(_DSCNT_0.match(line)) for line in lines[atomic + 1:barrier]) > 1:
      problems.append("%u: more than one dscnt wait between the no-op atomic and the barrier" % load)
  if len(set(guards)) != len(guards):
    problems.append("TDM loads of C share a no-op atomic")
  return problems


def _strayNoopAtomics(lines):
  """The ds_or_b32 lines of a kernel without a work-item mailbox that are none of TDMStoreInst's placements: the last
  one before each tensor_store_from_lds, the last one before each TDM load of C, the wave-start one and the
  tile-handoff one."""
  atomics = [i for i, line in enumerate(lines) if line.startswith("ds_or_b32 ")]
  guarded = [i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds ")] + _cLoads(lines)
  known = {max(a for a in atomics if a < g) for g in guarded if any(a < g for a in atomics)}
  known.update(_waveStartNoopAtomics(lines))
  known.update(_handoffNoopAtomics(lines))
  return [a for a in atomics if a not in known]


@pytest.mark.parametrize("policy", [{}, _DATA_PARALLEL, _PAP], ids=["one_tile", "data_parallel", "pap"])
@pytest.mark.parametrize("tdmInst", [3, 0], ids=["tdm_loads", "buffer_loads"])
def test_noop_atomic_precedes_every_tdm_store(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst, policy):
  """Each tensor_store_from_lds follows its own no-op atomic on LDS dword 0, after the last staging ds_store and before
  the staging wait and the barrier, with TDM loads or buffer loads, in one-tile and persistent kernels, also with
  PrefetchAcrossPersistent, whose staged tile lies outside the compute banks."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=True, TDMInst=tdmInst, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  problems = _storeNoopAtomicProblems([_code(line) for line in asm.splitlines()])
  assert not problems, problems


@pytest.mark.parametrize("policy", [{}, _DATA_PARALLEL, _PAP], ids=["one_tile", "data_parallel", "pap"])
@pytest.mark.parametrize("tdmInst", [0, 3], ids=["buffer_loads", "tdm_loads"])
def test_noop_atomic_precedes_every_tdm_c_load(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst, policy):
  """Each TDM load of C follows its own no-op atomic on LDS dword 0, then the dscnt wait and the barrier of the TDM
  block's setup: with a main loop that writes LDS with DS stores (buffer loads) and with TDM loads, in one-tile and
  persistent kernels, also with PrefetchAcrossPersistent, whose setup keeps that barrier for the no-op atomic."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=True, TDMInst=tdmInst, **policy)
  assert sol.get("Valid"), capsys.readouterr().out
  problems = _cLoadNoopAtomicProblems([_code(line) for line in asm.splitlines()])
  assert not problems, problems


@pytest.mark.parametrize("persistent", [False, True], ids=["one_tile", "data_parallel"])
@pytest.mark.parametrize("tdmInst, tdmStore", [(3, True), (0, True), (3, False), (0, False)],
                         ids=["tdm_loads_tdm_store", "buffer_loads_tdm_store", "tdm_loads", "buffer_loads"])
def test_noop_atomics_only_in_tdm_store_inst(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst, tdmStore,
                                             persistent):
  """Only TDMStoreInst emits the LDS no-op atomic: with it every ds_or_b32 is one of its placements, the tile-handoff
  one only in a persistent kernel with tensor loads, and without it the kernel has no ds_or_b32, with TDM loads or
  buffer loads, in one-tile and persistent kernels."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=tdmStore, TDMInst=tdmInst,
                       **(_DATA_PARALLEL if persistent else {}))
  assert sol.get("Valid"), capsys.readouterr().out
  lines = [_code(line) for line in asm.splitlines()]
  if tdmStore:
    assert not _strayNoopAtomics(lines), _strayNoopAtomics(lines)
    assert bool(_handoffNoopAtomics(lines)) == (persistent and tdmInst == 3)
  else:
    assert not any(line.startswith("ds_or_b32 ") for line in lines)


def test_noop_atomic_fences_only_where_stinkytofu_schedules(gfx1250_iim):
  """The scheduling fences around the no-op atomic go only into a kernel StinkyTofu reschedules, the only pipeline that
  consumes them; elsewhere the six instructions keep their emitted order and no fence reaches the assembler."""
  from rocisa import rocIsa
  from rocisa_test_state import preserve_rocisa_kernel_state
  from tensilelite.AsmMemoryHelpers import ldsNoopAtomic, stinkyTofuSchedules
  assert stinkyTofuSchedules({"_StinkyTofuOptLevel": 0}) and not stinkyTofuSchedules({"_StinkyTofuOptLevel": None})
  assert not stinkyTofuSchedules({}) and not stinkyTofuSchedules({"_StinkyTofuOptLevel": 0, "UseSubtileImpl": True})
  # The exec register is spelled for rocisa's active kernel, which an earlier test may have left at any target.
  with preserve_rocisa_kernel_state():
    rocIsa.getInstance().setKernel((12, 5, 0), 32)
    text = {fences: str(ldsNoopAtomic(4, 4, 6, 32, 0, [0], "test", fences)) for fences in (False, True)}
  assert text[True].count("scheduling_fence") == 4 and "scheduling_fence" not in text[False]
  for fences in (False, True):
    lines = [_code(line) for line in text[fences].splitlines() if _code(line) and _code(line) != "scheduling_fence"]
    assert lines == ["s_mov_b32 s6, exec_lo", "v_mov_b32 v4, 0x0", "s_mov_b32 exec_lo, 0x3f", "ds_or_b32 v4, v4",
                     "s_mov_b32 exec_lo, s6"], lines


def test_noop_atomic_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Mutation controls for the store-side, load-of-C and placement tests: their checks fail when the store-side or
  load-of-C no-op atomic is dropped, when a no-op atomic moves past the TDM store or the TDM load of C it orders, gets a
  dscnt wait of its own besides the one ahead of the barrier or ORs another dword than 0, and when a ds_or_b32 appears
  outside TDMStoreInst's placements."""
  import tensilelite.Components.TDMStoreInst as tdmStoreInst
  from rocisa.code import Module

  def emit():
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=True, TDMInst=3, **_DATA_PARALLEL)
    assert sol.get("Valid"), capsys.readouterr().out
    return [_code(line) for line in asm.splitlines()]

  lines = emit()
  assert not _storeNoopAtomicProblems(lines) and not _cLoadNoopAtomicProblems(lines)
  assert not _strayNoopAtomics(lines)
  for guarded, check in ((next(i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds ")),
                          _storeNoopAtomicProblems), (_cLoads(lines)[0], _cLoadNoopAtomicProblems)):
    atomic = max(i for i in range(guarded) if lines[i].startswith("ds_or_b32 "))
    assert check(lines[:atomic] + lines[atomic + 1:guarded + 1] + [lines[atomic]] + lines[guarded + 1:])
    assert check(lines[:atomic + 1] + ["s_wait_dscnt 0x0"] + lines[atomic + 1:])
    addr = lines[atomic][len("ds_or_b32 "):].split(",")[0].strip()
    assert check(lines[:atomic] + ["v_mov_b32 %s, 0x100" % addr] + lines[atomic:])
  first = next(i for i, line in enumerate(lines) if line.startswith("ds_or_b32 "))
  store = next(i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds "))
  staged = max(i for i in range(store) if lines[i].startswith("ds_store"))
  assert _strayNoopAtomics(lines[:staged] + [lines[first]] + lines[staged:])

  for name, check in (("_storeNoopAtomic", _storeNoopAtomicProblems), ("_cLoadNoopAtomic", _cLoadNoopAtomicProblems)):
    monkeypatch.setattr(tdmStoreInst, name, lambda *args, **kwargs: Module("dropped"))
    assert check(emit()), name
    monkeypatch.undo()


def _waveStartNoopAtomics(lines):
  """The no-op atomics ahead of the first tensor_load_to_lds that is not a TDM load of C."""
  cLoads = set(_cLoads(lines))
  first = next((i for i, line in enumerate(lines) if line.startswith("tensor_load_to_lds ") and i not in cLoads), None)
  return [] if first is None else [i for i in range(first) if lines[i].startswith("ds_or_b32 ")]


def _waveStartProblems(lines, expected, persistent):
  """What breaks the rule for the wave-start no-op atomic: expected, exactly one whole no-op atomic on LDS dword 0
  ahead of the first tensor load of A, B or the metadata, and of the persistent loop in a persistent kernel; not
  expected, none there."""
  atomics, problems = _noopAtomics(lines)
  start = _waveStartNoopAtomics(lines)
  if not expected:
    return problems + (["no-op atomics at the wave start: %s" % start] if start else [])
  if len(start) != 1:
    return problems + ["%u no-op atomics at the wave start" % len(start)]
  if persistent and start[0] > lines.index("label_PersistentLoopStart:"):
    problems.append("the wave-start no-op atomic is inside the persistent loop")
  if not _ordersDword0(lines, start[0]):
    problems.append("the wave-start no-op atomic does not OR LDS dword 0")
  return problems


@pytest.mark.parametrize("persistent", [False, True], ids=["one_tile", "data_parallel"])
@pytest.mark.parametrize("tdmInst, tdmStore", [(3, True), (0, True), (3, False), (0, False)],
                         ids=["tdm_loads_tdm_store", "buffer_loads_tdm_store", "tdm_loads", "buffer_loads"])
def test_wave_start_noop_atomic(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst, tdmStore, persistent):
  """In a TDMStoreInst kernel that loads A or B with tensor loads, each wave runs one no-op atomic on LDS dword 0 ahead
  of its first tensor load, outside the persistent loop; without TDMStoreInst, or with buffer loads, none."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=tdmStore, TDMInst=tdmInst,
                       **(_DATA_PARALLEL if persistent else {}))
  assert sol.get("Valid"), capsys.readouterr().out
  problems = _waveStartProblems([_code(line) for line in asm.splitlines()], tdmStore and tdmInst == 3, persistent)
  assert not problems, problems


def test_wave_start_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Mutation controls for test_wave_start_noop_atomic: its check fails when the wave-start no-op atomic is dropped or
  loses its wait, and when a kernel without TDMStoreInst gets one."""
  import tensilelite.KernelWriter as kernelWriter
  from rocisa.code import Module

  def emit(tdmStore):
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=tdmStore, TDMInst=3, **_DATA_PARALLEL)
    assert sol.get("Valid"), capsys.readouterr().out
    return [_code(line) for line in asm.splitlines()]

  lines = emit(True)
  assert not _waveStartProblems(lines, True, True)
  start = _waveStartNoopAtomics(lines)[0]
  first = next(i for i in range(start, len(lines)) if lines[i].startswith("tensor_load_to_lds "))
  assert _waveStartProblems(lines[:start] + lines[start + 1:], True, True)
  assert _waveStartProblems([line for i, line in enumerate(lines) if not (start < i < first and _DSCNT_0.match(line))],
                            True, True)
  monkeypatch.setattr(kernelWriter, "tensorLoadNoopAtomic", lambda *args, **kwargs: Module("dropped"))
  assert _waveStartProblems(emit(True), True, True)
  monkeypatch.undo()
  monkeypatch.setattr(kernelWriter, "isTensorLoadNoopAtomic", lambda kernel: True)
  assert _waveStartProblems(emit(False), False, True)


_DYNAMIC = {"StreamK": 4}
_HYBRID = {"StreamK": 5}


def _fetchMailboxes(raw):
  """[(index of the mailbox ds_store, index of its publish barrier)] of the mailboxes of work items popped from the
  queue, found from the v_mov of the work item index ahead of the mailbox ds_store."""
  lines = [_code(line) for line in raw]
  boxes = []
  for i, line in enumerate(raw):
    if "Move work item index to vgpr" not in line:
      continue
    store = next((j for j in range(i + 1, len(lines)) if lines[j].startswith("ds_store_b32 ")), None)
    barrier = next((j for j in range(store + 1, len(lines)) if lines[j].startswith("s_barrier_signal")), None) \
      if store is not None else None
    if barrier is not None:
      boxes.append((store, barrier))
  return boxes


def _mailboxNoopAtomicProblems(raw, expected):
  """What breaks the rule for the work-item mailboxes of a queue-based kernel with tensor loads: expected, at each
  mailbox of a popped work item one whole no-op atomic between the mailbox ds_store and the publish barrier, with
  s_wait_dscnt 0 before the barrier and none between the store and the no-op atomic, so one wait completes both, and
  every other ds_or_b32 at one of TDMStoreInst's placements; not expected, none at any such mailbox."""
  lines = [_code(line) for line in raw]
  atomics, problems = _noopAtomics(lines)
  boxes = _fetchMailboxes(raw)
  if not boxes:
    problems.append("no mailbox of a popped work item")
  inBoxes = set()
  for store, publish in boxes:
    inside = [a for a in atomics if store < a < publish]
    inBoxes.update(inside)
    if not expected:
      if inside:
        problems.append("%u: a no-op atomic at the mailbox" % publish)
    elif len(inside) != 1:
      problems.append("%u: %u no-op atomics between the mailbox store and the publish barrier" % (publish, len(inside)))
    elif not any(_DSCNT_0.match(line) for line in lines[inside[0] + 1:publish]):
      problems.append("%u: no s_wait_dscnt 0 between the no-op atomic and the publish barrier" % publish)
    elif any(_DSCNT_0.match(line) for line in lines[store + 1:inside[0]]):
      problems.append("%u: a dscnt wait between the mailbox store and the no-op atomic" % publish)
  stray = [a for a in _strayNoopAtomics(lines) if a not in inBoxes]
  if stray:
    problems.append("no-op atomics outside the placements: %s" % stray)
  return problems


@pytest.mark.parametrize("tdmStore", [True, False], ids=["tdm_store", "no_tdm_store"])
@pytest.mark.parametrize("assignment, workAssignment", [(_DYNAMIC, "DynamicWorkQueue"), (_HYBRID, "Hybrid")],
                         ids=["dynamic", "hybrid"])
def test_mailbox_noop_atomic(gp_gfx1250, gfx1250_iim, assembler, capsys, assignment, workAssignment, tdmStore):
  """Each work-item mailbox of a DynamicWorkQueue or Hybrid TDMStoreInst kernel with tensor loads runs one no-op atomic
  per wave between the mailbox ds_store and the publish barrier, ahead of the tile's tensor loads; without
  TDMStoreInst, none."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=tdmStore, TDMInst=3, **assignment)
  assert sol.get("Valid"), capsys.readouterr().out
  assert sol["WorkAssignment"] == workAssignment
  problems = _mailboxNoopAtomicProblems(asm.splitlines(), tdmStore)
  assert not problems, problems


def test_mailbox_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Mutation controls for test_mailbox_noop_atomic: its check fails when the mailbox no-op atomic is dropped, moved
  behind the publish barrier or loses its wait, when a dscnt wait comes back between the mailbox store and the no-op
  atomic, when the kernel emits it nowhere, and when a kernel without TDMStoreInst gets one."""
  import tensilelite.Components.WorkAssignment as workAssignment

  def emit(tdmStore):
    sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=tdmStore, TDMInst=3, **_DYNAMIC)
    assert sol.get("Valid"), capsys.readouterr().out
    return asm.splitlines()

  raw = emit(True)
  assert not _mailboxNoopAtomicProblems(raw, True)
  publish = _fetchMailboxes(raw)[0][1]
  atomic = max(i for i in range(publish) if _code(raw[i]).startswith("ds_or_b32 "))
  assert _mailboxNoopAtomicProblems(raw[:atomic] + raw[atomic + 1:], True)
  assert _mailboxNoopAtomicProblems(raw[:atomic] + raw[atomic + 1:publish + 1] + [raw[atomic]] + raw[publish + 1:], True)
  assert _mailboxNoopAtomicProblems([line for i, line in enumerate(raw)
                                     if not (atomic < i < publish and _DSCNT_0.match(_code(line)))], True)
  store = max(i for i in range(atomic) if _code(raw[i]).startswith("ds_store_b32 "))
  assert _mailboxNoopAtomicProblems(raw[:store + 1] + ["s_wait_dscnt 0x0"] + raw[store + 1:], True)
  monkeypatch.setattr(workAssignment, "_mailboxNoopAtomicOn", lambda kernel: False)
  assert _mailboxNoopAtomicProblems(emit(True), True)
  monkeypatch.setattr(workAssignment, "_mailboxNoopAtomicOn", lambda kernel: True)
  assert _mailboxNoopAtomicProblems(emit(False), False)


# Persistent TDMStoreInst kernels with tensor loads, one per way a tile ends and the next one starts: StaticGrid
# StreamK 3 with bias and scaleAlphaVec, whose epilogue stages the vectors in LDS and whose partial tiles end without a
# TDM store; data-parallel, also with PrefetchAcrossPersistent, which issues the next tile's tensor loads before the
# epilogue; DynamicWorkQueue; Hybrid, which also runs StaticGrid's arm; and one wave, whose handoff has no wait or
# barrier of its own.
_ONE_WAVE_MI = [16, 16, 32, 1, 1, 4, 4, 1, 1]
_REENTRY = {
  "static_grid_partials_vectors": ({"StreamK": 3, **_VECTORS}, _NOOP_MI),
  "data_parallel": (_DATA_PARALLEL, _NOOP_MI),
  "data_parallel_pap": (_PAP, _NOOP_MI),
  "dynamic_work_queue": (_DYNAMIC, _NOOP_MI),
  "hybrid": (_HYBRID, _NOOP_MI),
  "one_wave": (_DATA_PARALLEL, _ONE_WAVE_MI),
}


def _biasStagingStores(lines):
  """The DS stores that stage the bias in LDS: between a label_Load_Bias label and label_Load_Bias_End."""
  stores, inside = [], False
  for i, line in enumerate(lines):
    if line.startswith("label_Load_Bias_End"):
      inside = False
    elif line.startswith("label_Load_Bias"):
      inside = True
    elif inside and line.startswith("ds_store"):
      stores.append(i)
  return stores


def _emitReentry(gfx1250_iim, assembler, capsys, path):
  overrides, mi = _REENTRY[path]
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=mi, TDMStoreInst=True, TDMInst=3, **overrides)
  assert sol.get("Valid"), capsys.readouterr().out
  return sol, asm.splitlines()


@pytest.mark.parametrize("path", sorted(_REENTRY))
def test_ds_writes_reach_tensor_accesses_only_through_noop_atomics(gp_gfx1250, gfx1250_iim, assembler, capsys, path):
  """In persistent TDMStoreInst kernels with tensor loads no DS write reaches a tensor access of LDS without a no-op
  atomic and a later s_wait_dscnt 0 in between, over the kernel's control flow: within a tile, through the tile handoff
  and the persistent loop's back-edge into the next tile's tensor loads, and on the StreamK partial-tile path, which
  ends without a TDM store. Each kernel has a tile-handoff no-op atomic besides its work-item mailboxes."""
  sol, raw = _emitReentry(gfx1250_iim, assembler, capsys, path)
  lines = [_code(line) for line in raw]
  assert "label_PersistentLoopStart:" in lines
  if path == "static_grid_partials_vectors":
    assert _biasStagingStores(lines) and any(line.startswith("label_SK_Partials") for line in lines)
  if path == "one_wave":
    assert sol["NumThreads"] == sol["WavefrontSize"]
  boxes = _fetchMailboxes(raw)
  assert [a for a in _handoffNoopAtomics(lines) if not any(store < a < publish for store, publish in boxes)]
  problems = _dsWritesReachingTensorAccesses(lines)
  assert not problems, [(lines[t], sorted(lines[w] for w in writes)[:3]) for t, writes in problems[:3]]


def test_reentry_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Mutation controls for test_ds_writes_reach_tensor_accesses_only_through_noop_atomics: its check fails when the
  tile-handoff no-op atomic is dropped, on the bias staging stores of a partial tile, and when the store-side no-op
  atomic is dropped."""
  import tensilelite.Components.TDMStoreInst as tdmStoreInst
  import tensilelite.Components.WorkAssignment as workAssignment
  from rocisa.code import Module

  def emit():
    return [_code(line) for line in _emitReentry(gfx1250_iim, assembler, capsys, "static_grid_partials_vectors")[1]]

  assert not _dsWritesReachingTensorAccesses(emit())
  monkeypatch.setattr(workAssignment, "tensorLoadNoopAtomic", lambda *args, **kwargs: Module("dropped"))
  lines = emit()
  bias = set(_biasStagingStores(lines))
  assert any(bias & writes for _, writes in _dsWritesReachingTensorAccesses(lines))
  monkeypatch.undo()
  monkeypatch.setattr(tdmStoreInst, "_storeNoopAtomic", lambda *args, **kwargs: Module("dropped"))
  assert _dsWritesReachingTensorAccesses(emit())


_ISA_GATE_POLICIES = {"one_tile": {}, "data_parallel": _DATA_PARALLEL, "dynamic": _DYNAMIC}


def _emitGated(gfx1250_iim, assembler, capsys, policy):
  """The lines of a gfx1250 TDMStoreInst kernel with TDM loads and beta."""
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_NOOP_MI, TDMStoreInst=True, TDMInst=3, **_ISA_GATE_POLICIES[policy])
  assert sol.get("Valid"), capsys.readouterr().out
  return asm.splitlines()


def _isaGateProblems(raw, gate, policy):
  """Problems of the no-op atomics of an _emitGated kernel against the ISA gate. Open (ISA 12.5): one at each TDM
  store, each TDM load of C and the wave start, and at the tile handoff only in the data-parallel kernel; the work-item
  mailbox one in the DynamicWorkQueue kernel. Closed (any other ISA): no ds_or_b32, while the TDM stores remain."""
  lines = [_code(line) for line in raw]
  if not any(line.startswith("tensor_store_from_lds ") for line in lines):
    return ["no tensor_store_from_lds"]
  if not gate:
    return ["%u: ds_or_b32 with the ISA gate closed" % i for i, line in enumerate(lines)
            if line.startswith("ds_or_b32 ")]
  if policy == "dynamic":
    return list(_mailboxNoopAtomicProblems(raw, True))
  persistent = policy == "data_parallel"
  problems = list(_storeNoopAtomicProblems(lines)) + list(_cLoadNoopAtomicProblems(lines)) + \
    list(_waveStartProblems(lines, True, persistent))
  if bool(_handoffNoopAtomics(lines)) != persistent:
    problems.append("tile-handoff no-op atomic %s" % ("missing" if persistent else "in a one-tile kernel"))
  return problems


@pytest.mark.parametrize("version", [(12, 5, 0), (12, 5, 1), (12, 6, 0), (11, 5, 0), (9, 5, 0)],
                         ids=["isa_12_5_0", "isa_12_5_1", "isa_12_6_0", "isa_11_5_0", "isa_9_5_0"])
def test_noop_atomic_only_on_isa_12_5(version):
  """The LDS no-op atomic is emitted only on ISA 12.5 (gfx125x): isLdsNoopAtomicIsa, which the TDM store and C-load
  placements check, holds for 12.5.0 and 12.5.1 and for no other ISA, and so do isTensorLoadNoopAtomic (wave start,
  tile handoff) and the mailbox check of a DynamicWorkQueue TDMStoreInst kernel with tensor loads."""
  import tensilelite.Components.WorkAssignment as workAssignment
  from tensilelite.AsmMemoryHelpers import isLdsNoopAtomicIsa, isTensorLoadNoopAtomic

  kernel = {"ISA": version, "TDMStoreInst": True, "enableTDMA": True, "enableTDMB": True,
            "WorkAssignment": "DynamicWorkQueue"}
  checks = (isLdsNoopAtomicIsa(kernel), isTensorLoadNoopAtomic(kernel), workAssignment._mailboxNoopAtomicOn(kernel))
  assert checks == (version[:2] == (12, 5),) * 3, checks


@pytest.mark.parametrize("gate", [True, False], ids=["open", "closed"])
@pytest.mark.parametrize("policy", sorted(_ISA_GATE_POLICIES))
def test_noop_atomic_placements_follow_the_isa_gate(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch, policy,
                                                    gate):
  """Every no-op atomic of a gfx1250 TDMStoreInst kernel with tensor loads goes through isLdsNoopAtomicIsa: open, as
  on ISA 12.5, the kernel has every placement of its policy; closed, as on any other ISA, it has no ds_or_b32 while
  its TDM stores remain, one-tile, data-parallel and DynamicWorkQueue."""
  import tensilelite.AsmMemoryHelpers as asmMemoryHelpers
  import tensilelite.Components.TDMStoreInst as tdmStoreInst

  if not gate:
    for module in (asmMemoryHelpers, tdmStoreInst):
      monkeypatch.setattr(module, "isLdsNoopAtomicIsa", lambda kernel: False)
  problems = _isaGateProblems(_emitGated(gfx1250_iim, assembler, capsys, policy), gate, policy)
  assert not problems, problems


def test_isa_gate_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys, monkeypatch):
  """Mutation controls for the ISA gate tests: the closed-gate check fails when the gate is closed on one side only,
  the TDM store and C-load placements of TDMStoreInst or those of isTensorLoadNoopAtomic (wave start, tile handoff,
  work-item mailbox), and an ISA 12.6 kernel takes the no-op atomics once the ISA check is dropped."""
  import tensilelite.AsmMemoryHelpers as asmMemoryHelpers
  import tensilelite.Components.TDMStoreInst as tdmStoreInst
  import tensilelite.Components.WorkAssignment as workAssignment

  for module in (tdmStoreInst, asmMemoryHelpers):
    with monkeypatch.context() as patch:
      patch.setattr(module, "isLdsNoopAtomicIsa", lambda kernel: False)
      found = _isaGateProblems(_emitGated(gfx1250_iim, assembler, capsys, "dynamic"), False, "dynamic")
      assert found and all("ds_or_b32" in problem for problem in found), (module.__name__, found)
  monkeypatch.setattr(asmMemoryHelpers, "isLdsNoopAtomicIsa", lambda kernel: True)
  kernel = {"ISA": (12, 6, 0), "TDMStoreInst": True, "enableTDMA": True, "WorkAssignment": "DynamicWorkQueue"}
  assert asmMemoryHelpers.isTensorLoadNoopAtomic(kernel) and workAssignment._mailboxNoopAtomicOn(kernel)


# Persistent stores complete at the flush. A successor can be primed before that flush.
_PAP_STORE_WAIT_KERNELS = [(3, 1), (3, 2), (0, 2)]
_PAP_STORE_WAIT_IDS = ["tdm_loads_pgr1", "tdm_loads_pgr2", "buffer_loads_pgr2"]
_PPS_IMMEDIATE = re.compile(r"^s_c?mov_b32 s\[sgprPersistentPrefetchState\], (0x[0-9a-fA-F]+|\d+)$")
_SKIP_PREFETCH_BRANCH = re.compile(r"^s_cbranch_scc1 (label_PersistentSkipPrefetch\w*)$")
_TENSORCNT_0 = re.compile(r"^s_wait_tensorcnt 0(x0)?$")
_PRIMED_MERGE = re.compile(r"^label_SK_PrefetchPrimedMerge\w*:$")


def _emitPapKernel(gfx1250_iim, assembler, capsys, tdmInst, pgr, **overrides):
  sol, asm = _emit_asm(gfx1250_iim, assembler, mi=_MT128, TDMStoreInst=True, TDMInst=tdmInst, PrefetchGlobalRead=pgr,
                       **dict(_PAP, **overrides))
  assert sol.get("Valid") and sol["_PrefetchAcrossPersistentEnabled"], capsys.readouterr().out
  assert "STINKY_TOTAL_INST_BYTES" in asm and "label_PersistentLoopStart:" in asm
  return asm.splitlines()


def _tensorOrderProblems(lines, issues, accesses):
  """Track each issuer through a tensor drain, then a workgroup signal and wait. Follow both sides of
  every branch, including the per-wave transfer skips, the persistent handoff and the loop back-edge."""
  assert issues and accesses
  succ = _successors(lines)
  state, work, found = {0: frozenset()}, [0], {}
  while work:
    i = work.pop()
    live = state[i]
    op = lines[i].split()[0] if lines[i] else ""
    if i in accesses and live:
      found[i] = live
    if i in issues:
      live = live | {(i, "issued")}
    elif _TENSORCNT_0.match(lines[i]):
      live = frozenset((src, "drained" if phase == "issued" else phase) for src, phase in live)
    elif op == "s_barrier":
      live = frozenset((src, phase) for src, phase in live if phase == "issued")
    elif op == "s_barrier_signal":
      live = frozenset((src, "signalled" if phase == "drained" else phase) for src, phase in live)
    elif op == "s_barrier_wait":
      live = frozenset((src, phase) for src, phase in live if phase != "signalled")
    for nxt in succ(i):
      old = state.get(nxt)
      new = live if old is None else old | live
      if new != old:
        state[nxt] = new
        work.append(nxt)
  assert issues <= state.keys() and accesses <= state.keys()
  return found


def _stagedTileWriteProblems(raw):
  lines = [_code(line) for line in raw]
  stores = {i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds ")}
  writes = set(_cLoads(lines)) | {i for i, line in enumerate(raw)
                                  if lines[i].startswith("ds_store") and "stage D element" in line}
  return _tensorOrderProblems(lines, stores, writes)


@pytest.mark.parametrize("tdmInst, pgr", _PAP_STORE_WAIT_KERNELS, ids=_PAP_STORE_WAIT_IDS)
def test_pap_store_wait_completes_at_the_flush(gp_gfx1250, gfx1250_iim, assembler, capsys, tdmInst, pgr):
  """Require the issuing wave's wait at flush and the cross-wave fence before another write of the tile."""
  raw = _emitPapKernel(gfx1250_iim, assembler, capsys, tdmInst, pgr)
  _checkStoreWaits(raw, persistent=True)
  assert not _stagedTileWriteProblems(raw)


def _papLoads(lines):
  """Next-tile tensor loads inside the guarded reservation, not the current tile's prologue or the C load."""
  loads = set()
  for i, line in enumerate(lines):
    branch = _SKIP_PREFETCH_BRANCH.match(line)
    if branch:
      end = lines.index(branch.group(1) + ":", i)
      loads.update(j for j in range(i + 1, end) if lines[j].startswith("tensor_load_to_lds "))
  return loads


@pytest.mark.parametrize("pgr", [1, 2])
def test_pap_loads_complete_before_the_first_lds_atomic(gp_gfx1250, gfx1250_iim, assembler, capsys, pgr):
  """Either PAP bank may be filled. The first OR is at D flush for beta zero and at C setup otherwise.
  Both precede the branch around a wave's clipped transfer. Also check every path to the handoff OR."""
  raw = _emitPapKernel(gfx1250_iim, assembler, capsys, 3, pgr)
  lines = [_code(line) for line in raw]
  loads = _papLoads(lines)
  atomics, problems = _noopAtomics(lines)
  assert loads and not problems and _handoffNoopAtomics(lines)
  assert all(_ordersDword0(lines, i) for i in atomics)
  assert not _tensorOrderProblems(lines, loads | set(_cLoads(lines)), set(atomics))

  # Independently remove completion and rendezvous after prefetch, keeping the store drains.
  # Both beta paths must have a reachable, distinct first atomic that the mutation exposes.
  firstC = min(_cLoads(lines))
  firstD = next(i for i, line in enumerate(lines) if line.startswith("tensor_store_from_lds "))
  guards = {max(a for a in atomics if a < op) for op in (firstC, firstD)}
  assert len(guards) == 2
  for opcode in ("s_wait_tensorcnt", "s_barrier"):
    mutant = ["" if min(loads) < i < max(guards) and op.startswith(opcode) else op for i, op in enumerate(lines)]
    assert guards <= _tensorOrderProblems(mutant, loads, set(atomics)).keys()


def _prefetchStateProblems(raw):
  """What breaks the rule that a tile which issues no prefetch, the last one of each workgroup included, reaches its
  flush with bit 0 of PersistentPrefetchState clear: the kernel enters with the bit clear, the next tile clears it once
  it has merged the primed group, and only a prefetch block sets it, after the branch past the block that is taken when
  no next assignment is reserved."""
  lines = [_code(line) for line in raw]
  writes = [(i, int(m.group(1), 0)) for i, m in enumerate(map(_PPS_IMMEDIATE.match, lines)) if m]
  problems = []
  entry = [value for i, value in writes if "not primed at kernel entry" in raw[i]]
  if not entry or any(value & 1 for value in entry):
    problems.append("the kernel does not enter with bit 0 clear")
  merges = [i for i, line in enumerate(lines) if _PRIMED_MERGE.match(line)]
  if not merges:
    problems.append("no merge of a primed group")
  for merge in merges:
    end = next((j for j in range(merge + 1, len(lines)) if lines[j].endswith(":") or lines[j].startswith("s_branch")
                or lines[j].startswith("s_cbranch_")), len(lines))
    if not any(merge < i < end and not value & 1 for i, value in writes):
      problems.append("%u: the merge of the primed group leaves bit 0 set" % merge)
  primed = [i for i, value in writes if value & 1]
  if not primed:
    problems.append("bit 0 is never set")
  for i in primed:
    branch = next((j for j in range(i - 1, -1, -1) if _SKIP_PREFETCH_BRANCH.match(lines[j])), None)
    if branch is None or _SKIP_PREFETCH_BRANCH.match(lines[branch]).group(1) + ":" not in lines[i + 1:]:
      problems.append("%u: bit 0 is set outside a prefetch block" % i)
  return problems


def test_pap_prefetch_state_is_set_only_after_a_reservation(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Bit 0 of PersistentPrefetchState is set only inside a reserved prefetch block and cleared after the primed merge,
  so the last tile of a workgroup reaches its flush with the bit clear."""
  raw = _emitPapKernel(gfx1250_iim, assembler, capsys, 3, 2)
  assert not _prefetchStateProblems(raw)


def test_pap_store_wait_checks_fail_on_mutations(gp_gfx1250, gfx1250_iim, assembler, capsys):
  """Expose the issued-store path without removing any barriers, then break the barriers alone."""
  raw = _emitPapKernel(gfx1250_iim, assembler, capsys, 3, 1)
  lines = [_code(line) for line in raw]
  _checkStoreWaits(raw, persistent=True)
  assert not _stagedTileWriteProblems(raw) and not _prefetchStateProblems(raw)
  # Removing just flush waits leaves later drains on the path to the next staged write. Keep C's
  # load waits, but remove both sets of store protection and require a still-issued store as witness.
  cWaits = {next(j for j in range(i + 1, len(lines)) if _TENSORCNT_0.match(lines[j])) for i in _cLoads(lines)}
  noWait = [line for i, line in enumerate(raw) if i in cWaits or not _TENSORCNT_0.match(lines[i])]
  with pytest.raises(AssertionError):
    _checkStoreWaits(noWait, persistent=True)
  found = _stagedTileWriteProblems(noWait)
  assert any(phase == "issued" for live in found.values() for _, phase in live)
  noBarrier = [line for line, op in zip(raw, lines) if not op.startswith("s_barrier")]
  assert _stagedTileWriteProblems(noBarrier)

  primed = next(i for i, line in enumerate(lines)
                if _PPS_IMMEDIATE.match(line) and int(_PPS_IMMEDIATE.match(line).group(1), 0) & 1)
  targets = {j: _SKIP_PREFETCH_BRANCH.match(lines[j]).group(1) for j in range(primed)
             if _SKIP_PREFETCH_BRANCH.match(lines[j])}
  first = min(j for j, target in targets.items() if target == targets[max(targets)])
  assert _prefetchStateProblems(raw[:first] + [raw[primed]] + raw[first:primed] + raw[primed + 1:])
  cleared = {next(j for j in range(merge + 1, len(lines)) if _PPS_IMMEDIATE.match(lines[j]))
             for merge, line in enumerate(lines) if _PRIMED_MERGE.match(line)}
  assert cleared and _prefetchStateProblems([line for i, line in enumerate(raw) if i not in cleared])

  # Model a conditional deferral entirely in the emitted buffer-load kernel, leaving its waits intact.
  forced = _emitPapKernel(gfx1250_iim, assembler, capsys, 0, 2)
  assert not _stagedTileWriteProblems(forced)
  for i in reversed([i for i, line in enumerate(forced) if _code(line).startswith("tensor_store_from_lds ")]):
    skip = next(_code(op)[:-1] for op in forced[i + 1:] if _code(op).startswith("label_TDMStoreSkip"))
    forced.insert(i + 1, "s_cbranch_scc1 " + skip)
  assert _stagedTileWriteProblems(forced)
